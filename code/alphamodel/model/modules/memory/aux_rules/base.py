"""Auxiliary-rule protocol of the memory.aux slot: what a rule sees during the sequence forward and what it returns.

A rule is an nn.Module owned by the step driver (driver.aux) and active only inside AlphaVLA.forward_sequence; act,
write_memory_step and the other inference entries never call it. Per sequence forward the driver calls, in order:

  begin_sequence(AuxSequence)                     once, before step 0, outside any recomputed region
  per control step t:
    begin_step(StepInfo)                          rows of step t (kind, pos, valid, reset), R = B * noise repetitions
    observe(block, x_reg, readout_minus_q, ...)   once per selected DiT block, after that block's write and read
    end_step() -> (aux_loss | None, metrics)      after the last block; abort_step() instead when the step is dropped
  reduce(per-step results) -> (aux_loss, metrics) once, after the last step; the framework adds weight * aux_loss

observe gets, for the block's TTT shell at step t:
  x_reg            [R, N_reg, D_e]     the shell input at the register positions: the attention output that feeds the
                                       K/V projections of this step's write (the register input x_t, before the
                                       shell's RMSNorm)
  readout_minus_q  [R, H_act, H_m, d]  f_{W_t}(q) - q at the action tokens: the per-head memory read of the actions
                                       without its residual, before the output LayerNorm, o_proj and gate
  step             the StepInfo of step t; padded rows have valid=False and must be masked by the rule
  read_only        driver.read_only(block, query, pos_tau): reads W_t, the state step t just wrote (the state the
                   action tokens read), with queries the rule supplies; it writes nothing and returns f_W(q) - q
Tensors arrive connected to the training graph: a target must be detached by the rule (stop-grad); a prediction made
through read_only carries gradients into the query, the shell's write path (k/v/lr projections, input norm, the
registers) and every earlier step. N_reg = memory.num_registers, H_act = action horizon, D_e = DiT width,
H_m = memory.ttt.num_heads, d = memory.ttt.head_dim; read_only queries are [R, S_q, H_m, d] (or [R, S_q, D_e] with
project=True) with integer positions [R, S_q] or [R].

Recomputation: with memory.recompute step or sqrt, backward re-runs control steps, so begin_step, observe and end_step
run again during backward with the same inputs. A rule therefore (1) keeps cross-step data such as the targets saved at
step tau detached, and keeps it until the next begin_sequence (not cleared in end_step or reduce); (2) draws random
numbers (tau samples) in begin_sequence, best from a private generator so the action-noise stream stays as without the
rule, or inside a step only from the global torch generator (checkpoint replays it); (3) returns per-step losses from
end_step and leaves accumulation to reduce, because results of re-run steps are discarded.
"""

from abc import ABCMeta, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from alphamodel.model.modules.memory.drivers.base import StepInfo

ReadOnly = Callable[..., torch.Tensor]  # driver.read_only(block, query, pos_tau, *, project=False, subtract_query=True)
StepResult = tuple[torch.Tensor | None, dict[str, torch.Tensor]]


@dataclass
class AuxSequence:
    """The sequence forward a rule observes next.

    Components:
        kind, pos: Long [R, T]; valid, reset: Bool [R, T]. Row r is memory row r (noise repetitions tiled as
            StepInfo.repeat does), column t is control step t; reset[:, 0] is True.
        record: True on telemetry forwards (memory.telemetry.every_steps); metrics are reported only then.
        training: The model is in training mode.
        extras: Episode-level columns of the batch rows, {name: list of length B} as the data side passes them
            (read.sequence.extras), or None; memory row r belongs to batch row r % B.
    """

    kind: torch.Tensor
    pos: torch.Tensor
    valid: torch.Tensor
    reset: torch.Tensor
    record: bool
    training: bool
    extras: dict[str, list] | None = None

    @property
    def rows(self) -> int:
        return self.kind.shape[0]

    @property
    def steps(self) -> int:
        return self.kind.shape[1]


class AuxRule(nn.Module, metaclass=ABCMeta):
    """One memory.aux rule; a subclass registers its name in registry.AUX_RULES.

    Components:
        blocks: Selected DiT block indices, ascending (observe is called for each, in this order).
        num_heads, head_dim: Fast-weight head layout H_m, d of read_only queries.
        num_registers, hidden_dim: N_reg and D_e of x_reg.
    """

    name = ""

    def __init__(self, aux_cfg: Any, memory_cfg: Any, hidden_dim: int, blocks: tuple[int, ...]) -> None:
        """Keep the shapes every rule needs; subclasses create their parameters after calling this.

        Args:
            aux_cfg: memory.aux subtree (name, weight and the rule's own keys).
            memory_cfg: framework.memory subtree.
            hidden_dim: DiT width D_e.
            blocks: Selected DiT block indices.
        """
        super().__init__()
        self.blocks = tuple(blocks)
        self.num_heads, self.head_dim = memory_cfg.ttt.num_heads, memory_cfg.ttt.head_dim
        self.num_registers, self.hidden_dim = memory_cfg.num_registers, hidden_dim

    @classmethod
    def validate_config(cls, aux_cfg: Any, memory_cfg: Any) -> None:
        """Check the rule's own keys of memory.aux before any module is built; raise ValueError on the first."""

    def begin_sequence(self, sequence: AuxSequence) -> None:
        """Start one sequence forward: sample per-row offsets here and drop the previous sequence's saved data."""

    @abstractmethod
    def begin_step(self, step: StepInfo) -> None:
        """Start control step t; step has one row per memory row."""

    @abstractmethod
    def observe(
        self,
        block: int,
        x_reg: torch.Tensor,
        readout_minus_q: torch.Tensor,
        *,
        step: StepInfo,
        read_only: ReadOnly,
    ) -> None:
        """See one block of step t (shapes in the module docstring)."""

    @abstractmethod
    def end_step(self) -> StepResult:
        """Finish step t: its auxiliary loss (a scalar, or None when the step has nothing to supervise) and metrics."""

    def abort_step(self) -> None:
        """Drop the partial data of a discarded step (an error, or a recomputation that stopped early)."""

    def reduce(self, results: list[StepResult]) -> StepResult:
        """Combine the steps of one sequence forward; override for another weighting.

        Args:
            results: end_step results of the forward's steps, in time order.

        Returns:
            The mean of the step losses that are not None (None when there is none), and each metric averaged over
            the steps that report it (detached float32).
        """
        losses = [loss for loss, _ in results if loss is not None]
        loss = torch.stack(losses).mean() if losses else None
        series: dict[str, list[torch.Tensor]] = {}
        for _, metrics in results:
            for key, value in metrics.items():
                series.setdefault(key, []).append(value.detach().float())
        return loss, {key: torch.stack(values).mean(dim=0) for key, values in series.items()}
