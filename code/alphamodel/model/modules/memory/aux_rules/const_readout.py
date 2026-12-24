"""Example memory.aux rule const_readout: read the fast weights with learned queries and regress a constant.

It shows and tests the slot's path; it is not a training objective. Per selected block it learns queries
p [num_queries, H_m, d]; at control step t it reads W_t at RoPE position t - offset (clamped at 0) through
driver.read_only and takes the mean squared error of f_W(q) - q against memory.aux.target over the valid rows. The
gradient reaches p and, through W_t, the write path of every earlier step. On telemetry forwards it fills the two
slot channels: aux/recall_by_offset/<bucket> with this offset's loss, and aux/target_std_min with the smallest
per-dimension std over rows of the action readout (readout_minus_q averaged over action tokens, the target the
recall rule B regresses), so a collapsing readout shows even though this rule's own target is constant.
"""

from typing import Any

import torch
from torch import nn

from alphamodel.model.modules.memory.aux_rules.base import AuxRule, AuxSequence, ReadOnly, StepResult
from alphamodel.model.modules.memory.drivers.base import StepInfo
from alphamodel.model.modules.memory.telemetry import recall_by_offset, target_std_min

DEFAULTS = {"num_queries": 4, "offset": 2, "target": 0.0}


def _option(aux_cfg: Any, name: str):
    """A key of memory.aux, or its default when the recipe leaves it out."""
    value = aux_cfg.get(name) if aux_cfg is not None else None
    return DEFAULTS[name] if value is None else value


class ConstReadout(AuxRule):
    """Constant-target readout regression through driver.read_only.

    Components:
        queries: ParameterDict str(block) -> [num_queries, H_m, d], normal(0, memory.ttt.init_std).
    """

    name = "const_readout"

    def __init__(self, aux_cfg: Any, memory_cfg: Any, hidden_dim: int, blocks: tuple[int, ...]) -> None:
        super().__init__(aux_cfg, memory_cfg, hidden_dim, blocks)
        self.num_queries = int(_option(aux_cfg, "num_queries"))
        self.offset = int(_option(aux_cfg, "offset"))
        self.target = float(_option(aux_cfg, "target"))
        shape = (self.num_queries, self.num_heads, self.head_dim)
        self.queries = nn.ParameterDict({str(block): nn.Parameter(torch.empty(shape)) for block in self.blocks})
        for parameter in self.queries.values():
            nn.init.normal_(parameter, std=memory_cfg.ttt.init_std)
        self._record = False
        self._losses: list[torch.Tensor] = []
        self._readouts: list[torch.Tensor] = []

    @classmethod
    def validate_config(cls, aux_cfg: Any, memory_cfg: Any) -> None:
        for name, minimum in (("num_queries", 1), ("offset", 0)):
            value = _option(aux_cfg, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"memory.aux.{name} must be an integer >= {minimum}, got {value!r}")
        target = _option(aux_cfg, "target")
        if isinstance(target, bool) or not isinstance(target, (int, float)) or target != target:
            raise ValueError(f"memory.aux.target must be a number, got {target!r}")

    def begin_sequence(self, sequence: AuxSequence) -> None:
        self._record = sequence.record

    def begin_step(self, step: StepInfo) -> None:
        self._losses, self._readouts = [], []

    def observe(
        self,
        block: int,
        x_reg: torch.Tensor,
        readout_minus_q: torch.Tensor,
        *,
        step: StepInfo,
        read_only: ReadOnly,
    ) -> None:
        rows = step.valid  # [R]
        if not bool(rows.any()):
            return
        batch = step.rows
        query = self.queries[str(block)].unsqueeze(0).expand(batch, -1, -1, -1)  # [R, Q, H_m, d]
        pos_tau = (step.pos - self.offset).clamp_min(0)[:, None].expand(batch, self.num_queries)  # [R, Q]
        prediction = read_only(block, query, pos_tau)  # f_{W_t}(q) - q, [R, Q, H_m, d]
        error = (prediction - self.target).square().mean(dim=(1, 2, 3))  # [R]
        self._losses.append(error[rows].mean())
        if self._record:
            readout = readout_minus_q.detach()[rows].mean(dim=1)  # [R_valid, H_m, d]
            self._readouts.append(readout.flatten(start_dim=1))  # [R_valid, H_m * d]

    def end_step(self) -> StepResult:
        losses, readouts = self._losses, self._readouts
        self._losses, self._readouts = [], []
        if not losses:
            return None, {}
        loss = torch.stack(losses).mean()
        metrics = {}
        if self._record:
            offsets = torch.full((1,), self.offset, dtype=torch.long, device=loss.device)
            metrics.update(recall_by_offset(loss.detach()[None], offsets))
            metrics.update(target_std_min(torch.cat(readouts)))
        return loss, metrics

    def abort_step(self) -> None:
        self._losses, self._readouts = [], []
