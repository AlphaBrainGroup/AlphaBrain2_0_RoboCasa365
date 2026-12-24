"""Memory-driver protocol: who writes, when states are committed, and how they persist across control steps.

A driver owns one TTT shell per selected DiT block and the per-row fast-weight states. The framework brackets
every action-expert pass with begin_step(StepInfo) and end_step(commit); the action head binds the token layout
of the pass; the DiT calls block_delta(block_index, pre, out) inside each selected block and adds the returned
delta before the residual. States are keyed by block index and shaped by the write rule's state_spec.

write_source: "main" drivers write and read in the action pass itself. A "branch" driver only reads in the
action passes of a step; the head then calls begin_write_branch() and runs one write-branch pass, whose blocks
only write; end_step(commit=True) makes that write current.

Step kinds (contract v1): 0 exec (execution step: actions and registers write, the action loss applies) and
1 demo (demonstration step: only registers write, no action loss); padding is valid=False, not a kind.
The JAX long-memory code uses other constants (longmem_step_masks: STEP_VIDEO=0, STEP_EXEC=1, STEP_PAD=2; its
docstring lists them in another order, the code constants are authoritative). Mapping: JAX STEP_EXEC -> EXEC,
STEP_VIDEO -> DEMO, STEP_PAD -> valid=False.
"""

from abc import ABCMeta, abstractmethod
from dataclasses import dataclass, replace

import torch
from torch import nn

from alphamodel.model.interfaces import TokenLayout
from alphamodel.model.modules.memory.write_rules.base import State

EXEC, DEMO = 0, 1


def check_step_kinds(kind: torch.Tensor, name: str = "StepInfo.kind") -> None:
    """Raise ValueError unless every entry of kind (any shape) is EXEC or DEMO; reads a scalar, a GPU sync."""
    if not bool(((kind == EXEC) | (kind == DEMO)).all()):
        raise ValueError(f"{name} must hold {EXEC} (exec) or {DEMO} (demo), got {kind.tolist()}")


@dataclass
class StepInfo:
    """Per-row description of one control step.

    Components:
        kind: Long [R], EXEC or DEMO.
        pos: Long [R], step position within the episode (demonstration steps from 0, execution steps after them).
        valid: Bool [R]; False marks padding rows, which neither write, read nor enter the loss.
        reset: Bool [R]; True at an episode start, the row restarts from W0 before writing.
        action_valid: Optional Bool [R, H]; True at the action positions of the chunk that lie inside the episode
            and carry a target (training: any valid dimension of action_mask). None (inference) treats every
            position as inside. With memory.write_actions 'executed' the driver writes only those of the first
            execution_horizon positions; the write branch with write_branch.actions 'executed' carries and
            writes only those too.
        write: Optional Bool [R]; False rows still reset and read but write nothing (a step whose frame could not be
            read). None writes every valid row as before.
        action_dims: Optional Bool [R, A]; the action dimensions of each row's robot over its whole sequence, for the
            head's strict dimension mask (a step without action targets keeps them). Not read by the drivers.
    Step row r uses memory row r: one step row per memory row.
    """

    kind: torch.Tensor
    pos: torch.Tensor
    valid: torch.Tensor
    reset: torch.Tensor
    action_valid: torch.Tensor | None = None
    write: torch.Tensor | None = None
    action_dims: torch.Tensor | None = None

    @classmethod
    def uniform(cls, kind: int, pos: torch.Tensor) -> "StepInfo":
        """Build a step whose rows share one kind, are all valid and do not reset.

        Args:
            kind: EXEC or DEMO for every row.
            pos: Long [R] positions.

        Returns:
            StepInfo with R rows on pos's device.
        """
        rows = pos.shape[0]
        return cls(
            kind=torch.full((rows,), kind, dtype=torch.long, device=pos.device),
            pos=pos.to(dtype=torch.long),
            valid=torch.ones(rows, dtype=torch.bool, device=pos.device),
            reset=torch.zeros(rows, dtype=torch.bool, device=pos.device),
        )

    @property
    def rows(self) -> int:
        return self.kind.shape[0]

    def repeat(self, k: int) -> "StepInfo":
        """Tile every row k times along the batch, matching TaskContext.repeat_batch."""
        return replace(
            self,
            kind=self.kind.repeat(k),
            pos=self.pos.repeat(k),
            valid=self.valid.repeat(k),
            reset=self.reset.repeat(k),
            action_valid=None if self.action_valid is None else self.action_valid.repeat(k, 1),
            write=None if self.write is None else self.write.repeat(k),
            action_dims=None if self.action_dims is None else self.action_dims.repeat(k, 1),
        )

    @classmethod
    def cat(cls, steps: list["StepInfo"]) -> "StepInfo":
        """Join consecutive steps along the rows, step-major: row c * R + r is row r of steps[c] (R rows each).

        The optional fields must be present in every step or in none. Used by the packed training call of
        runtime.sequence_step_chunk (StepMemory.begin_steps).
        """

        def joined(name: str) -> torch.Tensor | None:
            values = [getattr(step, name) for step in steps]
            if all(value is None for value in values):
                return None
            if any(value is None for value in values):
                raise ValueError(f"StepInfo.{name} must be set in every joined step or in none")
            return torch.cat(values)

        return cls(
            kind=joined("kind"),
            pos=joined("pos"),
            valid=joined("valid"),
            reset=joined("reset"),
            action_valid=joined("action_valid"),
            write=joined("write"),
            action_dims=joined("action_dims"),
        )

    def to(self, device: torch.device) -> "StepInfo":
        return replace(
            self,
            kind=self.kind.to(device),
            pos=self.pos.to(device),
            valid=self.valid.to(device),
            reset=self.reset.to(device),
            action_valid=None if self.action_valid is None else self.action_valid.to(device),
            write=None if self.write is None else self.write.to(device),
            action_dims=None if self.action_dims is None else self.action_dims.to(device),
        )

    def validate(self, check_values: bool = True) -> None:
        """Raise ValueError unless every field is one-dimensional with the documented dtype and values.

        Shapes and dtypes are host metadata; check_values=False skips only the kind values, whose check reads a
        device scalar (a host synchronization on a GPU), for callers that checked the whole sequence's kinds once.
        """
        for name, dtypes in (
            ("kind", (torch.int32, torch.int64)),
            ("pos", (torch.int32, torch.int64)),
            ("valid", (torch.bool,)),
            ("reset", (torch.bool,)),
        ):
            value = getattr(self, name)
            if value.ndim != 1 or value.dtype not in dtypes or value.shape[0] != self.rows:
                raise ValueError(
                    f"StepInfo.{name} must be a [{self.rows}] {dtypes[0]} tensor, got {tuple(value.shape)} {value.dtype}"
                )
        action_valid = self.action_valid
        if action_valid is not None and (
            action_valid.ndim != 2 or action_valid.dtype != torch.bool or action_valid.shape[0] != self.rows
        ):
            raise ValueError(
                f"StepInfo.action_valid must be a [{self.rows}, H] bool tensor, got "
                f"{tuple(action_valid.shape)} {action_valid.dtype}"
            )
        write = self.write
        if write is not None and (write.ndim != 1 or write.dtype != torch.bool or write.shape[0] != self.rows):
            raise ValueError(
                f"StepInfo.write must be a [{self.rows}] bool tensor, got {tuple(write.shape)} {write.dtype}"
            )
        if check_values:
            check_step_kinds(self.kind)


class MemoryDriver(nn.Module, metaclass=ABCMeta):
    """Execution memory as seen by the framework, the action head and the DiT.

    Components:
        blocks: Selected zero-based DiT block indices; the DiT calls block_delta only for these.
        layers: One TTT shell per selected block, keyed by str(block index).
        registers: Learnable register tokens [N_register, D_e], placed before the actions in every control step.
        write_source: "main" (the action pass writes) or "branch" (a separate write-branch pass writes).
    """

    blocks: tuple[int, ...]
    write_source: str = "main"

    def begin_write_branch(self) -> None:
        """Switch the active step from its read-only action passes to the write branch (write_source branch)."""
        raise NotImplementedError(f"{type(self).__name__} has no write branch")

    def branch_action_horizon(self, action_horizon: int) -> int:
        """Action positions the write branch carries (0: none) for a chunk of action_horizon actions."""
        raise NotImplementedError(f"{type(self).__name__} has no write branch")

    def branch_action_valid(self, horizon: int) -> torch.Tensor:
        """Bool [R, horizon]: the active step's write-branch action positions that hold executed actions."""
        raise NotImplementedError(f"{type(self).__name__} has no write branch")

    @abstractmethod
    def reset(self, batch_size: int) -> None:
        """Clear every row of every block to W0 for batch_size independent episodes."""

    @abstractmethod
    def begin_step(self, step: StepInfo, check_values: bool = True) -> None:
        """Start one action-expert pass; writes made before end_step are staged, not committed.

        check_values=False skips the kind value check of StepInfo.validate (shapes and dtypes are still checked),
        for a caller that checked the kinds of every step of the sequence once.
        """

    def bind_layout(self, layout: TokenLayout) -> None:
        """Receive the token layout of the coming DiT call; drivers that ignore token roles keep this default."""

    @abstractmethod
    def block_delta(self, block_index: int, pre: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Return the gated memory delta [B, S, D_e] of one selected block.

        Args:
            block_index: Selected DiT block index.
            pre: Block input after norm1 (and positional embedding), [B, S, D_e]; unused by the step driver.
            out: Attention output after final_dropout, [B, S, D_e]; the TTT shells read it.
        """

    @abstractmethod
    def end_step(self, commit: bool) -> None:
        """Finish the pass; commit=True makes the staged states current, False discards them."""

    @abstractmethod
    def memory_state(self) -> dict[str, State]:
        """Return current states keyed by str(block index), each tensor [B, *state_spec[name]]."""

    @abstractmethod
    def load_memory_state(self, states: dict[str, State]) -> None:
        """Replace current states with a memory_state() result (same blocks, names and shapes)."""

    def telemetry(self) -> dict[str, torch.Tensor]:
        """Return detached statistics of the last step, keyed memory/block{i}/<name>; empty by default."""
        return {}

    def step_registers(self) -> torch.Tensor | None:
        """Register tokens [N_register, D_e] that join every control-step sequence, or None."""
        return None

    def _check_states(self, states: dict[str, State]) -> int | None:
        """Validate a memory_state() mapping against this driver's blocks and rule shapes; return its batch size."""
        expected = {str(block) for block in self.blocks}
        if set(states) != expected:
            raise ValueError(f"memory states must have block keys {sorted(expected)}, got {sorted(states)}")
        sizes = set()
        for block, state in states.items():
            spec = self.layers[block].rule.state_spec()
            if set(state) != set(spec):
                raise ValueError(f"memory state of block {block} must have keys {sorted(spec)}, got {sorted(state)}")
            for name, shape in spec.items():
                value = state[name]
                if value.ndim != len(shape) + 1 or tuple(value.shape[1:]) != shape:
                    raise ValueError(f"memory state {block}.{name} must be [B, {shape}], got {tuple(value.shape)}")
                sizes.add(value.shape[0])
        if len(sizes) > 1:
            raise ValueError(f"memory states must share one batch size, got {sorted(sizes)}")
        return sizes.pop() if sizes else None
