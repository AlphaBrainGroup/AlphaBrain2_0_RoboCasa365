"""Long-horizon memory driver: one write and read per control step, states carried across the episode.

Inputs are StepInfo rows, the token layout of each action-expert pass and the DiT hook activations; outputs are
gated deltas and committed per-block states (contract v1 section 2.3). Per step: exec rows write state, action and
register tokens, demo rows write state and register tokens (exec rows write nothing with freeze_after_demo; state
only when the sequence carries state tokens and memory.write_state is on), padded rows write nothing,
read nothing and keep their state; reset rows restart from W0. New states are staged per block and become current at
end_step(commit=True); commit=False discards them, which inference uses for intermediate denoising rounds.

A memory.aux rule (aux_rules) observes every block of every step of a sequence
forward, from begin_aux_sequence to the next reset, and read_only lets it read W_t with external queries; and
writes_enabled=False turns every write mask off (memory on, nothing written), the no-write control of evaluations.
With memory.aux.name null and writes enabled the driver computes exactly what it did before.

Per step the driver computes once what every block shares: the reset rows and the shells' StepTables (RoPE
tables, written-token divisor, token order), passed to each block's write_read; values are unchanged.

Which action tokens write (memory.write_actions): 'executed' (default) writes only the first
execution_horizon action positions of the chunk, and of those only the ones inside the episode (StepInfo.action_valid;
every position at inference). The later positions are noisy versions of actions the next control steps execute, so
writing them could reveal future targets. The legacy setting 'all' writes every action position.

Where the writes come from (memory.write_source, TTT in VLA arXiv 2610.32094 section 3.2.2):
'main' is everything above, the action pass writes and then reads its own write. 'branch' (default) splits a step in
two. The action passes (every denoising round) only read: each selected block adds the gated read of W_{t-1}, the
committed state (W0 on reset rows), and their sequence carries no registers. Then begin_write_branch() opens the
write branch, one pass over [state token, registers] (write_branch.actions 'none') or also the first
execution_horizon clean actions ('executed', only positions holding executed actions: exec rows, inside the
episode); its blocks only write W_t and add nothing to the branch's hidden states. The bidirectional action pass,
whose tokens see the noisy future actions, thus writes nothing. The write masks of the branch follow the rules
above (demo rows write registers and state only, write False and padded rows nothing, reset rows restart from W0);
write_actions does not apply.

Packed control steps (runtime.sequence_step_chunk): with write_source branch the branch's hidden states take no
read, so its block outputs do not depend on the fast weights, and step t's action pass depends on earlier steps only
through W_{t-1}. Training can therefore pack C consecutive steps into one DiT call of C * R rows (step-major, row
c * R + r is row r of step c): begin_steps(steps) opens them, and in each selected block the packed call first writes
the C branch parts in time order (the write of step c starts from step c - 1's, the first from the committed state
or W0, each with its own masks, resets, positions and tables, exactly as begin_step and the packed call of one step
compute them), then reads all C action parts in one batched read, step c reading the state step c - 1 wrote (the
first the state carried in; reset rows W0). end_step(commit=True) commits the last step's state. Values equal C
single steps up to float rounding of the batched products; with one step per call nothing of this runs.
begin_steps(steps, keep=rows) also leaves the padded rows out of the call (runtime.sequence_skip_padding): the call
carries only the joined rows `keep` (N of C * R), the writes still run on all R rows of each step with zero branch
features at the dropped rows (they write nothing and pass their state on), and the batched read covers the kept rows.
With merge_writes (runtime.sequence_merge_writes) each block runs its C writes as one TTTLayer.write_steps call
with the same per-step arguments: eager values are bit for bit those of C write calls; compiled, one graph per block
and group instead of C.
"""

from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from alphamodel.model.interfaces import TokenLayout
from alphamodel.model.modules.memory.drivers.base import EXEC, MemoryDriver, StepInfo
from alphamodel.model.modules.memory.placement import ActionExpertPlacement
from alphamodel.model.modules.memory.telemetry import gate_quantiles, write_statistics
from alphamodel.model.modules.memory.ttt import StepTables, TTTLayer
from alphamodel.model.modules.memory.write_rules.base import State, WriteRule

if TYPE_CHECKING:
    from alphamodel.model.modules.memory.aux_rules.base import AuxRule, AuxSequence, StepResult

WRITE_ACTIONS = ("executed", "all")  # memory.write_actions, see the module docstring
WRITE_SOURCES = ("branch", "main")  # memory.write_source, see the module docstring
BRANCH_ACTIONS = ("none", "executed")  # memory.write_branch.actions
# Pass kinds of an active step: the action pass of write_source main writes and reads ("write"); with branch the
# action passes only read ("read") and the write branch only writes ("branch").
_MAIN_PASS, _READ_PASS, _BRANCH_PASS = "write", "read", "branch"
# Training packs the write branch and the action pass into one DiT call ([branch tokens] [action-pass tokens]): its
# blocks write from the first part and read W_{t-1} with the second (bind_packed).


class StepMemory(MemoryDriver):
    """Per-control-step TTT memory inside the action expert.

    Components:
        layers: One TTTLayer per selected block, sharing one stateless write rule.
        registers: Learnable register tokens [N_register, D_e], identical at every step.
        aux: The memory.aux rule (created after the registers), or None when memory.aux.name is null.
        state: Committed states keyed by block index, or None while every row is at W0.
        writes_enabled: False masks every write (an inference control); training leaves it True.
        write_source, branch_actions: memory.write_source and memory.write_branch.actions.
    """

    def __init__(
        self,
        memory_cfg: Any,
        hidden_dim: int,
        placement: ActionExpertPlacement,
        rule: WriteRule,
        aux: "AuxRule | None" = None,
        execution_horizon: int | None = None,
    ) -> None:
        """Construct shells and registers.

        Args:
            memory_cfg: framework.memory subtree (driver step).
            hidden_dim: DiT width D_e.
            placement: Resolved action-expert placement.
            rule: Write rule shared by every shell.
            aux: Optional memory.aux rule, built by registry.build_memory after the registers.
            execution_horizon: Actions executed per control step (framework.execution_horizon); with
                write_actions 'executed' only that many leading action positions write, and the write branch with
                write_branch.actions 'executed' carries that many. None writes every position inside the episode.
        """
        super().__init__()
        self.placement = placement
        self.blocks = placement.blocks
        self.freeze_after_demo = memory_cfg.freeze_after_demo
        self.write_state = memory_cfg.write_state
        self.write_actions = memory_cfg.get("write_actions", "executed")
        if self.write_actions not in WRITE_ACTIONS:
            raise ValueError(f"memory.write_actions must be one of {WRITE_ACTIONS}, got {self.write_actions!r}")
        self.write_source = memory_cfg.get("write_source", "branch")
        if self.write_source not in WRITE_SOURCES:
            raise ValueError(f"memory.write_source must be one of {WRITE_SOURCES}, got {self.write_source!r}")
        self.branch_actions = (memory_cfg.get("write_branch") or {}).get("actions", "none")
        if self.branch_actions not in BRANCH_ACTIONS:
            raise ValueError(f"memory.write_branch.actions must be one of {BRANCH_ACTIONS}, got {self.branch_actions!r}")
        if aux is not None and self.write_source == "branch":
            raise NotImplementedError("memory.aux rules observe the action pass's writes: use memory.write_source main")
        self.execution_horizon = execution_horizon
        self.layers = nn.ModuleDict({str(index): TTTLayer(memory_cfg.ttt, hidden_dim, rule) for index in self.blocks})
        self.registers = nn.Parameter(torch.empty(memory_cfg.num_registers, hidden_dim))
        nn.init.normal_(self.registers, std=memory_cfg.ttt.init_std)
        self.aux = aux  # a submodule only when present: the null slot leaves parameters and state dict unchanged
        self.writes_enabled = True
        self.state: dict[int, State] | None = None
        self._batch_size: int | None = None
        self._step: StepInfo | None = None
        self._row_writes: tuple[torch.Tensor, torch.Tensor] | None = None
        self._write_mask: torch.Tensor | None = None
        self._reset: torch.Tensor | None = None  # reset & valid of the active step
        self._tables: dict[torch.dtype, StepTables] = {}  # shared write_read tables of the active step, by dtype
        self._rope: dict[torch.dtype, tuple] = {}  # shared read RoPE tables of the active step (write_source branch)
        self._initial: dict[int, State] = {}  # W0 copied per row for the active step (_branch_prior)
        self._packed: tuple[slice, slice] | None = None  # (branch, action pass) tokens of a packed call (bind_packed)
        self._phase: str | None = None  # pass kind of the active step (_MAIN_PASS, _READ_PASS, _BRANCH_PASS)
        self._pending: dict[int, State] = {}
        self._record = False
        self._statistics: dict[str, torch.Tensor] = {}
        self._layout: TokenLayout | None = None
        self._aux_active = False  # observe from begin_aux_sequence to the next reset (backward recomputation included)
        self._aux_results: list | None = None  # end_step results of the forward pass; None once collected
        # Packed control steps (begin_steps): C steps of R rows each; per step tables, read priors and statistics
        self._chunk: int = 1
        self._chunk_rows: int | None = None
        self._chunk_tables: dict[torch.dtype, list[StepTables]] = {}
        self._chunk_priors: dict[int, list[State]] = {}
        self._chunk_statistics: list[dict[str, torch.Tensor]] = []
        self._last_chunk = 1  # steps of the last closed call, for chunk_telemetry
        self._read_rows: torch.Tensor | None = None  # rows of the batched read with kept rows (_bucket_rows)
        self._keep: torch.Tensor | None = None  # joined rows the packed call carries (begin_steps keep), or None
        # runtime.sequence_merge_writes: each block of a packed call runs its C writes as one
        # TTTLayer.write_steps call instead of C write calls (set by AlphaVLA.enable_sequence_step_chunk)
        self.merge_writes = False

    def reset(self, batch_size: int) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
        if self._step is not None:
            raise RuntimeError("cannot reset memory while a step is active")
        self.state = None
        self._batch_size = batch_size
        self._aux_active, self._aux_results = False, None

    def set_telemetry(self, enabled: bool) -> None:
        """Collect per-block write statistics in the following steps (telemetry steps only; costs extra reads)."""
        self._record = enabled

    def begin_step(self, step: StepInfo, check_values: bool = True) -> None:
        if self._step is not None:
            raise RuntimeError("begin_step called while another step is active")
        if self._batch_size is None:
            raise RuntimeError("reset(batch_size) must precede the first step")
        step.validate(check_values)
        if step.rows != self._batch_size:
            raise ValueError(f"step memory needs one step row per memory row: {self._batch_size} rows, got {step.rows}")
        self._begin(step.to(self.registers.device))

    def begin_steps(self, steps: list[StepInfo], check_values: bool = True, keep: torch.Tensor | None = None) -> None:
        """Open C >= 2 consecutive control steps for one packed training call (runtime.sequence_step_chunk).

        Each step is checked as begin_step checks it; the masks, resets and positions are those of the joined
        StepInfo.cat(steps) (C * R rows, step-major), so the head builds the packed sequence of all C steps at once.
        Only write_source branch without a memory.aux rule, and only the packed call (bind_packed), see the module
        docstring. keep (runtime.sequence_skip_padding): long [N] increasing joined rows the call carries instead of
        all C * R (the valid ones); one step is then allowed too.
        """
        if self._step is not None:
            raise RuntimeError("begin_steps called while another step is active")
        if self._batch_size is None:
            raise RuntimeError("reset(batch_size) must precede the first step")
        if self.write_source != "branch" or self.aux is not None:
            raise RuntimeError("packed control steps need memory.write_source 'branch' and no memory.aux rule")
        if len(steps) < (1 if keep is not None else 2):
            raise ValueError(f"begin_steps packs at least two steps (one step is begin_step), got {len(steps)}")
        for step in steps:
            step.validate(check_values)
            if step.rows != self._batch_size:
                raise ValueError(
                    f"step memory needs one step row per memory row: {self._batch_size} rows, got {step.rows}"
                )
        if keep is not None:
            keep = keep.to(device=self.registers.device, dtype=torch.long)
            joined = len(steps) * self._batch_size
            if keep.ndim != 1 or not 0 < keep.numel() <= joined:
                raise ValueError(f"keep must hold 1 to {joined} joined rows, got {tuple(keep.shape)}")
        self._begin(StepInfo.cat(steps).to(self.registers.device))
        self._chunk, self._chunk_rows, self._keep = len(steps), self._batch_size, keep
        self._read_rows = None if keep is None else self._bucket_rows(keep)

    def _bucket_rows(self, keep: torch.Tensor) -> torch.Tensor:
        """The joined rows the batched read takes with kept rows: keep, then dropped rows up to R * 2^j rows (at most
        C * R). A compiled read (memory.ttt.compile, static shapes) then compiles once per size, log2(C) + 1 sizes,
        instead of once per valid-row count; the extra rows read nothing. One host read per packed call."""
        rows, joined = self._chunk_rows, self._step.rows
        blocks = -(-keep.numel() // rows)
        bucket = min(joined, rows * (1 << (blocks - 1).bit_length()))
        if bucket == keep.numel():
            return keep
        dropped = torch.ones(joined, dtype=torch.bool, device=keep.device)
        dropped[keep] = False
        return torch.cat((keep, dropped.nonzero().flatten()[: bucket - keep.numel()]))  # [bucket]

    def _packed_steps(self) -> bool:
        """Whether begin_steps opened the active call (several steps, or kept rows only)."""
        return self._chunk > 1 or self._keep is not None

    def _begin(self, step: StepInfo) -> None:
        """Body of begin_step after its checks: row write masks, resets and the cleared per-step buffers."""
        execute = step.kind == EXEC
        writes_actions = step.valid & execute & (not self.freeze_after_demo)
        writes_registers = step.valid & (~execute | writes_actions)
        if step.write is not None:  # unreadable steps: read and reset, write nothing
            writes_actions, writes_registers = writes_actions & step.write, writes_registers & step.write
        if not self.writes_enabled:  # no-write control: memory reads as usual, every write mask is False
            writes_actions, writes_registers = torch.zeros_like(writes_actions), torch.zeros_like(writes_registers)
        self._step = step
        self._row_writes = (writes_registers, writes_actions)
        self._write_mask = None
        self._reset = step.reset & step.valid
        self._tables = {}
        self._rope, self._initial, self._packed = {}, {}, None
        self._phase = _MAIN_PASS if self.write_source == "main" else _READ_PASS
        self._layout = None
        self._pending = {}
        self._statistics = {}
        self._clear_chunk()
        if self._aux_active:
            self.aux.begin_step(step)

    def _clear_chunk(self) -> None:
        """Back to one step per call (begin_steps sets the packed fields after _begin)."""
        self._chunk, self._chunk_rows, self._keep = 1, None, None
        self._chunk_tables, self._chunk_priors, self._chunk_statistics = {}, {}, []

    def begin_write_branch(self) -> None:
        """End the active step's read-only action passes and open its write branch (write_source branch).

        The next bound layout is the write branch's [state, registers, executed actions]; its block_delta calls write
        and return zeros, and end_step(commit=True) makes the written states current.
        """
        if self._step is None:
            raise RuntimeError("begin_write_branch requires an active step")
        if self.write_source != "branch":
            raise RuntimeError("begin_write_branch needs memory.write_source 'branch'; 'main' writes in the action pass")
        if self._phase != _READ_PASS:
            raise RuntimeError("the write branch runs once per step, after the step's action passes")
        self._phase = _BRANCH_PASS
        self._layout, self._write_mask, self._tables = None, None, {}

    def branch_action_horizon(self, action_horizon: int) -> int:
        """Action positions of the write branch: 0 with write_branch.actions 'none', else the executed ones."""
        if self.branch_actions == "none":
            return 0
        return action_horizon if self.execution_horizon is None else min(self.execution_horizon, action_horizon)

    def branch_action_valid(self, horizon: int) -> torch.Tensor:
        """Bool [R, horizon] of the active step: exec rows' positions inside the episode (StepInfo.action_valid)."""
        if self._step is None:
            raise RuntimeError("branch_action_valid requires an active step")
        step = self._step
        valid = (step.kind == EXEC)[:, None].expand(-1, horizon)  # [R, horizon]; demo rows carry no executed actions
        if step.action_valid is not None:
            if step.action_valid.shape[1] < horizon:
                raise ValueError(
                    f"StepInfo.action_valid has {step.action_valid.shape[1]} positions, the write branch {horizon}"
                )
            valid = valid & step.action_valid[:, :horizon]
        if self._keep is not None:  # packed steps without their padded rows: the call's rows only
            return valid[self._keep]
        return valid.clone()

    def bind_packed(self, branch_layout: TokenLayout, length: int) -> None:
        """Bind one DiT call of training that holds the write branch (its first branch_layout.length tokens, laid out
        as branch_layout) followed by the action pass (the rest, up to length): each selected block writes W_t from
        the branch tokens and adds the read of W_{t-1} to the action-pass tokens; the two parts do not interact here.
        Call after begin_write_branch, instead of bind_layout."""
        if self._phase != _BRANCH_PASS:
            raise RuntimeError("bind_packed follows begin_write_branch")
        if not 0 < branch_layout.length < length:
            raise ValueError(f"packed call of {length} tokens cannot hold a branch of {branch_layout.length}")
        self.bind_layout(branch_layout)
        self._packed = (slice(0, branch_layout.length), slice(branch_layout.length, length))

    def bind_layout(self, layout: TokenLayout) -> None:
        if self._step is None:
            raise RuntimeError("bind_layout requires an active step")
        if self._phase == _READ_PASS:  # action pass of write_source branch: reads only, carries no registers
            if layout.registers is not None:
                raise ValueError("with memory.write_source 'branch' the action pass carries no registers")
            self._layout, self._write_mask = layout, None
            return
        if layout.registers is None:
            raise ValueError("step memory needs registers in every control-step sequence")
        writes_registers, writes_actions = self._row_writes
        if self._keep is not None:  # the layout covers the call's kept rows only
            writes_registers, writes_actions = writes_registers[self._keep], writes_actions[self._keep]
        mask = torch.zeros(writes_actions.shape[0], layout.length, dtype=torch.bool, device=writes_actions.device)
        mask[:, layout.registers] = writes_registers[:, None]
        mask[:, layout.actions] = writes_actions[:, None] & self._action_columns(layout)
        if self.write_state and layout.state is not None:
            mask |= layout.state.to(mask.device) & writes_registers[:, None]  # state writes whenever registers do
        if self._keep is not None:  # back to every joined row: the dropped (padded) rows write nothing
            mask = mask.new_zeros(self._step.rows, layout.length).index_copy(0, self._keep, mask)
        self._write_mask = mask  # [B, S]
        self._tables = {}
        self._layout = layout

    def _action_columns(self, layout: TokenLayout) -> torch.Tensor | bool:
        """Which action positions of the bound layout may write: [B, H] bool, or True for all (write_actions 'all').
        In the write branch: its executed-action positions (branch_action_valid), whatever write_actions says."""
        if self._phase == _BRANCH_PASS:
            return self.branch_action_valid(layout.actions.stop - layout.actions.start)
        if self.write_actions == "all":
            return True
        step = self._step
        horizon = layout.actions.stop - layout.actions.start
        device = step.valid.device
        columns = torch.ones(step.rows, horizon, dtype=torch.bool, device=device)  # [B, H]
        if self.execution_horizon is not None:
            columns[:, self.execution_horizon :] = False  # actions after the next control step starts
        if step.action_valid is not None:
            if step.action_valid.shape[1] != horizon:
                raise ValueError(
                    f"StepInfo.action_valid has {step.action_valid.shape[1]} positions, the layout {horizon} actions"
                )
            columns &= step.action_valid  # positions past the episode end carry no action
        return columns

    def block_delta(self, block_index: int, pre: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        if self._step is None or self._layout is None:
            raise RuntimeError("block_delta requires begin_step and a bound token layout")
        if self._packed_steps():  # packed control steps (begin_steps)
            if self._phase != _BRANCH_PASS or self._packed is None:
                raise RuntimeError("packed control steps (begin_steps) run only in the packed training call")
            if block_index in self._pending:
                raise RuntimeError(f"block {block_index} was already written in this step; one DiT pass per step")
            branch, main = self._packed
            written = self._chunk_write(block_index, out[:, branch])  # zeros [C*R or N, S_branch, D_e]
            return torch.cat((written, self._chunk_read(block_index, out[:, main])), dim=1)
        if self._phase == _READ_PASS:
            return self._read_delta(block_index, out)
        if block_index in self._pending:
            raise RuntimeError(f"block {block_index} was already written in this step; one DiT pass per step")
        if self._phase == _BRANCH_PASS:
            if self._packed is None:
                return self._branch_write(block_index, out)
            branch, main = self._packed
            written = self._branch_write(block_index, out[:, branch])  # zeros [B, S_branch, D_e]
            return torch.cat((written, self._read_delta(block_index, out[:, main])), dim=1)
        layer = self.layers[str(block_index)]
        x = out  # the shell reads the attention output
        prior = None if self.state is None else self.state[block_index]
        step = self._step
        reset = self._reset
        acc = layer.accumulation_dtype(x.dtype)
        tables = self._tables.get(acc)
        if tables is None:  # every shell has the same memory.ttt subtree, so the first block's tables serve all
            tables = self._tables[acc] = layer.step_tables(self._write_mask, step.pos, acc)
        if self._aux_active:
            delta, new_state, q, z = layer.write_read(
                x, prior, self._write_mask, reset, step.pos, return_read=True, tables=tables
            )
        else:
            delta, new_state = layer.write_read(x, prior, self._write_mask, reset, step.pos, tables=tables)
        self._pending[block_index] = new_state
        if self._aux_active:
            # The rule sees the block after its write, so read_only reads W_t, the state the actions just read.
            x_reg = x[:, self._layout.registers]  # [B, N_reg, D_e]
            readout_minus_q = (z - q)[:, self._layout.actions]  # [B, H_act, H_m, d]
            self.aux.observe(block_index, x_reg, readout_minus_q, step=step, read_only=self.read_only)
        if self._record:
            statistics = write_statistics(layer, x, prior, new_state, self._write_mask, reset, step.pos, step.valid)
            self._statistics.update({f"memory/block{block_index}/{name}": value for name, value in statistics.items()})
        return torch.where(step.valid[:, None, None], delta, 0.0)  # padded rows read nothing

    def _branch_prior(self, block_index: int) -> State:
        """The committed state of a block for write_source branch, or W0 copied to every row while all rows are at W0.

        The einsums of the separate read and write can round differently on a broadcast W0 view than on a full state;
        the copy (one per block and step) makes a segment without a carried state compute bit for bit what one whose
        carried rows all reset computes (test_carry).
        """
        if self.state is not None:
            return self.state[block_index]
        initial = self._initial.get(block_index)
        if initial is None:
            state = self.layers[str(block_index)].initial_state(self._step.rows)
            initial = self._initial[block_index] = {name: value.contiguous() for name, value in state.items()}
        return initial

    def _read_delta(self, block_index: int, out: torch.Tensor) -> torch.Tensor:
        """Action pass of write_source branch: the gated read [B, S, D_e] of W_{t-1} (W0 on reset rows)."""
        layer = self.layers[str(block_index)]
        prior = self._branch_prior(block_index)
        step = self._step
        acc = layer.accumulation_dtype(out.dtype)
        rope = self._rope.get(acc)
        if rope is None:  # every shell has the same memory.ttt subtree, so the first block's tables serve all
            rope = self._rope[acc] = layer.rope(step.pos, acc)
        delta = layer.read(out, prior, self._reset, step.pos, rope=rope)
        return torch.where(step.valid[:, None, None], delta, 0.0)  # padded rows read nothing

    def _branch_write(self, block_index: int, out: torch.Tensor) -> torch.Tensor:
        """Write branch of write_source branch: stage W_t of the block; the branch's hidden states take no read."""
        layer = self.layers[str(block_index)]
        prior = self._branch_prior(block_index)
        step = self._step
        acc = layer.accumulation_dtype(out.dtype)
        tables = self._tables.get(acc)
        if tables is None:
            tables = self._tables[acc] = layer.step_tables(self._write_mask, step.pos, acc)
        mask, reset = self._write_mask, self._reset
        new_state = layer.write(out, prior, mask, reset, step.pos, tables=tables)
        self._pending[block_index] = new_state
        if self._record:
            statistics = write_statistics(layer, out, prior, new_state, mask, reset, step.pos, step.valid)
            self._statistics.update({f"memory/block{block_index}/{name}": value for name, value in statistics.items()})
        return torch.zeros_like(out)

    def _chunk_prior(self, block_index: int) -> State:  # _branch_prior for R rows of the packed call
        """The state the first packed step starts from: the committed state, or W0 copied to its R rows (as
        _branch_prior copies it for one step)."""
        if self.state is not None:
            return self.state[block_index]
        initial = self._initial.get(block_index)
        if initial is None:
            state = self.layers[str(block_index)].initial_state(self._chunk_rows)
            initial = self._initial[block_index] = {name: value.contiguous() for name, value in state.items()}
        return initial

    def _chunk_write(self, block_index: int, out: torch.Tensor) -> torch.Tensor:
        """Write branch of C packed steps: C writes in time order, each on its R rows of out [C*R, S_b, D_e].

        Step c's write starts from step c - 1's (the first from _chunk_prior) with step c's write mask, resets,
        positions and StepTables, the arguments _branch_write gives one step. Stages the last state; keeps every
        step's prior for _chunk_read. Returns zeros [C*R, S_b, D_e] (the branch's hidden states take no read).
        """
        layer = self.layers[str(block_index)]
        rows, step = self._chunk_rows, self._step
        written = torch.zeros_like(out)
        if self._keep is not None:  # [N, S_b, D_e] of the kept rows -> every joined row, zeros at the dropped ones
            out = out.new_zeros(step.rows, *out.shape[1:]).index_copy(0, self._keep, out)
        acc = layer.accumulation_dtype(out.dtype)
        tables = self._chunk_tables.get(acc)
        if tables is None:  # every shell has the same memory.ttt subtree, so the first block's tables serve all
            tables = self._chunk_tables[acc] = [
                layer.step_tables(self._write_mask[c * rows : (c + 1) * rows], step.pos[c * rows : (c + 1) * rows], acc)
                for c in range(self._chunk)
            ]
        prior, priors = self._chunk_prior(block_index), []
        merged = None
        if self.merge_writes:  # runtime.sequence_merge_writes: the C writes in one call, same arguments per step
            merged = layer.write_steps(out, prior, self._write_mask, self._reset, step.pos, tables)
        for c in range(self._chunk):
            part = slice(c * rows, (c + 1) * rows)
            mask, reset, pos = self._write_mask[part], self._reset[part], step.pos[part]
            if merged is None:
                new_state = layer.write(out[part], prior, mask, reset, pos, tables=tables[c])
            else:
                new_state = merged[c]
            if self._record:
                statistics = write_statistics(layer, out[part], prior, new_state, mask, reset, pos, step.valid[part])
                if len(self._chunk_statistics) <= c:
                    self._chunk_statistics.append({})
                self._chunk_statistics[c].update(
                    {f"memory/block{block_index}/{name}": value for name, value in statistics.items()}
                )
            priors.append(prior)
            prior = new_state
        self._pending[block_index] = prior
        self._chunk_priors[block_index] = priors
        return written

    def _chunk_read(self, block_index: int, out: torch.Tensor) -> torch.Tensor:
        """Action passes of C packed steps: one read of out [C*R, S_m, D_e], step c's rows reading the state step
        c - 1 wrote (the first step's the state carried in), reset rows W0; padded rows read nothing."""
        layer = self.layers[str(block_index)]
        priors = self._chunk_priors.pop(block_index)  # [C] states of R rows, from _chunk_write of this block
        prior = {name: torch.cat([state[name] for state in priors]) for name in priors[0]}  # [C*R, ...]
        step = self._step
        reset, pos, valid = self._reset, step.pos, step.valid
        count = out.shape[0]
        if self._keep is not None:  # the call's kept rows, padded to a bucket size (_bucket_rows): [N_b, ...]
            index = self._read_rows
            prior = {name: value[index] for name, value in prior.items()}
            reset, pos, valid = reset[index], pos[index], valid[index]
            if index.numel() > count:
                out = torch.cat((out, out.new_zeros(index.numel() - count, *out.shape[1:])))
        acc = layer.accumulation_dtype(out.dtype)
        rope = self._rope.get(acc)
        if rope is None:  # positions of the call's rows; every shell has the same memory.ttt subtree
            rope = self._rope[acc] = layer.rope(pos, acc)
        delta = layer.read(out, prior, reset, pos, rope=rope)
        return torch.where(valid[:, None, None], delta, 0.0)[:count]  # padded rows read nothing

    def chunk_telemetry(self) -> list[dict[str, torch.Tensor]]:
        """Per packed step, what telemetry() returns after that step alone: its write statistics and the gate
        quantiles; empty dicts without set_telemetry. Read after end_step of begin_steps."""
        if not self._record:
            return [{} for _ in range(self._last_chunk)]
        gates = {f"memory/block{key}/gate_abs_quantiles": gate_quantiles(shell) for key, shell in self.layers.items()}
        statistics = self._chunk_statistics + [{}] * (self._last_chunk - len(self._chunk_statistics))
        return [{**step, **gates} for step in statistics]

    def end_step(self, commit: bool) -> None:
        if self._step is None:
            raise RuntimeError("end_step requires an active step")
        pending, complete = self._pending, set(self._pending) == set(self.blocks)
        self._step = None  # the step closes either way; an incomplete pass is discarded
        self._row_writes = None
        self._write_mask = None
        self._reset = None
        self._tables = {}
        self._rope, self._initial, self._packed = {}, {}, None
        self._phase = None
        self._layout = None
        self._pending = {}
        # _chunk_statistics stays until the next _begin: chunk_telemetry reads it after this end_step
        self._last_chunk = self._chunk  # chunk_telemetry reads the statistics of the closed call's steps
        self._chunk, self._chunk_rows, self._chunk_tables, self._chunk_priors = 1, None, {}, {}
        self._keep = None
        if self._aux_active:
            if commit and complete:
                result = self.aux.end_step()
                if self._aux_results is not None:  # None while backward recomputes steps: their results are dropped
                    self._aux_results.append(result)
            else:
                self.aux.abort_step()
        if commit and not complete:
            raise RuntimeError(
                f"end_step(commit=True) needs one DiT pass over blocks {list(self.blocks)}, "
                f"got writes for {sorted(pending)}"
            )
        if commit and self.blocks:
            self.state = pending

    def memory_state(self) -> dict[str, State]:
        """Current states, still connected to the training graph; detach them before saving a checkpoint."""
        if self._batch_size is None:
            raise RuntimeError("reset(batch_size) must precede memory_state")
        if self.state is None:
            return {str(block): self.layers[str(block)].initial_state(self._batch_size) for block in self.blocks}
        return {str(block): dict(self.state[block]) for block in self.blocks}

    def load_memory_state(self, states: dict[str, State] | None) -> None:
        """Replace current states; None returns every row of the current batch to W0."""
        if self._step is not None:
            raise RuntimeError("cannot load memory states while a step is active")
        if states is None:
            if self._batch_size is None:
                raise RuntimeError("load_memory_state(None) needs a batch size from reset or an earlier load")
            self.state = None
            return
        batch_size = self._check_states(states)
        if batch_size is not None:
            self._batch_size = batch_size
        self.state = {int(block): dict(state) for block, state in states.items()} if states else None

    def telemetry(self) -> dict[str, torch.Tensor]:
        statistics = dict(self._statistics)
        if self._record:
            for block, layer in self.layers.items():
                statistics[f"memory/block{block}/gate_abs_quantiles"] = gate_quantiles(layer)
        return statistics

    def step_registers(self) -> torch.Tensor | None:
        """The registers, or None in the read-only action passes of write_source branch (only its branch has them)."""
        return None if self._phase == _READ_PASS else self.registers

    def read_only(
        self,
        block_index: int,
        query: torch.Tensor,
        pos_tau: torch.Tensor,
        *,
        project: bool = False,
        subtract_query: bool = True,
    ) -> torch.Tensor:
        """Read one block's current fast weights W_t with external queries, writing nothing.

        W_t is, inside a step after the block's pass, the state that step just wrote (the state its action tokens
        read); otherwise the committed state, or W0 for rows nothing was written to. The queries take the actions'
        read path (TTTLayer.read_query: optional input RMSNorm and q_proj, RoPE at pos_tau, f_W). No state, mask or
        statistic changes, so memory_state() is the same before and after.

        Args:
            block_index: Selected DiT block index.
            query: Per-head queries [B, S_q, H_m, d] before rotation, or features [B, S_q, D_e] with project=True.
            pos_tau: Integer RoPE positions [B, S_q] or [B].
            project: Apply the shell's input RMSNorm and q_proj first.
            subtract_query: Return f_W(q) - q (default) rather than f_W(q).

        Returns:
            [B, S_q, H_m, d] in the accumulation dtype, with gradients into the query and the state's write path.
        """
        if block_index not in self.blocks:
            raise ValueError(f"block {block_index} has no memory; selected blocks are {list(self.blocks)}")
        if self._batch_size is None:
            raise RuntimeError("reset(batch_size) must precede read_only")
        if query.shape[0] != self._batch_size or pos_tau.shape[0] != self._batch_size:
            raise ValueError(
                f"read_only needs {self._batch_size} rows, got query {tuple(query.shape)}, pos {tuple(pos_tau.shape)}"
            )
        layer = self.layers[str(block_index)]
        if block_index in self._pending:
            state = self._pending[block_index]
        elif self.state is not None:
            state = self.state[block_index]
        else:
            state = layer.initial_state(self._batch_size)
        pos_tau = pos_tau.to(device=query.device, dtype=torch.long)
        return layer.read_query(state, query, pos_tau, project=project, subtract_query=subtract_query)

    def begin_aux_sequence(self, sequence: "AuxSequence") -> None:
        """Activate the memory.aux rule for one sequence forward, after reset. It stays active until the next reset,
        so backward recomputation of the steps observes them again (their results are not collected)."""
        if self.aux is None:
            raise RuntimeError("begin_aux_sequence requires a memory.aux rule")
        if self._step is not None:
            raise RuntimeError("cannot begin an auxiliary sequence while a step is active")
        self.aux.begin_sequence(sequence)
        self._aux_active, self._aux_results = True, []

    def collect_aux(self) -> "StepResult":
        """The rule's reduced (aux_loss, metrics) of the forward since begin_aux_sequence, once."""
        if not self._aux_active or self._aux_results is None:
            raise RuntimeError("collect_aux requires an active auxiliary sequence that was not collected yet")
        results, self._aux_results = self._aux_results, None
        return self.aux.reduce(results)
