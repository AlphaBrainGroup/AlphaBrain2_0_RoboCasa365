"""memory.aux rules recall_register (target A) and recall_readout (target B): read the fast weights about a sampled
past step tau and regress what the memory saw then.

Per selected block the rule learns queries p [S, H_m, d] (S slots). At control step t it reads W_t through
driver.read_only for m sampled past steps tau of the same row, and regresses the readout f_W(q) - q, flattened per
slot to H_m * d and normalized by a parameter-free LayerNorm, onto a detached target saved when step tau was
observed, also LayerNorm-ed:
  recall_register (A): the register input x_reg of step tau, one slot per register (S = N_reg, needs D_e = H_m * d);
  recall_readout (B): the action readout f_{W_tau}(q_tau) - q_tau averaged over the action tokens (S = 1).
The loss is the mean squared error over the slots and features, averaged over the sampled (row, tau) pairs.

Queries (memory.aux.query): "rope" reads q = RoPE_tau(p), the time cue being the rotation only; "offset" reads
q = p + scale * E(t - tau) at the current position t, E a parameter-free sinusoidal encoding of the offset over
H_m * d features (the fallback when the zero-training probe finds no tau peak under RoPE).

tau sampling, drawn in begin_sequence from a private torch.Generator (memory.aux.seed plus a per-sequence counter,
so the action-noise stream is that of the null slot): per row and step t, m ~ U{min_samples..samples} offsets
t - tau log-uniform in [min_offset, t - episode start]; on rows with demonstration steps, each sample instead falls
on a uniform demonstration step before t - min_offset with probability demo_fraction. Padded steps, steps before
the first feasible offset and samples outside the row's episode (a reset between tau and t) are masked.

Targets are stored per block only for the steps some sample asks for, detached, and kept until the next
begin_sequence (recomputation in backward observes the steps again and overwrites them with equal values).
Telemetry (record forwards): aux/recall_by_offset/<bucket> and aux/target_std_min over the targets of the step;
memory.aux.variance_floor > 0 adds a VICReg-style hinge mean(relu(floor - std_dim)) on the non-detached targets.

The rows' step positions must increase strictly along the sequence (no reset inside a row); gradient-free forwards
(the trainer's memory probes, which pin or reset positions) produce no recall loss.
"""

import math
from typing import Any

import torch
from torch import nn

from alphamodel.model.modules.memory.aux_rules.base import AuxRule, AuxSequence, ReadOnly, StepResult
from alphamodel.model.modules.memory.drivers.base import DEMO, StepInfo
from alphamodel.model.modules.memory.telemetry import recall_by_offset, target_std_min

DEFAULTS = {
    "slots": None,
    "samples": 4,
    "min_samples": 2,
    "min_offset": 2,
    "demo_fraction": 0.5,
    "query": "rope",
    "offset_theta": 10000.0,
    "seed": 0,
    "variance_floor": 0.0,
    "ln_eps": 1e-6,
}
QUERY_MODES = ("rope", "offset")


def _option(aux_cfg: Any, name: str):
    """A key of memory.aux, or its default when the recipe leaves it out."""
    value = aux_cfg.get(name) if aux_cfg is not None else None
    return DEFAULTS[name] if value is None else value


def plain_layer_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free LayerNorm over the last axis (population variance)."""
    centered = x - x.mean(dim=-1, keepdim=True)
    return centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + eps)


def offset_encoding(offset: torch.Tensor, features: int, theta: float) -> torch.Tensor:
    """Sinusoidal encoding of integer offsets [...] -> [..., features]: sin then cos over features/2 frequencies."""
    half = features // 2
    frequency = theta ** (-torch.arange(half, dtype=torch.float32, device=offset.device) / half)
    angle = offset.to(dtype=torch.float32)[..., None] * frequency  # [..., half]
    return torch.cat((angle.sin(), angle.cos()), dim=-1)


def episode_starts(reset: torch.Tensor) -> torch.Tensor:
    """Index of the last reset at or before every step: Long [R, T] from Bool reset [R, T] (reset[:, 0] True)."""
    steps = reset.shape[1]
    index = torch.arange(steps, device=reset.device).expand_as(reset)
    return torch.where(reset, index, torch.zeros_like(index)).cummax(dim=1).values


def sample_taus(
    kind: torch.Tensor,
    valid: torch.Tensor,
    reset: torch.Tensor,
    *,
    samples: int,
    min_samples: int,
    min_offset: int,
    demo_fraction: float,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample past steps per row and step on the CPU.

    Args:
        kind, valid, reset: Bool/Long [R, T] of the sequence (CPU).
        samples: Slots M per step; min_samples..samples of them are drawn.
        min_offset: Smallest offset t - tau.
        demo_fraction: Probability that a sample of a row with demonstration steps lands on one of them.
        generator: Private CPU generator.

    Returns:
        tau Long [R, T, M] (-1 where the slot is unused) and its Bool validity [R, T, M].
    """
    rows, steps = kind.shape
    start = episode_starts(reset)  # [R, T]
    demo = (kind == DEMO) & valid  # [R, T]
    tau = torch.full((rows, steps, samples), -1, dtype=torch.long)
    count = torch.randint(min_samples, samples + 1, (rows, steps), generator=generator)  # [R, T]
    uniform = torch.rand((rows, steps, samples), generator=generator)
    pick_demo = torch.rand((rows, steps, samples), generator=generator) < demo_fraction
    choice = torch.rand((rows, steps, samples), generator=generator)
    t = torch.arange(steps)
    slot = torch.arange(samples)
    for r in range(rows):
        high = t - start[r]  # [T] largest offset inside the episode
        feasible = valid[r] & (high >= min_offset)  # [T]
        low = math.log(min_offset)
        span = torch.log(high.clamp_min(min_offset).float() + 1.0) - low  # log-uniform over [min_offset, high]
        offset = torch.exp(low + uniform[r] * span[:, None]).floor().long().clamp(min_offset)  # [T, M]
        offset = torch.minimum(offset, high.clamp_min(min_offset)[:, None])
        candidate = (t[:, None] - offset).clamp_min(0)  # [T, M]
        # Demonstration steps of this row between the episode start and t - min_offset, picked uniformly.
        demo_index = torch.nonzero(demo[r], as_tuple=False).flatten()  # [N_demo] ascending
        if demo_index.numel():
            cumulative = demo[r].long().cumsum(dim=0)  # [T] demonstration steps at index <= t
            before = torch.where(start[r] > 0, cumulative[(start[r] - 1).clamp_min(0)], torch.zeros_like(start[r]))
            upper = (t - min_offset).clamp_min(0)
            available = torch.where(t - min_offset >= 0, cumulative[upper] - before, torch.zeros_like(t))  # [T]
            index = before[:, None] + (choice[r] * available[:, None]).floor().long()  # [T, M] into demo_index
            index = index.clamp(0, demo_index.numel() - 1)
            use_demo = pick_demo[r] & (available[:, None] > 0)
            candidate = torch.where(use_demo, demo_index[index], candidate)
        used = feasible[:, None] & (slot[None, :] < count[r][:, None])  # [T, M]
        chosen = candidate.clamp(0, steps - 1)
        ok = used & valid[r][chosen] & (chosen >= start[r][:, None]) & (t[:, None] - chosen >= min_offset)
        tau[r] = torch.where(ok, chosen, torch.full_like(chosen, -1))
    return tau, tau >= 0


class RecallRule(AuxRule):
    """Shared body of the two recall rules; subclasses fix the target and the default slot count.

    Components:
        queries: ParameterDict str(block) -> [S, H_m, d], normal(0, memory.ttt.init_std).
        offset_scale: Scalar scale of the offset encoding (query "offset" only).
    """

    name = ""
    target = ""  # "register" (x_reg, one slot per register) or "readout" (action readout mean, one slot)

    def __init__(self, aux_cfg: Any, memory_cfg: Any, hidden_dim: int, blocks: tuple[int, ...]) -> None:
        super().__init__(aux_cfg, memory_cfg, hidden_dim, blocks)
        self.features = self.num_heads * self.head_dim
        slots = _option(aux_cfg, "slots")
        self.slots = int(self.default_slots(memory_cfg) if slots is None else slots)
        if self.target == "register" and self.features != self.hidden_dim:
            raise ValueError(
                f"recall_register regresses the register input of width {self.hidden_dim} onto readouts of width "
                f"H_m * d = {self.features}; the widths must match"
            )
        if self.target == "register" and self.slots != self.num_registers:
            raise ValueError(f"recall_register needs one slot per register ({self.num_registers}), got {self.slots}")
        self.samples, self.min_samples = int(_option(aux_cfg, "samples")), int(_option(aux_cfg, "min_samples"))
        self.min_offset = int(_option(aux_cfg, "min_offset"))
        self.demo_fraction = float(_option(aux_cfg, "demo_fraction"))
        self.query_mode = str(_option(aux_cfg, "query"))
        self.offset_theta = float(_option(aux_cfg, "offset_theta"))
        self.seed = int(_option(aux_cfg, "seed"))
        self.variance_floor = float(_option(aux_cfg, "variance_floor"))
        self.eps = float(_option(aux_cfg, "ln_eps"))
        shape = (self.slots, self.num_heads, self.head_dim)
        self.queries = nn.ParameterDict({str(block): nn.Parameter(torch.empty(shape)) for block in self.blocks})
        for parameter in self.queries.values():
            nn.init.normal_(parameter, std=memory_cfg.ttt.init_std)
        # Only the offset query reads the scale: an unread trainable parameter breaks DDP without
        # find_unused_parameters; _load_from_state_dict drops it from older rope states.
        if self.query_mode == "offset":
            self.offset_scale = nn.Parameter(torch.tensor(float(memory_cfg.ttt.init_std)))
        self._sequences = 0  # sequences begun, the per-sequence salt of the private generator
        self._record = False
        self._inactive = True  # True until begin_sequence of a forward with gradients enabled
        self._pos: torch.Tensor | None = None  # [R, T]
        self._valid: torch.Tensor | None = None  # [R, T]
        self._tau: torch.Tensor | None = None  # [R, T, M]
        self._tau_valid: torch.Tensor | None = None  # [R, T, M]
        self._need: torch.Tensor | None = None  # [R, T] steps whose targets some sample reads
        self._targets: dict[int, dict[int, torch.Tensor]] = {}  # block -> step index -> [R, S, F]
        self._t: int | None = None  # current step index
        self._losses: list[torch.Tensor] = []
        self._offsets: list[torch.Tensor] = []
        self._std_inputs: list[torch.Tensor] = []
        self._floor_terms: list[torch.Tensor] = []

    @classmethod
    def default_slots(cls, memory_cfg: Any) -> int:
        """Query slots when memory.aux.slots is null."""
        raise NotImplementedError

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs) -> None:
        """Rope-query states saved by older versions carry the unread offset_scale; it is dropped, not restored."""
        if self.query_mode != "offset":
            state_dict.pop(prefix + "offset_scale", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @classmethod
    def validate_config(cls, aux_cfg: Any, memory_cfg: Any) -> None:
        slots = _option(aux_cfg, "slots")
        if slots is not None and (type(slots) is not int or slots < 1):
            raise ValueError(f"memory.aux.slots must be null or a positive integer, got {slots!r}")
        if cls.target == "register" and slots is not None and slots != memory_cfg.num_registers:
            raise ValueError(f"memory.aux.slots of recall_register must be memory.num_registers, got {slots!r}")
        samples, min_samples = _option(aux_cfg, "samples"), _option(aux_cfg, "min_samples")
        for name, value in (
            ("samples", samples),
            ("min_samples", min_samples),
            ("min_offset", _option(aux_cfg, "min_offset")),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"memory.aux.{name} must be a positive integer, got {value!r}")
        if min_samples > samples:
            raise ValueError(f"memory.aux.min_samples ({min_samples}) must not exceed samples ({samples})")
        fraction = _option(aux_cfg, "demo_fraction")
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0.0 <= fraction <= 1.0:
            raise ValueError(f"memory.aux.demo_fraction must be a number in [0, 1], got {fraction!r}")
        query = _option(aux_cfg, "query")
        if query not in QUERY_MODES:
            raise ValueError(f"memory.aux.query must be one of {QUERY_MODES}, got {query!r}")
        for name in ("offset_theta", "variance_floor", "ln_eps"):
            value = _option(aux_cfg, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"memory.aux.{name} must be a finite number >= 0, got {value!r}")
        seed = _option(aux_cfg, "seed")
        if type(seed) is not int:
            raise ValueError(f"memory.aux.seed must be an integer, got {seed!r}")

    def begin_sequence(self, sequence: AuxSequence) -> None:
        self._record = sequence.record
        # Gradient-free forwards (the trainer's memory probes, which pin or reset the step positions) get no recall
        # loss: nothing could train on it and pinned positions cannot name the steps.
        self._inactive = not torch.is_grad_enabled()
        self._pos = self._t = None
        self._clear_step()
        if self._inactive:
            return
        pos, valid = sequence.pos, sequence.valid
        increasing = (pos[:, 1:] > pos[:, :-1]) | ~valid[:, 1:]
        if not bool(increasing.all()):
            raise ValueError("recall rules need strictly increasing step positions per row (no reset inside a row)")
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + self._sequences)
        self._sequences += 1
        tau, tau_valid = sample_taus(
            sequence.kind.cpu(),
            valid.cpu(),
            sequence.reset.cpu(),
            samples=self.samples,
            min_samples=self.min_samples,
            min_offset=self.min_offset,
            demo_fraction=self.demo_fraction,
            generator=generator,
        )
        need = torch.zeros_like(valid.cpu())
        rows = torch.arange(tau.shape[0])[:, None, None].expand_as(tau)
        need[rows[tau_valid], tau[tau_valid]] = True
        device = pos.device
        self._pos, self._valid = pos, valid
        self._tau, self._tau_valid, self._need = tau.to(device), tau_valid.to(device), need.to(device)
        self._targets = {block: {} for block in self.blocks}
        self._t = None
        self._clear_step()

    def _clear_step(self) -> None:
        self._losses, self._offsets, self._std_inputs, self._floor_terms = [], [], [], []

    def begin_step(self, step: StepInfo) -> None:
        if self._inactive:
            return
        if self._pos is None:
            raise RuntimeError("begin_sequence must precede begin_step")
        match = (self._pos == step.pos[:, None]) & self._valid & step.valid[:, None]  # [R, T]
        if not bool(step.valid.any()):
            self._t = None
        else:
            index = match.float().argmax(dim=1)[step.valid]
            if not bool(match.any(dim=1)[step.valid].all()) or int(index.min()) != int(index.max()):
                raise RuntimeError("step positions do not name one sequence step for every valid row")
            self._t = int(index[0])
        self._clear_step()

    def step_target(self, x_reg: torch.Tensor, readout_minus_q: torch.Tensor) -> torch.Tensor:
        """The LayerNorm-ed target of the current step, [R, S, F], attached to the graph."""
        if self.target == "register":
            return plain_layer_norm(x_reg.float(), self.eps)  # [R, N_reg, D_e]
        return plain_layer_norm(readout_minus_q.float().mean(dim=1).flatten(start_dim=1), self.eps)[:, None]

    def observe(
        self,
        block: int,
        x_reg: torch.Tensor,
        readout_minus_q: torch.Tensor,
        *,
        step: StepInfo,
        read_only: ReadOnly,
    ) -> None:
        t = self._t
        if self._inactive or t is None:
            return
        rows = x_reg.shape[0]
        target = self.step_target(x_reg, readout_minus_q)  # [R, S, F]
        if bool(self._need[:, t].any()):
            self._targets[block][t] = target.detach()
        # The std is over the valid rows' targets: one row with one slot has none.
        samples = target[step.valid].flatten(0, 1) if self._record or self.variance_floor > 0 else None  # [N, F]
        if self._record and samples.shape[0] >= 2:
            self._std_inputs.append(samples.detach())
        if self.variance_floor > 0 and samples.shape[0] >= 2:
            std = samples.std(dim=0, unbiased=False)
            self._floor_terms.append(torch.relu(self.variance_floor - std).mean())
        selected = self._tau_valid[:, t] & step.valid[:, None]  # [R, M]
        if not bool(selected.any()):
            return
        tau = self._tau[:, t].clamp_min(0)  # [R, M]
        tau_pos = torch.gather(self._pos, 1, tau)  # [R, M]
        t_pos = step.pos  # [R]
        slots, heads, dim, features = self.slots, self.num_heads, self.head_dim, self.features
        samples = tau.shape[1]
        p = self.queries[str(block)][None, None]  # [1, 1, S, H_m, d]
        if self.query_mode == "rope":
            query = p.expand(rows, samples, slots, heads, dim)
            position = tau_pos[:, :, None].expand(rows, samples, slots)
        else:
            encoding = offset_encoding(t_pos[:, None] - tau_pos, features, self.offset_theta)  # [R, M, F]
            query = p + self.offset_scale * encoding.reshape(rows, samples, 1, heads, dim)
            query = query.expand(rows, samples, slots, heads, dim)
            position = t_pos[:, None, None].expand(rows, samples, slots)
        prediction = read_only(block, query.reshape(rows, samples * slots, heads, dim), position.reshape(rows, -1))
        prediction = plain_layer_norm(prediction.reshape(rows, samples, slots, features), self.eps)
        stored = self._targets[block]
        gathered = torch.zeros_like(prediction)
        for value in torch.unique(tau[selected]).tolist():
            if value not in stored:
                raise RuntimeError(f"recall target of step {value} was not stored for block {block}")
            hit = selected & (tau == value)  # [R, M]
            gathered[hit] = stored[value][:, None].expand(rows, samples, slots, features)[hit]
        error = (prediction - gathered).square().mean(dim=(2, 3))  # [R, M]
        self._losses.append(error[selected])
        self._offsets.append((t_pos[:, None] - tau_pos)[selected])

    def end_step(self) -> StepResult:
        losses, offsets, std_inputs, floor_terms = self._losses, self._offsets, self._std_inputs, self._floor_terms
        self._clear_step()
        if not losses:
            return None, {}
        errors = torch.cat(losses)
        loss = errors.mean()
        if floor_terms:
            loss = loss + torch.stack(floor_terms).mean()
        metrics = {"aux/recall_n": torch.tensor(float(errors.numel()), device=errors.device)}
        if self._record:
            metrics.update(recall_by_offset(errors.detach(), torch.cat(offsets)))
            if std_inputs:
                metrics.update(target_std_min(torch.cat(std_inputs)))
        return loss, metrics

    def abort_step(self) -> None:
        self._clear_step()

    def reduce(self, results: list[StepResult]) -> StepResult:
        """Sample-weighted mean of the step losses; bucket and std metrics averaged over the steps reporting them."""
        steps = [(loss, metrics) for loss, metrics in results if loss is not None]
        if not steps:
            return None, {}
        counts = torch.stack([metrics["aux/recall_n"] for _, metrics in steps])
        total = counts.sum()
        loss = torch.stack([loss * metrics["aux/recall_n"] for loss, metrics in steps]).sum() / total
        _, metrics = super().reduce(results)
        metrics["aux/recall_n"] = total
        return loss, metrics


class RecallRegister(RecallRule):
    """Target A: the register input x_reg of step tau, one query slot per register."""

    name = "recall_register"
    target = "register"

    @classmethod
    def default_slots(cls, memory_cfg: Any) -> int:
        return int(memory_cfg.num_registers)


class RecallReadout(RecallRule):
    """Target B: the action readout of step tau averaged over the action tokens, one query slot."""

    name = "recall_readout"
    target = "readout"

    @classmethod
    def default_slots(cls, memory_cfg: Any) -> int:
        return 1
