"""Online signals of whether the execution memory is used (contract v1 section 7), per block and head.

write_statistics (inside a step, per block): relative write increment ||W_new - W_start|| / ||W_start||, static
ratio ||f_W0(q)|| / ||f_W(q) - f_W0(q)||, and reconstruction ratio L(W_new) / L(W_start) of the inner loss
0.5 * ||f_W(k) - v||^2 on written tokens. gate_quantiles: |tanh(alpha)| quantiles. grad_rms_ratio (after backward):
gradient RMS of each block's memory parameters over that of the action expert. probe_metrics: memory gain
D = (L_reset - L_full) / L_reset and the pinned-position difference L_pos0 - L_full from the framework's probe passes.
memory_ages, age_sums and age_metrics: the same gain by memory age (control steps already written into the memory a
step reads, buckets MEMORY_AGE_BUCKETS) from the framework's memory_age_probe on an update's windows.
Every function returns detached float32 tensors, runs without gradients and draws no random numbers; small gates or
weight changes alone do not show the memory is unused, these signals are read together.

The memory.aux slot (aux_rules) adds two channels that its rules fill: recall_by_offset, the auxiliary loss per bucket
of the read-back offset t - tau (aux/recall_by_offset/<bucket>), and target_std_min, the smallest per-dimension std of
a rule's targets over rows (aux/target_std_min), the collapse signal for VICReg-style variance terms.
"""

from collections.abc import Iterable
from itertools import chain, pairwise

import torch
from torch import nn

GATE_QUANTILES = (0.0, 0.1, 0.5, 0.9, 1.0)


def _per_head_square(state: dict[str, torch.Tensor], rows: torch.Tensor) -> torch.Tensor:
    """Sum of squares over every state tensor, per head, over the selected rows: [H]."""
    return sum(value[rows].square().flatten(start_dim=2).sum(dim=(0, 2)) for value in state.values())


def inner_losses(layer: nn.Module, params: dict, state: dict, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Per-token, per-head inner loss 0.5 * ||f_W(k) - v||^2 (summed over d) of a state: [B, S, H]."""
    return 0.5 * (layer.rule.read(params, state, k) - v).square().sum(dim=-1)


@torch.no_grad()
def write_statistics(
    layer: nn.Module,
    x: torch.Tensor,
    prior: dict[str, torch.Tensor] | None,
    new_state: dict[str, torch.Tensor],
    write_mask: torch.Tensor,
    reset: torch.Tensor,
    pos: torch.Tensor,
    rows: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Per-head statistics of one block's write and read.

    Args:
        layer: TTT shell of the block.
        x: Block activation the shell read, [B, S, D].
        prior: State before the step, or None for W0 on every row.
        new_state: State after the write.
        write_mask: Bool [B, S] of written tokens.
        reset: Bool [B] rows restarted from W0.
        pos: Long [B] step positions.
        rows: Bool [B] rows to include (valid rows).

    Returns:
        write_rel, recon_ratio (rows that wrote) and static_ratio (included rows), each float32 [H]; a statistic
        without rows is omitted.
    """
    with torch.autocast(device_type=x.device.type, enabled=False):
        acc = layer.accumulation_dtype(x.dtype)
        params = layer.rule_params(acc)
        initial = layer.rule.init_state(params, x.shape[0])
        if prior is None:
            start = initial
        else:
            start = {
                name: torch.where(reset.reshape(-1, *([1] * (weight.ndim - 1))), weight, prior[name].to(dtype=acc))
                for name, weight in initial.items()
            }
        new = {name: value.to(dtype=acc) for name, value in new_state.items()}
        q, k, v, _ = layer.project(x.to(dtype=acc), pos)  # [B, S, H, d]
        stats = {}

        # Step 1: write size and inner-loss reduction on rows that wrote.
        token_mask = write_mask & rows[:, None]  # [B, S]
        written = token_mask.any(dim=1)  # [B]
        if bool(written.any()):
            change = {name: new[name] - start[name] for name in new}
            stats["write_rel"] = (_per_head_square(change, written) / _per_head_square(start, written)).sqrt()
            weights = token_mask.to(dtype=acc)[..., None]  # [B, S, 1]
            before = inner_losses(layer, params, start, k, v)  # [B, S, H]
            after = inner_losses(layer, params, new, k, v)
            stats["recon_ratio"] = (after * weights).sum(dim=(0, 1)) / (before * weights).sum(dim=(0, 1))

        # Step 2: how much of the read comes from W0 rather than from the written memory.
        if bool(rows.any()):
            static = layer.rule.read(params, initial, q)[rows]  # [R, S, H, d]
            dynamic = layer.rule.read(params, new, q)[rows] - static
            stats["static_ratio"] = (
                static.square().sum(dim=(0, 1, 3)).sqrt() / dynamic.square().sum(dim=(0, 1, 3)).sqrt()
            )
        return {name: value.float() for name, value in stats.items()}


@torch.no_grad()
def gate_quantiles(layer: nn.Module) -> torch.Tensor:
    """Quantiles GATE_QUANTILES of |tanh(alpha)| over the output channels of one shell: float32 [5]."""
    gate = torch.tanh(layer.alpha.float()).abs()
    return torch.quantile(gate, torch.tensor(GATE_QUANTILES, device=gate.device))


def _gradient_squares(parameters: Iterable[nn.Parameter], device: torch.device) -> torch.Tensor:
    """[sum of squared gradient entries, number of entries] over the parameters that have a gradient."""
    total = torch.zeros(2, dtype=torch.float32, device=device)
    from torch.distributed.tensor import DTensor

    for parameter in parameters:
        if parameter.grad is not None:
            gradient = parameter.grad
            if isinstance(gradient, DTensor):
                gradient = gradient.to_local()
            total[0] += gradient.float().square().sum()
            total[1] += gradient.numel()
    return total


@torch.no_grad()
def grad_rms_ratio(layers: nn.ModuleDict, expert: nn.Module) -> dict[str, torch.Tensor]:
    """Gradient RMS of each shell over the action expert's gradient RMS, after backward and before zero_grad.

    With a process group of several ranks the squares and entry counts are summed over ranks first (a collective:
    every rank must call this at the same point). Sharded gradients (FSDP) then give the global RMS; replicated ones
    (DDP, or FSDP-ignored memory modules) give the local RMS unchanged, since squares and counts scale alike.

    Args:
        layers: TTT shells keyed by str(block index).
        expert: Action-expert module whose parameters exclude the memory.

    Returns:
        memory/block{i}/grad_rms_ratio scalars for shells with gradients; empty when the expert has none.
    """
    device = next(chain(*(layer.parameters() for layer in layers.values()), expert.parameters())).device
    groups = [expert.parameters()] + [layer.parameters() for layer in layers.values()]
    totals = torch.stack([_gradient_squares(group, device) for group in groups])  # [1 + blocks, 2]
    if (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    ):
        torch.distributed.all_reduce(totals)
    rms = (totals[:, 0] / totals[:, 1].clamp_min(1)).sqrt()
    if totals[0, 1] == 0:
        return {}
    return {
        f"memory/block{block}/grad_rms_ratio": rms[index + 1] / rms[0]
        for index, block in enumerate(layers.keys())
        if totals[index + 1, 1] > 0
    }


def probe_metrics(full: torch.Tensor, reset: torch.Tensor, pinned: torch.Tensor) -> dict[str, torch.Tensor]:
    """Memory gain and pinned-position difference from three probe losses on the same batch and noise.

    Args:
        full: Loss with memory carried across steps.
        reset: Loss with every step restarted from W0.
        pinned: Loss with every step position set to 0.

    Returns:
        memory/probe_loss_{full,reset,pos0}, memory/gain and memory/pin_pos_delta scalars.
    """
    full, reset, pinned = full.detach().float(), reset.detach().float(), pinned.detach().float()
    return {
        "memory/probe_loss_full": full,
        "memory/probe_loss_reset": reset,
        "memory/probe_loss_pos0": pinned,
        "memory/gain": (reset - full) / reset,
        "memory/pin_pos_delta": pinned - full,
    }


# Lower edges of the memory age buckets: control steps already written into the memory a step reads (0: it reads W0).
# The four filled buckets follow the curriculum caps 32, 64, 128 and 256; 257+ only occurs without a cap.
MEMORY_AGE_BUCKETS = (0, 1, 33, 65, 129, 257)
AGE_SUMS_PREFIX = "memory/age_sums/"
AGE_SUM_FIELDS = ("full", "reset", "entries", "steps")


def age_bucket_names(edges: tuple[int, ...] = MEMORY_AGE_BUCKETS) -> list[str]:
    """Labels of the age buckets: "0", "1-32", "33-64", "65-128", "129-256", "257+" for the defaults."""
    names = [str(low) if high == low + 1 else f"{low}-{high - 1}" for low, high in pairwise(edges)]
    return [*names, f"{edges[-1]}+"]


@torch.no_grad()
def memory_ages(reset: torch.Tensor, valid: torch.Tensor, start: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory age of every step of a window and the age after its last step.

    The memory a step reads holds the writes of the row's valid steps since its last reset (padded steps write
    nothing). A step with reset reads W0, age 0.

    Args:
        reset: Bool [B, T], True where a step restarts from W0 (as the forward applies it).
        valid: Bool [B, T], False on padded steps.
        start: Long [B], age of the state the window starts from (0 for W0).

    Returns:
        ages long [B, T] and the end age long [B] (the start of a window that continues this one).
    """
    age = start.long().clone()
    ages = []
    for t in range(reset.shape[1]):
        age = torch.where(reset[:, t], torch.zeros_like(age), age)
        ages.append(age)
        age = age + valid[:, t].long()
    return torch.stack(ages, dim=1), age


@torch.no_grad()
def age_sums(
    full: torch.Tensor,
    reset: torch.Tensor,
    entries: torch.Tensor,
    ages: torch.Tensor,
    edges: tuple[int, ...] = MEMORY_AGE_BUCKETS,
) -> dict[str, torch.Tensor]:
    """Per-bucket sums of the age probe on one window, to be added over windows and ranks before age_metrics.

    Args:
        full: Float [B, T] summed squared errors of each (row, step) with memory as in training (repetitions summed).
        reset: Float [B, T] the same with every step reset to W0, same noise.
        entries: Long [B, T] supervised action entries of each (row, step), before noise repetitions.
        ages: Long [B, T] memory ages (memory_ages).
        edges: Increasing lower bucket edges starting at 0.

    Returns:
        memory/age_sums/<bucket>/{full,reset,entries,steps} float32 scalars for the buckets that hold a supervised
        step: error sums, entry count and (row, step) count.
    """
    supervised = entries > 0  # [B, T]
    index = torch.bucketize(ages, torch.tensor(edges, device=ages.device), right=True) - 1  # [B, T] in [0, len)
    out = {}
    for bucket, name in enumerate(age_bucket_names(edges)):
        selected = supervised & (index == bucket)
        if bool(selected.any()):
            prefix = f"{AGE_SUMS_PREFIX}{name}/"
            out[prefix + "full"] = full[selected].double().sum().float()
            out[prefix + "reset"] = reset[selected].double().sum().float()
            out[prefix + "entries"] = entries[selected].sum().float()
            out[prefix + "steps"] = selected.sum().float()
    return out


def age_metrics(sums: dict[str, float], repetitions: int = 1) -> dict[str, float]:
    """Gain by memory age from summed age_sums (over windows, batches and ranks).

    For each bucket with steps: memory/gain_by_age/<b> = (reset - full) / reset of the summed errors,
    memory/probe_loss_{full,reset}_by_age/<b> the mean squared error per entry and noise repetition, and
    memory/probe_steps_by_age/<b> the number of supervised (row, step) pairs. Bucket "0" reads W0 in both passes:
    only its step count is reported (its gain is 0 by construction). Keys outside memory/age_sums/ pass unchanged.
    """
    out = {key: value for key, value in sums.items() if not key.startswith(AGE_SUMS_PREFIX)}
    names = {key[len(AGE_SUMS_PREFIX) :].rsplit("/", 1)[0] for key in sums if key.startswith(AGE_SUMS_PREFIX)}
    for name in sorted(names, key=lambda label: int(label.split("-")[0].rstrip("+"))):
        full, reset, entries, steps = (
            float(sums.get(f"{AGE_SUMS_PREFIX}{name}/{field}", 0.0)) for field in AGE_SUM_FIELDS
        )
        if steps <= 0:
            continue
        out[f"memory/probe_steps_by_age/{name}"] = steps
        if name == "0":
            continue
        entries = max(entries, 1.0) * repetitions
        out[f"memory/probe_loss_full_by_age/{name}"] = full / entries
        out[f"memory/probe_loss_reset_by_age/{name}"] = reset / entries
        if reset > 0:
            out[f"memory/gain_by_age/{name}"] = (reset - full) / reset
    return out


# Lower edges of the read-back offset buckets t - tau (control steps); the last bucket is open-ended.
RECALL_OFFSET_BUCKETS = (2, 4, 8, 16, 32, 64)
AUX_RECALL_PREFIX = "aux/recall_by_offset/"
AUX_TARGET_STD_MIN = "aux/target_std_min"


def offset_bucket_names(edges: tuple[int, ...] = RECALL_OFFSET_BUCKETS) -> list[str]:
    """Bucket labels of the offset edges: "<2", "2-3", "4-7", ..., "64+" for the defaults."""
    names = [f"<{edges[0]}"]
    names += [f"{low}-{high - 1}" for low, high in zip(edges[:-1], edges[1:])]
    return names + [f"{edges[-1]}+"]


@torch.no_grad()
def recall_by_offset(
    losses: torch.Tensor, offsets: torch.Tensor, edges: tuple[int, ...] = RECALL_OFFSET_BUCKETS
) -> dict[str, torch.Tensor]:
    """Mean auxiliary loss per offset bucket.

    Args:
        losses: Floating per-sample losses [N].
        offsets: Integer read-back offsets t - tau [N] of the same samples.
        edges: Increasing lower bucket edges; offsets below edges[0] go to "<edges[0]".

    Returns:
        aux/recall_by_offset/<bucket> float32 scalars for the buckets that hold a sample.
    """
    losses, offsets = losses.detach().float().flatten(), offsets.flatten()
    index = torch.bucketize(offsets, torch.tensor(edges, device=offsets.device), right=True)  # [N] in [0, len(edges)]
    out = {}
    for bucket, name in enumerate(offset_bucket_names(edges)):
        selected = index == bucket
        if bool(selected.any()):
            out[AUX_RECALL_PREFIX + name] = losses[selected].mean()
    return out


@torch.no_grad()
def target_std_min(targets: torch.Tensor) -> dict[str, torch.Tensor]:
    """Smallest per-dimension standard deviation of targets [N, F] over the N samples (population std).

    Returns:
        {aux/target_std_min: float32 scalar}; empty for fewer than two samples.
    """
    targets = targets.detach().float().flatten(start_dim=1)
    if targets.shape[0] < 2:
        return {}
    return {AUX_TARGET_STD_MIN: targets.std(dim=0, unbiased=False).min()}
