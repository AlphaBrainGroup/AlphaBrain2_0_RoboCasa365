"""Probe forward and evaluation of AlphaVLA with framework.probe_heads (heads in probe_heads.py).

encode_probe_batch runs the backbone once, without gradients, on exactly the window forward's inputs (prompt, subtask
answer segment, hidden answers, Harness slots, FAST tokens): the same AlphaVLA._encode_fast_supervised (or
_encode_supervised without FAST) call, whose text and FAST logits are discarded; with the interface's cache packing
on (runtime.vlm_cache_packing) that call runs packed inside QwenVLInterface.cache_calls. AlphaVLA._context_from_hidden
hands the hidden states it projects to model._probe_hidden_sink; the layers no projector reads are dropped.

probe_forward (training): one draw of noise and flow times for the k repeated rows, in the order
LayerwiseFlowMatchingHead.loss draws them, then one seed from the global CPU stream (probe_heads.draw_head_seed).
Every probe head, then the original head, runs on the CPU and current-GPU generators seeded with it inside a fork
(probe_heads.seeded_rng): heads of one structure share their dropout masks, a head larger than the original draws
nothing a later step reuses, and the global streams advance by the draws and the seed whatever the heads are. This
is not the plain window forward's consumption (its dropout draws from the global streams), so the stream after a
probe forward differs from the one after a single-head forward, and with DiT dropout on the original head's masks
differ from the plain forward's. Each head's loss reads only its own parameters and constant inputs, so its
parameters take gradients from its loss alone.

probe_flow_errors and probe_sample (evaluation, eval mode, no gradients): every head and the original on caller-fixed
noise and flow times, or caller-fixed initial noise, so readings compare across heads and updates.

Inputs: B window examples (AlphaVLA.forward's list format) or a ProbeBatch. Outputs: see each function.
"""

from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch

from alphamodel.model.framework.probe_heads import draw_head_seed, sample_with_steps, seeded_rng
from alphamodel.model.interfaces import FastObservation, TaskContext
from alphamodel.model.modules.host_transfer import to_device

REFERENCE = "reference"  # key of the original head in the evaluation readings; no probe head may take this name


@dataclass
class ProbeBatch:
    """The backbone's part of a probe step, computed once without gradients.

    hidden_states: num_vlm_layers + 1 entries [B, L, D_vlm], None for the layers no projector reads.
    context: the original projector's TaskContext, frame flags and poses attached, no time condition yet.
    fast_obs: the rows' state windows. deltas: each row's harness_delta or None (Harness 3D version B input).
    actions: [B, H, A] fp32 targets; action_mask: [B, H, A] bool or None.
    valid_count: host long scalar, valid action entries (before repetitions), the loss normalization.
    row_counts: host long [B], valid action entries per row.
    """

    hidden_states: tuple
    context: TaskContext
    fast_obs: FastObservation
    deltas: list
    actions: torch.Tensor
    action_mask: torch.Tensor | None
    valid_count: torch.Tensor
    row_counts: torch.Tensor


@dataclass
class ProbeFlowErrors:
    """probe_flow_errors: row_sums name -> detached fp32 [B] squared velocity errors summed over each row's valid
    entries (the probe heads in recipe order, then REFERENCE); row_counts host long [B], those entries' counts."""

    row_sums: dict
    row_counts: torch.Tensor


def encode_probe_batch(model, examples: list[dict]) -> ProbeBatch:
    """Run the backbone of AlphaVLA.forward's steps 1 and 2 without gradients; see the module docstring."""
    from alphamodel.model.framework.alphavla import _HostTargets

    if not isinstance(examples, list):
        raise ValueError("framework.probe_heads trains on window batches (a list of examples), not sequence batches")
    slow_obs = model._slow_observation(examples)
    if model._geometry_on() and (slow_obs.geometry is None or any(row is None for row in slow_obs.geometry)):
        raise ValueError(
            "action_model.frame_flag / camera_pe training needs every example's camera_geometry "
            "(AlphaVLAProcessor camera_geometry); only inference requests fall back to the request frame"
        )
    host = _HostTargets() if getattr(model.qwen_vl_interface, "builds_host_inputs", False) else None
    labels, _, texts, given = model._collect_training_targets(examples, host)
    hidden_rows = model._hidden_answers([ex.get("subtask_hidden") for ex in examples])
    sink = []
    model._probe_hidden_sink = sink
    try:
        with torch.no_grad(), _packed_backbone_call(model):
            if model.fast_supervision is not None:
                context = model._encode_fast_supervised(
                    slow_obs, labels, texts, given, examples, host, hidden_rows=hidden_rows
                )[0]
            else:
                context = model._encode_supervised(slow_obs, labels, texts, given, host, hidden_rows)[0]
    finally:
        model._probe_hidden_sink = None
    if len(sink) != 1 or context is None:
        raise RuntimeError(f"the probe forward expects one projected VLM pass, got {len(sink)}")
    read = model._probe_read_layers()
    hidden_states = tuple(state if index in read else None for index, state in enumerate(sink[0]))

    actions = model._to_tensor([ex["action"] for ex in examples])[:, -model.action_horizon :]  # [B, H, A]
    action_mask = None
    if "action_mask" in examples[0]:
        host_mask = torch.as_tensor(np.stack([ex["action_mask"] for ex in examples]), dtype=torch.float32).bool()
        action_mask = to_device(host_mask, model.device)  # [B, H, A]
        row_counts = host_mask.sum(dim=(1, 2))  # [B]
    else:
        row_counts = torch.full((len(examples),), actions[0].numel(), dtype=torch.long)
    return ProbeBatch(
        hidden_states=hidden_states,
        context=context,
        fast_obs=model._fast_observation(examples),
        deltas=[ex.get("harness_delta") for ex in examples],
        actions=actions,
        action_mask=action_mask,
        valid_count=row_counts.sum(),
        row_counts=row_counts,
    )


def _packed_backbone_call(model):
    """runtime.vlm_cache_packing (V2 text_packing.py): pack the no-grad backbone call as the frozen-VLM cache's calls
    are packed, scattering back the layers the projectors and the last state read; otherwise nothing changes."""
    interface = model.qwen_vl_interface
    layers = model._packed_hidden_layers()
    if not getattr(interface, "cache_packing", False) or layers is None:
        return nullcontext()
    return interface.cache_calls(layers)


def probe_forward(model, examples: list[dict]) -> dict[str, torch.Tensor]:
    """Training forward with probe heads.

    Returns:
        probe_<name>_action_loss per head (recipe order), scalar, differentiable in that head's parameters only;
        reference_action_loss, the original head on the same rows, noise and flow times, detached and not in the
        total; action_valid_count, valid action entries before repetitions (host long); total_loss, the sum of the
        probe losses.
    """
    batch = encode_probe_batch(model, examples)
    k = model.repeated_diffusion_steps
    actions = batch.actions.repeat(k, 1, 1)  # [k*B, H, A]
    action_mask = None if batch.action_mask is None else batch.action_mask.repeat(k, 1, 1)
    if model._row_count_sink is not None:  # runtime.source_metrics: the rows' valid entries, as _action_loss
        model._row_count_sink.append(batch.row_counts)
    draws = model.action_model.sequence_step_draws(actions)  # noise [k*B, H, A], tau [k*B]: loss's draw order
    seed = draw_head_seed()  # the step's head streams; the global streams move by this draw only
    losses = {}
    for name, head in model.probe_heads.items():
        with seeded_rng(seed, actions.device):
            losses[f"probe_{name}_action_loss"] = head.flow_loss(
                batch.hidden_states, batch.context, batch.fast_obs, actions, action_mask, draws, k
            )
    rows = [] if model._row_error_sink is not None else None
    with torch.no_grad(), seeded_rng(seed, actions.device):
        reference = _reference_loss(model, batch, actions, action_mask, draws, k, rows)
    if rows is not None:  # runtime.source_metrics reads the original head's per-row errors [k*B]
        model._row_error_sink.extend(rows)
    total = sum(losses.values())
    return {
        **losses,
        "reference_action_loss": reference.detach(),
        "action_valid_count": batch.valid_count,
        "total_loss": total,
    }


def _reference_loss(model, batch, actions, action_mask, draws, k, row_sums=None) -> torch.Tensor:
    """The original head's loss on the batch, as AlphaVLA.forward steps 4 and 5 compute it, on the given draws."""
    fast_tokens = model._encode_fast(batch.fast_obs)
    context = model._with_pose_condition(batch.context, batch.deltas)
    with torch.autocast("cuda", dtype=torch.float32):
        return model.action_model.loss(
            context.repeat_batch(k),
            actions,
            None if fast_tokens is None else fast_tokens.repeat_batch(k),
            action_mask,
            plugins=model.dit_plugins,
            draws=draws,
            **({} if row_sums is None else {"row_sums": row_sums}),
        )


def _evaluation_batch(model, batch) -> ProbeBatch:
    if model.training:
        raise ValueError("probe evaluation runs in eval mode (model.eval()): dropout would make readings random")
    return batch if isinstance(batch, ProbeBatch) else encode_probe_batch(model, batch)


@torch.no_grad()
def probe_flow_errors(model, batch, noise: torch.Tensor, tau: torch.Tensor) -> ProbeFlowErrors:
    """Flow-matching errors of every probe head and the original head on fixed noise and flow times, no repetitions.

    Args:
        batch: B window examples or a ProbeBatch of them.
        noise: [B, H, A] fp32 noise; tau: [B] flow times in the head's convention (tau = 1 is clean data).
    """
    batch = _evaluation_batch(model, batch)
    expected = tuple(batch.actions.shape)
    if tuple(noise.shape) != expected or tuple(tau.shape) != (expected[0],):
        raise ValueError(
            f"noise must be {list(expected)} and tau [{expected[0]}], got {list(noise.shape)} and {list(tau.shape)}"
        )
    device = batch.actions.device
    draws = (noise.to(device, dtype=batch.actions.dtype), tau.to(device, dtype=batch.actions.dtype))
    sums = {}
    for name, head in model.probe_heads.items():
        rows = []
        head.flow_loss(
            batch.hidden_states, batch.context, batch.fast_obs, batch.actions, batch.action_mask, draws, 1, rows
        )
        sums[name] = rows[0].float()
    rows = []
    _reference_loss(model, batch, batch.actions, batch.action_mask, draws, 1, rows)
    sums[REFERENCE] = rows[0].float()
    return ProbeFlowErrors(row_sums=sums, row_counts=batch.row_counts)


@torch.no_grad()
def probe_sample(model, batch, noise: torch.Tensor, num_steps: int = 10) -> dict[str, torch.Tensor]:
    """Action chunks of every probe head and the original head, Euler-sampled in num_steps steps from one initial
    noise [B, H, A] (strict_dim_mask: the rows' dimensions from their action masks, as AlphaVLA._action_dims).

    Returns:
        name -> fp32 [B, H, A] normalized actions, the probe heads in recipe order, then REFERENCE.
    """
    batch = _evaluation_batch(model, batch)
    if tuple(noise.shape) != tuple(batch.actions.shape):
        raise ValueError(f"noise must be {list(batch.actions.shape)}, got {list(noise.shape)}")
    dims = None
    if model.action_model.strict_dim_mask:
        if batch.action_mask is None:
            raise ValueError("action_model.strict_dim_mask sampling needs the rows' action_mask")
        dims = batch.action_mask.any(dim=1)  # [B, A]
    sampled = {
        name: head.sample(batch.hidden_states, batch.context, batch.fast_obs, noise, num_steps, dims)
        for name, head in model.probe_heads.items()
    }
    context = model._with_pose_condition(batch.context, batch.deltas)
    fast_tokens = model._encode_fast(batch.fast_obs)
    sampled[REFERENCE] = sample_with_steps(
        model.action_model, context, fast_tokens, noise, num_steps, dims, plugins=model.dit_plugins
    )
    return sampled
