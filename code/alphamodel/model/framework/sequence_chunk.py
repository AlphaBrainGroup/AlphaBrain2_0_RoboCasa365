"""Packed control steps of sequence training (runtime.sequence_step_chunk): what joins C steps into one call.

With memory.write_source branch, one control step's write branch and action pass already
share one DiT call (layerwise_fm_head._packed_velocity) and the branch's hidden states take no read. C consecutive
steps can then share one call of C * R rows (StepMemory.begin_steps, module docstring of step_memory.py). This file
holds the pieces that do not belong to the driver or the head:

- check_step_chunk: whether a built AlphaVLA can pack its steps, raising at build time otherwise (memory on with
  write_source branch, no memory.aux rule, memory.recompute none or step, no DiT plugin, DiT dropout 0 so the DiT
  draws no random number, no FAST supervision, not trainer.train_only vlm);
- join_contexts: C step contexts [R, L_c, D_e] joined along the rows, each padded to the longest L with zeros that no
  query reads (attention mask False; camera poses the identity), step-major like StepInfo.cat; a step whose context
  has no camera poses (token_poses None: every pose the identity, context_poses) joins posed steps as identity poses;
- join_fast_tokens: the steps' fast tokens joined along the rows;
- select_context_rows, select_fast_rows: the valid rows of joined inputs (runtime.sequence_skip_padding).

Input and output are TaskContext and FastTokens of the interfaces module; nothing here draws random numbers.
"""

from dataclasses import replace
from typing import Any

import torch

from alphamodel.model.interfaces import FastTokens, TaskContext


def chunk_setting(value: Any) -> int:
    """runtime.sequence_step_chunk as a positive int (1: one control step per DiT call, the path before the key)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"runtime.sequence_step_chunk must be a positive integer, got {value!r}")
    return value


def check_step_chunk(model: Any, chunk: int) -> None:
    """Raise unless AlphaVLA `model` can train with `chunk` > 1 control steps per DiT call (see the module docstring).

    Args:
        model: The AlphaVLA framework module, built with its memory, head and plugins.
        chunk: runtime.sequence_step_chunk.
    """
    key = f"runtime.sequence_step_chunk={chunk}"
    memory = getattr(model, "memory", None)
    if memory is None:
        raise ValueError(f"{key} packs control steps of step memory; memory.enabled is false")
    if getattr(memory, "write_source", None) != "branch":
        raise ValueError(f"{key} needs memory.write_source 'branch' (the action pass of 'main' writes its own reads)")
    if getattr(memory, "aux", None) is not None:
        raise ValueError(f"{key} does not support memory.aux rules (they observe the action pass's writes)")
    recompute = model.memory_cfg.recompute
    if recompute not in ("none", "step"):
        raise ValueError(f"{key} needs memory.recompute none or step (a group recomputes as one), got {recompute!r}")
    if len(model.dit_plugins):
        raise ValueError(f"{key} does not support DiT plugins (they bind one step's context per call)")
    dit = model.config.framework.action_model.diffusion_model_cfg
    dropout = [m.p for m in model.action_model.modules() if isinstance(m, torch.nn.Dropout) and m.p > 0]
    if float(dit.dropout) != 0.0 or dropout:
        raise ValueError(
            f"{key} needs action_model.diffusion_model_cfg.dropout 0: the DiT would draw its dropout once per packed "
            f"call instead of once per step, another random stream than one step per call (got {dit.dropout})"
        )
    if model.fast_supervision is not None:
        raise ValueError(f"{key} does not support FAST supervision (framework.fast.supervise)")
    if model.subtask_supervision is not None and model._vlm_cache_decision()[0] is None:
        # The packed path encodes cached steps only; without the frozen-VLM cache text supervision would need
        # _encode_training per step. Checked after the training policy froze the parameters.
        raise ValueError(
            f"{key} with subtask supervision needs the frozen-VLM cache (framework.vlm_cache auto, VLM frozen); "
            f"inactive here: {model._vlm_cache_decision()[1]}"
        )
    if model.train_only_vlm:
        raise ValueError(f"{key} needs the action head: trainer.train_only vlm makes no action-head call")
    if not callable(getattr(model.action_model, "sequence_step_draws", None)):
        raise ValueError(f"{key} needs the layer-wise flow-matching head (action_model.head_type layerwise_fm)")


def join_contexts(contexts: list[TaskContext]) -> TaskContext:
    """Join step contexts along the rows: [R, L_c, ...] per step -> [C*R, L, ...] with L = max L_c.

    Positions past a step's L_c are zeros with attention mask False (no query reads them) and identity camera poses;
    without differing lengths nothing is padded. time_condition and frame_flag are joined as they are; the fields a
    sequence step does not carry here (Harness and plugin condition tokens) must be None.

    token_poses: None means the identity at every position (TaskContext.token_poses; context_poses returns None when
    no row of a step has a pose other than the identity, e.g. a step whose rows are all camera-frame, without a valid
    extrinsic or padding). When at least one step carries poses, a step without them takes identity poses
    [R, L_c, 4, 4] (dtype and device of the posed steps), which the DiT reads as it reads None
    (test_the_transform_with_identity_poses_equals_the_stock_attention); when none does, the result has None.
    """
    first = contexts[0]
    for context in contexts:
        if context.condition_tokens is not None or context.condition_mask is not None:
            raise NotImplementedError("packed control steps carry no plugin condition tokens")
        if context.harness_tokens is not None:
            raise NotImplementedError("packed control steps carry no Harness tokens (harness.mode steerable or None)")
        if context.harness_groups != first.harness_groups:
            raise ValueError("packed control steps need one Harness token layout")
    length = max(context.attention_mask.shape[1] for context in contexts)

    def padded(value: torch.Tensor, fill: float | bool) -> torch.Tensor:
        """[R, L_c, ...] -> [R, L, ...], the new positions set to fill."""
        missing = length - value.shape[1]
        if not missing:
            return value
        pad = value.new_full((value.shape[0], missing, *value.shape[2:]), fill)
        return torch.cat((value, pad), dim=1)

    def joined(name: str) -> torch.Tensor | None:
        values = [getattr(context, name) for context in contexts]
        if all(value is None for value in values):
            return None
        if any(value is None for value in values):
            raise ValueError(f"TaskContext.{name} must be set in every packed step or in none")
        return torch.cat(values)

    features = []
    for index, value in enumerate(first.layer_features):
        if value is None:
            if any(context.layer_features[index] is not None for context in contexts):
                raise ValueError(f"layer {index} carries context features in some packed steps only")
            features.append(None)
            continue
        features.append(torch.cat([padded(context.layer_features[index], 0.0) for context in contexts]))
    poses = None
    posed = [context.token_poses for context in contexts if context.token_poses is not None]
    if posed:
        dtype, device = posed[0].dtype, posed[0].device
        parts = []
        for context in contexts:
            rows, width = context.attention_mask.shape
            value = context.token_poses  # [R, L_c, 4, 4], None = the identity everywhere
            if value is None:
                value = torch.eye(4, dtype=dtype, device=device).expand(rows, width, 4, 4)
            elif tuple(value.shape) != (rows, width, 4, 4):
                raise ValueError(
                    f"TaskContext.token_poses must be [{rows}, {width}, 4, 4] like its attention mask, "
                    f"got {list(value.shape)}"
                )
            elif value.dtype != dtype or value.device != device:
                raise ValueError(
                    f"TaskContext.token_poses of the packed steps differ in dtype or device: {value.dtype} on "
                    f"{value.device} and {dtype} on {device}"
                )
            missing = length - width
            if missing:
                eye = torch.eye(4, dtype=dtype, device=device).expand(rows, missing, 4, 4)
                value = torch.cat((value, eye), dim=1)
            parts.append(value)
        poses = torch.cat(parts)  # [C*R, L, 4, 4]
    return replace(
        first,
        layer_features=features,
        attention_mask=torch.cat([padded(context.attention_mask, False) for context in contexts]),  # [C*R, L]
        time_condition=joined("time_condition"),
        frame_flag=joined("frame_flag"),
        token_poses=poses,
    )


def join_fast_tokens(parts: list[FastTokens | None]) -> FastTokens | None:
    """The steps' fast tokens [R, K, ...] joined along the rows to [C*R, K, ...]; None when no step has any."""
    if all(part is None for part in parts):
        return None
    if any(part is None for part in parts):
        raise ValueError("fast tokens must be present in every packed step or in none")
    return FastTokens(
        tokens=torch.cat([part.tokens for part in parts]),
        token_valid=torch.cat([part.token_valid for part in parts]),
        time_range=torch.cat([part.time_range for part in parts]),
        token_type=torch.cat([part.token_type for part in parts]),
    )


def select_context_rows(context: TaskContext, rows: torch.Tensor) -> TaskContext:
    """The rows `rows` (long [N]) of a joined context (runtime.sequence_skip_padding): features, mask, time condition,
    frame flag and camera poses; join_contexts already refused the fields a packed step does not carry."""

    def picked(value: torch.Tensor | None) -> torch.Tensor | None:
        return None if value is None else value[rows]

    return replace(
        context,
        layer_features=[picked(value) for value in context.layer_features],
        attention_mask=context.attention_mask[rows],
        time_condition=picked(context.time_condition),
        frame_flag=picked(context.frame_flag),
        token_poses=picked(context.token_poses),
    )


def select_fast_rows(tokens: FastTokens | None, rows: torch.Tensor) -> FastTokens | None:
    """The rows `rows` (long [N]) of joined fast tokens, or None."""
    if tokens is None:
        return None
    return FastTokens(
        tokens=tokens.tokens[rows],
        token_valid=tokens.token_valid[rows],
        time_range=tokens.time_range[rows],
        token_type=tokens.token_type[rows],
    )
