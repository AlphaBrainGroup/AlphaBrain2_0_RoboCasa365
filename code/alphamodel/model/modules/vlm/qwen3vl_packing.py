"""Padding-free Qwen3-VL language model for windowed training (runtime.vlm_text_packing).

The frozen-VLM cache of sequence training arms the same packed calls without gradients (runtime.vlm_cache_packing,
QwenVLInterface.cache_calls).

Responsibility: run the Qwen3-VL decoder layers on one packed sequence of a batch's real tokens while every caller
keeps the padded [B, L] contract. The Qwen3-VL counterpart of qwen35_packing.py, whose plan (TextPackingPlan:
row-major gather, segment table, PACK_MULTIPLE tail, host mask) and arming scope (packed_call) it shares.

Inputs (one language-model call, armed by `packed_call` around it): the keywords Qwen3VLModel.forward passes:
inputs_embeds [B, L, D] (vision features already scattered in), the 2D padding mask [B, L], the M-RoPE position_ids
[P, B, L] (P = 3, or 4 with the text row in front; calls with images get positions counted over real tokens from
get_rope_index, a text-only call gets none and keeps HF's default, every padded slot counted) and, with images,
visual_pos_masks [B, L] plus deepstack_visual_embeds, one [V, D] per DeepStack level for the V visual tokens in
row-major order. The plan is built from the same padding mask before the call and, when the caller has it, a
visual-token mask [B, L] equal to visual_pos_masks (QwenVLInterface builds it from input_ids).
Outputs: the HF output unchanged in form: last_hidden_state [B, L, D] and, when requested, num_layers + 1
hidden_states [B, L, D], every one zero at padding positions; with the plan's hidden_layers only those indices and
the last are scattered back, the others are SkippedHiddenState placeholders (qwen35_packing.py).

Inside, the valid tokens (row-major) are gathered into [1, N]; a tail of zero tokens pads N to a multiple of
PACK_MULTIPLE as one extra segment whose outputs are dropped. Every decoder layer is full attention: FlashAttention-2's
variable-length kernel (cu_seq_lens_q/k, max_length_q/k) in training, sdpa with a block-diagonal causal mask on CPU
(attention "block_mask", tests only). There is no recurrent layer, so nothing else needs the segment table.

Positions: the three M-RoPE rows are gathered with the same index (the tail reads position 0). The text row of a
4-row input is not passed on: Qwen3-VL's rotary reads only the M-RoPE rows, and the text row's other uses in HF (the
padding mask, FlashAttention's guess of packed sequences from positions) are replaced by the segment table.

DeepStack: HF adds level j's features to the visual positions after decoder layer j (j < number of levels; the
recorded hidden state of layer j is the output before that addition). Visual tokens are real tokens, so the row-major
gather keeps their order; their packed positions are found once per call and every level is added there with HF's
gather, add and write back. With the plan's visual mask the positions come from the host with the segment table
(no device read); without it (tests, callers without host data) from visual_pos_masks on the device, one
host read where HF's boolean indexing reads back twice per level. A level whose row count differs from the packed
visual tokens (a visual token at a padding position) raises.

Numerics: full attention keeps no state across padding, so the packed outputs equal HF's padded forward at real
positions up to the summation order of the kernels, and each packed sample equals the same sample run alone.
"""

from dataclasses import dataclass
from importlib.util import find_spec
from types import MethodType

import torch
from torch import nn

from alphamodel.model.modules.vlm.qwen35_packing import ATTENTION_MODES, _ResolvedPlan


@dataclass(frozen=True)
class PackedVisualPositions:
    """Visual-token positions of one packed call, passed to `_deepstack_process` in place of visual_pos_masks.

    Attributes:
        index: int64 [V] on the model device, the positions of the visual tokens in the packed row [1, N_pad].
    """

    index: torch.Tensor


def install_text_packing(
    language_model: nn.Module, attention: str = "flash_attention_2", key: str = "runtime.vlm_text_packing"
) -> None:
    """Make `language_model` (a Qwen3VLTextModel) pack the calls armed by `packed_call`; others are unchanged.

    Args:
        language_model: the text model whose forward and DeepStack addition get the packed paths.
        attention: "flash_attention_2" (training: varlen FlashAttention-2) or "block_mask" (tests: sdpa with a
            block-diagonal causal mask).
        key: the runtime key that asks for packing, named in the errors (runtime.vlm_cache_packing).

    Raises:
        ValueError: unknown mode, a model other than Qwen3VLTextModel, an attention implementation that does not
            match the mode, flash_attn not installed, or a second installation.
    """
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextModel

    if attention not in ATTENTION_MODES:
        raise ValueError(f"text packing attention must be one of {ATTENTION_MODES}, got {attention!r}")
    if not isinstance(language_model, Qwen3VLTextModel):
        raise ValueError(f"Qwen3-VL text packing needs a Qwen3VLTextModel, got {type(language_model).__name__}")
    implementation = language_model.config._attn_implementation
    if attention == "flash_attention_2":
        if implementation != "flash_attention_2":
            raise ValueError(
                f"{key} requires framework.qwenvl.attn_implementation: flash_attention_2, got {implementation!r}"
            )
        if find_spec("flash_attn") is None:
            raise ValueError(f"{key} requires the kernels ['flash_attn'] (not installed)")
    elif implementation != "sdpa":
        raise ValueError(f"text packing attention 'block_mask' runs on sdpa, got {implementation!r}")
    if "_text_packing_attention" in language_model.__dict__:
        raise ValueError("text packing is already installed on this language model")
    language_model.forward = MethodType(_text_model_forward, language_model)
    language_model._deepstack_process = MethodType(_deepstack_process, language_model)
    language_model._text_packing_attention = attention


def _text_model_forward(self: nn.Module, *args, **kwargs):
    """Qwen3VLTextModel.forward, packed when `packed_call` armed this call (keywords only, as Qwen3VLModel calls)."""
    original = type(self).forward
    plan = self.__dict__.pop("_text_packing_plan", None)
    if plan is None:
        return original(self, *args, **kwargs)
    if args:
        raise TypeError("a packed language-model call takes keyword arguments only")
    embeds, mask = kwargs.get("inputs_embeds"), kwargs.get("attention_mask")
    if embeds is None or kwargs.get("input_ids") is not None:
        raise ValueError("a packed language-model call takes inputs_embeds, not input_ids")
    if kwargs.get("past_key_values") is not None:
        raise ValueError("a packed language-model call cannot continue a cache")
    if mask is None or tuple(mask.shape) != plan.shape or tuple(embeds.shape[:2]) != plan.shape:
        raise ValueError(f"packing plan {plan.shape} does not match the call's mask / inputs_embeds")
    positions = _rope_positions(kwargs.get("position_ids"), plan.shape, embeds.device)  # [3, B, L]
    visual, deepstack = kwargs.get("visual_pos_masks"), kwargs.get("deepstack_visual_embeds")
    deepstack = deepstack if deepstack is not None and len(deepstack) else None  # HF skips an empty list too
    if deepstack is not None and (visual is None or tuple(visual.shape) != plan.shape):
        raise ValueError(
            f"DeepStack features need visual_pos_masks of the packing plan's shape {plan.shape}, got "
            f"{None if visual is None else tuple(visual.shape)}"
        )
    resolved = plan.resolve(embeds.device)
    if resolved is None:  # no real token: nothing to pack
        return original(self, **kwargs)

    # Step 1: one packed row; the padding mask is replaced by the segment table, visual masks by packed positions.
    segments = resolved.segments
    call = {
        **kwargs,
        "inputs_embeds": resolved.pack(embeds),  # [1, N_pad, D]
        "position_ids": resolved.pack_positions(positions),  # [3, 1, N_pad]
        "attention_mask": resolved.block_mask() if self._text_packing_attention == "block_mask" else None,
        "past_key_values": None,
        "use_cache": False,
        "visual_pos_masks": None if deepstack is None else _packed_visual_positions(resolved, visual, deepstack),
        "deepstack_visual_embeds": deepstack,
    }
    if self._text_packing_attention == "flash_attention_2":
        call.update(
            cu_seq_lens_q=segments.cu_seqlens_int32,
            cu_seq_lens_k=segments.cu_seqlens_int32,
            max_length_q=segments.max_length,
            max_length_k=segments.max_length,
        )
    outputs = original(self, **call)

    # Step 2: scatter back to [B, L, D]; the last hidden state stays the same tensor as last_hidden_state.
    packed_last = outputs.last_hidden_state
    outputs.last_hidden_state = last = resolved.unpack(packed_last)
    if outputs.hidden_states is not None:
        outputs.hidden_states = resolved.unpack_hidden_states(outputs.hidden_states, packed_last, last)
    return outputs


def _rope_positions(position_ids: torch.Tensor | None, shape: tuple[int, int], device: torch.device) -> torch.Tensor:
    """The three M-RoPE rows [3, B, L] that Qwen3VLTextModel.forward rotates with for this call's position_ids."""
    batch, length = shape
    if position_ids is None:  # text-only call: HF's default, every padded slot counts (no cache here)
        rows = torch.arange(length, device=device).view(1, 1, -1).expand(3, batch, -1)
    elif position_ids.ndim == 2:  # [B, L], HF expands it to every row
        rows = position_ids[None].expand(3, *position_ids.shape)
    elif position_ids.ndim == 3 and position_ids.shape[0] == 4:  # the text row only feeds HF's mask and FA2 guess
        rows = position_ids[1:]
    else:
        rows = position_ids
    if rows.ndim != 3 or tuple(rows.shape) != (3, batch, length):
        raise ValueError(f"position_ids {tuple(position_ids.shape)} do not match the packing plan {shape}")
    return rows


def _packed_visual_positions(
    resolved: _ResolvedPlan, visual: torch.Tensor, deepstack: list[torch.Tensor]
) -> PackedVisualPositions:
    """Positions [V] of the visual tokens in the packed row; raises when a DeepStack level has another row count.

    From the plan's host visual mask when it has one (resolved.visual_index, counted on the host); otherwise from
    the call's visual_pos_masks [B, L] on the device, the call's one host read for DeepStack.
    """
    if resolved.visual_index is not None:
        index, count = resolved.visual_index, resolved.num_visual  # [V] int64 on the device, V from the host
    else:
        batch, length = resolved.shape
        real = visual.reshape(batch * length).to(resolved.index.device).index_select(0, resolved.index)  # [N] bool
        index = real.nonzero().squeeze(1)  # [V] int64
        count = index.numel()
    rows = sorted({int(level.shape[0]) for level in deepstack})
    if rows != [count]:
        raise ValueError(
            f"DeepStack features have {rows} rows per level but the packed call has {count} visual tokens "
            "(a visual token at a padding position?)"
        )
    return PackedVisualPositions(index)


def _deepstack_process(
    self: nn.Module, hidden_states: torch.Tensor, visual_pos_masks, visual_embeds: torch.Tensor
) -> torch.Tensor:
    """Qwen3VLTextModel._deepstack_process. On a packed row [1, N_pad, D] with PackedVisualPositions it adds the
    level's [V, D] features at those positions (HF's gather, add and write back); otherwise it is HF's method."""
    if not isinstance(visual_pos_masks, PackedVisualPositions):
        return type(self)._deepstack_process(self, hidden_states, visual_pos_masks, visual_embeds)
    index = visual_pos_masks.index  # [V]
    visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)  # [V, D]
    local = hidden_states.index_select(1, index) + visual_embeds[None]  # [1, V, D]
    return hidden_states.index_copy(1, index, local)  # [1, N_pad, D]
