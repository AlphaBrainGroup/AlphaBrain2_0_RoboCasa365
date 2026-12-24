"""Build VLM block-attention layouts and DiT visibility masks for tokenized Harness turns.

Inputs are token ids, padding masks and segment boundaries; outputs are block ids and boolean attention masks.
These helpers do not render conditions or tokenize text. Qwen3.5 linear-attention layers retain their own layout.
"""

from collections.abc import Sequence

import torch

BLOCK_PADDING = 0
BLOCK_OBSERVATION = 1
BLOCK_CONDITIONS = 2
BLOCK_H_TOKENS = 3
BLOCK_TAIL = 4


def attention_blocks(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    marker_id: int,
    placeholder_id: int,
    turn_end_id: int,
    group_ranges: dict[str, tuple[int, int]] | None = None,
) -> torch.Tensor:
    """Label the observation, conditions, H tokens and template tail in a tokenized user turn.

    Args:
        input_ids: [B, L] integer ids from the chat template, with left padding.
        attention_mask: [B, L] padding mask; nonzero positions are valid tokens.
        marker_id: single token starting the optional conditions segment.
        placeholder_id: single token repeated for the optional H embeddings.
        turn_end_id: single `<|im_end|>` token; its last occurrence starts the template tail.
        group_ranges: Ordered H group ranges [start, end) within K_h, or None for one shared H block.

    Returns:
        [B, L] integer block ids on the input device. Grouped H ids start at BLOCK_TAIL + 1;
        other positions retain the BLOCK_* constants.
    """
    # Step 1: locate boundaries using only valid tokens; absent segments end at the template tail.
    length = input_ids.shape[1]
    positions = torch.arange(length, device=input_ids.device)[None, :]  # [1, L]
    valid = attention_mask.bool()  # [B, L]
    marker_start = torch.where(valid & (input_ids == marker_id), positions, length).amin(dim=1)  # [B]
    h_start = torch.where(valid & (input_ids == placeholder_id), positions, length).amin(dim=1)  # [B]
    tail_start = torch.where(valid & (input_ids == turn_end_id), positions, -1).amax(dim=1)  # [B]
    tail_start = torch.where(tail_start < 0, length, tail_start)
    conditions_end = torch.minimum(h_start, tail_start)  # [B]

    # Step 2: assign the optional segments, then tail and padding with higher precedence.
    blocks = torch.full_like(input_ids, BLOCK_OBSERVATION)  # [B, L]
    conditions = (positions >= marker_start[:, None]) & (positions < conditions_end[:, None])
    blocks = blocks.masked_fill(conditions, BLOCK_CONDITIONS)
    blocks = blocks.masked_fill(input_ids == placeholder_id, BLOCK_H_TOKENS)
    if group_ranges is not None:
        placeholders = valid & (input_ids == placeholder_id)  # [B, L]
        ordinal = placeholders.long().cumsum(dim=1) - 1  # zero-based H index within each row
        for group_index, (start, end) in enumerate(group_ranges.values()):
            in_group = placeholders & (ordinal >= start) & (ordinal < end)
            blocks = blocks.masked_fill(in_group, BLOCK_TAIL + 1 + group_index)
    blocks = blocks.masked_fill(positions >= tail_start[:, None], BLOCK_TAIL)
    return blocks.masked_fill(~valid, BLOCK_PADDING)


def block_attention_mask(
    blocks: torch.Tensor, bidirectional_blocks: Sequence[str], group_mask: bool = False
) -> torch.Tensor:
    """Allow causal attention plus optional within-block bidirectionality, with padding self-access.

    Args:
        blocks: [B, L] integer block ids returned by `attention_blocks`.
        bidirectional_blocks: subset of `observation`, `conditions`, `h_tokens`, validated at configuration entry.
        group_mask: Forbid attention between distinct H groups, including otherwise causal edges.

    Returns:
        [B, L, L] bool; True means query q can read key k. T remains causal, padding keys are hidden
        from other positions, and every diagonal entry is True to avoid fully masked padding queries.

    Qwen3.5 linear-attention layers ignore this override; H groups are separated only in full-attention layers.
    """
    # Step 1: start from the causal layout and add only the requested within-block edges.
    length = blocks.shape[1]
    positions = torch.arange(length, device=blocks.device)  # [L]
    causal = positions[:, None] >= positions[None, :]  # [L, L]
    h_tokens = (blocks == BLOCK_H_TOKENS) | (blocks > BLOCK_TAIL)  # [B, L]
    # Without group masking, all H positions still form one bidirectional block when requested.
    layout = blocks if group_mask else blocks.masked_fill(h_tokens, BLOCK_H_TOKENS)
    enabled = torch.zeros_like(blocks, dtype=torch.bool)  # [B, L]
    for name, block_id in (
        ("observation", BLOCK_OBSERVATION),
        ("conditions", BLOCK_CONDITIONS),
        ("h_tokens", BLOCK_H_TOKENS),
    ):
        if name in bidirectional_blocks:
            enabled |= h_tokens if name == "h_tokens" else blocks == block_id
    same_block = layout[:, :, None] == layout[:, None, :]  # [B, L, L]
    allowed = causal | (same_block & enabled[:, :, None])

    # Step 2: remove cross-group H edges without changing H access to observations or conditions.
    if group_mask:
        cross_group = h_tokens[:, :, None] & h_tokens[:, None, :] & ~same_block
        allowed &= ~cross_group

    # Step 3: exclude padding keys, except each query's own diagonal entry.
    allowed &= (blocks != BLOCK_PADDING)[:, None, :]
    return allowed | torch.eye(length, dtype=torch.bool, device=blocks.device)[None, :, :]


def harness_position_mask(input_ids: torch.Tensor, marker_id: int, placeholder_id: int) -> torch.Tensor:
    """Locate the Harness segment hidden from the action expert in method 1.

    Args:
        input_ids: [B, L] integer ids, including any left padding.
        marker_id: the single token that starts the Harness segment.
        placeholder_id: the token repeated at the end of the user turn for learnable Harness embeddings.

    Returns:
        [B, L] bool, True from the marker (inclusive) to the first placeholder (exclusive).
        Rows without a marker contain no Harness segment and are entirely False.
    """
    # Step 1: find the two boundaries in the tokenized external input.
    markers = input_ids == marker_id
    placeholders = input_ids == placeholder_id
    has_marker = markers.any(dim=1)
    start = markers.long().argmax(dim=1)  # [B]
    end = placeholders.long().argmax(dim=1)  # [B]
    if (markers.sum(dim=1) > 1).any() or (has_marker & (~placeholders.any(dim=1) | (start >= end))).any():
        raise ValueError("Harness segment requires at most one marker per row, before the first placeholder")

    # Step 2: keep padding, preceding observations and the Harness tokens outside the segment.
    positions = torch.arange(input_ids.shape[1], device=input_ids.device)  # [L]
    return has_marker[:, None] & (positions >= start[:, None]) & (positions < end[:, None])
