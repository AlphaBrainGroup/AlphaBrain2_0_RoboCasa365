"""Read a separate condition group through gated per-block attention.

Inputs are bound TaskContext conditions and normalized DiT queries; outputs are attention residuals.
This module does not produce condition tokens or change the main context. It implements the task-card
equations directly: independent condition attention (IP-Adapter / DECO) with a tanh gate (VLA-Adapter).
"""

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from alphamodel.model.interfaces import TaskContext


class _ConditionAttention(nn.Module):
    """Compute one block's gated condition residual.

    Components:
        q, k, v, o: biased D_e-to-D_e projections with default nn.Linear initialization, as in DiT.
        g: scalar tanh gate initialized to zero; projections remain trainable once the gate opens.
    """

    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.q = nn.Linear(hidden_dim, hidden_dim)
        self.k = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, hidden_dim)
        self.o = nn.Linear(hidden_dim, hidden_dim)
        self.g = nn.Parameter(torch.zeros(()))

    def forward(self, pre: torch.Tensor, tokens: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        """Return floating [B, T, D_e] deltas from queries, conditions [B, N, D_e] and bool mask [B, N]."""
        # Step 1: project into heads, preserving gradients into the condition producer.
        batch, length, width = pre.shape
        tokens = tokens.to(pre.dtype)
        q = self.q(pre).view(batch, length, self.num_heads, -1).transpose(1, 2)  # [B, h, T, d]
        k = self.k(tokens).view(batch, tokens.shape[1], self.num_heads, -1).transpose(1, 2)  # [B, h, N, d]
        v = self.v(tokens).view(batch, tokens.shape[1], self.num_heads, -1).transpose(1, 2)  # [B, h, N, d]

        # Step 2: avoid an empty softmax for masked rows, then erase them after the biased output projection.
        attention_mask = None
        if mask is not None:
            row_valid = mask.any(dim=-1)  # [B]
            attention_mask = (mask | ~row_valid[:, None])[:, None, None, :]  # [B, 1, 1, N]
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)  # [B, h, T, d]
        attended = attended.transpose(1, 2).reshape(batch, length, width)  # [B, T, D_e]
        delta = self.g.tanh() * self.o(attended)  # [B, T, D_e]
        if mask is not None:
            delta = delta.masked_fill(~row_valid[:, None, None], 0)
        return delta


class ConditionAttentionPlugin(nn.Module):
    """Bind conditions and dispatch S2 attention to independently parameterized DiT blocks.

    Components:
        blocks: selected zero-based block indices; None in config selects all blocks.
        attentions: one set of q/k/v/o projections and a scalar g for each selected block.
        condition_tokens, condition_mask: transient context references, never checkpoint buffers.
    """

    def __init__(self, cfg: Any, hidden_dim: int, num_heads: int, num_blocks: int) -> None:
        super().__init__()
        self.blocks = tuple(range(num_blocks)) if cfg.blocks is None else tuple(cfg.blocks)
        if num_heads <= 0 or hidden_dim <= 0 or hidden_dim % num_heads:
            raise ValueError(f"hidden_dim must be positive and divisible by num_heads, got {hidden_dim}, {num_heads}")
        self.attentions = nn.ModuleDict({str(idx): _ConditionAttention(hidden_dim, num_heads) for idx in self.blocks})
        self.condition_tokens: list[torch.Tensor | None] | None = None
        self.condition_mask: torch.Tensor | None = None
        self._bound = False

    def bind(self, context: TaskContext) -> None:
        """Bind conditions before each DiT call without detaching them.

        Args:
            context: Per-block floating condition_tokens [B, N, D_e], with None for self-attention blocks,
                or no conditions; shared bool condition_mask [B, N] or None (all keys readable).
                Training batch repetition is already done by the framework.

        Returns:
            None; the next block_delta calls read these transient tensor references.
        """
        self.condition_tokens = context.condition_tokens
        self.condition_mask = context.condition_mask
        self._bound = True

    def block_delta(self, block_index: int, pre: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Read conditions for a selected block and return its additive attention residual.

        Args:
            block_index: Zero-based block index in blocks.
            pre: Floating [B, T, D_e] queries after norm1 and positional embedding.
            out: Floating [B, T, D_e] original attention output after final_dropout.

        Returns:
            [B, T, D_e] delta in out's dtype/device; absent conditions bypass every projection.
        """
        if not self._bound:
            raise RuntimeError("ConditionAttentionPlugin: bind(context) must precede block_delta")
        if self.condition_tokens is None or self.condition_tokens[block_index] is None:
            return torch.zeros_like(out)
        return self.attentions[str(block_index)](pre, self.condition_tokens[block_index], self.condition_mask)
