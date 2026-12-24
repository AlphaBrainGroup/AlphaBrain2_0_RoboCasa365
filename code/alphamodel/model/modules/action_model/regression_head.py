"""Regression comparison head on the cached context: context -> action chunk with an L1 loss.

This is our own comparison, not an OFT reproduction. The original OFT readout (action placeholder tokens in the VLM
input, starVLA `QwenOFT`) changes the VLM input and is a separate switch on the context side. The head structure is
still to be defined. Signatures match the flow-matching head so the framework uses the same calls.
"""

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn

from alphamodel.model.interfaces import DiTPlugin, FastTokens, TaskContext


class ContextRegressionHead(nn.Module):
    """Deterministic action head with the same `loss` / `sample` interface as the flow-matching head."""

    def __init__(self, action_cfg: Any, dit_hidden_dim: int, fast_token_types: list[str]) -> None:
        super().__init__()
        self.action_dim = action_cfg.action_dim
        self.action_horizon = action_cfg.action_horizon
        self.dit_hidden_dim = dit_hidden_dim
        self.fast_token_types = tuple(fast_token_types)

    def loss(
        self,
        context: TaskContext,
        actions: torch.Tensor,
        fast_tokens: FastTokens | None = None,
        action_mask: torch.Tensor | None = None,
        memory: nn.Module | None = None,
        sample_weight: torch.Tensor | None = None,
        plugins: Sequence[DiTPlugin] = (),
    ) -> torch.Tensor:
        """Reserve the shared action-loss entry point until the regression head is implemented.

        Args:
            context: Layer-wise context, batch B.
            actions: Floating [B, H, A] normalized target chunk.
            fast_tokens: Optional fast-side tokens, batch B.
            action_mask: Optional bool [B, H, A] validity mask.
            memory: Optional execution memory.
            sample_weight: Optional finite nonnegative [B] weights with a positive sum.
            plugins: Optional DiT plugins.

        Returns:
            No value; raises NotImplementedError until the head is implemented.
        """
        raise NotImplementedError("Regression head: not implemented")

    def sample(
        self,
        context: TaskContext,
        fast_tokens: FastTokens | None = None,
        memory: nn.Module | None = None,
        noise: torch.Tensor | None = None,
        plugins: Sequence[DiTPlugin] = (),
    ) -> torch.Tensor:
        """Reserve the shared action-sampling entry point until the regression head is implemented.

        Args:
            context: Layer-wise context, batch B.
            fast_tokens: Optional fast-side tokens, batch B.
            memory: Optional execution memory.
            noise: Optional floating [B, H, A] initial noise.
            plugins: Optional DiT plugins.

        Returns:
            No value; raises NotImplementedError until the head is implemented.
        """
        raise NotImplementedError("Regression head: not implemented")
