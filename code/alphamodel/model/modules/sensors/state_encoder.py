"""Proprioceptive state encoder: every state in the fast window becomes one fast token (state modes B and C).

Same Linear -> ReLU -> Linear as the state MLP inside starVLA's flow-matching head (layer names `layer1`, `layer2`);
here it lives outside the head so that state, sensors and later fast observations share one FastTokens interface.
Type and relative-time embeddings of the fast tokens are added by the action head (shared DiT code).
"""

import torch
import torch.nn.functional as F
from torch import nn

from alphamodel.model.interfaces import FastTokens


class StateEncoder(nn.Module):
    """State window [B, W, S] -> W fast tokens [B, W, D_e].

    Components:
        layer1: Linear(S -> 1024); layer2: Linear(1024 -> D_e), with ReLU between, applied per time step
    """

    def __init__(
        self, state_dim: int, dit_hidden_dim: int, token_type: int, hidden_dim: int = 1024, state_dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.token_type = token_type
        self.state_dropout = state_dropout
        self.layer1 = nn.Linear(state_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, dit_hidden_dim)

    def forward(self, state: torch.Tensor, relative_time: torch.Tensor, valid: torch.Tensor) -> FastTokens:
        """Encode each state in the window as one fast token.

        Args:
            state: [B, W, S] normalized states ending at the fast observation time.
            relative_time: [B, W] seconds relative to the fast observation time, <= 0.
            valid: [B, W] bool, True for observed samples, False for window padding.

        Returns:
            W fast tokens per sample, with validity, type indices and instantaneous time ranges.
        """
        # Step 1: independently encode each sample, including finite padding values.
        tokens = self.layer2(F.relu(self.layer1(state)))  # [B, W, D_e]
        if self.training and self.state_dropout > 0:
            keep = torch.rand((state.shape[0], 1), device=state.device) >= self.state_dropout
            valid = valid & keep

        # Step 2: carry metadata to the action head, which owns embeddings and key masking.
        time_range = relative_time[..., None].expand(-1, -1, 2)  # [B, W, 2], each token covers one instant
        token_type = torch.full(tokens.shape[:2], self.token_type, dtype=torch.long, device=tokens.device)  # [B, W]
        return FastTokens(tokens=tokens, token_valid=valid, time_range=time_range, token_type=token_type)
