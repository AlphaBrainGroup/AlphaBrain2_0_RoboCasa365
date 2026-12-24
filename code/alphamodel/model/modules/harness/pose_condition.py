"""3D version B of Harness v1: the target pose relative to the current end effector, injected
into the DiT's time modulation instead of the Harness text slot (Fast Plans style).

    delta [B, 2, 10] = per arm (dx, dy, dz, rot6d of R_target R_current^T, valid)   from the data side
        -> MLP (last layer zero) -> [B, D_e]  added to every block's time embedding (AdaLN)
        rows without a valid arm read a learnable null embedding (zero at start)

At initialization the output is zero for every row, so the action expert starts exactly as without the condition.
"""

import torch
from torch import nn

ARMS = 2  # fixed width: one-arm data fills arm 0 and leaves arm 1 invalid
DELTA_WIDTH = 10  # 3 position, 6 rotation (rot6d), 1 valid flag


class PoseCondition(nn.Module):
    """delta [B, ARMS, DELTA_WIDTH] -> time-embedding offset [B, D_e].

    Components:
        mlp: Linear(ARMS * DELTA_WIDTH, D_e) -> SiLU -> Linear(D_e, D_e), last layer zero-initialized
        null: learnable [D_e] used by rows with no valid arm, zero-initialized
    """

    def __init__(self, dit_hidden_dim: int, position_scale: float) -> None:
        super().__init__()
        self.position_scale = float(position_scale)
        self.mlp = nn.Sequential(
            nn.Linear(ARMS * DELTA_WIDTH, dit_hidden_dim), nn.SiLU(), nn.Linear(dit_hidden_dim, dit_hidden_dim)
        )
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)
        self.null = nn.Parameter(torch.zeros(dit_hidden_dim))

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        """Args: delta float [B, ARMS, DELTA_WIDTH]; returns float [B, D_e]."""
        if delta.shape[1:] != (ARMS, DELTA_WIDTH):
            raise ValueError(f"pose delta must be [B, {ARMS}, {DELTA_WIDTH}], got {tuple(delta.shape)}")
        delta = delta.to(self.mlp[0].weight.dtype)
        valid = delta[..., -1] > 0.5  # [B, ARMS]
        scale = delta.new_ones(DELTA_WIDTH)
        scale[:3] = self.position_scale  # meters -> roughly unit range
        features = (delta * scale).masked_fill(~valid[..., None], 0.0)  # invalid arms contribute nothing
        out = self.mlp(features.flatten(1))  # [B, D_e]
        return torch.where(valid.any(1, keepdim=True), out, self.null.to(out.dtype).expand_as(out))
