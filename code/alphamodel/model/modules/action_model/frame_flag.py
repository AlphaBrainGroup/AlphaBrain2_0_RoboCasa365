"""Frame flag of the action expert (action_model.frame_flag): which frame a sample's actions are in, told to the DiT.

Three values (camera_geometry.py): 0 a camera frame, 1 a base frame with a valid camera extrinsic, 2 a base frame
without. One learned row per value, added to the DiT time condition (every block's time modulation and the output
projection), like Harness 3D version B's pose embedding. Zero-initialized without drawing random numbers, so turning it
on changes neither the first forward nor any random stream.

Inputs: flags [B] long. Output: [B, D_e] rows of the table.
"""

import torch
from torch import nn

NUM_FRAME_FLAGS = 3


class FrameFlagEmbedding(nn.Module):
    """weight [3, D_e], zero-initialized; forward(flags [B]) -> [B, D_e]."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(NUM_FRAME_FLAGS, width))

    def forward(self, flags: torch.Tensor) -> torch.Tensor:
        return self.weight[flags]  # [B, D_e]
