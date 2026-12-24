"""High-frequency sensor encoder: one sensor window -> K ordered fast tokens.

Planned computation:
    1. causal window cut at the observation time, defined in milliseconds;
    2. per-channel normalization after removing the per-episode zero offset, plus a difference (trend) channel;
    3. Conv1d / TCN for local changes (contact onset, sustained force, vibration);
    4. K time segments, masked pooling over valid samples;
    5. projection to D_e.
Candidates to compare under the same action head: current value only, whole-window MLP, temporal convolution.
"""

from collections.abc import Mapping
from typing import Any

from torch import nn

from alphamodel.model.interfaces import FastTokens, SensorWindow


class SensorEncoder(nn.Module):
    """Encoder of one sensor stream described by `spec` (channels, units, frame, nominal rate, window ms, K)."""

    def __init__(self, spec: Mapping[str, Any], dit_hidden_dim: int, token_type: int) -> None:
        super().__init__()
        self.spec = spec
        self.dit_hidden_dim = dit_hidden_dim
        self.token_type = token_type

    def forward(self, window: SensorWindow) -> FastTokens:
        raise NotImplementedError("SensorEncoder: not implemented")
