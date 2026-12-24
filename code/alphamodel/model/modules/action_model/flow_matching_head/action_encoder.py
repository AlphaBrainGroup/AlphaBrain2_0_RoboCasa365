# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified for alphamodel (2026), from starVLA @ 985c223: the sinusoidal encoding and swish of
# `flow_matching_head/action_encoder.py`; `ActionEncoder` (layer1/2/3 naming, the one released checkpoints use) and
# `MLP` of `LayerwiseFM_ActionHeader.py`. The W1/W2/W3 ActionEncoder variant was not copied.
# 2026-10-20: rewritten in alphamodel style (function `sinusoidal_features`, inlined swish); parameter names and
# arithmetic are unchanged.
"""Token encoders of the flow-matching head: noisy actions + denoising time -> action tokens, and a two-layer MLP."""

import torch
from torch import nn


def sinusoidal_features(values: torch.Tensor, width: int) -> torch.Tensor:
    """Encode scalars [...] as [..., width] features: sines then cosines at frequencies 10000^(-k / (width / 2)).

    The features are computed in fp32 whatever the input dtype.
    """
    half = width // 2
    log_step = torch.log(torch.tensor(10000.0)) / half
    inv_freq = (-torch.arange(half, dtype=torch.float, device=values.device) * log_step).exp()  # [width/2]
    angles = values.float()[..., None] * inv_freq  # [..., width/2]
    return torch.cat((angles.sin(), angles.cos()), dim=-1)  # [..., width]


class ActionEncoder(nn.Module):
    """Noisy action chunk [B, H, A] and one denoising time per sample [B] -> action tokens [B, H, D].

    Components:
        layer1: embeds each action row
        layer2: mixes the row embedding with the sinusoidal time features, followed by swish
        layer3: output projection
    """

    def __init__(self, action_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.layer1 = nn.Linear(action_dim, hidden_size)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)

    def forward(self, actions: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        row_emb = self.layer1(actions)  # [B, H, D]
        row_time = timesteps.unsqueeze(1).expand(-1, actions.shape[1])  # [B, H], same time on every row
        time_emb = sinusoidal_features(row_time, self.hidden_size).to(row_emb.dtype)  # [B, H, D]
        mixed = self.layer2(torch.cat((row_emb, time_emb), dim=-1))  # [B, H, D]
        return self.layer3(mixed * torch.sigmoid(mixed))  # swish, then project


class MLP(nn.Module):
    """Two linear layers with a ReLU between them."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(torch.relu(self.layer1(x)))
