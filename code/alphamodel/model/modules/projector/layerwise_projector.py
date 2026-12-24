# Generalizes starVLA QwenPI_v3 `project_layers` (MIT License, Copyright (c) StarVLA Team).
"""Layer map and per-block projection from the VLM width to the DiT width.

In QwenPI_v3 the DiT has as many blocks as the VLM has layers and block i reads VLM layer i. Here the DiT depth is
free: the layer map names the VLM layer each cross-attention block reads, and self-attention blocks read nothing.
With equal depths and all-cross attention the map is the identity, so starVLA checkpoints keep their parameter
names (`project_layers.{i}.0` LayerNorm, `project_layers.{i}.1` Linear).
"""

import torch
from torch import nn


def build_layer_map(
    num_vlm_layers: int,
    num_dit_layers: int,
    interleave_self_attention: bool,
    layer_map: list[int] | None = None,
) -> list[int | None]:
    """Return, for every DiT block, the VLM layer it reads (1 = first layer), or None for self-attention blocks.

    Args:
        num_vlm_layers: language-model depth N.
        num_dit_layers: DiT depth.
        interleave_self_attention: odd blocks are self-attention blocks (starVLA convention).
        layer_map: explicit VLM layer per cross-attention block; None spreads the cross-attention blocks evenly
            over the VLM layers, ending at the last one (block k of m reads layer (k + 1) * N // m).

    Returns:
        A list of length `num_dit_layers`.
    """
    cross_blocks = [i for i in range(num_dit_layers) if not (interleave_self_attention and i % 2 == 1)]
    if layer_map is None:
        layer_map = [(k + 1) * num_vlm_layers // len(cross_blocks) for k in range(len(cross_blocks))]
    if len(layer_map) != len(cross_blocks):
        raise ValueError(f"layer_map has {len(layer_map)} entries for {len(cross_blocks)} cross-attention blocks")

    block_to_layer: list[int | None] = [None] * num_dit_layers
    for block, layer in zip(cross_blocks, layer_map, strict=True):
        block_to_layer[block] = int(layer)
    return block_to_layer


class LayerwiseProjector(nn.ModuleList):
    """Picks the mapped VLM layer for every cross-attention block and projects it to the DiT width.

    A ModuleList with one entry per DiT block, like QwenPI_v3 `project_layers`: LayerNorm + Linear (Identity when
    the widths match), Identity for self-attention blocks.
    """

    def __init__(self, layer_map: list[int | None], vlm_hidden_dim: int, dit_hidden_dim: int) -> None:
        super().__init__(
            (
                nn.Identity()
                if layer is None or vlm_hidden_dim == dit_hidden_dim
                else nn.Sequential(nn.LayerNorm(vlm_hidden_dim), nn.Linear(vlm_hidden_dim, dit_hidden_dim))
            )
            for layer in layer_map
        )
        self.layer_map = layer_map

    def forward(self, hidden_states: tuple[torch.Tensor, ...]) -> list[torch.Tensor | None]:
        """Args:
            hidden_states: `num_vlm_layers + 1` tensors [B, L, D_vlm] (index 0 = embedding output).

        Returns:
            One entry per DiT block: [B, L, D_e], or None for self-attention blocks.
        """
        return [
            None if layer is None else projection(hidden_states[layer])
            for projection, layer in zip(self, self.layer_map, strict=True)
        ]
