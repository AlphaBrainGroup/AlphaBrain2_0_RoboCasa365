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
# Modified for alphamodel (2026), from starVLA `flow_matching_head/cross_attention_dit.py` @ 985c223:
#   - plain nn.Module instead of diffusers ModelMixin / ConfigMixin (parameter names unchanged);
#   - the layer-wise context may hold None for self-attention blocks;
#   - removed the parameter-count print, the deprecated `use_canonical_forward` alias, the never-taken 4-D squeeze
#     and the unused SelfAttentionTransformer;
#   - 2026-10-20: helper classes renamed (DenoiseTimeEmbedding, TimeModulatedNorm, DiTBlock) and their bodies
#     rewritten in alphamodel naming; parameter attribute names and arithmetic are unchanged;
#   - 2026-11-11: optional camera extrinsic position encoding of the cross-attention blocks (camera_pe.py).
"""DiT of the flow-matching action head: a stack of DiTBlock modules conditioned on the denoising time.

DiTBlock: time-modulated norm -> attention -> (plugin deltas) -> residual -> norm -> feed-forward -> residual.
Cross-attention blocks each read their own context tensor; with `interleave_self_attention` the odd blocks attend
over the action-side sequence instead. One denoising time per sample modulates every block (TimeModulatedNorm).
With camera_pe_dims (action_model.camera_pe) every cross-attention block takes the camera transform of camera_pe.py
on the poses of the context positions; without poses each block computes exactly what it did before.
"""

from collections.abc import Callable, Sequence
from functools import partial

import torch
import torch.nn.functional as F
from diffusers.models.attention import Attention, FeedForward
from diffusers.models.embeddings import SinusoidalPositionalEmbedding, TimestepEmbedding, Timesteps
from torch import nn

from alphamodel.model.interfaces import DiTPlugin
from alphamodel.model.modules.action_model.flow_matching_head.camera_pe import install_camera_pe, rigid_inverse


def _plugin_delta(block_index: int, plugins: Sequence[DiTPlugin], pre: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Sum independent plugin deltas; each plugin reads the same pre and unmodified out."""
    delta = plugins[0].block_delta(block_index, pre, out)
    for plugin in plugins[1:]:
        delta = delta + plugin.block_delta(block_index, pre, out)
    return delta


class DenoiseTimeEmbedding(nn.Module):
    """Map the discrete denoising step [B] to a time embedding [B, D].

    Components (attribute names fixed by released checkpoints):
        time_proj: 256 sinusoidal channels (diffusers `Timesteps`, cos first, frequency shift 1)
        timestep_embedder: two-layer MLP from the 256 channels to the embedding width (diffusers `TimestepEmbedding`)
    """

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=1)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)

    def forward(self, step: torch.Tensor) -> torch.Tensor:
        # The sinusoid is computed in fp32 and cast to the MLP weight dtype before embedding.
        weight_dtype = self.timestep_embedder.linear_1.weight.dtype
        channels = self.time_proj(step).to(weight_dtype)  # [B, 256]
        return self.timestep_embedder(channels)  # [B, D]


class TimeModulatedNorm(nn.Module):
    """LayerNorm followed by a per-sample affine map predicted from the time embedding.

    out = norm(x) * (1 + gain) + bias, where (gain, bias) = linear(silu(time_emb)).
    """

    def __init__(self, embedding_dim: int, norm_elementwise_affine: bool = False, norm_eps: float = 1e-5) -> None:
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, embedding_dim * 2)  # -> (gain, bias)
        self.norm = nn.LayerNorm(embedding_dim, norm_eps, norm_elementwise_affine)

    def forward(self, hidden: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        if time_emb.ndim == 3:  # per-token times [B, T, D] (packed write branch)
            gain, bias = self.linear(self.silu(time_emb)).chunk(2, dim=-1)  # [B, T, D] each
            return self.norm(hidden) * (1 + gain) + bias
        gain, bias = self.linear(self.silu(time_emb)).chunk(2, dim=1)  # [B, D] each
        return self.norm(hidden) * (1 + gain[:, None]) + bias[:, None]


class DiTBlock(nn.Module):
    """Attention sub-layer (cross when `context_dim` is set, else self) followed by a feed-forward sub-layer.

    Components (attribute names fixed by released checkpoints):
        norm1: TimeModulatedNorm when `norm_type == "ada_norm"`, else LayerNorm
        pos_embed: optional sinusoidal position embedding applied after norm1
        attn1: diffusers `Attention`; reads the context in cross-attention blocks
        final_dropout: optional dropout on the attention output
        norm3, ff: LayerNorm and diffusers `FeedForward`
    """

    def __init__(
        self,
        width: int,
        heads: int,
        head_dim: int,
        dropout: float = 0.0,
        context_dim: int | None = None,
        activation_fn: str = "geglu",
        attention_bias: bool = False,
        upcast_attention: bool = False,
        norm_elementwise_affine: bool = True,
        norm_type: str = "layer_norm",  # "layer_norm" | "ada_norm"
        norm_eps: float = 1e-5,
        final_dropout: bool = False,
        positional_embeddings: str | None = None,
        max_positions: int | None = None,
    ) -> None:
        super().__init__()
        self.time_modulated = norm_type == "ada_norm"
        self.pos_embed = (
            SinusoidalPositionalEmbedding(width, max_seq_length=max_positions)
            if positional_embeddings == "sinusoidal"
            else None
        )
        self.norm1 = (
            TimeModulatedNorm(width)
            if self.time_modulated
            else nn.LayerNorm(width, elementwise_affine=norm_elementwise_affine, eps=norm_eps)
        )
        self.attn1 = Attention(
            query_dim=width,
            cross_attention_dim=context_dim,
            heads=heads,
            dim_head=head_dim,
            dropout=dropout,
            bias=attention_bias,
            upcast_attention=upcast_attention,
        )
        self.norm3 = nn.LayerNorm(width, norm_eps, norm_elementwise_affine)
        self.ff = FeedForward(width, dropout=dropout, activation_fn=activation_fn, final_dropout=final_dropout)
        self.final_dropout = nn.Dropout(dropout) if final_dropout else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        time_emb: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        encoder_attention_mask: torch.Tensor | None = None,
        plugin_delta: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        key_inverse: torch.Tensor | None = None,
        query_pose: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the attention and feed-forward sub-layers, each with its residual.

        Args:
            hidden_states: [B, T, D] action-side sequence.
            time_emb: [B, D] time embedding.
            encoder_hidden_states: [B, L, D] context of a cross-attention block; None in a self-attention block.
            encoder_attention_mask: [B, L] bool for cross-attention; [B, T] keys or [B, T, T] query-key pairs for
                self-attention; True = readable.
            plugin_delta: Optional (pre, out) -> [B, T, D] delta summed over the block's DiT plugins (execution
                memory included), added after final_dropout and before the residual.
            key_inverse: Optional [B, L, 4, 4] float32 inverse poses of the context positions (camera_pe: the block's
                CameraPEAttnProcessor transforms keys and values); None calls the attention as before.
            query_pose: Optional [B, T, 4, 4] query poses (camera_pe's general form, for tests); None = identity.
        """
        # Step 1: attention sub-layer; plugins see the normalized input and the attention output
        normed = self.norm1(hidden_states, time_emb) if self.time_modulated else self.norm1(hidden_states)
        if self.pos_embed is not None:
            normed = self.pos_embed(normed)
        if key_inverse is None and query_pose is None:
            update = self.attn1(
                normed, encoder_hidden_states=encoder_hidden_states, attention_mask=encoder_attention_mask
            )
        else:
            update = self.attn1(
                normed,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=encoder_attention_mask,
                key_inverse=key_inverse,
                query_pose=query_pose,
            )
        if self.final_dropout is not None:
            update = self.final_dropout(update)
        if plugin_delta is not None:
            update = update + plugin_delta(normed, update)
        residual = update + hidden_states

        # Step 2: feed-forward sub-layer
        return self.ff(self.norm3(residual)) + residual


class DiT(nn.Module):
    """Stack of DiT blocks that read a layer-wise context.

    Components:
        timestep_encoder: discrete denoising time -> time embedding
        transformer_blocks: `num_layers` blocks; block i is self-attention when interleaving and i is odd
        norm_out, proj_out_1, proj_out_2: output projection (unused by the action head, which decodes the
            pre-output states; kept so released checkpoints load with identical keys)
    camera_pe_dims (action_model.camera_pe.dims, or None when off) installs the camera transform in every
    cross-attention block; it adds no parameter.
    """

    def __init__(
        self,
        num_attention_heads: int = 8,
        attention_head_dim: int = 64,
        output_dim: int = 26,
        num_layers: int = 12,
        dropout: float = 0.1,
        attention_bias: bool = True,
        activation_fn: str = "gelu-approximate",
        upcast_attention: bool = False,
        norm_type: str = "ada_norm",
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-5,
        max_num_positional_embeddings: int = 512,
        final_dropout: bool = True,
        positional_embeddings: str | None = "sinusoidal",
        interleave_self_attention: bool = False,
        cross_attention_dim: int | None = None,
        camera_pe_dims: int | None = None,
    ) -> None:
        super().__init__()
        self.interleave_self_attention = interleave_self_attention
        self.camera_pe_dims = camera_pe_dims
        self.inner_dim = num_attention_heads * attention_head_dim
        self.timestep_encoder = DenoiseTimeEmbedding(embedding_dim=self.inner_dim)
        block_options = dict(
            dropout=dropout,
            activation_fn=activation_fn,
            attention_bias=attention_bias,
            upcast_attention=upcast_attention,
            norm_type=norm_type,
            norm_elementwise_affine=norm_elementwise_affine,
            norm_eps=norm_eps,
            positional_embeddings=positional_embeddings,
            max_positions=max_num_positional_embeddings,
            final_dropout=final_dropout,
        )
        self.transformer_blocks = nn.ModuleList(
            DiTBlock(
                self.inner_dim,
                num_attention_heads,
                attention_head_dim,
                context_dim=None if self.is_self_attention_block(index) else cross_attention_dim,
                **block_options,
            )
            for index in range(num_layers)
        )
        self.norm_out = nn.LayerNorm(self.inner_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out_1 = nn.Linear(self.inner_dim, 2 * self.inner_dim)
        self.proj_out_2 = nn.Linear(self.inner_dim, output_dim)
        if camera_pe_dims is not None:
            for index, block in enumerate(self.transformer_blocks):
                if not self.is_self_attention_block(index):
                    install_camera_pe(block.attn1, camera_pe_dims)

    def is_self_attention_block(self, idx: int) -> bool:
        """Whether block `idx` attends over the action-side sequence instead of the context."""
        return self.interleave_self_attention and idx % 2 == 1

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: list[torch.Tensor | None],
        timestep: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None = None,
        return_pre_output: bool = False,
        return_all_hidden_states: bool = False,
        self_attention_mask: torch.Tensor | None = None,
        memory: nn.Module | None = None,
        plugins: Sequence[DiTPlugin] = (),
        time_condition: torch.Tensor | None = None,
        context_poses: torch.Tensor | None = None,
        query_poses: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        """Run all blocks on the action-side sequence, each cross-attention block reading its own context entry.

        Args:
            hidden_states: [B, T, D] action-side sequence.
            encoder_hidden_states: one entry per block, [B, L, D] for cross-attention blocks, None otherwise.
            timestep: [B] discrete denoising time, or [B, T] one per token (the packed write branch of
                memory.write_source branch; needs return_pre_output).
            encoder_attention_mask: [B, L] bool, shared by all cross-attention blocks.
            return_pre_output: return the last block's states [B, T, D] instead of the output projection.
            return_all_hidden_states: also return the input and every block's states (for probes).
            self_attention_mask: [B, T] bool key mask or [B, T, T] query-key mask, True = readable;
                None leaves every key readable.
            memory: Optional execution memory, applied inside its `blocks` like a plugin, before `plugins`.
            plugins: Bound DiT plugins; each selected block sums their deltas before the attention residual.
            time_condition: Optional [B, D] added to the time embedding of every block and of the output projection
                (Harness 3D version B, frame flag); None computes exactly what it did before.
            context_poses: Optional [B, L, 4, 4] pose E_j of every context position (camera_pe; x_cam = E_j x_action,
                identity at text and invalid views); needs camera_pe_dims. None computes exactly what it did before.
            query_poses: Optional [B, T, 4, 4] pose of every action-side token, the general form of camera_pe for
                tests; None = identity (the action head's tokens are in the action frame).

        Returns:
            Floating states [B, T, D] before projection or [B, T, output_dim] after it; optionally paired
            with the input and each block's states after memory read/write.
        """
        # Step 1: one time embedding per sample, shared by all blocks
        if timestep.ndim == 2:  # per-token times: [B, T] -> [B, T, D]
            if not return_pre_output:
                raise ValueError("per-token timesteps need return_pre_output (the output projection takes one time)")
            time_emb = self.timestep_encoder(timestep.flatten()).unflatten(0, timestep.shape)
            if time_condition is not None:
                time_emb = time_emb + time_condition.to(time_emb.dtype)[:, None]
        else:
            time_emb = self.timestep_encoder(timestep)  # [B, D]
            if time_condition is not None:
                time_emb = time_emb + time_condition.to(time_emb.dtype)
        states = hidden_states.contiguous()
        trace = [states]
        camera = {}
        if context_poses is not None or query_poses is not None:
            if self.camera_pe_dims is None:
                raise ValueError("camera poses reached a DiT built without camera_pe (action_model.camera_pe.enabled)")
            if query_poses is not None and tuple(query_poses.shape) != (*states.shape[:2], 4, 4):
                raise ValueError(f"query_poses must be {[*states.shape[:2], 4, 4]}, got {list(query_poses.shape)}")
            key_inverse = None if context_poses is None else rigid_inverse(context_poses)  # [B, L, 4, 4], once per call
            camera = {"key_inverse": key_inverse, "query_pose": query_poses}

        # Step 2: blocks; memory runs before the other plugins in every block it covers
        providers = ([] if memory is None else [memory]) + list(plugins)
        for index, block in enumerate(self.transformer_blocks):
            active = tuple(provider for provider in providers if index in provider.blocks)
            delta_fn = partial(_plugin_delta, index, active) if active else None
            if self.is_self_attention_block(index):
                states = block(states, time_emb, encoder_attention_mask=self_attention_mask, plugin_delta=delta_fn)
            else:
                context = encoder_hidden_states[index].contiguous()
                if context_poses is not None and tuple(context_poses.shape) != (*context.shape[:2], 4, 4):
                    raise ValueError(
                        f"context_poses must be {[*context.shape[:2], 4, 4]}, got {list(context_poses.shape)}"
                    )
                states = block(
                    states,
                    time_emb,
                    encoder_hidden_states=context,
                    encoder_attention_mask=encoder_attention_mask,
                    plugin_delta=delta_fn,
                    **camera,
                )
            trace.append(states)

        # Step 3: optional time-modulated output projection (kept for checkpoint compatibility)
        if not return_pre_output:
            out_bias, out_gain = self.proj_out_1(F.silu(time_emb)).chunk(2, dim=1)
            states = self.proj_out_2(self.norm_out(states) * (1 + out_gain[:, None]) + out_bias[:, None])
        if return_all_hidden_states:
            return states, trace
        return states
