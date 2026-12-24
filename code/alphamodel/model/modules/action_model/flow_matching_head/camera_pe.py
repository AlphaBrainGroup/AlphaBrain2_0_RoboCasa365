"""Camera extrinsic position encoding of the DiT cross-attention (action_model.camera_pe; CaPE of Qwen-RobotManip,
arXiv 2606.17846 section 3.3, in the form of GTA, Miyato et al. 2024).

Every cross-attention token carries a rigid pose E [4, 4] with x_cam = E @ x_action (translation in meters): a
context token the extrinsic E_j of its camera relative to the action frame (identity at text, padding and invalid
views), a query token E_q (the action head's queries sit in the action frame: identity). rho(E) repeats E dims / 4
times along the diagonal and acts on the first `dims` channels of every head; the other channels are left alone.
After the q/k/v projections and the head split, before the dot product:
    Q <- rho(E_q)^T Q,   K <- rho(E_j)^-1 K,   V <- rho(E_j)^-1 V,   output <- rho(E_q) output   (before the merge)
so the logit is Q^T rho(E_q E_j^-1) K and the output sums rho(E_q E_j^-1) V: attention reads only the relative
transforms, and multiplying every pose on the right by one rigid H (another reference frame) changes nothing.
rho(E_j)^-1 is the camera-to-action transform, inverted analytically (rigid_inverse). The action head passes no
query poses (E_q = identity), so only keys and values change; the query and output steps are the general form.

The DiT's diffusers Attention normalizes neither q nor k and adds no other position encoding (install_camera_pe
checks every option that would), so the transform sits directly before scaled_dot_product_attention.

Precision: poses and the transform run as float32 elementwise products and sums (no matmul, so TF32 never applies)
and the result is cast back to the activation dtype (float32 under the head's autocast, bf16 parameters or not). For
an identity pose the transform returns its input exactly: such rows get bitwise the plain path's keys and values.
"""

import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import Attention, AttnProcessor2_0

from alphamodel.model.modules.camera_geometry import check_camera_pe_dims


def rigid_inverse(poses: torch.Tensor) -> torch.Tensor:
    """Analytic inverse of rigid transforms: rotation transposed, translation -R^T t (no general matrix inverse).

    Args:
        poses: [..., 4, 4] rigid transforms (orthonormal rotation block, bottom row 0 0 0 1).

    Returns:
        [..., 4, 4] float32 inverses.
    """
    poses = poses.float()
    rotation_t = poses[..., :3, :3].transpose(-1, -2)  # [..., 3, 3]: R^T
    translation = -(rotation_t * poses[..., None, :3, 3]).sum(dim=-1)  # [..., 3]: -R^T t, elementwise
    top = torch.cat((rotation_t, translation[..., None]), dim=-1)  # [..., 3, 4]
    bottom = poses.new_tensor([0.0, 0.0, 0.0, 1.0]).expand(*poses.shape[:-2], 1, 4)  # [..., 1, 4]
    return torch.cat((top, bottom), dim=-2)


def pose_blocks(x: torch.Tensor, matrices: torch.Tensor, dims: int) -> torch.Tensor:
    """rho(M) x: every 4-channel group of the first `dims` channels of each head times its token's matrix M.

    Args:
        x: [B, h, N, d] queries, keys, values or attention outputs after the head split.
        matrices: [B, N, 4, 4] one matrix per token.
        dims: Rotated channels per head, a multiple of 4 and at most d.

    Returns:
        [B, h, N, d] in x's dtype; channels dims to d are x's own.
    """
    groups = x[..., :dims].float().unflatten(-1, (dims // 4, 4))  # [B, h, N, dims / 4, 4]
    matrix = matrices.float()[:, None, :, None]  # [B, 1, N, 1, 4, 4]
    # (M g)_i = sum_k M[i, k] g_k: four broadcast products of a group channel and a matrix column
    moved = (
        groups[..., 0:1] * matrix[..., :, 0]
        + groups[..., 1:2] * matrix[..., :, 1]
        + groups[..., 2:3] * matrix[..., :, 2]
        + groups[..., 3:4] * matrix[..., :, 3]
    )  # [B, h, N, dims / 4, 4]
    return torch.cat((moved.flatten(-2).to(x.dtype), x[..., dims:]), dim=-1)


class CameraPEAttnProcessor:
    """Attention processor of one cross-attention block: AttnProcessor2_0 with the camera transform.

    Without poses it calls the stock processor, so the computation is the plain block's bit for bit. With poses it
    runs the stock processor's steps for a 3-D input without group, spatial, cross or q/k norms (install_camera_pe
    refuses blocks that have any) and applies pose_blocks between the head split and the dot product.
    """

    def __init__(self, dims: int) -> None:
        self.dims = dims
        self.plain = AttnProcessor2_0()

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        key_inverse: torch.Tensor | None = None,
        query_pose: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Cross-attention of queries [B, T, D] over the context [B, L, D].

        Args:
            attn: The block's diffusers Attention (its projections and head count).
            hidden_states: [B, T, D] queries.
            encoder_hidden_states: [B, L, D] context.
            attention_mask: [B, L] bool keys, True = readable, or None.
            key_inverse: [B, L, 4, 4] float32 E_j^-1 of every context position, or None (identity everywhere).
            query_pose: [B, T, 4, 4] E_q of every query, or None (identity: the action head).

        Returns:
            [B, T, D] attention output after the output projection.
        """
        if key_inverse is None and query_pose is None:
            return self.plain(attn, hidden_states, encoder_hidden_states, attention_mask)
        if encoder_hidden_states is None or hidden_states.ndim != 3:
            raise ValueError("camera_pe transforms cross-attention over a [B, L, D] context only")
        batch_size, length, _ = encoder_hidden_states.shape
        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, length, batch_size)
            attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])  # [B, h, 1, L]
        query = attn.to_q(hidden_states)  # [B, T, h * d]
        key = attn.to_k(encoder_hidden_states)  # [B, L, h * d]
        value = attn.to_v(encoder_hidden_states)
        head_dim = key.shape[-1] // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)  # [B, h, T, d]
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)  # [B, h, L, d]
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        if key_inverse is not None:  # K, V <- rho(E_j)^-1 K, V
            key = pose_blocks(key, key_inverse, self.dims)
            value = pose_blocks(value, key_inverse, self.dims)
        if query_pose is not None:  # Q <- rho(E_q)^T Q
            query = pose_blocks(query, query_pose.float().transpose(-1, -2), self.dims)
        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )  # [B, h, T, d]
        if query_pose is not None:  # output <- rho(E_q) output
            hidden_states = pose_blocks(hidden_states, query_pose, self.dims)
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)
        hidden_states = attn.to_out[0](hidden_states)  # linear projection
        return attn.to_out[1](hidden_states)  # dropout


def install_camera_pe(attn: Attention, dims: int) -> None:
    """Give one cross-attention block the camera transform (CameraPEAttnProcessor); no parameters are added.

    Raises at build time when the block uses an option that CameraPEAttnProcessor does not reproduce (another
    processor, group / spatial / cross / q / k norms, a residual connection or output rescaling).
    """
    if not attn.is_cross_attention:
        raise ValueError("camera_pe applies to cross-attention blocks only")
    unsupported = [
        name
        for name, present in (
            ("processor", type(attn.processor) is not AttnProcessor2_0),
            ("group_norm", attn.group_norm is not None),
            ("spatial_norm", attn.spatial_norm is not None),
            ("norm_cross", bool(attn.norm_cross)),
            ("norm_q", attn.norm_q is not None),
            ("norm_k", attn.norm_k is not None),
            ("residual_connection", bool(attn.residual_connection)),
            ("rescale_output_factor", attn.rescale_output_factor != 1.0),
        )
        if present
    ]
    if unsupported:
        raise NotImplementedError(f"camera_pe cannot transform a cross-attention block with {unsupported}")
    check_camera_pe_dims(dims, attn.inner_dim // attn.heads)
    attn.set_processor(CameraPEAttnProcessor(dims))
