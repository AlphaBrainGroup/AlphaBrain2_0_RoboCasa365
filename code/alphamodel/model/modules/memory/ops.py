"""Numeric primitives of the TTT formulas, shared by the TTT shell and the write rules.

Inputs and outputs are floating tensors; every function is an ordinary differentiable expression with the reference
constants (eps 1e-6, population variance, tanh GELU, half-split RoPE), matching the JAX long-memory layer. This
module holds no parameters and no state.
"""

import math

import torch


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """Evaluate the reference tanh approximation to GELU.

    Args:
        x: Floating activations of any shape.

    Returns:
        Activations with the same shape and dtype.
    """
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))


def gelu_tanh_bwd(x: torch.Tensor) -> torch.Tensor:
    """Evaluate the analytic derivative of the reference tanh GELU.

    Args:
        x: Floating pre-activation values of any shape.

    Returns:
        Elementwise derivatives with the same shape and dtype.
    """
    c = math.sqrt(2.0 / math.pi)
    t = torch.tanh(c * x * (1.0 + 0.044715 * x**2))
    return 0.5 * x * ((1.0 - t**2) * (c + 3.0 * 0.044715 * c * x**2)) + 0.5 * (1.0 + t)


def rms_norm(x: torch.Tensor, scale: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMS-normalize the last axis and apply a learned scale.

    Args:
        x: Floating features [..., D].
        scale: Floating scale broadcastable to x.
        eps: Stabilizer added to the mean square.

    Returns:
        Normalized features [..., D] in the input dtype.
    """
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * scale


def layer_norm(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normalize the last axis with population variance and apply an affine transform.

    Args:
        x: Floating features [..., D].
        gamma: Floating scale broadcastable to x.
        beta: Floating bias broadcastable to x.
        eps: Stabilizer added to the population variance.

    Returns:
        Affine normalized features [..., D] in the input dtype.
    """
    centered = x - x.mean(dim=-1, keepdim=True)
    normalized = centered * torch.rsqrt(centered.square().mean(dim=-1, keepdim=True) + eps)
    return normalized * gamma + beta


def rope_tables(
    pos: torch.Tensor, dim: int, theta: float, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotation tables of rope_rotate at per-row step positions, shared by q and k and by every block of a step.

    Args:
        pos: Integer step positions [B].
        dim: Even per-head width d.
        theta: Base of the rotary frequencies.
        dtype: Floating dtype of the features to rotate.
        device: Device of the features to rotate.

    Returns:
        cos(angle) repeated over both halves and (-sin, sin)(angle), each [B, 1, 1, d] in dtype.
    """
    frequency = theta ** ((2.0 / dim) * torch.arange(dim // 2, dtype=dtype, device=device))
    angle = pos.to(dtype=dtype)[:, None] / frequency  # [B, d / 2]
    cosine, sine = angle.cos(), angle.sin()
    return torch.cat((cosine, cosine), dim=-1)[:, None, None], torch.cat((-sine, sine), dim=-1)[:, None, None]


def rope_rotate(x: torch.Tensor, cosine: torch.Tensor, signed_sine: torch.Tensor) -> torch.Tensor:
    """Rotate feature halves (x1, x2) to (x1 cos - x2 sin, x2 cos + x1 sin) with tables from rope_tables.

    Computed as x * cos + roll(x, d / 2) * (-sin, sin): every output element is the same two rounded products and
    one rounded sum as the chunk/cat form (a + (-b) is a - b exactly), and so are the input gradients; the form needs
    four kernels instead of seven forward and fewer backward.

    Args:
        x: Floating per-head features [B, S, H, d], with even d.
        cosine: [B, 1, 1, d] from rope_tables.
        signed_sine: [B, 1, 1, d] from rope_tables.

    Returns:
        Rotated features [B, S, H, d] in the input dtype.
    """
    return x * cosine + torch.roll(x, shifts=x.shape[-1] // 2, dims=-1) * signed_sine


def rope_same_pos(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """Rotate all tokens in a row at the same step position, pairing feature halves.

    Args:
        x: Floating per-head features [B, S, H, d], with even d.
        pos: Integer step positions [B].
        theta: Base of the rotary frequencies.

    Returns:
        Rotated features [B, S, H, d] in the input dtype.
    """
    return rope_rotate(x, *rope_tables(pos, x.shape[-1], theta, x.dtype, x.device))


def rope_token_pos(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """Rotate every token at its own step position, pairing feature halves (rope_same_pos with per-token positions).

    Used by external read-only queries (memory.aux rules) that ask the fast weights about several past steps at once.
    A row whose positions are all equal rotates exactly as rope_same_pos does.

    Args:
        x: Floating per-head features [B, S, H, d], with even d.
        pos: Integer step positions [B, S].
        theta: Base of the rotary frequencies.

    Returns:
        Rotated features [B, S, H, d] in the input dtype.
    """
    dim = x.shape[-1]
    frequency = theta ** ((2.0 / dim) * torch.arange(dim // 2, dtype=x.dtype, device=x.device))
    angle = pos.to(dtype=x.dtype)[..., None] / frequency  # [B, S, d / 2]
    cosine, sine = angle.cos()[:, :, None], angle.sin()[:, :, None]  # [B, S, 1, d / 2]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cosine - x2 * sine, x2 * cosine + x1 * sine), dim=-1)
