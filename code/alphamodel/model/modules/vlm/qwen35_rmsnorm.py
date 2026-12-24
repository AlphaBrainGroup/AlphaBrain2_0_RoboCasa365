"""Opt-in training fusion of the plain Qwen RMSNorms: Qwen3.5 and the Qwen3-VL text norms.

Responsibility: route every plain Qwen3_5RMSNorm / Qwen3VLTextRMSNorm at least `min_dim` wide through fla's fused
rms_norm kernel in CUDA training calls.

Input: the model after pretrained loading and the fla setup, before the optimizer and FSDP, and the width threshold
(runtime.vlm_fused_rmsnorm_min_dim).
Output: the number of norms that now run the kernel; parameters and state_dict keys are unchanged, eval and CPU calls
keep the reference arithmetic.

The two families differ in the affine weight. Qwen3_5RMSNorm is zero-centered: HF multiplies by 1 + w in fp32 before
the final cast, so the kernel gets the fp32 1 + w. Qwen3VLTextRMSNorm casts the normalized value back to the input
dtype and then multiplies by w; the kernel gets w itself and multiplies in fp32 before one final rounding, so the
fused Qwen3-VL norm is close to, not bit-identical with, HF's (one bf16 rounding instead of two). Small head norms
(q/k, width 256 in Qwen3.5-4B and 128 in Qwen3-VL-4B) keep the reference implementation: the current fla backward
specializes its row-block size on the token count and can add compilation tails for those shapes. Gated norms
(Qwen3_5RMSNormGated) are never touched.
"""

from types import MethodType

import torch


def _zero_centered_forward(self, value: torch.Tensor) -> torch.Tensor:
    """Qwen3_5RMSNorm.forward [..., D] -> [..., D]: the kernel with the fp32 weight 1 + w in CUDA training calls."""
    if not self.training or not value.is_cuda:
        return self._alphavla_unfused_rmsnorm(value)
    # Preserve the existing Parameter and Qwen's FP32 zero-centered affine multiply before the final cast to the
    # activation dtype.
    return self._alphavla_rmsnorm_kernel(value, 1.0 + self.weight.float(), None, eps=self.eps)


def _plain_forward(self, value: torch.Tensor) -> torch.Tensor:
    """Qwen3VLTextRMSNorm.forward [..., D] -> [..., D]: the kernel with the weight w itself in CUDA training calls."""
    if not self.training or not value.is_cuda:
        return self._alphavla_unfused_rmsnorm(value)
    output = self._alphavla_rmsnorm_kernel(value, self.weight, None, eps=self.variance_epsilon)  # in value's dtype
    # HF returns w * normalized.to(value.dtype), in the promoted dtype: the same unless w is wider than value.
    return output.to(torch.promote_types(self.weight.dtype, value.dtype))


def _norm_forwards() -> dict:
    """Plain norm class -> its fused forward."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRMSNorm

    return {Qwen3_5RMSNorm: _zero_centered_forward, Qwen3VLTextRMSNorm: _plain_forward}


def enable_fused_rmsnorm(model, min_dim) -> int:
    """Install after pretrained loading and FLA setup, before optimizer/FSDP; a second call patches nothing new.

    Returns:
        The number of plain Qwen3.5 / Qwen3-VL text norms at least `min_dim` wide, each patched once.

    Raises:
        ValueError: `min_dim` is not a positive integer, or no plain norm is that wide.
        ImportError: fla's rms_norm kernel is not installed.
    """
    if type(min_dim) is not int or min_dim <= 0:
        raise ValueError("fused_rmsnorm_min_dim must be a positive integer")
    from fla.modules.layernorm import rms_norm  # fail early if the opt-in kernel is unavailable

    forwards = _norm_forwards()
    count = 0
    for module in model.modules():
        forward = next((forward for kind, forward in forwards.items() if isinstance(module, kind)), None)
        if forward is not None and module.weight.numel() >= min_dim:
            if not hasattr(module, "_alphavla_unfused_rmsnorm"):
                module._alphavla_unfused_rmsnorm = module.forward
                module._alphavla_rmsnorm_kernel = rms_norm
                module.forward = MethodType(forward, module)
            count += 1
    if not count:
        raise ValueError("fused_rmsnorm_min_dim selected no plain Qwen3.5 or Qwen3-VL norms")
    return count
