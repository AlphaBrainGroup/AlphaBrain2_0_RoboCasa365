"""The per-row action dimensions a strict-mask checkpoint samples with, shared by every inference entry.

A checkpoint with framework.action_model.strict_dim_mask samples only the dimensions each row's robot has
and the head refuses to sample without them (LayerwiseFlowMatchingHead.sample). BatchPolicy, SequencePolicy and
HarnessPolicy all read them here, from the embodiment's slot map (Embodiment.action_dim_mask(), the mask training
took per row from the data engine).

Input: the action model (its strict_dim_mask and action_dim) and the embodiment's dimensions, [A] bool or a
zero-argument callable returning them, read only when the mask is on.
Output: [A] bool tensor, or None for a checkpoint without the mask, whose sampling then stays as it was.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # torch loads at the call sites, as batch_policy keeps numerical imports out of module import
    import torch


def strict_action_dims(action_model, dims) -> torch.Tensor | None:
    """[A] bool action dimensions for a strict-mask action model, None when action_model.strict_dim_mask is off.

    Args:
        action_model: The model's action head (strict_dim_mask, action_dim).
        dims: The embodiment's [A] action dimensions (True where the robot acts), a zero-argument callable returning
            them (called only when the mask is on), or None.

    Raises:
        ValueError: The mask is on and no dimensions were given, or they do not have the head's action_dim.
    """
    if not getattr(action_model, "strict_dim_mask", False):
        return None
    import torch

    if callable(dims):
        dims = dims()
    if dims is None:
        raise ValueError(
            "This checkpoint has action_model.strict_dim_mask and samples only the dimensions the robot has; "
            "pass the embodiment's action_dim_mask() (scripts/v2/eval/embodiments) as action_dim_mask"
        )
    dims = torch.as_tensor(dims, dtype=torch.bool)  # [A]
    if dims.shape != (int(action_model.action_dim),):
        raise ValueError(f"Embodiment action mask {tuple(dims.shape)} does not fit the model's action_dim")
    return dims


def action_dim_rows(dims: torch.Tensor | None, batch_size: int, device) -> torch.Tensor | None:
    """The sampler's action_dim_mask [B, A] from strict_action_dims' [A] (every row the same robot); None stays None."""
    if dims is None:
        return None
    return dims.to(device).expand(batch_size, -1)
