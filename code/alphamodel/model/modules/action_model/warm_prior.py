"""WarmPrior-Preview sources in the model's normalized action space.

The first K prediction positions start around a preview; other positions keep
the standard Gaussian source. Paper Preview uses E=K=T/2; the prefix partition
also supports independently configured execution E and warm-prefix K, E+K<=T.
No state or parameters live here. See arXiv:2605.13959, equation 1 and section 3.
"""

from collections.abc import Mapping
import math

import torch


def settings(value=None):
    """Validate the optional configuration without creating tensors or random draws."""
    if value is None:
        return {"mode": "off", "sigma": 1.0, "warm_steps": "remaining"}
    if not isinstance(value, Mapping) or set(value) - {"mode", "sigma", "warm_steps"}:
        raise ValueError("action_model.warm_prior accepts only mode, sigma and warm_steps")
    mode, sigma = value.get("mode", "off"), value.get("sigma", 1.0)
    if mode not in ("off", "preview"):
        raise ValueError("action_model.warm_prior.mode must be 'off' or 'preview'")
    if type(sigma) not in (int, float) or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("action_model.warm_prior.sigma must be finite and strictly positive")
    steps = value.get("warm_steps", "remaining")
    if steps != "remaining" and (type(steps) is not int or steps < 0):
        raise ValueError("action_model.warm_prior.warm_steps must be a nonnegative integer or 'remaining'")
    return {"mode": mode, "sigma": float(sigma), "warm_steps": steps}


def resolve_steps(steps, prediction_horizon, execution_horizon):
    """Resolve the fixed training partition; a runtime sampler can use another explicit K."""
    if (type(prediction_horizon) is not int or prediction_horizon <= 0
            or type(execution_horizon) is not int or not 0 < execution_horizon <= prediction_horizon):
        raise ValueError("WarmPrior requires 0 < execution_horizon <= action_horizon")
    count = prediction_horizon - execution_horizon if steps == "remaining" else steps
    if type(count) is not int or not 0 <= count <= prediction_horizon - execution_horizon:
        raise ValueError("WarmPrior requires warm_steps >= 0 and execution_horizon + warm_steps <= action_horizon")
    return count


def training_source(noise, actions, sigma, warm_steps, action_mask=None):
    """Use the demonstrated first K actions as the training preview, with fresh residual noise.

    Invalid dimensions and episode-tail targets remain cold. Inputs are not
    modified. The caller uses the returned source for both interpolation and
    target velocity; changing only the interpolant would train the wrong field.
    """
    if not warm_steps:
        return noise
    warm = actions[:, :warm_steps].detach() + sigma * noise[:, :warm_steps]
    if action_mask is not None:
        warm = torch.where(action_mask[:, :warm_steps], warm, noise[:, :warm_steps])
    return torch.cat((warm, noise[:, warm_steps:]), dim=1)


def sampling_source(noise, actions, mask, sigma):
    """Build an initial source from explicit row-wise previews; None is a cold start.

    actions and mask, when supplied, have shape [B,K,A], where 0<=K<=T.
    K may differ from the configured training partition; the policy records that
    difference and checks alignment against the actual executed E.
    Shape/dtype checks use host metadata only; this adds no CUDA synchronization.
    Callers validate finite host inputs before transferring them to the device.
    """
    if actions is None:
        if mask is not None:
            raise ValueError("warm_prior_mask requires warm_prior_actions")
        return noise
    if (not isinstance(actions, torch.Tensor) or actions.ndim != 3
            or actions.shape[0] != noise.shape[0] or actions.shape[2] != noise.shape[2]
            or not 0 <= actions.shape[1] <= noise.shape[1] or not actions.is_floating_point()):
        raise ValueError(f"warm_prior_actions must be floating [{noise.shape[0]}, K, {noise.shape[2]}], 0<=K<={noise.shape[1]}")
    count, shape = actions.shape[1], tuple(actions.shape)
    actions = actions.detach().to(device=noise.device, dtype=noise.dtype)
    if mask is not None:
        if not isinstance(mask, torch.Tensor) or tuple(mask.shape) != shape or mask.dtype != torch.bool:
            raise ValueError(f"warm_prior_mask must be bool {list(shape)}")
        mask = mask.to(device=noise.device)
    if not count:
        return noise
    warm = actions + sigma * noise[:, :count]
    if mask is not None:
        warm = torch.where(mask, warm, noise[:, :count])
    return torch.cat((warm, noise[:, count:]), dim=1)
