"""Denoising acceleration (accel): a training-free uncertainty readout of the flow-matching sampler.

Rao et al., "The Geometry of Flow-Matching Uncertainty" (arXiv 2607.27933; reference code github.com/rrrrrrzy/
fm-geometry, fmaccel/geometry/accel.py `_prefix_accel` and `score_chunks` mode "accel_prefix"). A confident
conditional flow-matching field contracts straight to one action, so the Euler path is a straight line at constant
velocity; posterior spread bends it. accel reads the bend from the iterates the sampler computes anyway:

    path      [B, T+1, D]   Euler iterates noise -> action, the executed window flattened, each dim divided by a
                            fixed scale + EPS (the per-dim std of calibration paths; ones = the normalized space)
    step      s_t = path[t+1] - path[t]            proportional to the velocity v_t (constant dt)
    accel_p = sum_{t=1}^{p-1} ||s_t - s_{t-1}||  /  mean_{t<p} ||s_t||      over the first p of the T steps

p defaults to T - 1, the reference's deployed "second-to-last prefix": the last Euler steps carry the 1/(1-s)
discretization noise and little signal. Higher accel = less confident. One number per chunk; it means nothing on
its own and becomes an alarm only through a calibrated CUSUM (scripts/v2/infer/accel_monitor.py).
"""

import torch

EPS = 1e-12  # as the reference


def default_prefix_steps(num_steps: int) -> int:
    """The second-to-last prefix of `num_steps` Euler steps (at least 2 steps are needed for one difference)."""
    return max(2, num_steps - 1)


def scale_path(path: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """[B, T+1, D] iterates divided per dim by scale [D] + EPS, as the reference z-scores (`flat / (std + EPS)`)."""
    return path / (scale.to(path.device, path.dtype) + EPS)


def prefix_accel(path: torch.Tensor, prefix_steps: int) -> torch.Tensor:
    """accel of the first `prefix_steps` steps of each scaled path.

    Args:
        path: float [B, T+1, D], Euler iterates already divided by the per-dim scale.
        prefix_steps: p in [2, T].

    Returns:
        float32 [B].
    """
    steps_total = path.shape[1] - 1
    if not 2 <= prefix_steps <= steps_total:
        raise ValueError(f"prefix_steps must be in [2, {steps_total}] for {steps_total} Euler steps, got {prefix_steps}")
    steps = (path[:, 1 : prefix_steps + 1] - path[:, :prefix_steps]).float()  # [B, p, D]
    jerk = (steps[:, 1:] - steps[:, :-1]).norm(dim=-1).sum(dim=1)  # [B]
    mean_step = steps.norm(dim=-1).mean(dim=1)  # [B]
    return jerk / (mean_step + EPS)
