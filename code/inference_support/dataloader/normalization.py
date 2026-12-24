"""Native q01/q99 quantile transforms, owned by V2.

Widths come from the statistics file.
A dimension whose q01 equals its q99 (a constant channel) is allowed with a warning and maps to 0.
"""

import json
import warnings
from pathlib import Path

import numpy as np

KINDS = ("action", "state")


def stats_width(stats, kind):
    """Number of dimensions of `kind` ("action" or "state") recorded in validated statistics."""
    return len(stats[kind]["q01"])


def validate_stats(stats):
    for name in KINDS:
        try:
            low, high = (np.asarray(stats[name][key], dtype=np.float64) for key in ("q01", "q99"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Missing/invalid {name} q01/q99 normalization statistics") from exc
        if (
            low.ndim != 1
            or low.size == 0
            or high.shape != low.shape
            or not np.isfinite(low).all()
            or not np.isfinite(high).all()
            or not (high >= low).all()
        ):
            raise ValueError(f"{name} quantiles must be finite nonempty [D] vectors of one width with q99 >= q01")
        constant = np.flatnonzero(high == low).tolist()
        if constant:
            warnings.warn(
                f"{name} normalization: q01 == q99 in dimensions {constant}; they normalize to 0", stacklevel=2
            )
    if not isinstance(stats.get("source"), str) or not stats["source"]:
        raise ValueError("Normalization statistics require a nonempty source")
    if type(stats.get("episodes")) is not int or stats["episodes"] < 1:
        raise ValueError("Normalization statistics require episodes >= 1")
    if stats.get("delta_action_mask") is not None:
        from .action_space import make_bool_mask

        make_bool_mask(stats["delta_action_mask"])
    return stats


def load_norm_stats(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"norm_stats_path does not exist: {path}. Supply a statistics file at {path}.")
    return validate_stats(json.loads(path.read_text(encoding="utf-8")))


def _bounds(stats, kind):
    return tuple(np.asarray(stats[kind][key], dtype=np.float32) for key in ("q01", "q99"))


def normalize(values, stats, kind, mask=None, clip=True):
    """Map q01/q99 to -1/1, optionally clip outliers, and zero invalid padding and constant dimensions."""
    values = np.asarray(values, dtype=np.float32)
    low, high = _bounds(stats, kind)
    if values.shape[-1:] != low.shape:
        raise ValueError(f"Expected native {kind} width {len(low)}, got {values.shape}")
    valid = np.ones(values.shape, dtype=bool) if mask is None else np.asarray(mask)
    if valid.dtype != bool or valid.shape != values.shape:
        raise ValueError(f"{kind} normalization mask must be boolean and match values")
    if not np.isfinite(values[valid]).all():
        raise ValueError(f"Non-finite valid {kind}")
    clean = np.where(valid, values, low)
    spread = high - low
    varying = spread > 0
    scaled = 2 * (clean - low) / np.where(varying, spread, 1) - 1
    result = np.where(varying, np.clip(scaled, -1, 1) if clip else scaled, 0)
    return np.where(valid, result, 0).astype(np.float32)


def denormalize_action(values, stats, clip=True):
    """Convert a normalized action chunk back to native controller commands (constant dimensions give q01)."""
    values = np.asarray(values, dtype=np.float32)
    low, high = _bounds(stats, "action")
    if values.shape[-1:] != low.shape or not np.isfinite(values).all():
        raise ValueError(f"Expected finite normalized native actions [...,{len(low)}]")
    return (((np.clip(values, -1, 1) if clip else values) + 1) * 0.5 * (high - low) + low).astype(np.float32)
