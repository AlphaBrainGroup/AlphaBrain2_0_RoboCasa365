"""Validate explicit state quantile bounds for inference."""
import hashlib
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]

def read_state_bounds(settings):
    if type(settings.get("enabled", False)) is not bool:
        raise ValueError("Adapter state.enabled must be boolean")
    if not settings.get("enabled", False):
        return None
    path = Path(settings["stats_path"]).expanduser()
    content = (path if path.is_absolute() else ROOT / path).read_bytes()
    if hashlib.sha256(content).hexdigest() != settings.get("stats_sha256"):
        raise ValueError("State stats_sha256 differs from stats_path contents")
    stats = json.loads(content)
    low, high = (np.asarray(stats[k], dtype=np.float32) for k in ("q01", "q99"))
    if (
        low.ndim != 1
        or low.size == 0
        or high.shape != low.shape
        or not np.isfinite(low).all()
        or not np.isfinite(high).all()
        or not (high >= low).all()  # q01 == q99, a constant channel, maps to 0 (state_snapshots, normalization.py)
    ):
        raise ValueError("State quantiles must be finite nonempty [D] vectors with q99 >= q01")
    return low, high
