"""Calibrated alarms from the per-chunk denoising acceleration (accel) of a flow-matching policy.

accel (alphamodel/model/modules/action_model/denoise_geometry.py, AlphaVLA.set_denoise_readout) is one number per
action chunk; alone it means nothing. The detector of Rao et al. (arXiv 2607.27933, reference code fm-geometry
fmaccel/detection/cusum.py) turns the stream of an episode into an alarm:

    S_t = max(0, S_{t-1} + (accel_t - mu0 - k)),  S_0 = 0,  k = k_sigma * sigma     alarm at the first S_t > h

mu0, sigma: mean and std of the chunk scores of M held-out successful episodes; h: the ceil((M+1)(1-alpha))-th
smallest of their per-episode CUSUM peaks (split conformal), which bounds the false-alarm rate on future successes
by alpha. Calibration stores those numbers with the per-dim scale of the readout into one JSON
file kept next to the checkpoint (CALIBRATION_FILE); read_calibration loads it and AccelMonitor applies it online.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

SCHEMA = "alphavla.accel_calibration.v1"
CALIBRATION_FILE = "accel_calibration.json"  # next to norm_stats.json in a checkpoint directory


def cusum_peak(stream, mu0: float, k: float) -> float:
    """Peak of the one-sided CUSUM over a whole episode (calibration only; it looks at every chunk)."""
    s = peak = 0.0
    for x in np.asarray(stream, float):
        s = max(0.0, s + (x - mu0 - k))
        peak = max(peak, s)
    return peak


def cusum_alarm(stream, mu0: float, k: float, h: float) -> tuple[int | None, int | None]:
    """(alarm chunk, onset chunk) of the causal CUSUM, or (None, None); onset = the last chunk where S was 0."""
    s, last_zero = 0.0, 0
    for t, x in enumerate(np.asarray(stream, float)):
        s = max(0.0, s + (x - mu0 - k))
        if s == 0.0:
            last_zero = t
        if s > h:
            return t, last_zero
    return None, None


def conformal_height(peaks, alpha: float) -> float:
    """The ceil((M+1)(1-alpha))-th smallest of M success peaks (the largest when M is too small to certify alpha)."""
    peaks = np.sort(np.asarray(peaks, float))
    if peaks.size == 0:
        raise ValueError("conformal_height needs at least one calibration episode")
    rank = math.ceil((peaks.size + 1) * (1.0 - alpha))
    return float(peaks[min(rank, peaks.size) - 1])


def read_calibration(path) -> dict:
    """Load and check an accel calibration file."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("schema") != SCHEMA:
        raise ValueError(f"{path}: not a {SCHEMA} file")
    for name in ("scale", "prefix_steps", "window", "action_dim", "num_inference_steps", "mu0", "sigma", "k", "h"):
        if name not in document:
            raise ValueError(f"{path}: missing {name}")
    if len(document["scale"]) != document["window"] * document["action_dim"]:
        raise ValueError(f"{path}: scale must have window x action_dim entries")
    return document


class AccelMonitor:
    """Online CUSUM of one episode with a calibration's mu0, k and h."""

    def __init__(self, calibration: dict) -> None:
        self.mu0, self.k, self.h = float(calibration["mu0"]), float(calibration["k"]), float(calibration["h"])
        self.reset()

    def reset(self) -> None:
        """Episode start."""
        self.s, self.t, self.alarm, self.onset, self._last_zero = 0.0, 0, None, None, 0

    def update(self, accel: float) -> bool:
        """Add one chunk's accel; True from the chunk the alarm fires on (it stays raised until reset)."""
        self.s = max(0.0, self.s + (float(accel) - self.mu0 - self.k))
        if self.s == 0.0:
            self._last_zero = self.t
        if self.alarm is None and self.s > self.h:
            self.alarm, self.onset = self.t, self._last_zero
        self.t += 1
        return self.alarm is not None
