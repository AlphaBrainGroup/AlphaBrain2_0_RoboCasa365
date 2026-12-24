"""Blend overlapping executable RoboCasa commands at the same control step."""

import math

import numpy as np


CONTINUOUS = (0, 1, 2, 3, 5, 6, 7, 8, 9, 10)
MODE = 4


class TemporalEnsemble:
    def __init__(self, replan_steps, half_life_chunks):
        if not math.isfinite(half_life_chunks) or half_life_chunks <= 0:
            raise ValueError("Temporal ensemble half-life must be positive and finite")
        self.half_life_steps = replan_steps * half_life_chunks
        self.history = []

    def blend(self, step, predictions):
        chunk = np.asarray(predictions, dtype=np.float32)
        if chunk.ndim != 2 or chunk.shape[1] != 12 or not len(chunk) or not np.isfinite(chunk).all():
            raise ValueError("Temporal ensemble requires finite native RoboCasa action chunks")
        if self.history and step <= self.history[-1][0]:
            raise ValueError("Temporal ensemble control steps must be strictly increasing")
        self.history = [(start, old) for start, old in self.history if start + len(old) > step]
        # Only mix commands expressed in the same controller mode, at the same absolute step.
        sums = chunk[:, CONTINUOUS].copy()
        weights = np.ones(len(chunk), dtype=np.float32)
        for start, old in self.history:
            offset = step - start
            overlap = min(len(chunk), len(old) - offset)
            rows = old[offset:offset + overlap]
            weight = np.exp2(-offset / self.half_life_steps)
            compatible = (rows[:, MODE] == chunk[:overlap, MODE]).astype(np.float32) * weight
            sums[:overlap] += rows[:, CONTINUOUS] * compatible[:, None]
            weights[:overlap] += compatible
        self.history.append((step, chunk.copy()))
        result = chunk.copy()
        result[:, CONTINUOUS] = sums / weights[:, None]
        return result
