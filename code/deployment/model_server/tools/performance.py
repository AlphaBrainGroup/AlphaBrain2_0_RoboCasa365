"""Bounded, activity-triggered JSON performance logs; no observation contents.

ALPHABRAIN_PERF_INTERVAL_S: summary interval (default 10, 0 disables logging).
ALPHABRAIN_PERF_TRACE=1: additionally log each explicit event with correlation IDs.
Durations use the local monotonic clock. Wall timestamps are for log discovery,
not for subtracting timestamps from different processes/machines.
"""

from collections import Counter, deque
import json
import logging
import math
import os
import socket
import time

logger = logging.getLogger("alphabrain.performance")


class PerformanceLog:
    def __init__(self, component, **identity):
        self.component = component
        self.identity = dict(
            host=socket.gethostname(),
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            egl_device=os.environ.get("MUJOCO_EGL_DEVICE_ID"),
            **identity,
        )
        self.interval = float(os.environ.get("ALPHABRAIN_PERF_INTERVAL_S", "10"))
        if not math.isfinite(self.interval) or self.interval < 0:
            raise ValueError("ALPHABRAIN_PERF_INTERVAL_S must be finite and nonnegative")
        self.trace = os.environ.get("ALPHABRAIN_PERF_TRACE", "0") == "1"
        self.started = time.monotonic()
        self.metrics = {}
        self.counts = Counter()

    def observe(self, **values):
        if not self.interval:
            return
        for key, value in values.items():
            value = float(value)
            row = self.metrics.setdefault(key, [0, 0.0, -math.inf, deque(maxlen=256)])
            row[0] += 1
            row[1] += value
            row[2] = max(row[2], value)
            row[3].append(value)
        if time.monotonic() - self.started >= self.interval:
            self.flush()

    def count(self, name, value=1):
        if self.interval:
            self.counts[name] += value

    def _write(self, event, **fields):
        # AlphaBrain's training imports use disable_existing_loggers=True and a
        # Rich handler that wraps JSON. Keep this explicitly enabled diagnostic
        # stream independent, without changing the application's root logger.
        logger.disabled = False
        if logger.level != logging.INFO:
            logger.setLevel(logging.INFO)
        logger.propagate = False
        owned = [h for h in logger.handlers if getattr(h, "_alphabrain_performance", False)]
        for handler in owned:
            if handler._closed:
                logger.removeHandler(handler)
        if not any(not h._closed for h in owned):
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            handler._alphabrain_performance = True
            logger.addHandler(handler)
        logger.info(
            "PERF %s",
            json.dumps(
                dict(
                    event=event,
                    component=self.component,
                    pid=os.getpid(),
                    wall_time_s=time.time(),
                    **self.identity,
                    **fields,
                ),
                separators=(",", ":"),
            ),
        )

    def event(self, event, **fields):
        if self.interval and self.trace:
            self._write(event, **fields)

    def flush(self):
        if not self.interval or not (self.metrics or self.counts):
            return
        metrics = {}
        for key, (count, total, maximum, recent) in self.metrics.items():
            ordered = sorted(recent)
            metrics[key] = dict(
                count=count,
                total=total,
                mean=total / count,
                max=maximum,
                recent_p95=ordered[math.ceil(0.95 * len(ordered)) - 1],
                recent_count=len(ordered),
            )
        self._write("summary", window_s=time.monotonic() - self.started, counts=dict(self.counts), metrics=metrics)
        self.metrics.clear()
        self.counts.clear()
        self.started = time.monotonic()
