"""Process-local stage timing; shared by readers and collators."""
from collections import defaultdict
from contextlib import contextmanager
from threading import Lock
import os
import time


_timing_lock = Lock()
_timing_generation = 0
_timing_active = False
_timing_owner_pid = None
_timing_batch_start_ns = 0
_timing_events = defaultdict(list)


def install_lerobot_decode_timer() -> None:
    """Wrap the LeRobot decode call used by DatasetReader in this worker."""
    from lerobot.datasets import dataset_reader

    current = dataset_reader.decode_video_frames
    if getattr(current, "_data_engine_stage_timer", False):
        return

    def timed_decode(*args, **kwargs):
        with measure_stage("video_decode"):
            return current(*args, **kwargs)

    timed_decode._data_engine_stage_timer = True
    dataset_reader.decode_video_frames = timed_decode


def begin_stage_timing() -> None:
    global _timing_active, _timing_batch_start_ns, _timing_events
    global _timing_generation, _timing_owner_pid
    with _timing_lock:
        _timing_generation += 1
        _timing_active = True
        _timing_owner_pid = os.getpid()
        _timing_batch_start_ns = time.perf_counter_ns()
        _timing_events = defaultdict(list)


def _active_timing_generation():
    with _timing_lock:
        if not _timing_active or _timing_owner_pid != os.getpid():
            return None
        return _timing_generation


def record_stage_interval(stage: str, start_ns: int, stop_ns: int, generation=None) -> None:
    if stop_ns < start_ns:
        raise ValueError("Timing interval stops before it starts")
    with _timing_lock:
        if not _timing_active or _timing_owner_pid != os.getpid():
            return
        if generation is not None and generation != _timing_generation:
            return
        _timing_events[stage].append((start_ns, stop_ns))


@contextmanager
def measure_stage(stage: str):
    generation = _active_timing_generation()
    if generation is None:
        yield
        return
    started = time.perf_counter_ns()
    try:
        yield
    finally:
        record_stage_interval(stage, started, time.perf_counter_ns(), generation)


def _interval_union_ns(intervals, lower, upper):
    clipped = sorted(
        (max(lower, start), min(upper, stop))
        for start, stop in intervals if stop > lower and start < upper
    )
    total = 0
    end = lower
    for start, stop in clipped:
        if stop <= end:
            continue
        total += stop - max(start, end)
        end = stop
    return total


def finish_stage_timing() -> dict:
    """Return inclusive timings and an exact exclusive wall-time partition."""
    global _timing_active
    stopped = time.perf_counter_ns()
    with _timing_lock:
        if not _timing_active or _timing_owner_pid != os.getpid():
            return {}
        _timing_active = False
        started = _timing_batch_start_ns
        events = {stage: list(intervals) for stage, intervals in _timing_events.items()}

    inclusive_ns = {
        stage: _interval_union_ns(intervals, started, stopped)
        for stage, intervals in events.items()
    }
    boundaries = {started, stopped}
    for intervals in events.values():
        for start, stop in intervals:
            boundaries.add(max(started, min(stopped, start)))
            boundaries.add(max(started, min(stopped, stop)))
    boundaries = sorted(boundaries)
    exclusive_ns = defaultdict(int)
    priorities = (
        ("cache_lock_wait", "cache_lock_wait"),
        ("cache_lease_wait", "cache_lease_wait"),
        ("cache_fill_wait", "cache_fill_wait"),
        ("cache_slot_wait", "cache_slot_wait"),
        ("cache_eviction", "cache_eviction"),
        ("cache_recovery", "cache_recovery"),
        ("cache_lock_hold", "cache_metadata_other"),
        ("cache_copy_verify", "cache_copy_verify"),
        ("cache_verify", "cache_verify"),
        ("cache_admission", "cache_admission_other"),
        ("video_decode", "video_decode"),
        ("reader_metadata", "reader_metadata"),
        ("reader_tables", "reader_tables"),
        ("reader_init", "reader_init"),
        ("collate_resize", "collate_resize"),
        ("normalization", "normalization"),
        ("collate_total", "collate_other"),
        ("sample_adaptation", "sample_adaptation"),
        ("native_read", "native_read_other"),
    )
    for left, right in zip(boundaries, boundaries[1:]):
        if right <= left:
            continue
        label = "worker_other"
        for stage, candidate in priorities:
            if any(start < right and stop > left for start, stop in events.get(stage, ())):
                label = candidate
                break
        exclusive_ns[label] += right - left

    scale = 1e-9
    result = {
        "worker_total_seconds": (stopped - started) * scale,
        "inclusive_seconds": {
            stage: value * scale for stage, value in sorted(inclusive_ns.items())
        },
        "exclusive_seconds": {
            stage: value * scale for stage, value in sorted(exclusive_ns.items())
        },
        "counts": {stage: len(intervals) for stage, intervals in sorted(events.items())},
        "exclusive_priority": [candidate for _, candidate in priorities] + ["worker_other"],
    }
    # Same-host perf_counter timestamps let the supply probe separate worker
    # completion from parent delivery. Summary construction is timed explicitly:
    # it happens after the original worker_total interval, before IPC begins.
    finished = time.perf_counter_ns()
    result.update(worker_pid=os.getpid(), worker_started_ns=started,
                  worker_finished_ns=finished, summary_seconds=(finished - stopped) * scale)
    return result
