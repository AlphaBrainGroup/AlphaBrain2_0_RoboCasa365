"""Capture spawned worker stderr and turn process/pipe failures into bounded diagnostics.

Inputs are a worker callable, its arguments and process metadata; outputs are per-launch
stderr files and RuntimeErrors containing episode identity, exit status and a log tail.
"""

import faulthandler
import os
import signal
import sys
import traceback
from pathlib import Path


def logged_worker(target, stderr_path, *args):
    """Capture Python and native stderr before importing a simulator in the worker."""
    with open(stderr_path, "ab", buffering=0) as stream:
        os.dup2(stream.fileno(), 2)
        sys.stderr = open(2, "w", buffering=1, closefd=False, encoding="utf-8", errors="replace")
        faulthandler.enable(file=sys.stderr, all_threads=True)
        try:
            target(*args)
        except BaseException:
            traceback.print_exc()
            raise
        finally:
            sys.stderr.flush()
            faulthandler.disable()


def worker_failure(worker, reason):
    """Observe natural exit before cleanup; never attribute a cleanup kill to the failure."""
    process = worker["process"]
    process.join(timeout=1)
    code = process.exitcode
    status = f"exitcode={code}"
    if code is None:
        status += " (still running after pipe/error notification)"
    elif code < 0:
        try:
            status += f" signal={signal.Signals(-code).name}"
        except ValueError:
            status += f" signal={-code}"
    path = Path(worker["stderr"])
    try:
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - 8192))
            tail = stream.read().decode("utf-8", errors="replace")
    except OSError as error:
        tail = f"<stderr unavailable: {error}>"
    episode = worker["episode"]["episode_id"]
    return RuntimeError(
        f"worker={worker['index']} pid={process.pid} episode={episode} {status}: {reason}; "
        f"stderr={path}\nstderr tail (last 8192 bytes):\n{tail}"
    )
