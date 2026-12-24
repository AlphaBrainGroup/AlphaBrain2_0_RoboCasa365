"""Opt-in, node-local limits for simultaneous RoboCasa EGL initialization.

RC_EGL_INIT_SLOTS=0 (the default) leaves the existing path unchanged. A launcher
may explicitly set a positive slot count and RC_EGL_INIT_LOCK_DIR under /tmp.
Slot files must remain in place: unlinking a held file would split the lock.
Only environment creation and the first reset belong inside this context.
"""
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import time


@contextmanager
def initialization_slot(render_gpu, progress=None):
    slots = int(os.environ.get("RC_EGL_INIT_SLOTS", "0"))
    if slots == 0:
        yield
        return
    if slots < 0:
        raise ValueError("RC_EGL_INIT_SLOTS must be zero or a positive integer")

    sequence = os.environ.get("ROBOCASA_SEQUENCE_ID", "standalone")
    sequence_key = hashlib.sha256(sequence.encode()).hexdigest()[:20]
    root = Path(os.environ.get("RC_EGL_INIT_LOCK_DIR", f"/tmp/rc-egl-init/{sequence_key}")).resolve()
    if not root.is_relative_to(Path("/tmp")):
        raise ValueError("RC_EGL_INIT_LOCK_DIR must be node-local under /tmp")
    gpu = int(render_gpu)
    if gpu < 0:
        raise ValueError("render_gpu must be nonnegative")
    directory = root / f"gpu-{gpu}"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    timeout = float(os.environ.get("RC_EGL_INIT_WAIT_TIMEOUT_S", "900"))
    if timeout <= 0:
        raise ValueError("RC_EGL_INIT_WAIT_TIMEOUT_S must be positive")

    descriptors = []
    acquired = None
    started = time.monotonic()
    try:
        for slot in range(slots):
            descriptors.append(os.open(directory / f"slot-{slot}.lock",
                                       os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600))
        # Do not draw from either random stream used by the scene protocol.
        order = [(os.getpid() + offset) % slots for offset in range(slots)]
        print(f"EGL_INIT_WAIT gpu={gpu} slots={slots} pid={os.getpid()}", flush=True)
        if progress is not None:
            progress("waiting_init_slot")
        while acquired is None:
            for slot in order:
                try:
                    fcntl.flock(descriptors[slot], fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                acquired = slot
                break
            if acquired is None:
                if time.monotonic() - started >= timeout:
                    raise TimeoutError(f"EGL initialization slot wait exceeded {timeout}s on GPU {gpu}")
                time.sleep(0.05)
        entered = time.monotonic()
        print(f"EGL_INIT_ACQUIRED gpu={gpu} slot={acquired} pid={os.getpid()} "
              f"wait_s={entered - started:.3f}", flush=True)
        try:
            if progress is not None:
                progress("resetting")
            yield
        finally:
            fcntl.flock(descriptors[acquired], fcntl.LOCK_UN)
            print(f"EGL_INIT_RELEASED gpu={gpu} slot={acquired} pid={os.getpid()} "
                  f"held_s={time.monotonic() - entered:.3f}", flush=True)
    finally:
        # Kernel releases flock on abrupt process exit as well; no stale-owner
        # PID bookkeeping or lock-file deletion is needed.
        for descriptor in descriptors:
            os.close(descriptor)
