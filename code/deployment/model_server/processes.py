"""Linux process-tree supervision for benchmark children.

The supervisor is intentionally small and standard-library-only.  A benchmark
control process starts one supervisor per policy/rollout child; if the control
process is SIGKILLed, Linux delivers SIGTERM to the supervisor via
``PR_SET_PDEATHSIG``.  The supervisor then kills the child's process group,
including simulator descendants that created their own subprocesses.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

if sys.platform == "linux":
    import fcntl


def _set_parent_death_signal(parent_pid=None, group=None) -> None:
    """Set Linux parent-death handling, retaining the async-eval helper contract."""
    if group is not None:
        os.setpgid(0, group)
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    if libc.prctl(1, signal.SIGTERM) != 0:  # PR_SET_PDEATHSIG
        raise OSError(ctypes.get_errno(), "PR_SET_PDEATHSIG failed")
    if parent_pid is not None and os.getppid() != parent_pid:
        os.kill(os.getpid(), signal.SIGTERM)


def _kill_group(process, grace=30, group=None) -> None:
    """Terminate a process group and reap its leader."""
    pgid = process.pid if group is None else group
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        pass
    finally:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def stop_processes(processes, grace=10):
    """Stop and reap owned supervisors or ordinary children on every platform."""
    for process in reversed(processes):
        if os.name == "posix":
            # The leader can exit before its descendants; still stop the group.
            _kill_group(process, grace=grace)
        elif process.poll() is None:
            process.terminate()
    for process in reversed(processes):
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


@contextmanager
def execution_lock(path):
    """Serialize shared output on Linux; inherited descriptors keep the lock during teardown."""
    if sys.platform != "linux":
        yield None
        return
    with Path(path).open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield stream.fileno()
        # Do not LOCK_UN: supervisors share this open-file description and may still be cleaning up.


def _supervise(command, parent_pid):
    stop_requested = False

    def request_stop(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    _set_parent_death_signal(parent_pid)
    if stop_requested:
        return 128 + signal.SIGTERM
    child = subprocess.Popen(command, start_new_session=True)
    try:
        while child.poll() is None:
            if stop_requested:
                break
            time.sleep(0.1)
        return child.returncode if child.returncode is not None else 128 + signal.SIGTERM
    finally:
        _kill_group(child, grace=2)


def spawn_supervised(
    command, *, cwd, env, stdout, stderr, popen=subprocess.Popen, enabled=None, lock_fd=None
):
    """Start a child with a Linux supervisor, retaining ordinary Popen elsewhere."""
    if enabled is None:
        enabled = sys.platform == "linux"
    options = {"start_new_session": os.name == "posix"}
    if enabled:
        command = [sys.executable, "-m", "deployment.model_server.processes", str(os.getpid()), *command]
        if lock_fd is not None:
            options["pass_fds"] = (lock_fd,)
    return popen(command, cwd=cwd, env=env, stdout=stdout, stderr=stderr, **options)


if __name__ == "__main__":
    raise SystemExit(_supervise(sys.argv[2:], int(sys.argv[1])))
