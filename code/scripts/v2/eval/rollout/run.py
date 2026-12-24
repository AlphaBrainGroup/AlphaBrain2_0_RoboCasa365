"""Parallel, resumable episode runner for V2 benchmark modules.
"""

import argparse
import importlib
import json
import multiprocessing as mp
import os
import signal
import sys
import time
import uuid
from collections import Counter, OrderedDict, deque
from multiprocessing.connection import wait
from pathlib import Path

from .diagnostics import logged_worker, worker_failure
from .results import totals, validate_counts
from .worker import main as worker_main

DEFAULT_SEGFAULT_RETRIES = 2


def _clean_mp_context():
    ctx = mp.get_context("forkserver")
    ctx.set_forkserver_preload([])
    return ctx


def _scalar(value):
    text = value.strip()
    if text.lower() in {"null", "none"}:
        return None
    if text.lower() in {"true", "false"}:
        return text.lower() == "true"
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def load_config(path, overrides=()):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("rollout config must be a JSON object")
    return apply_overrides(config, overrides)


def apply_overrides(config, overrides=()):
    config = dict(config)
    for item in overrides:
        key, separator, value = item.partition("=")
        if not separator or not key:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        config[key] = _scalar(value)
    return config


def read_records(path):
    if not path.exists():
        return []
    records = []
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    valid_end = 0
    for index, line in enumerate(lines):
        if not line.strip():
            valid_end += len(line)
            continue
        try:
            records.append(json.loads(line))
        except (json.JSONDecodeError, UnicodeDecodeError):
            if index != len(lines) - 1:
                raise ValueError(f"invalid JSON in {path} line {index + 1}") from None
            path.write_bytes(raw[:valid_end])
            break
        valid_end += len(line)
    if records and raw and not raw.endswith((b"\n", b"\r")):
        path.write_bytes(path.read_bytes() + b"\n")
    return records


def validate_record(record, episode):
    if any(record.get(key) != value for key, value in episode.items()):
        raise ValueError("episodes.jsonl episode metadata does not match the current config")
    if "episode_error" in record and (
        not isinstance(record["episode_error"], str) or not record["episode_error"] or record.get("success") is not False
    ):
        raise ValueError("An errored episode needs a nonempty episode_error and success: false")
    if "error_phase" in record and (
        record["error_phase"] not in {"reset", "execution", "infrastructure"} or "episode_error" not in record
    ):
        raise ValueError("error_phase requires an episode_error and a supported phase")
    if record.get("error_phase") == "infrastructure" and not isinstance(record.get("infrastructure_error"), dict):
        raise ValueError("Infrastructure episode errors require explicit infrastructure_error metadata")
    if "success" in record:
        if type(record["success"]) is not bool or "successes" in record or "trials" in record:
            raise ValueError("A result must contain either success: bool or successes/trials")
    else:
        validate_counts(record.get("successes"), record.get("trials"))
    if type(record.get("steps")) is not int or record["steps"] < 0:
        raise ValueError("A result must contain nonnegative integer steps")


def validate_resume(records, episodes, old_config, config):
    if old_config != config:
        raise ValueError("output contains results for a different config")
    expected = {episode["episode_id"]: episode for episode in episodes}
    seen = [record.get("episode_id") for record in records]
    if any(identifier not in expected for identifier in seen):
        raise ValueError("episodes.jsonl contains an episode_id not present in the current config")
    if len(set(seen)) != len(seen):
        raise ValueError("episodes.jsonl contains duplicate episode_id values")
    for record in records:
        validate_record(record, expected[record["episode_id"]])


class EpisodeQueue:
    def __init__(self, episodes):
        self.groups = OrderedDict()
        for episode in episodes:
            self.groups.setdefault(episode["group"], deque()).append(episode)
        self.active = Counter()

    def __len__(self):
        return sum(len(queue) for queue in self.groups.values())

    def requeue(self, episode):
        self.groups[episode["group"]].appendleft(episode)

    def release(self, group):
        if group is not None:
            self.active[group] -= 1

    def take(self, current_group):
        if current_group is not None and self.groups.get(current_group):
            return self.groups[current_group].popleft()
        remaining = [group for group, queue in self.groups.items() if queue]
        if not remaining:
            return None
        self.release(current_group)
        group = min(remaining, key=lambda item: self.active[item])
        self.active[group] += 1
        return self.groups[group].popleft()


def _save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def stop_workers(workers, grace_seconds=1.0, kill_seconds=None):
    """Notify every owned worker, share one grace period, then kill all survivors."""
    for worker in workers:
        try:
            worker["connection"].send(None)
        except OSError:
            pass
    deadline = time.monotonic() + grace_seconds
    for worker in workers:
        worker["process"].join(timeout=max(0.0, deadline - time.monotonic()))
    for worker in workers:
        if worker["process"].is_alive():
            worker["process"].kill()
    kill_deadline = None if kill_seconds is None else time.monotonic() + kill_seconds
    unreaped = []
    for worker in workers:
        process = worker["process"]
        timeout = None if kill_deadline is None else max(0.0, kill_deadline - time.monotonic())
        process.join(timeout=timeout)
        worker["connection"].close()
        if process.is_alive():
            unreaped.append(worker)
    return unreaped


def run(args):
    if getattr(args, "continue_worker_errors", False):
        from .resilient import run as resilient_run
        return resilient_run(args)
    config = load_config(args.config, args.set)
    if len(args.servers) != len(args.render_gpus):
        raise ValueError("--servers and --render_gpus must have the same length")
    if args.workers_per_server <= 0 or args.episode_timeout_s <= 0:
        raise ValueError("--workers_per_server and --episode_timeout_s must be positive")
    restart_limit = getattr(args, "segfault_retries", DEFAULT_SEGFAULT_RETRIES)
    if type(restart_limit) is not int or not 0 <= restart_limit <= 3:
        raise ValueError("--segfault_retries must be an integer in [0,3]")
    ctx = _clean_mp_context()
    render_locks = {gpu: ctx.Lock() for gpu in {0, *map(int, args.render_gpus)}}
    module = importlib.import_module(config["benchmark"])
    episodes = module.episodes(config)
    if len({episode["episode_id"] for episode in episodes}) != len(episodes):
        raise ValueError("benchmark returned duplicate episode_id values")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    records_path = output / "episodes.jsonl"
    if config_path.exists():
        old = json.loads(config_path.read_text(encoding="utf-8"))
        if old != config:
            raise ValueError("output contains results for a different config")
    elif records_path.exists():
        raise ValueError("episodes.jsonl exists without config.json; use a new output directory")
    else:
        _save(config_path, config)
    records = read_records(records_path)
    if any(record.get("infrastructure_error") is not None for record in records):
        raise ValueError("Resuming infrastructure terminal records requires --continue_worker_errors")
    validate_resume(records, episodes, config, config)
    retry = getattr(module, "retry_episode", lambda record: False)
    retained = [record for record in records if not retry(record)]
    if len(retained) != len(records):
        temporary = records_path.with_suffix(".jsonl.tmp")
        temporary.write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in retained), encoding="utf-8"
        )
        temporary.replace(records_path)
        records = retained
    done = {record["episode_id"] for record in records}
    queue = EpisodeQueue([episode for episode in episodes if episode["episode_id"] not in done])
    workers = []
    log_directory = output / "workers"
    log_directory.mkdir(exist_ok=True)
    launch_id = uuid.uuid4().hex
    crash_counts = Counter()

    def spawn_worker(index, server, gpu, generation=0):
        host, port = server.rsplit(":", 1)
        parent, child = ctx.Pipe()
        suffix = "" if generation == 0 else f"-restart-{generation}"
        stderr_path = log_directory / f"{launch_id}-worker-{index}{suffix}.stderr.log"
        process = ctx.Process(
            target=logged_worker,
            args=(worker_main, str(stderr_path), child, config["benchmark"], config, index,
                  host, int(port), int(gpu), str(output), render_locks),
            daemon=True,
        )
        process.start()
        child.close()
        return {"connection": parent, "process": process, "group": None, "episode": None,
                "index": index, "stderr": stderr_path, "server": server, "gpu": gpu,
                "generation": generation}

    def retry_segfault(worker):
        """Replay only an unrecorded episode after a bounded native crash."""
        process = worker["process"]
        process.join(timeout=1)
        episode = worker["episode"]
        identifier = episode["episode_id"]
        if process.exitcode != -signal.SIGSEGV or crash_counts[identifier] >= restart_limit:
            return False
        crash_counts[identifier] += 1
        event = {"episode_id": identifier, "worker": worker["index"], "pid": process.pid,
                 "exitcode": process.exitcode, "attempt": crash_counts[identifier],
                 "stderr": str(worker["stderr"]), "unix_time": time.time()}
        with (output / "worker_restarts.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event) + "\n")
        print("WORKER_SIGSEGV_RETRY", json.dumps(event), flush=True)
        worker["connection"].close()
        group = worker["group"]
        replacement = spawn_worker(worker["index"], worker["server"], worker["gpu"], worker["generation"] + 1)
        worker.clear()
        worker.update(replacement)
        worker.update(group=group, episode=episode, sent=time.monotonic())
        worker["connection"].send(episode)
        return True

    try:
        for _ in range(args.workers_per_server):
            for server, gpu in zip(args.servers, args.render_gpus, strict=False):
                if len(workers) >= len(queue):
                    break
                workers.append(spawn_worker(len(workers), server, gpu))

        def dispatch(worker):
            episode = queue.take(worker["group"])
            if episode is not None:
                worker["group"] = episode["group"]
                worker["episode"] = episode
                worker["sent"] = time.monotonic()
                try:
                    worker["connection"].send(episode)
                except OSError as error:
                    raise worker_failure(worker, "pipe closed during dispatch") from error

        for worker in workers:
            dispatch(worker)
        with records_path.open("a", encoding="utf-8") as stream:
            while any(worker["episode"] is not None for worker in workers):
                now = time.monotonic()
                for worker in workers:
                    if (
                        worker["episode"] is not None
                        and not worker["process"].is_alive()
                        and not worker["connection"].poll()
                    ):
                        if retry_segfault(worker):
                            continue
                        raise worker_failure(worker, "exited without a record")
                    if worker["episode"] is not None and now - worker["sent"] > args.episode_timeout_s:
                        raise TimeoutError(f"episode {worker['episode']['episode_id']} exceeded timeout")
                active = {worker["connection"]: worker for worker in workers if worker["episode"] is not None}
                ready = wait(list(active), timeout=0.2)
                if not ready:
                    continue
                for connection in ready:
                    worker = active[connection]
                    try:
                        record = connection.recv()
                    except (EOFError, OSError) as error:
                        if retry_segfault(worker):
                            continue
                        raise worker_failure(worker, "pipe closed without a record") from error
                    if "error" in record:
                        raise worker_failure(worker, record["error"])
                    validate_record(record, worker["episode"])
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    stream.flush()
                    records.append(record)
                    worker["episode"] = None
                    dispatch(worker)
    finally:
        stop_workers(workers)
    summary = module.summarize(records)
    counted = totals(records)
    if any(summary[key] != counted[key] for key in ("successes", "trials")):
        raise ValueError("Benchmark summary disagrees with recorded successes/trials")
    summary = {
        **summary,
        "episodes": len(records),
        "complete": summary.get("complete", True) and len(records) == len(episodes),
    }
    _save(output / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--servers", nargs="+", required=True)
    parser.add_argument("--render_gpus", nargs="+", type=int, required=True)
    parser.add_argument("--workers_per_server", type=int, default=8)
    parser.add_argument("--episode_timeout_s", type=float, default=3600)
    parser.add_argument("--worker_progress_timeout_s", type=float,
                        help="In resilient mode, retry a worker after this many seconds without benchmark progress.")
    parser.add_argument("--segfault_retries", type=int, default=DEFAULT_SEGFAULT_RETRIES,
                        help="Retry an unrecorded episode after SIGSEGV only (default 2; 0 disables, max 3).")
    parser.add_argument("--continue_worker_errors", action="store_true",
                        help="Isolate episode/worker failures for a parameter sweep; exhausted cases stay explicit errors.")
    parser.add_argument("--episode_retries", type=int, default=2,
                        help="Retries per failed episode in --continue_worker_errors mode (0..3).")
    parser.add_argument("--retry_infrastructure_errors", action="store_true",
                        help="In sweep mode, replay previously exhausted infrastructure terminal records on resume.")
    parser.add_argument("--set", action="append", default=[])

    def terminate(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    args = parser.parse_args(argv)
    if args.worker_progress_timeout_s is not None and not args.continue_worker_errors:
        parser.error("--worker_progress_timeout_s requires --continue_worker_errors")
    summary = run(args)
    if summary.get("unreaped_worker_pids"):
        # SIGKILL has been sent. Skip multiprocessing's unbounded exit-time
        # join after flushing the completed records and summary.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
