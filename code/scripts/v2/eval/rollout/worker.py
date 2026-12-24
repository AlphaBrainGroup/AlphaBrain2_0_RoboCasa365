"""Spawned worker: one benchmark environment and one websocket client.
"""
import dataclasses
import importlib
import os
import time
import traceback
from pathlib import Path


@dataclasses.dataclass
class Context:
    index: int
    host: str
    port: int
    render_gpu: int
    output: Path
    render_lock: object


def main(connection, benchmark, config, index, host, port, render_gpu, output, render_locks):
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    environment = None
    try:
        module = importlib.import_module(benchmark)
        actual_gpu = module.prepare_worker(render_gpu)
        lock = render_locks[actual_gpu]
        environment = module.Environment(config, Context(index, host, port, actual_gpu, Path(output), lock))
        while True:
            try:
                episode = connection.recv()
            except EOFError:
                break
            if episode is None:
                break
            started = time.monotonic()
            result = environment.run(episode)
            connection.send({**episode, **result, "seconds": time.monotonic() - started,
                             "worker": index, "render_gpu": actual_gpu,
                             "requested_render_gpu": render_gpu, "port": port})
    except BaseException:
        try:
            connection.send({"error": traceback.format_exc(), "worker": index})
        except OSError:
            pass
        raise
    finally:
        if environment is not None:
            environment.close()
        connection.close()
