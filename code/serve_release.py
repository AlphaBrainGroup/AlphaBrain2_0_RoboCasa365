"""Single-GPU serving with per-batch memory sampling and optional idle-cache release."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


def main():
    import torch
    limit_mib = os.environ.get('V2_EVAL_MEMORY_LIMIT_MIB')
    if limit_mib:
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, int(limit_mib) * 1024**2 / total), 0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    from alphamodel.model.modules.vlm.qwen_vl import QwenVLInterface
    from deployment.model_server.tools.batch_executor import BatchExecutor
    from scripts.v2.infer.batch_policy import BatchPolicy
    from deployment.model_server.server_policy import main as serve, build_argparser

    if os.environ.get('EVAL_IMAGES_ON_DEVICE') == '1':
        QwenVLInterface.images_on_device = True
    images_on_device = QwenVLInterface.images_on_device
    torch_threads = torch.get_num_threads()
    release = os.environ.get('EVAL_RELEASE_CACHE', '1') == '1'
    output = Path(os.environ['EVAL_MEMORY_LOG'])
    output.parent.mkdir(parents=True, exist_ok=True)
    batches = 0
    trace_history = os.environ.get('RC_TRACE_HISTORY') == '1'
    history_trace = []

    def record(phase, peak_allocated, peak_reserved, started, frames=()):
        before = {'allocated_bytes': torch.cuda.memory_allocated(),
                  'reserved_bytes': torch.cuda.memory_reserved()}
        if release:
            torch.cuda.empty_cache()
        row = {'phase': phase, 'unix_time': time.time(), 'batch': batches,
               'release_cache': release, 'peak_allocated_bytes': peak_allocated,
               'images_on_device': images_on_device, 'torch_threads': torch_threads,
               'peak_reserved_bytes': peak_reserved, 'before_release': before,
               'after_release': {'allocated_bytes': torch.cuda.memory_allocated(),
                                 'reserved_bytes': torch.cuda.memory_reserved()},
               'seconds_including_release': time.monotonic() - started}
        if trace_history:
            row.update(control_frames=list(frames), qwen=history_trace[:])
            history_trace.clear()
        with output.open('a') as stream:
            stream.write(json.dumps(row) + '\n')

    original_execute, original_warmup = BatchExecutor._execute, BatchPolicy.warmup
    if trace_history:
        original_inputs = QwenVLInterface.build_inputs

        def build_inputs(self, *args, **kwargs):
            inputs = original_inputs(self, *args, **kwargs)
            grids = {key: inputs[key].tolist() for key in ('image_grid_thw', 'video_grid_thw') if key in inputs}
            merge = self.processor.image_processor.merge_size ** 2
            history_trace.append({**grids, 'visual_tokens': sum(
                time_steps * height * width // merge for grid in grids.values()
                for time_steps, height, width in grid)})
            return inputs

        QwenVLInterface.build_inputs = build_inputs

    def execute(self, requests):
        nonlocal batches
        batches += 1
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        # The original frame and its payload/output locals are gone before cache release.
        with torch.inference_mode():
            result = original_execute(self, requests)
        torch.cuda.synchronize()
        frames = []
        if trace_history:
            for request in requests:
                for example in request.payload["examples"]:
                    history = example["observation_history"]
                    sparse = history.get("sparse", {})
                    frames.append({"near": history["frame_index"].tolist(), "sparse": sparse.get("frame_index", []),
                                   "camera": sparse.get("camera"), "episode_start": example.get("episode_start", False)})
        record('batch', torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), started, frames)
        return result

    def warmup(self, size):
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        with torch.inference_mode():
            result = original_warmup(self, size)
        torch.cuda.synchronize()
        record('warmup', torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(), started)
        return result

    BatchExecutor._execute, BatchPolicy.warmup = execute, warmup
    serve(build_argparser().parse_args())


if __name__ == '__main__':
    main()
