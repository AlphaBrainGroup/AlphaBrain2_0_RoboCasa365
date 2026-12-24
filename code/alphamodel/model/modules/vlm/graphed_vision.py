"""Capture the Qwen vision tower for CUDA inference only, preserving its original output structure.

Inputs are flattened pixel patches [N_patch, C * T_patch * H_patch * W_patch] and image grids [N_image, 3].
The grid stays on the CPU during forward so HF's grid/cu_seqlens .tolist() calls do not synchronize CUDA.
Position interpolation and rotary tables are computed once on the GPU per grid and substituted only during
warmup/capture. This targets transformers 4.57 Qwen3-VL and 5.3 Qwen3.5 without changing HF source code.

Each graph retains one pixel buffer, two position tables and all output tensors (including deepstack features).
Their storage is the sum of numel * element_size for those tensors; graphs share a vision-only allocation pool
whose workspace high-water mark adds to that storage. Returned clones allocate separate output storage per call.
The tables and graphs are tied to the captured weights: discard this wrapper after changing weights, dtype or
device. Calls must be serialized on one CUDA stream. This module does not handle training or input preprocessing.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from transformers.utils import ModelOutput

from alphamodel.model.modules.vlm.graphed_language_model import _preserve_forward_methods, _replace_method

if TYPE_CHECKING:
    from alphamodel.model.modules.vlm.qwen_vl import QwenVLInterface


def _clone_output(output: Any) -> Any:
    """Copy tensor leaves without depending on ModelOutput's version-specific pytree registration."""
    if isinstance(output, torch.Tensor):
        return output.clone()
    if isinstance(output, ModelOutput):
        return type(output)(**{name: _clone_output(value) for name, value in output.items()})
    if isinstance(output, tuple):
        return tuple(_clone_output(value) for value in output)
    if isinstance(output, list):
        return [_clone_output(value) for value in output]
    return output


@dataclass
class _CapturedVision:
    """Keep the graph's static inputs, cached tables and output storage alive until the graph is discarded."""

    graph: torch.cuda.CUDAGraph
    pixels: torch.Tensor
    position_embeddings: torch.Tensor
    rotary_embeddings: torch.Tensor
    output: Any


class GraphedVision:
    """Cache one vision graph per grid layout, pixel shape and pixel dtype.

    Components:
        interface: existing Qwen wrapper, referenced without registering duplicate parameters.
        visual: HF vision tower, with its original bound forward retained for capture.
        _graphs: static pixel buffers, position tables and outputs sharing a vision-only CUDA pool.
    """

    def __init__(self, interface: "QwenVLInterface") -> None:
        self.interface = interface
        self.visual = interface.model.model.visual
        for name in ("fast_pos_embed_interpolate", "rot_pos_emb"):
            if not callable(getattr(self.visual, name, None)):
                raise ValueError(f"CUDA graph capture requires visual.{name}; the transformers implementation has changed")
        # Extraction temporarily replaces visual.forward; calling the saved method avoids recursion.
        self._forward = self.visual.forward
        self._graphs: dict[tuple, _CapturedVision] = {}  # (grid rows, pixel shape, dtype, sorted forward flags)
        self._pool = None

    @torch.inference_mode()
    def __call__(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor, **forward_kwargs: Any) -> Any:
        """Replay the vision tower with fresh pixels and return independent copies of all output tensors.

        Args:
            pixel_values: CUDA floating-point patches [N_patch, C * T_patch * H_patch * W_patch].
            grid_thw: integer grid sizes [N_image, 3] in temporal, height and width patch units.
            forward_kwargs: flags HF passes to the vision tower (transformers 5.x adds return_dict=True and the
                outer call's output flags). They change the output structure, so they join the cache key and the
                captured call unchanged.

        Returns:
            The original visual.forward structure: merged features and deepstack list for Qwen3-VL,
            or a ModelOutput for Qwen3.5, with every tensor cloned from the captured storage.
        """
        # Step 1: reject unsupported calls at the boundary before allocating or capturing anything.
        if self.interface.training or self.visual.training:
            raise ValueError("GraphedVision is inference-only; call interface.eval() first")
        if pixel_values.device.type != "cuda" or next(self.visual.parameters()).device != pixel_values.device:
            raise ValueError("GraphedVision requires pixels and vision tower on the same CUDA device")
        if any(isinstance(value, torch.Tensor) for value in forward_kwargs.values()):
            raise ValueError(f"GraphedVision accepts only flag keyword arguments, got {sorted(forward_kwargs)}")

        # Step 2: resolve the grid on the CPU once, outside capture, and select its static storage.
        grid_cpu = grid_thw.cpu()  # [N_image, 3]; HF's variable-length bookkeeping stays on the CPU.
        flags = tuple(sorted(forward_kwargs.items()))
        key = (tuple(tuple(row) for row in grid_cpu.tolist()), tuple(pixel_values.shape), pixel_values.dtype, flags)
        if key not in self._graphs:
            self._graphs[key] = self._capture(pixel_values, grid_cpu, forward_kwargs)
        captured = self._graphs[key]

        # Step 3: refresh pixels, replay, and separate every output from shared graph storage.
        captured.pixels.copy_(pixel_values)  # [N_patch, C * T_patch * H_patch * W_patch]
        captured.graph.replay()
        return _clone_output(captured.output)

    def _capture(
        self, pixel_values: torch.Tensor, grid_cpu: torch.Tensor, forward_kwargs: dict[str, Any]
    ) -> _CapturedVision:
        # Step 1: compute weight-dependent position tables on the GPU, as in the eager HF path.
        with torch.cuda.device(pixel_values.device), torch.autocast("cuda", dtype=torch.bfloat16):
            grid_gpu = grid_cpu.to(pixel_values.device)
            position_embeddings = self.visual.fast_pos_embed_interpolate(grid_gpu)  # [N_patch, D_vision]
            rotary_embeddings = self.visual.rot_pos_emb(grid_gpu)  # [N_patch, D_rotary]
            static_pixels = pixel_values.clone()

        def cached_position(grid_thw: torch.Tensor) -> torch.Tensor:
            return position_embeddings

        def cached_rotary(grid_thw: torch.Tensor) -> torch.Tensor:
            return rotary_embeddings

        # Step 2: temporarily bypass grid-dependent GPU work in transformers 4.57 / 5.3, restoring on failure too.
        with (
            torch.cuda.device(pixel_values.device),
            _preserve_forward_methods(self.visual),
            _replace_method(self.visual, "fast_pos_embed_interpolate", cached_position),
            _replace_method(self.visual, "rot_pos_emb", cached_rotary),
        ):
            if self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()
            caller_stream = torch.cuda.current_stream()
            capture_stream = torch.cuda.Stream()
            capture_stream.wait_stream(caller_stream)
            with torch.cuda.stream(capture_stream), torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(3):
                    self._forward(static_pixels, grid_thw=grid_cpu, **forward_kwargs)
            caller_stream.wait_stream(capture_stream)

            # Step 3: capture the full tower, retaining the HF tuple/list/ModelOutput structure unchanged.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._pool, stream=capture_stream):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    output = self._forward(static_pixels, grid_thw=grid_cpu, **forward_kwargs)
            caller_stream.wait_stream(capture_stream)
        return _CapturedVision(graph, static_pixels, position_embeddings, rotary_embeddings, output)
