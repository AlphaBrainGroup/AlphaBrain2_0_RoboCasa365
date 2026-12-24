"""Capture the Qwen language model for batch-one CUDA inference, with optional graphed vision during packing.

Inputs are packed HF inputs; outputs are independent, unpadded per-layer states [1, L, D]. The temporary forward
stub only extracts language inputs. Synchronization-removing method replacements exist only during warmup and
capture, then are restored even on failure; replay executes no Python. This targets transformers 4.57 Qwen3-VL
and 5.3 Qwen3.5 internals and fails explicitly if a replacement target is missing.

Each (sequence bucket, visual token count) retains static embeddings, positions, visual features/indices and
(num_layers + 1) hidden states. Hidden states alone cost (num_layers + 1) * bucket * D * element_size bytes;
graphs share one CUDA allocation pool, whose workspace high-water mark adds to this storage. Right padding is
causally invisible but changes floating-point numerics.
Keep weights, dtype and device fixed after capture and serialize calls on one CUDA stream. This module does not
schedule concurrent calls or support KV-cache decoding; optional vision capture belongs to GraphedVision.
"""

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import torch
import transformers
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithPast

# The eager full-model call (QwenVLInterface.forward) defines the hidden-state contract. Its last element is the
# final decoder layer's pre-norm output in transformers 4.x and the normed last_hidden_state in 5.x.
_TRANSFORMERS_MAJOR = int(transformers.__version__.split(".")[0])
_LAST_STATE_IS_PRE_NORM = _TRANSFORMERS_MAJOR < 5
# Qwen3-VL deepstack injects in place in 4.x (the recorded layer output includes it) and on a clone in 5.x.
_DEEPSTACK_IN_PLACE = _TRANSFORMERS_MAJOR < 5

if TYPE_CHECKING:
    from alphamodel.model.modules.vlm.graphed_vision import GraphedVision
    from alphamodel.model.modules.vlm.qwen_vl import QwenVLInterface


@contextmanager
def _replace_method(module: nn.Module, name: str, replacement: Callable) -> Iterator[None]:
    """Restore the original instance attribute, or remove the temporary shadow of a class method."""
    if not callable(getattr(module, name, None)):
        raise ValueError(f"CUDA graph capture requires language_model.{name}; the transformers implementation has changed")
    had_instance_value = name in vars(module)
    original = vars(module).get(name)
    setattr(module, name, replacement)
    try:
        yield
    finally:
        if had_instance_value:
            setattr(module, name, original)
        else:
            delattr(module, name)


@contextmanager
def _preserve_forward_methods(module: nn.Module) -> Iterator[None]:
    """Clean up HF hidden-state recording wrappers even when a decoder or vision layer raises."""
    # transformers 4.57 check_model_inputs temporarily wraps descendant forwards without a finally block.
    originals = [(child, "forward" in vars(child), vars(child).get("forward")) for child in module.modules()]
    try:
        yield
    finally:
        for child, had_instance_value, original in originals:
            if had_instance_value:
                child.forward = original
            elif "forward" in vars(child):
                del child.forward


@dataclass
class _CapturedGraph:
    """Own one graph together with the static input and output storage used by its kernels."""

    graph: torch.cuda.CUDAGraph
    kwargs: dict[str, Any]
    visual_index: torch.Tensor
    hidden_states: tuple[torch.Tensor, ...]


class GraphedLanguageModel:
    """Cache a language-model graph per padded length and visual token count.

    Components:
        interface: existing Qwen wrapper, referenced without registering duplicate parameters.
        language_model: HF decoder whose inputs are extracted from the eager multimodal forward.
        vision: optional vision graph used only while extracting the decoder inputs.
        _graphs: lazily captured graphs and their static buffers, sharing one CUDA memory pool.
    """

    def __init__(self, interface: "QwenVLInterface", buckets: list[int], vision: "GraphedVision | None" = None) -> None:
        if (
            not buckets
            or any(type(size) is not int or size <= 0 for size in buckets)
            or any(left >= right for left, right in pairwise(buckets))
        ):
            raise ValueError(f"sequence buckets must be strictly increasing positive integers, got {buckets!r}")
        self.interface = interface
        self.buckets = tuple(buckets)
        if not hasattr(interface.model.model, "language_model"):
            raise ValueError("CUDA graph capture requires model.model.language_model; the transformers implementation has changed")
        self.language_model = interface.model.model.language_model
        self.vision = vision
        target = "_deepstack_process" if interface.family == "qwen3_vl" else "_update_linear_attn_mask"
        for name in ("forward", target):
            if not callable(getattr(self.language_model, name, None)):
                raise ValueError(f"CUDA graph capture requires language_model.{name}; the transformers implementation has changed")
        self._graphs: dict[tuple[int, int], _CapturedGraph] = {}
        self._pool = None

    @torch.inference_mode()
    def __call__(self, inputs: Mapping[str, Any]) -> tuple[torch.Tensor, ...]:
        """Replay a language model using the smallest bucket that contains the input.

        Args:
            inputs: HF packed CUDA inputs, batch one, with no masked tokens or KV cache.

        Returns:
            num_layers + 1 independent tensors [1, L, D_vlm], including embedding output at index zero.
        """
        # Step 1: reject unsupported inference inputs before running the vision tower.
        self._validate_inputs(inputs)
        kwargs = self._extract_inputs(inputs)
        length = kwargs["inputs_embeds"].shape[1]
        if length > self.buckets[-1]:
            raise ValueError(f"sequence length {length} exceeds maximum bucket {self.buckets[-1]}")
        bucket = next(size for size in self.buckets if size >= length)

        # Step 2: compute dynamic visual indices outside capture, then select or create the graph.
        visual_mask = kwargs.get("visual_pos_masks")
        if self.interface.family == "qwen3_5":
            # Qwen3.5 merges vision before the decoder and does not forward a visual mask.
            config = self.interface.model.config
            ids = inputs["input_ids"]
            visual_mask = (ids == config.image_token_id) | (ids == config.video_token_id)
        visual_index = torch.empty(0, device=kwargs["inputs_embeds"].device, dtype=torch.long)
        if visual_mask is not None:
            visual_index = visual_mask.reshape(-1).nonzero().squeeze(1)  # [N_vis]; batch one, right padding only.
        # transformers 5 passes position_ids=None for text-only inputs and the decoder counts 0..L_b-1 itself, which
        # matches the unpadded positions on every real token. Within one process the visual count decides this case.
        key = (bucket, visual_index.numel())
        if key not in self._graphs:
            self._graphs[key] = self._capture(kwargs, bucket, visual_index)
        captured = self._graphs[key]

        # Step 3: refresh static inputs, clearing padding left over from any longer previous input.
        self._copy_inputs(kwargs, visual_index, captured.kwargs, captured.visual_index)

        # Step 4: replay in inference mode and separate outputs from shared graph storage.
        captured.graph.replay()
        return tuple(hidden[:, :length].clone() for hidden in captured.hidden_states)  # each [1, L, D_vlm]

    def _validate_inputs(self, inputs: Mapping[str, Any]) -> None:
        if self.interface.training:
            raise ValueError("GraphedLanguageModel is inference-only; call interface.eval() first")
        ids = inputs["input_ids"]
        if ids.shape[0] != 1:
            raise ValueError(f"GraphedLanguageModel requires batch size 1, got {ids.shape[0]}")
        if ids.device.type != "cuda" or next(self.language_model.parameters()).device != ids.device:
            raise ValueError("GraphedLanguageModel requires inputs and language model on the same CUDA device")
        if ids.shape[1] == 0:
            raise ValueError("GraphedLanguageModel requires a nonempty sequence")
        mask = inputs.get("attention_mask")
        if mask is not None and (mask.ndim != 2 or not bool(torch.all(mask == 1))):
            raise ValueError("GraphedLanguageModel requires an unpadded input with an all-one attention_mask")
        if inputs.get("past_key_values") is not None:
            raise ValueError("GraphedLanguageModel does not support past_key_values")
        if inputs.get("cache_position") is not None or inputs.get("use_cache") is True:
            raise ValueError("GraphedLanguageModel requires cache_position=None and use_cache=False or omitted")

    def _extract_inputs(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        recorded: dict[str, Any] = {}

        # The HF boundary is intentionally variadic: record the decoder's actual keyword call, including flags.
        def record_forward(**kwargs: Any) -> BaseModelOutputWithPast:
            recorded.update(kwargs)
            return BaseModelOutputWithPast(last_hidden_state=kwargs["inputs_embeds"])

        # HF 4.57 / 5.3 run vision before the decoder; restore forward when extraction finishes or fails.
        vision_forward = (
            _replace_method(self.vision.visual, "forward", self.vision) if self.vision is not None else nullcontext()
        )
        with (
            _preserve_forward_methods(self.interface.model),
            _replace_method(self.language_model, "forward", record_forward),
            vision_forward,
        ):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                self.interface.model(**inputs, output_hidden_states=True, return_dict=True)
        return recorded

    @contextmanager
    def _capture_replacements(self, visual_index: torch.Tensor) -> Iterator[None]:
        if self.interface.family == "qwen3_5":

            def no_linear_mask(attention_mask: torch.Tensor | None, cache_position: torch.Tensor | None) -> None:
                # transformers 5.3 inspects torch.all(mask) and cache_position[0] on the CPU; neither is needed.
                return None

            with _replace_method(self.language_model, "_update_linear_attn_mask", no_linear_mask):
                yield
        else:

            def deepstack(
                hidden_states: torch.Tensor, visual_pos_masks: torch.Tensor, visual_embeds: torch.Tensor
            ) -> torch.Tensor:
                # transformers 4.57 boolean indexing synchronizes to discover the selected size during capture.
                if not _DEEPSTACK_IN_PLACE:
                    hidden_states = hidden_states.clone()  # mirror 5.x, which leaves the recorded output untouched
                flat = hidden_states.view(-1, hidden_states.shape[-1])  # [L_b, D_vlm], batch one.
                flat.index_add_(0, visual_index, visual_embeds.to(hidden_states.device, hidden_states.dtype))
                return hidden_states

            with _replace_method(self.language_model, "_deepstack_process", deepstack):
                yield

    def _copy_inputs(
        self,
        kwargs: dict[str, Any],
        visual_index: torch.Tensor,
        static: dict[str, Any],
        static_visual_index: torch.Tensor,
    ) -> None:
        embeds = kwargs["inputs_embeds"]
        if embeds.device != static["inputs_embeds"].device or embeds.dtype != static["inputs_embeds"].dtype:
            raise ValueError("language input device/dtype differs from the captured graph")
        length = embeds.shape[1]
        static["inputs_embeds"].zero_()
        static["inputs_embeds"][:, :length].copy_(embeds)  # [1, L_b, D_vlm]
        positions = kwargs["position_ids"]
        if positions is not None:
            static["position_ids"][..., :length].copy_(positions)  # [R, 1, L], R rotary rows
            tail_length = static["position_ids"].shape[-1] - length
            increments = torch.arange(1, tail_length + 1, device=positions.device, dtype=positions.dtype)
            static["position_ids"][..., length:].copy_(positions[..., -1:] + increments)
        static_visual_index.copy_(visual_index)
        if self.interface.family == "qwen3_vl":
            static["visual_pos_masks"].zero_()
            if kwargs.get("visual_pos_masks") is not None:
                static["visual_pos_masks"][:, :length].copy_(kwargs["visual_pos_masks"])
            visual_embeds = kwargs.get("deepstack_visual_embeds")
            if visual_embeds is not None:
                for source, target in zip(visual_embeds, static["deepstack_visual_embeds"], strict=True):
                    target.copy_(source)  # [N_vis, D_vlm] for each injection layer.

    def _capture(self, kwargs: dict[str, Any], bucket: int, visual_index: torch.Tensor) -> _CapturedGraph:
        # Step 1: allocate stable inputs and disable masks/caches for causal, right-padded inference.
        embeds, positions = kwargs["inputs_embeds"], kwargs["position_ids"]
        static = {
            "input_ids": None,
            "inputs_embeds": embeds.new_zeros(1, bucket, embeds.shape[-1]),
            "position_ids": None if positions is None else positions.new_empty(*positions.shape[:-1], bucket),
            "attention_mask": None,
            "past_key_values": None,
            "cache_position": None,
            "output_hidden_states": True,
            "return_dict": True,
        }
        if self.interface.family == "qwen3_vl":
            static["visual_pos_masks"] = torch.zeros((1, bucket), device=embeds.device, dtype=torch.bool)
            visual_embeds = kwargs.get("deepstack_visual_embeds")
            static["deepstack_visual_embeds"] = None if visual_embeds is None else [t.clone() for t in visual_embeds]
        static_visual_index = visual_index.clone()
        self._copy_inputs(kwargs, visual_index, static, static_visual_index)

        # Step 2: warm up three times on a side stream with the same temporary replacements as capture.
        with (
            torch.cuda.device(embeds.device),
            _preserve_forward_methods(self.language_model),
            self._capture_replacements(static_visual_index),
        ):
            if self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()
            caller_stream = torch.cuda.current_stream()
            capture_stream = torch.cuda.Stream()
            capture_stream.wait_stream(caller_stream)
            with torch.cuda.stream(capture_stream), torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(3):
                    self.language_model(**static)
            caller_stream.wait_stream(capture_stream)

            # Step 3: retain every layer's output and restore HF methods before returning to the caller.
            # use_cache keeps the model default, as in the eager call: in transformers 4.57 use_cache=False makes
            # Qwen3-VL build an explicit causal mask and drift from the eager result.
            last_layer: dict[str, torch.Tensor] = {}
            hook = self.language_model.layers[-1].register_forward_hook(
                lambda _m, _a, output: last_layer.update(state=output[0] if isinstance(output, tuple) else output)
            )
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph, pool=self._pool, stream=capture_stream):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        hidden_states = self.language_model(**static).hidden_states
            finally:
                hook.remove()
            caller_stream.wait_stream(capture_stream)
        if _LAST_STATE_IS_PRE_NORM:
            hidden_states = (*hidden_states[:-1], last_layer["state"])  # match the eager full-model contract
        return _CapturedGraph(graph, static, static_visual_index, hidden_states)
