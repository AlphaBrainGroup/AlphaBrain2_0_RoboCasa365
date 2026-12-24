# Adapted from starVLA `starVLA/model/modules/vlm/QWen3.py` and `QWen3_5.py`
# (MIT License, Copyright (c) StarVLA Team). The two near-identical wrappers became one class; the model family is
# an explicit config key instead of a substring of the checkpoint path; the hard-coded `sdpa` override,
# `ignore_mismatched_sizes=True` and the read of the dataset CoT prompt were removed.
"""Qwen VLM wrapper for the slow branch: one interface for Qwen3-VL and Qwen3.5, returning every layer's states.

The wrapper packs chat-template inputs and runs the model. It does not choose layers or project features (the
projector does) and does not know about actions. With text packing on, the owning framework may name the layers
it reads (packed_hidden_layers); packed training calls then scatter back only those. With cache packing on,
the no-grad calls of the frozen-VLM cache (inside cache_calls) pack too and scatter back the layers that scope
names.
"""

import inspect
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext

import torch
import transformers
from packaging.version import Version
from torch import nn
from transformers import AutoProcessor, BatchFeature

from alphamodel.model.modules.action_tokens.vocabulary import extend_qwen_vocabulary
from alphamodel.model.modules.supervised_logits import SupervisedLogits, project_supervised
from alphamodel.model.modules.vlm import qwen3vl_packing, qwen35_packing
from alphamodel.model.modules.vlm.graphed_language_model import GraphedLanguageModel
from alphamodel.model.modules.vlm.graphed_vision import GraphedVision
from alphamodel.model.modules.vlm.qwen35_packing import packed_call

# Qwen3_5ForConditionalGeneration first shipped in transformers 5.2. Both families run on one 5.x install: the
# layerwise reader then sees the same hidden-state contract for either backbone (the last entry is the final
# RMSNorm output, Qwen3-VL DeepStack is added after the recorded layer output; graphed_language_model.py).
MIN_TRANSFORMERS = {"qwen3_5": "5.2"}

# Extra chat-template variables of build_inputs. Qwen3.5's template opens a thinking block after the assistant
# header by default (`<think>\n`); enable_thinking=False renders its non-thinking generation prompt, an empty closed
# block (`<think>\n\n</think>\n\n`), so the action context never ends inside an open thinking block. Qwen3-VL's
# template has no such switch (its processor warns about and ignores the keyword), so it gets none.
CHAT_TEMPLATE_KWARGS = {"qwen3_vl": {}, "qwen3_5": {"enable_thinking": False}}


def require_transformers(family: str, installed: str | None = None) -> None:
    """Fail early, with the reason, when the installed transformers cannot build this Qwen family."""
    minimum = MIN_TRANSFORMERS.get(family)
    installed = transformers.__version__ if installed is None else installed
    if minimum is not None and Version(installed) < Version(minimum):
        raise ImportError(
            f"qwenvl.family={family!r} needs transformers >= {minimum} (Qwen3_5ForConditionalGeneration), "
            f"found {installed}"
        )


def _qwen3_vl_class():
    from transformers import Qwen3VLForConditionalGeneration

    return Qwen3VLForConditionalGeneration


def _qwen3_5_class():
    require_transformers("qwen3_5")
    from transformers import Qwen3_5ForConditionalGeneration

    return Qwen3_5ForConditionalGeneration


_MODEL_CLASSES = {"qwen3_vl": _qwen3_vl_class, "qwen3_5": _qwen3_5_class}

# runtime.vlm_text_packing per family: Qwen3.5 and Qwen3-VL; both arm a call with packed_call.
TEXT_PACKING_INSTALLERS = {
    "qwen3_vl": qwen3vl_packing.install_text_packing,
    "qwen3_5": qwen35_packing.install_text_packing,
}


# forward_supervised (and, for the packed cache calls, forward) input keys, popped before the HF call: host
# copies of attention_mask and input_ids (the visual-token mask of Qwen3-VL DeepStack) for packing
HOST_ATTENTION_MASK = "host_attention_mask"
HOST_INPUT_IDS = "host_input_ids"


def load_qwen_processor(model_path, use_fast=True, *, local_files_only=False):
    kwargs = {"local_files_only": True} if local_files_only else {}
    if use_fast:
        kwargs["use_fast"] = True
    processor = AutoProcessor.from_pretrained(model_path, **kwargs)
    processor.tokenizer.padding_side = "left"
    return processor


def qwen_view_items(views, video_metadata=None, sparse_history=None):
    """Describe still images and already sampled clips in camera order."""
    items = []
    if sparse_history is not None:
        from alphamodel.model.modules.vlm.own_size_images import OWN_SIZE

        items.extend({"type": "image", "image": frame, OWN_SIZE: True}
                     for frame in sparse_history["images"])
    if video_metadata is not None or any(isinstance(v, (tuple, list)) for v in views):
        from alphamodel.model.modules.vlm.paired_video import pair_items

        items.extend(pair_items(views, video_metadata))
    else:
        items.extend({"type": "image", "image": view} for view in views)
    return items

def prepare_chat_inputs(processor, contents, *, device=None, chat_template_kwargs=None,
                        raw_video_patches=False, raw_image_patches=False):
    """Apply the same Qwen template and media preprocessing on a worker or a training rank."""
    from alphamodel.model.modules.vlm.own_size_images import OWN_SIZE, own_size_contents

    image_size = None
    if any(item.get(OWN_SIZE) for content in contents for item in content):
        contents, image_size = own_size_contents(processor.image_processor, contents, device=device)
    messages = [[{"role": "user", "content": content}] for content in contents]
    processor_kwargs = {"padding": True}
    if image_size is not None:
        processor_kwargs["images_kwargs"] = {"size": image_size}
    if raw_image_patches:
        processor_kwargs.setdefault("images_kwargs", {}).update(do_rescale=False, do_normalize=False)
    video_items = [item for content in contents for item in content if item.get("type") == "video"]
    if video_items:
        if any(item.get("video_metadata") is None for item in video_items):
            raise ValueError("Pre-sampled video clips need explicit fps/frame-index metadata")
        processor_kwargs.update(do_sample_frames=False,
                                video_metadata=[dict(item["video_metadata"]) for item in video_items])
    if video_items:
        # Each paired video already has a patch-aligned 256 or 384 pixel edge.
        processor_kwargs["videos_kwargs"] = {"do_resize": False}
    if raw_video_patches:
        processor_kwargs.setdefault("videos_kwargs", {}).update(do_rescale=False, do_normalize=False)
    if device is not None:
        processor_kwargs["device"] = device
    # In Transformers 5.17+, processing kwargs and chat template variables have separate namespaces.
    if "processor_kwargs" in inspect.signature(processor.apply_chat_template).parameters:
        keywords = {"processor_kwargs": processor_kwargs}
    else:
        keywords = processor_kwargs
    return processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        **keywords,
        **(chat_template_kwargs or {}),
    )


class QwenVLInterface(nn.Module):
    """Qwen3-VL / Qwen3.5 backbone.

    Components:
        model: HF `*ForConditionalGeneration` (vision encoder + language model + LM head), bf16
        processor: matching `AutoProcessor`, left padding so every sample ends at the last position
        chat_template_kwargs: extra template variables of every prompt (Qwen3.5: thinking off)
        _graphed_language_model: optional inference-only decoder graphs, outside the registered parameters

    Qwen3.5 checkpoints carry a one-layer multi-token-prediction head (`mtp.*`); Qwen3_5ForConditionalGeneration
    has no such module and drops those tensors at load (`_keys_to_ignore_on_load_unexpected`), so it is neither
    loaded nor trained here.
    """

    text_packing = False  # runtime.vlm_text_packing; a class default, as some callers build the module bare
    cache_packing = False  # runtime.vlm_cache_packing, a class default for the same reason
    images_on_device = False  # runtime.vlm_images_on_device, a class default for the same reason
    # Hidden-state indices (0 = embedding output, j = layer j) a packed training call scatters back; the others come
    # as SkippedHiddenState. Set by the owning framework from what it reads (AlphaVLA._packed_hidden_layers);
    # None scatters back all, and calls that do not pack always return all.
    packed_hidden_layers: tuple[int, ...] | None = None
    # Inside cache_calls: the hidden-state indices the frozen-VLM cache reads; None outside that scope.
    _cache_hidden_layers: tuple[int, ...] | None = None

    def __init__(self, qwenvl_cfg) -> None:
        super().__init__()
        if qwenvl_cfg.family not in _MODEL_CLASSES:
            raise ValueError(f"qwenvl.family must be one of {sorted(_MODEL_CLASSES)}, got {qwenvl_cfg.family!r}")
        self.family = qwenvl_cfg.family
        model_class = _MODEL_CLASSES[qwenvl_cfg.family]()
        self.model = model_class.from_pretrained(
            qwenvl_cfg.base_vlm,
            attn_implementation=qwenvl_cfg.attn_implementation,
            dtype=torch.bfloat16,
        )
        if qwenvl_cfg.gradient_checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.processor = load_qwen_processor(qwenvl_cfg.base_vlm, qwenvl_cfg.use_fast_image_processor)
        self.fast_token_ids: tuple[int, ...] = ()
        turn_end_ids = self.processor.tokenizer.encode("<|im_end|>", add_special_tokens=False)
        if len(turn_end_ids) != 1:
            raise ValueError(f"Qwen turn end '<|im_end|>' must encode to exactly one token, got {turn_end_ids}")
        self.turn_end_id = turn_end_ids[0]
        # Block attention: full-attention layers take an optional mask from their keyword arguments.
        # A keyword, unlike a hook added per call, is stored with gradient-checkpointed calls and so survives the
        # backward recomputation.
        for layer in self._full_attention_layers():
            layer.self_attn.register_forward_pre_hook(_use_attention_override, with_kwargs=True)
        self._graphed_language_model = (
            GraphedLanguageModel(
                self,
                qwenvl_cfg.cuda_graph.sequence_buckets,
                vision=GraphedVision(self) if qwenvl_cfg.cuda_graph.vision else None,
            )
            if qwenvl_cfg.cuda_graph.enabled
            else None
        )

    def enable_fast_tokens(self, vocab_size: int) -> tuple[int, ...]:
        """Extend the tokenizer/model for training-only FAST action tokens."""
        mapping = extend_qwen_vocabulary(self.model, self.processor.tokenizer, vocab_size)
        self.fast_token_ids = tuple(mapping[index] for index in range(vocab_size))
        return self.fast_token_ids

    def enable_text_packing(self, attention: str = "flash_attention_2") -> None:
        """Run gradient-enabled training calls of the language model on packed real tokens.

        Callers keep the [B, L] contract (qwen35_packing for Qwen3.5, qwen3vl_packing for Qwen3-VL); `attention` is
        flash_attention_2 in training ("block_mask" is the sdpa reference of the CPU tests). Raises when packing
        cannot apply.
        """
        self._install_packing(attention, "runtime.vlm_text_packing", shared=self.cache_packing)
        self.text_packing = True

    def enable_cache_packing(self, attention: str = "flash_attention_2") -> None:
        """Run the no-grad calls of the frozen-VLM cache (inside cache_calls) on packed real tokens.

        The same packed language model as enable_text_packing, installed once when both keys are on; training calls
        keep enable_text_packing's rule. Raises when packing cannot apply: a family other than qwen3_5 / qwen3_vl,
        an attention implementation that does not match `attention`, missing kernels, or the inference CUDA graphs
        (qwenvl.cuda_graph.enabled), whose eval-mode calls would replay the padded decoder instead.
        """
        if getattr(self, "_graphed_language_model", None) is not None:
            raise ValueError("runtime.vlm_cache_packing does not support qwenvl.cuda_graph.enabled (padded graphs)")
        self._install_packing(attention, "runtime.vlm_cache_packing", shared=self.text_packing)
        self.cache_packing = True

    def _install_packing(self, attention: str, key: str, shared: bool) -> None:
        """Install the family's packed language model for runtime key `key`; with `shared` (the other packing key
        is on) reuse its installation, which must use the same attention mode."""
        install = TEXT_PACKING_INSTALLERS.get(self.family)
        if install is None:
            raise ValueError(f"{key} supports qwenvl.family {sorted(TEXT_PACKING_INSTALLERS)}, got {self.family!r}")
        language_model = self.model.model.language_model
        installed = language_model.__dict__.get("_text_packing_attention")
        if shared and installed is not None:
            if installed != attention:
                raise ValueError(f"{key} needs packing attention {attention!r}, installed with {installed!r}")
            return
        install(language_model, attention, key=key)

    @contextmanager
    def cache_calls(self, hidden_layers: tuple[int, ...]) -> Iterator[None]:
        """Pack the no-grad calls inside this scope, the frozen-VLM cache's; needs enable_cache_packing.

        Args:
            hidden_layers: the hidden-state indices the cache reads (0 = embedding output, j = layer j); a packed
                call scatters back those and the last state, the others come as SkippedHiddenState.
        """
        if not self.cache_packing:
            raise ValueError("cache_calls needs enable_cache_packing (runtime.vlm_cache_packing)")
        if self._cache_hidden_layers is not None:
            raise ValueError("cache_calls scopes do not nest")
        self._cache_hidden_layers = tuple(int(layer) for layer in hidden_layers)
        try:
            yield
        finally:
            self._cache_hidden_layers = None

    def _packing_scope(
        self,
        inputs: BatchFeature,
        attention_override: torch.Tensor | None = None,
        host_mask: torch.Tensor | None = None,
        host_input_ids: torch.Tensor | None = None,
    ) -> AbstractContextManager:
        """Pack this call when a packing key covers it; else change nothing.

        runtime.vlm_text_packing packs the call when the module trains and gradients are enabled, and scatters back
        packed_hidden_layers. runtime.vlm_cache_packing packs a no-grad call inside cache_calls (the frozen-VLM cache
        of sequence training) and scatters back the layers that scope names. Other no-grad calls (evaluation)
        keep the padded batch. host_mask, a host copy of the call's attention_mask, saves the asynchronous read back
        of a device mask; host_input_ids likewise for the visual-token mask (_visual_token_mask).
        """
        mask = inputs.get("attention_mask")
        cache = self.cache_packing and self._cache_hidden_layers is not None and not torch.is_grad_enabled()
        if not (cache or (self.text_packing and self.training and torch.is_grad_enabled())):
            return nullcontext()
        key = "runtime.vlm_cache_packing" if cache else "runtime.vlm_text_packing"
        if mask is None:
            if cache:  # the cache always builds a padded batch with its mask; a call without one cannot pack
                raise ValueError(f"{key} needs the cache call's attention_mask")
            return nullcontext()
        if attention_override is not None:
            raise ValueError(f"{key} does not support attention_override (block masks)")
        return packed_call(
            self.model.model.language_model,
            mask if host_mask is None else host_mask,
            visual_mask=self._visual_token_mask(inputs, host_input_ids),
            hidden_layers=self._cache_hidden_layers if cache else self.packed_hidden_layers,
        )

    def _visual_token_mask(self, inputs, host_input_ids: torch.Tensor | None) -> torch.Tensor | None:
        """[B, L] bool, True where Qwen3-VL's forward puts visual features: its visual_pos_masks, built the same way.

        HF marks image tokens when the call has pixel_values and video tokens when it has pixel_values_videos
        (Qwen3VLModel.get_placeholder_mask on input_ids). Built on the host from host_input_ids, else on the device
        from input_ids (one comparison, copied back asynchronously with the padding mask). None for Qwen3.5 (no
        DeepStack), a call without visual input or without input_ids, or precomputed encoder outputs; the packed
        call then reads visual_pos_masks on the device.
        """
        if self.family != "qwen3_vl" or inputs.get("mm_encoder_outputs") is not None:
            return None
        ids = host_input_ids if host_input_ids is not None else inputs.get("input_ids")  # [B, L]
        image, video = inputs.get("pixel_values") is not None, inputs.get("pixel_values_videos") is not None
        if ids is None or not (image or video):
            return None
        config = self.model.config
        if image and video:
            return (ids == config.image_token_id) | (ids == config.video_token_id)
        return ids == (config.image_token_id if image else config.video_token_id)

    @property
    def chat_template_kwargs(self) -> dict:
        """Extra chat-template variables of every prompt of this family (CHAT_TEMPLATE_KWARGS)."""
        return dict(CHAT_TEMPLATE_KWARGS[self.family])

    @property
    def image_token_id(self) -> int:
        """Id of the image placeholder token; each image is one run of it in input_ids (action_model.camera_pe)."""
        return self.model.config.image_token_id

    @property
    def hidden_size(self) -> int:
        """Language-model width D_vlm (2560 for both 4B models)."""
        return self.model.config.text_config.hidden_size

    @property
    def num_layers(self) -> int:
        """Number of language-model layers (36 for Qwen3-VL-4B, 32 for Qwen3.5-4B)."""
        return self.model.config.text_config.num_hidden_layers

    # build_inputs(to_device=False) returns host tensors; AlphaVLA then packs training targets on the host.
    builds_host_inputs = True

    def enable_images_on_device(self) -> None:
        """Let build_inputs run the image processor on the model's CUDA device.

        pixel_values then come back on the device even with to_device=False; ids, masks and image grids stay on the
        host. On a CPU model nothing changes.
        """
        self.images_on_device = True

    def normalize_video_patches(self, pixels: torch.Tensor) -> torch.Tensor:
        """Apply Qwen's video transform after moving the Worker's byte patches to the model device."""
        return self._normalize_patches(pixels, self.processor.video_processor)

    def normalize_image_patches(self, pixels: torch.Tensor) -> torch.Tensor:
        """Apply the still-image processor's channel transform to transferred byte patches."""
        return self._normalize_patches(pixels, self.processor.image_processor)

    @staticmethod
    def _normalize_patches(pixels, processor):
        if pixels.dtype != torch.uint8 or pixels.ndim != 2 or pixels.shape[-1] % 3:
            raise ValueError("Expected a matrix of uint8 RGB patches")
        # Qwen3-VL stores each patch as [C, temporal_patch, patch_h, patch_w].
        # Rescale and normalization operate independently on each channel.
        views = pixels.reshape(pixels.shape[0], 3, -1, 1)
        normalized = processor.rescale_and_normalize(
            views, processor.do_rescale, processor.rescale_factor, processor.do_normalize,
            tuple(processor.image_mean), tuple(processor.image_std),
        )
        return normalized.reshape_as(pixels)

    def build_inputs(self, contents: list[list[dict]], to_device: bool = True) -> BatchFeature:
        """Pack B user turns into the Qwen chat template and tokenize them.

        Args:
            contents: per sample, the user-turn items in order, e.g.
                `[{"type": "image", "image": PIL.Image}, ..., {"type": "text", "text": "..."}]`.
            to_device: False keeps the processor's host tensors, for a caller that extends them on the host and
                copies them once (host_transfer.to_device); with images_on_device the pixel_values are already
                on the model's CUDA device.

        Returns:
            `input_ids` / `attention_mask` [B, L] plus the vision tensors, on the model device. Every row ends with
            the generation prompt: `<|im_start|>assistant\n` for Qwen3-VL, followed by the closed empty thinking
            block `<think>\n\n</think>\n\n` for Qwen3.5 (chat_template_kwargs).
        """
        device = None
        if getattr(self, "images_on_device", False) and self.model.device.type == "cuda":  # bare callers too
            device = self.model.device
        inputs = prepare_chat_inputs(
            self.processor, contents, device=device, chat_template_kwargs=self.chat_template_kwargs,
        )
        return inputs.to(self.model.device) if to_device else inputs

    def host_rope_positions(self, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """M-RoPE positions of packed host inputs, exactly as the base model's own forward would build them.

        Args:
            inputs: the final packed inputs on the host, after every answer and FAST segment (their right padding
                takes part in the position compression): `input_ids`, `attention_mask`, `mm_token_type_ids` [B, L]
                and `image_grid_thw` / `video_grid_thw` [N, 3].

        Returns:
            `position_ids` [3, B, L] and `rope_deltas` [B, 1] from the base model's `get_rope_index`, for
            forward_supervised after one copy with the inputs. On the device that per-row loop reads back about
            5 values per row and 4 per image. Empty when the model would not build M-RoPE positions itself (no
            vision grid or no `mm_token_type_ids`), or its transformers has another position route; those inputs
            keep the model's own path.
        """
        base = self.model.model
        rope_index = getattr(base, "get_rope_index", None)
        if rope_index is None or not hasattr(base, "compute_3d_position_ids"):
            return {}
        if "mm_token_type_ids" not in inspect.signature(rope_index).parameters:
            return {}
        image_grid, video_grid = inputs.get("image_grid_thw"), inputs.get("video_grid_thw")
        if inputs.get("input_ids") is None or inputs.get("mm_token_type_ids") is None:
            return {}
        if image_grid is None and video_grid is None:
            return {}
        # The same call and arguments as compute_3d_position_ids without a cache (transformers 5.17 and 5.21).
        position_ids, rope_deltas = rope_index(
            inputs["input_ids"],
            image_grid_thw=image_grid,
            video_grid_thw=video_grid,
            attention_mask=inputs.get("attention_mask"),
            mm_token_type_ids=inputs["mm_token_type_ids"],
        )
        return {"position_ids": position_ids, "rope_deltas": rope_deltas}

    def forward(self, inputs: BatchFeature, attention_override: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
        """Run the VLM and return the hidden states of every layer.

        Args:
            inputs: packed chat inputs with the original [B, L] padding mask and M-RoPE metadata; the frozen-VLM
                cache's packed calls add host_attention_mask and host_input_ids, as for forward_supervised.
            attention_override: optional [B, L, L] bool mask, True for allowed query/key pairs. It replaces the mask
                of every full-attention decoder layer for this call; Qwen3.5 linear layers keep their padding mask.
                Without it the call is Qwen's own causal forward (pure-language co-training batches stay causal).

        Returns:
            `num_layers + 1` tensors [B, L, D_vlm]: index 0 is the embedding output, index j the output of layer j.
        """
        if self._graphed_language_model is not None and not self.training and attention_override is None:
            return self._graphed_language_model(inputs)

        return self._forward_eager(inputs, None, attention_override).hidden_states

    def forward_with_logits(
        self, inputs: BatchFeature, num_logits: int
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        """Return all layer states and the last N vocabulary logits in one eager Qwen call.

        Args:
            inputs: processor inputs [B, L] and vision metadata, with a causal padding mask.
            num_logits: positive number N of final positions to project through the existing LM head.

        Returns:
            num_layers + 1 hidden states [B, L, D_vlm] and logits [B, N, V].
            This teacher-forcing path never uses inference-only CUDA graphs.
        """
        if type(num_logits) is not int or num_logits <= 0:
            raise ValueError(f"num_logits must be a positive integer, got {num_logits!r}")
        outputs = self._forward_eager(inputs, num_logits)
        return outputs.hidden_states, outputs.logits

    def forward_supervised(
        self, inputs: BatchFeature, *labels: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, ...], SupervisedLogits]:
        """Run the HF base model, then project only labeled next-token positions with its existing head.

        Calling the base model avoids the conditional-generation forward's dense vocabulary projection.
        The head is neither copied nor re-registered, so tied input/output parameters keep their ownership.
        Inputs may carry `position_ids` and `rope_deltas` from host_rope_positions: the base model then skips its
        own position pass, and the deltas are kept where that pass would have stored them. They may also carry
        `host_attention_mask`, the host copy of `attention_mask` that packing plans from without reading the
        device back on the host path, and `host_input_ids`, the host copy of `input_ids` that gives
        Qwen3-VL's packed DeepStack positions on the host.
        """
        host_mask, host_ids = None, None
        if "rope_deltas" in inputs or HOST_ATTENTION_MASK in inputs or HOST_INPUT_IDS in inputs:
            inputs = dict(inputs)
            if "rope_deltas" in inputs:
                self.model.model.rope_deltas = inputs.pop("rope_deltas")  # [B, 1]; prefill recomputes it
            host_mask = inputs.pop(HOST_ATTENTION_MASK, None)  # [B, L] on the host
            host_ids = inputs.pop(HOST_INPUT_IDS, None)  # [B, L] on the host
        scope = self._packing_scope(inputs, host_mask=host_mask, host_input_ids=host_ids)
        with scope, torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = self.model.model(**inputs, output_hidden_states=True, return_dict=True)
            logits = project_supervised(outputs.last_hidden_state, self.model.get_output_embeddings(), *labels)
        return outputs.hidden_states, logits

    def _forward_eager(
        self, inputs: BatchFeature, num_logits: int | None, attention_override: torch.Tensor | None = None
    ):
        """Share causal/block-mask inputs, projecting vocabulary rows only when requested."""

        # Step 1: convert the override to the attention backend's mask format.
        override = {}
        if attention_override is not None:
            mask = attention_override[:, None, :, :]  # [B, 1, L, L], True = may attend (sdpa)
            if self.model.config.text_config._attn_implementation == "eager":
                mask = torch.zeros_like(mask, dtype=self.model.dtype).masked_fill(
                    ~mask, torch.finfo(self.model.dtype).min
                )  # additive
            override["attention_override"] = mask

        # Step 2: use the supplied host position encoding when available and keep Qwen's 2D padding mask.
        # Host copies of the mask and ids feed the packing plan.
        host_mask, host_ids = None, None
        if "rope_deltas" in inputs or HOST_ATTENTION_MASK in inputs or HOST_INPUT_IDS in inputs:
            inputs = dict(inputs)
            if "rope_deltas" in inputs:
                self.model.model.rope_deltas = inputs.pop("rope_deltas")
            host_mask = inputs.pop(HOST_ATTENTION_MASK, None)  # [B, L] on the host
            host_ids = inputs.pop(HOST_INPUT_IDS, None)  # [B, L] on the host
        scope = self._packing_scope(inputs, attention_override, host_mask, host_ids)
        with scope, torch.autocast("cuda", dtype=torch.bfloat16):
            if num_logits is None:
                outputs = self.model.model(**inputs, output_hidden_states=True, return_dict=True, **override)
            else:
                outputs = self.model(
                    **inputs, output_hidden_states=True, return_dict=True, logits_to_keep=num_logits, **override
                )
        return outputs

    def _full_attention_layers(self) -> list[nn.Module]:
        """Decoder layers with softmax attention: all of Qwen3-VL, 8 of 32 in Qwen3.5 (the rest are linear)."""
        language_model = self.model.model.language_model
        if self.family == "qwen3_5":
            # The config field is stable across transformers 5.x; the per-layer attribute was renamed in 5.17.
            kinds = language_model.config.layer_types
            return [layer for layer, kind in zip(language_model.layers, kinds, strict=True) if kind == "full_attention"]
        return list(language_model.layers)


def _use_attention_override(module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """Swap in the block mask that `QwenVLInterface.forward` passed down as a keyword; without one, change nothing."""
    override = kwargs.pop("attention_override", None)
    if override is not None:
        kwargs["attention_mask"] = override
    return args, kwargs
