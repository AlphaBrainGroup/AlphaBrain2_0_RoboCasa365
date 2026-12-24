"""Replay the action head's full sampling loop with bucketed CUDA graphs, for inference only.

Inputs are TaskContext and optional FastTokens; outputs are independent action tensors [B, H, A]. Each
(batch size, context bucket) owns static context, mask, fast-token, noise and output buffers until this sampler
is released. Each graph retains its CUDA allocation pool, so memory use grows with bucket size and graph count.
The head must stay in eval mode with fixed parameters, device and sampling settings after capture. Callers must
serialize calls on one CUDA stream; this class does not schedule concurrent inference or manage execution memory.
"""

from dataclasses import dataclass
from itertools import pairwise

import torch

from alphamodel.model.interfaces import FastTokens, TaskContext
from alphamodel.model.modules.action_model.layerwise_fm_head import LayerwiseFlowMatchingHead


@dataclass
class _CapturedGraph:
    """Keep one graph and every tensor whose address its kernels use alive together."""

    graph: torch.cuda.CUDAGraph
    context: TaskContext
    fast_tokens: FastTokens | None
    noise: torch.Tensor
    output: torch.Tensor


class GraphedSampler:
    """Cache an inference sampling graph per batch size and padded context length.

    Components:
        head: existing action head, referenced without registering a second set of model parameters.
        buckets: strictly increasing context lengths in tokens.
        _graphs: captured graphs and their static input/output storage, created lazily on CUDA.
    """

    def __init__(self, head: LayerwiseFlowMatchingHead, buckets: list[int]) -> None:
        if (
            not buckets
            or any(type(size) is not int or size <= 0 for size in buckets)
            or any(left >= right for left, right in pairwise(buckets))
        ):
            raise ValueError(f"context buckets must be strictly increasing positive integers, got {buckets!r}")
        self.head = head
        self.buckets = tuple(buckets)
        self._graphs: dict[tuple[int, int], _CapturedGraph] = {}

    @torch.inference_mode()
    def __call__(self, context: TaskContext, fast_tokens: FastTokens | None = None) -> torch.Tensor:
        """Sample fresh normalized actions using the smallest bucket that fits the context.

        Args:
            context: CUDA layer features [B, L, D_e] and boolean attention mask [B, L].
            fast_tokens: Optional CUDA tokens [B, K, D_e] and validity/type/time metadata.

        Returns:
            Independent normalized actions [B, H, A], with the same dtype semantics as head.sample.
        """
        # Step 1: validate external tensors and select the smallest fitting bucket.
        self._validate_inputs(context, fast_tokens)
        batch, length = context.attention_mask.shape
        if length > self.buckets[-1]:
            raise ValueError(f"context length {length} exceeds maximum bucket {self.buckets[-1]}")
        bucket = next(size for size in self.buckets if size >= length)
        key = (batch, bucket)

        # Step 2: capture once; subsequent calls must match the captured tensor layout.
        if key not in self._graphs:
            self._graphs[key] = self._capture(context, fast_tokens, bucket)
        captured = self._graphs[key]
        self._validate_capture(context, fast_tokens, captured)

        # Step 3: refresh all static inputs, including padding left over from a longer previous context.
        self._copy_inputs(context, fast_tokens, captured.context, captured.fast_tokens)
        first_feature = next(feature for feature in context.layer_features if feature is not None)
        noise = torch.randn(
            batch, self.head.action_horizon, self.head.action_dim, device=first_feature.device, dtype=first_feature.dtype
        )  # [B, H, A]; randomness stays outside the graph.
        captured.noise.copy_(noise)

        # Step 4: replay on the caller's stream and detach the result from reusable graph storage.
        captured.graph.replay()
        return captured.output.clone()  # [B, H, A]

    def _validate_inputs(self, context: TaskContext, fast_tokens: FastTokens | None) -> None:
        if self.head.training:
            raise ValueError("GraphedSampler is inference-only; call head.eval() before sampling")
        tensors = [context.attention_mask, *(feature for feature in context.layer_features if feature is not None)]
        if fast_tokens is not None:
            tensors.extend(vars(fast_tokens).values())
        device = context.attention_mask.device
        if device.type != "cuda" or any(tensor.device != device for tensor in tensors):
            raise ValueError("GraphedSampler requires all context and fast-token tensors on the same CUDA device")
        if next(self.head.parameters()).device != device:
            raise ValueError(f"GraphedSampler head and inputs must share CUDA device {device}")
        if context.attention_mask.ndim != 2 or context.attention_mask.dtype != torch.bool:
            raise ValueError("context attention_mask must be bool [B, L]")
        for feature in context.layer_features:
            if feature is not None and (feature.ndim != 3 or feature.shape[:2] != context.attention_mask.shape):
                raise ValueError("context features must be [B, L, D_e] matching attention_mask [B, L]")

    def _validate_capture(self, context: TaskContext, fast_tokens: FastTokens | None, captured: _CapturedGraph) -> None:
        if context.attention_mask.device != captured.context.attention_mask.device:
            raise ValueError("context CUDA device differs from the captured graph")
        if len(context.layer_features) != len(captured.context.layer_features):
            raise ValueError("context layer count differs from the captured graph")
        for feature, static in zip(context.layer_features, captured.context.layer_features, strict=True):
            if (feature is None) != (static is None):
                raise ValueError("context self/cross-attention layout differs from the captured graph")
            if feature is not None and (feature.dtype != static.dtype or feature.shape[-1] != static.shape[-1]):
                raise ValueError(
                    f"context dtype/feature width must match captured {static.dtype}/{static.shape[-1]}, "
                    f"got {feature.dtype}/{feature.shape[-1]}"
                )
        if (fast_tokens is None) != (captured.fast_tokens is None):
            raise ValueError("fast-token presence/shape differs from the captured graph")
        if fast_tokens is not None:
            for name, tensor in vars(fast_tokens).items():
                static = vars(captured.fast_tokens)[name]
                if tensor.shape != static.shape or tensor.dtype != static.dtype:
                    raise ValueError(
                        f"fast-token {name} shape/dtype must match captured {tuple(static.shape)}/{static.dtype}, "
                        f"got {tuple(tensor.shape)}/{tensor.dtype}"
                    )

    def _copy_inputs(
        self,
        context: TaskContext,
        fast_tokens: FastTokens | None,
        static_context: TaskContext,
        static_fast_tokens: FastTokens | None,
    ) -> None:
        length = context.attention_mask.shape[1]
        for feature, static in zip(context.layer_features, static_context.layer_features, strict=True):
            if static is not None:
                static.zero_()
                static[:, :length].copy_(feature)  # [B, L, D_e], with zero padding to L_b.
        static_context.attention_mask.zero_()
        static_context.attention_mask[:, :length].copy_(context.attention_mask)  # [B, L_b], padded keys stay hidden.
        if fast_tokens is not None:
            for name, tensor in vars(fast_tokens).items():
                vars(static_fast_tokens)[name].copy_(tensor)

    def _capture(self, context: TaskContext, fast_tokens: FastTokens | None, bucket: int) -> _CapturedGraph:
        # Step 1: allocate stable inputs on the caller's device and populate them before warmup.
        first_feature = next(feature for feature in context.layer_features if feature is not None)
        batch = first_feature.shape[0]
        static_context = TaskContext(
            layer_features=[
                None if feature is None else feature.new_zeros(batch, bucket, feature.shape[-1])
                for feature in context.layer_features
            ],
            attention_mask=context.attention_mask.new_zeros(batch, bucket),
        )
        static_fast_tokens = None
        if fast_tokens is not None:
            static_fast_tokens = FastTokens(
                tokens=fast_tokens.tokens.clone(),
                token_valid=fast_tokens.token_valid.clone(),
                time_range=fast_tokens.time_range.clone(),
                token_type=fast_tokens.token_type.clone(),
            )
        static_noise = first_feature.new_zeros(batch, self.head.action_horizon, self.head.action_dim)  # [B, H, A]
        self._copy_inputs(context, fast_tokens, static_context, static_fast_tokens)

        # Step 2: warm up libraries/allocators three times off the caller's stream, without consuming random noise.
        with torch.cuda.device(first_feature.device):
            caller_stream = torch.cuda.current_stream()
            capture_stream = torch.cuda.Stream()
            capture_stream.wait_stream(caller_stream)
            with torch.cuda.stream(capture_stream), torch.autocast("cuda", dtype=torch.float32):
                for _ in range(3):
                    self.head.sample(static_context, static_fast_tokens, noise=static_noise)
            caller_stream.wait_stream(capture_stream)

            # Step 3: capture the full Euler loop in the same fp32 autocast context as AlphaVLA.act.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream), torch.autocast("cuda", dtype=torch.float32):
                output = self.head.sample(static_context, static_fast_tokens, noise=static_noise)
            caller_stream.wait_stream(capture_stream)
        return _CapturedGraph(graph, static_context, static_fast_tokens, static_noise, output)
