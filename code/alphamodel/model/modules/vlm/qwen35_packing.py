"""Padding-free Qwen3.5 language model for windowed training (runtime.vlm_text_packing).

The frozen-VLM cache of sequence training arms the same packed calls without gradients (runtime.vlm_cache_packing,
QwenVLInterface.cache_calls).

Responsibility: run the Qwen3.5 decoder layers on one packed sequence of a batch's real tokens while every caller
keeps the padded [B, L] contract.

Inputs (one language-model call, armed by `packed_call` around it): the usual HF keywords inputs_embeds [B, L, D]
(vision features already scattered in), the 2D padding mask [B, L] and the M-RoPE position_ids [P, B, L] (P = 3, or
4 with the text row in front). Calls with images get positions counted over real tokens (get_rope_index); a
text-only call gets none and keeps HF's default, every padded slot counted. The plan is built from the same mask
before the call.
Outputs: the HF output unchanged in form: last_hidden_state [B, L, D] and, when requested, num_layers + 1
hidden_states [B, L, D], every one zero at padding positions. A caller that reads only some of them names their
indices in `packed_call` (hidden_layers); the others are not scattered back and come as SkippedHiddenState
placeholders, which raise on any read.

Inside, the valid tokens (row-major) are gathered into [1, N]; a tail of zero tokens pads N to a multiple of
PACK_MULTIPLE as one extra segment whose outputs are dropped, so compiled code sees fewer shapes. Full attention
runs FlashAttention-2's variable-length kernel (cu_seq_lens_q/k, max_length_q/k); every Gated DeltaNet layer runs
causal-conv1d with seq_idx and fla's chunk_gated_delta_rule with cu_seqlens and cu_seqlens_cpu, so neither the
convolution nor the recurrence crosses a sample boundary. Hugging Face's own DeltaNet forward cannot do this: its
convolution call drops the variable-length keywords (seq_idx stays None) and runs across the whole packed row.
On CPU (tests only) full attention takes a block-diagonal causal mask (attention "block_mask", sdpa) and the
DeltaNet loops over segments with Hugging Face's torch implementations.

Numerics: a packed sample equals the same sample run alone without padding. The padded batch does not where a row
has padding between real tokens (right-padded answer before FAST tokens): HF zeroes the DeltaNet input there, but
the gate g = -exp(A_log) * softplus(a + dt_bias) with a = 0 still decays the state at every padding step and the
convolution carries the last real tokens into the hole.

Host data: the segment table needs the mask on the host. A CPU mask costs nothing; a CUDA mask is copied
asynchronously when the call is armed and awaited only when the language model starts. An optional visual-token
mask [B, L] (Qwen3-VL DeepStack, qwen3vl_packing.py) takes the same route and gives the packed visual positions
without a device read.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.util import find_spec
from itertools import accumulate
from types import MethodType

import torch
import torch.nn.functional as F
from torch import nn

PACK_MULTIPLE = 128
ATTENTION_MODES = ("flash_attention_2", "block_mask")
KERNEL_PACKAGES = ("flash_attn", "fla", "causal_conv1d")


@dataclass(frozen=True)
class PackedSegments:
    """Segment table of one packed call, given to every decoder layer as the `text_packing` keyword.

    Attributes:
        lengths: the S segment lengths; the zero-input tail is the last one when N is not a multiple of 128.
        cu_seqlens: int64 [S + 1] on the model device (fla).
        cu_seqlens_int32: int32 [S + 1] on the model device (FlashAttention-2).
        cu_seqlens_cpu: int64 [S + 1] on CPU, so fla builds its chunk table without a device-to-host copy.
        seq_idx: int32 [1, N_pad] on the model device, the segment of every packed token (causal-conv1d).
        max_length: longest segment rounded up to PACK_MULTIPLE, an upper bound for FlashAttention-2's grid.
    """

    lengths: tuple[int, ...]
    cu_seqlens: torch.Tensor
    cu_seqlens_int32: torch.Tensor
    cu_seqlens_cpu: torch.Tensor
    seq_idx: torch.Tensor
    max_length: int

    def bounds(self) -> list[tuple[int, int]]:
        """Python (start, end) of every segment."""
        ends = list(accumulate(self.lengths))
        return list(zip([0, *ends[:-1]], ends, strict=True))


class SkippedHiddenState:
    """Placeholder for a hidden state that a packed call did not scatter back (not in its hidden_layers).

    Slicing, detach and masked_fill, which callers apply to every state of the tuple, give the placeholder back;
    any other attribute raises AttributeError and torch functions reject it, so a reader of a layer the caller did
    not request fails at once instead of reading a wrong tensor.
    """

    __slots__ = ("index", "kept")

    def __init__(self, index: int, kept: tuple[int, ...]) -> None:
        self.index, self.kept = index, kept

    def __getitem__(self, key) -> "SkippedHiddenState":
        return self

    def detach(self) -> "SkippedHiddenState":
        return self

    def masked_fill(self, *args, **kwargs) -> "SkippedHiddenState":
        return self

    def __iter__(self):
        raise TypeError(self._message())

    def __len__(self) -> int:
        raise TypeError(self._message())

    def __getattr__(self, name: str):
        raise AttributeError(f"{self._message()} (read .{name})")

    def __repr__(self) -> str:
        return f"SkippedHiddenState(index={self.index}, kept={self.kept})"

    def _message(self) -> str:
        return (
            f"hidden state {self.index} was not unpacked by this packed call (hidden_layers {self.kept}); "
            "add it to QwenVLInterface.packed_hidden_layers"
        )


class TextPackingPlan:
    """Gather and scatter of one [B, L] padding mask; created when a call is armed, resolved when it starts.

    Args:
        attention_mask: [B, L] padding mask, on the host or a CUDA device.
        visual_mask: optional [B, L] bool, True at visual tokens (Qwen3-VL DeepStack), on the host or the device.
        hidden_layers: optional hidden-state indices to scatter back (0 = embedding output, j = layer j, negative
            from the end); None scatters back all.
    """

    def __init__(
        self,
        attention_mask: torch.Tensor,
        visual_mask: torch.Tensor | None = None,
        hidden_layers: tuple[int, ...] | None = None,
    ) -> None:
        if attention_mask.ndim != 2:
            raise ValueError(f"text packing needs a 2D [B, L] padding mask, got shape {tuple(attention_mask.shape)}")
        self.shape = tuple(attention_mask.shape)  # (B, L)
        if visual_mask is not None and tuple(visual_mask.shape) != self.shape:
            raise ValueError(f"visual mask {tuple(visual_mask.shape)} does not match the padding mask {self.shape}")
        self.hidden_layers = None if hidden_layers is None else tuple(int(layer) for layer in hidden_layers)
        self._ready, self._device_masks = None, []
        self._host = self._to_host(attention_mask)  # [B, L] bool, CPU
        self._host_visual = None if visual_mask is None else self._to_host(visual_mask)  # [B, L] bool, CPU
        if self._device_masks:
            self._ready = torch.cuda.Event()
            self._ready.record(torch.cuda.current_stream(self._device_masks[0].device))

    def _to_host(self, mask: torch.Tensor) -> torch.Tensor:
        """Host bool copy of `mask`; from a CUDA device asynchronously (the event recorded after it is awaited at
        resolve time, so the host waits only for the queue up to this point)."""
        if mask.device.type == "cpu":
            return mask.bool()
        device_mask = mask.bool()  # kept alive until resolve
        host = torch.empty(self.shape, dtype=torch.bool, pin_memory=True)
        host.copy_(device_mask, non_blocking=True)
        self._device_masks.append(device_mask)
        return host

    def resolve(self, device: torch.device) -> "_ResolvedPlan | None":
        """Build the index and segment tables on the host and send them to `device`; None when no token is real."""
        if self._ready is not None:
            self._ready.synchronize()
            self._ready, self._device_masks = None, []
        mask = self._host  # [B, L] bool, CPU
        index = mask.reshape(-1).nonzero().squeeze(1)  # [N] row-major positions of the real tokens
        num_tokens = int(index.numel())
        if num_tokens == 0:
            return None
        visual_index, num_visual = None, None
        if self._host_visual is not None:
            real_visual = self._host_visual.reshape(-1).index_select(0, index)  # [N] bool, CPU
            visual_index = real_visual.nonzero().squeeze(1)  # [V] positions in the packed row
            num_visual = int(visual_index.numel())
            visual_index = _to_device(visual_index, device)
        padded = -(-num_tokens // PACK_MULTIPLE) * PACK_MULTIPLE
        lengths = [int(length) for length in mask.sum(1).tolist() if length > 0]
        if padded > num_tokens:
            lengths.append(padded - num_tokens)
        cu_seqlens = torch.tensor([0, *accumulate(lengths)], dtype=torch.int64)  # [S + 1]
        seq_idx = torch.repeat_interleave(
            torch.arange(len(lengths), dtype=torch.int32), torch.tensor(lengths)
        )  # [N_pad]
        max_length = min(-(-max(lengths) // PACK_MULTIPLE) * PACK_MULTIPLE, padded)
        segments = PackedSegments(
            lengths=tuple(lengths),
            cu_seqlens=_to_device(cu_seqlens, device),
            cu_seqlens_int32=_to_device(cu_seqlens.to(torch.int32), device),
            cu_seqlens_cpu=cu_seqlens,
            seq_idx=_to_device(seq_idx, device)[None],
            max_length=max_length,
        )
        return _ResolvedPlan(
            self.shape,
            _to_device(index, device),
            num_tokens,
            padded,
            segments,
            visual_index=visual_index,
            num_visual=num_visual,
            hidden_layers=self.hidden_layers,
        )


@dataclass(frozen=True)
class _ResolvedPlan:
    """Device-side index of a plan: B, L, the N real-token positions, N_pad and the segment table; with a visual
    mask also the packed visual positions and their host count; the hidden-state indices to scatter back."""

    shape: tuple[int, int]
    index: torch.Tensor  # [N] int64, row-major positions in [B * L]
    num_tokens: int
    padded_tokens: int
    segments: PackedSegments
    visual_index: torch.Tensor | None = None  # [V] int64, visual-token positions in the packed row [1, N_pad]
    num_visual: int | None = None  # V, counted on the host
    hidden_layers: tuple[int, ...] | None = None  # None: every hidden state

    def unpack_hidden_states(self, states: tuple[torch.Tensor, ...], packed_last: torch.Tensor, last: torch.Tensor):
        """Scatter the requested packed hidden states [1, N_pad, D] back to [B, L, D].

        Args:
            states: the packed call's num_layers + 1 hidden states; the final one is `packed_last`.
            packed_last: the packed last_hidden_state [1, N_pad, D].
            last: its scattered form [B, L, D], returned for it without a second scatter.

        Returns:
            A tuple of the same length: scattered states at the requested indices and the last one, a
            SkippedHiddenState at every other index.
        """
        kept = range(len(states))
        if self.hidden_layers is not None:
            try:
                kept = {range(len(states))[layer] for layer in self.hidden_layers}
            except IndexError:
                raise ValueError(
                    f"hidden_layers {self.hidden_layers} out of range for {len(states)} hidden states"
                ) from None
        kept = {*kept, len(states) - 1}  # the final state always, even when it is not packed_last itself
        names = tuple(sorted(kept))
        unpacked = []
        for index, state in enumerate(states):
            if state is packed_last:
                unpacked.append(last)
            elif index in kept:
                unpacked.append(self.unpack(state))  # [B, L, D]
            else:
                unpacked.append(SkippedHiddenState(index, names))
        return tuple(unpacked)

    def pack(self, states: torch.Tensor) -> torch.Tensor:
        """[B, L, D] -> [1, N_pad, D]: real tokens in row-major order, then the zero tail."""
        batch, length = self.shape
        flat = states.reshape(batch * length, states.shape[-1]).index_select(0, self.index)  # [N, D]
        return F.pad(flat, (0, 0, 0, self.padded_tokens - self.num_tokens))[None]

    def pack_positions(self, position_ids: torch.Tensor) -> torch.Tensor:
        """[P, B, L] -> [P, 1, N_pad]; the tail reads position 0."""
        batch, length = self.shape
        flat = position_ids.reshape(position_ids.shape[0], batch * length).index_select(1, self.index)  # [P, N]
        return F.pad(flat, (0, self.padded_tokens - self.num_tokens))[:, None]

    def unpack(self, packed: torch.Tensor) -> torch.Tensor:
        """[1, N_pad, D] -> [B, L, D], zero at padding; the tail is dropped."""
        batch, length = self.shape
        real = packed[0, : self.num_tokens]  # [N, D]
        return real.new_zeros(batch * length, real.shape[-1]).index_copy(0, self.index, real).view(batch, length, -1)

    def block_mask(self) -> torch.Tensor:
        """[1, 1, N_pad, N_pad] bool, True where a query may attend a key: causal within each segment."""
        seq_idx = self.segments.seq_idx[0]  # [N_pad]
        same = seq_idx[:, None] == seq_idx[None, :]
        return torch.tril(same)[None, None]


def _to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Host-to-device copy that does not wait for the device queue (pinned source)."""
    if torch.device(device).type == "cpu":
        return tensor
    return tensor.pin_memory().to(device, non_blocking=True)


def install_text_packing(
    language_model: nn.Module, attention: str = "flash_attention_2", key: str = "runtime.vlm_text_packing"
) -> None:
    """Make `language_model` (a Qwen3_5TextModel) pack the calls armed by `packed_call`; others are unchanged.

    Args:
        language_model: the text model whose forward and Gated DeltaNet forwards get the packed paths.
        attention: "flash_attention_2" (training: varlen FlashAttention-2, fla, causal-conv1d), or "block_mask"
            (tests: sdpa with a block-diagonal causal mask; the DeltaNet uses the kernels on CUDA, segment loops on
            CPU).
        key: the runtime key that asks for packing, named in the errors (runtime.vlm_cache_packing).

    Raises:
        ValueError: unknown mode, attention implementation that does not match it, missing kernels, a layer type
            other than linear_attention / full_attention, or a second installation.
    """
    if attention not in ATTENTION_MODES:
        raise ValueError(f"text packing attention must be one of {ATTENTION_MODES}, got {attention!r}")
    config = language_model.config
    implementation = config._attn_implementation
    if attention == "flash_attention_2":
        if implementation != "flash_attention_2":
            raise ValueError(
                f"{key} requires framework.qwenvl.attn_implementation: flash_attention_2, got {implementation!r}"
            )
        missing = [name for name in KERNEL_PACKAGES if find_spec(name) is None]
        if missing:
            raise ValueError(f"{key} requires the kernels {missing} (not installed)")
    elif implementation != "sdpa":
        raise ValueError(f"text packing attention 'block_mask' runs on sdpa, got {implementation!r}")
    if "_text_packing_attention" in language_model.__dict__:
        raise ValueError("text packing is already installed on this language model")
    kinds = set(config.layer_types)
    if not kinds <= {"linear_attention", "full_attention"}:
        raise ValueError(f"text packing supports linear_attention and full_attention layers, got {sorted(kinds)}")
    for layer, kind in zip(language_model.layers, config.layer_types, strict=True):
        if kind == "linear_attention":
            layer.linear_attn.forward = MethodType(_gated_delta_net_forward, layer.linear_attn)
    language_model.forward = MethodType(_text_model_forward, language_model)
    language_model._text_packing_attention = attention


@contextmanager
def packed_call(
    language_model: nn.Module,
    attention_mask: torch.Tensor,
    *,
    visual_mask: torch.Tensor | None = None,
    hidden_layers: tuple[int, ...] | None = None,
) -> Iterator[None]:
    """Pack the next call of `language_model` inside this scope with the plan of `attention_mask` [B, L].

    visual_mask [B, L] (True at the call's visual tokens) lets Qwen3-VL place DeepStack features without a device
    read; hidden_layers names the hidden-state indices to scatter back (None: all). TextPackingPlan has the details.
    """
    if "_text_packing_attention" not in language_model.__dict__:
        raise ValueError("packed_call needs install_text_packing on the language model first")
    language_model._text_packing_plan = TextPackingPlan(attention_mask, visual_mask, hidden_layers)
    try:
        yield
    finally:
        language_model.__dict__.pop("_text_packing_plan", None)


def _text_model_forward(self: nn.Module, *args, **kwargs):
    """Qwen3_5TextModel.forward, packed when `packed_call` armed this call (keywords only, as Qwen3_5Model calls)."""
    original = type(self).forward
    plan = self.__dict__.pop("_text_packing_plan", None)
    if plan is None:
        return original(self, *args, **kwargs)
    if args:
        raise TypeError("a packed language-model call takes keyword arguments only")
    embeds, mask, positions = kwargs.get("inputs_embeds"), kwargs.get("attention_mask"), kwargs.get("position_ids")
    if embeds is None or kwargs.get("input_ids") is not None:
        raise ValueError("a packed language-model call takes inputs_embeds, not input_ids")
    if kwargs.get("past_key_values") is not None:
        raise ValueError("a packed language-model call cannot continue a cache")
    if mask is None or tuple(mask.shape) != plan.shape or tuple(embeds.shape[:2]) != plan.shape:
        raise ValueError(f"packing plan {plan.shape} does not match the call's mask / inputs_embeds")
    if positions is None:  # text-only call: HF's default, every padded slot counts (no cache here)
        positions = torch.arange(plan.shape[1], device=embeds.device).view(1, 1, -1).expand(4, plan.shape[0], -1)
    elif positions.ndim == 2:
        positions = positions[None].expand(4, *positions.shape)  # [4, B, L], as HF expands it
    if positions.ndim != 3 or tuple(positions.shape[1:]) != plan.shape:
        raise ValueError(f"position_ids {tuple(positions.shape)} do not match the packing plan {plan.shape}")
    resolved = plan.resolve(embeds.device)
    if resolved is None:  # no real token: nothing to pack
        return original(self, **kwargs)

    # Step 1: one packed row; padding masks are replaced by the segment table.
    segments = resolved.segments
    full_mask = resolved.block_mask() if self._text_packing_attention == "block_mask" else None
    call = {
        **kwargs,
        "inputs_embeds": resolved.pack(embeds),  # [1, N_pad, D]
        "position_ids": resolved.pack_positions(positions),  # [P, 1, N_pad]
        "attention_mask": {"full_attention": full_mask, "linear_attention": None},
        "past_key_values": None,
        "use_cache": False,
        "text_packing": segments,
    }
    if self._text_packing_attention == "flash_attention_2":
        call.update(
            cu_seq_lens_q=segments.cu_seqlens_int32,
            cu_seq_lens_k=segments.cu_seqlens_int32,
            max_length_q=segments.max_length,
            max_length_k=segments.max_length,
        )
    outputs = original(self, **call)

    # Step 2: scatter back to [B, L, D]; the last hidden state stays the same tensor as last_hidden_state.
    packed_last = outputs.last_hidden_state
    outputs.last_hidden_state = last = resolved.unpack(packed_last)
    if outputs.hidden_states is not None:
        outputs.hidden_states = resolved.unpack_hidden_states(outputs.hidden_states, packed_last, last)
    return outputs


def _gated_delta_net_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    cache_params=None,
    attention_mask: torch.Tensor | None = None,
    text_packing: PackedSegments | None = None,
    **kwargs,
) -> torch.Tensor:
    """Qwen3_5GatedDeltaNet.forward on a packed row [1, N_pad, D]: HF's computation with per-segment conv and
    recurrence. Without `text_packing` this is HF's forward."""
    if text_packing is None:
        return type(self).forward(
            self, hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs
        )
    if cache_params is not None or attention_mask is not None:
        raise ValueError("a packed Gated DeltaNet call takes neither a cache nor a padding mask")
    batch, length, _ = hidden_states.shape  # [1, N_pad, D]

    # Step 1: projections, as in HF.
    mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)  # [1, C, N_pad], channel-last strides
    z = self.in_proj_z(hidden_states).reshape(batch, length, -1, self.head_v_dim)  # [1, N_pad, H_v, V]
    b = self.in_proj_b(hidden_states)  # [1, N_pad, H_v]
    a = self.in_proj_a(hidden_states)  # [1, N_pad, H_v]

    # Step 2: causal convolution within each segment.
    mixed_qkv = _segment_conv(mixed_qkv, self.conv1d.weight.squeeze(1), self.conv1d.bias, self.activation, text_packing)
    mixed_qkv = mixed_qkv.transpose(1, 2)  # [1, N_pad, C]
    query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    query = query.reshape(batch, length, -1, self.head_k_dim)  # [1, N_pad, H_k, K]
    key = key.reshape(batch, length, -1, self.head_k_dim)
    value = value.reshape(batch, length, -1, self.head_v_dim)  # [1, N_pad, H_v, V]

    # Step 3: gates and the gated delta rule within each segment.
    beta = b.sigmoid()
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)  # [1, N_pad, H_v]
    if self.num_v_heads // self.num_k_heads > 1:
        query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)  # [1, N_pad, H_v, K]
        key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
    core = _segment_delta_rule(query, key, value, g, beta, text_packing)  # [1, N_pad, H_v, V]

    # Step 4: gated norm and output projection, as in HF.
    core = self.norm(core.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
    return self.out_proj(core.reshape(batch, length, -1))  # [1, N_pad, D]


def _segment_conv(
    states: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, activation: str, segments: PackedSegments
) -> torch.Tensor:
    """Depthwise causal conv [1, C, N_pad] -> [1, C, N_pad] that restarts at every segment start."""
    if states.is_cuda:
        from causal_conv1d import causal_conv1d_fn

        if segments.seq_idx.shape != (1, states.shape[-1]):
            raise ValueError(f"seq_idx {tuple(segments.seq_idx.shape)} does not cover {states.shape[-1]} tokens")
        return causal_conv1d_fn(states, weight, bias, seq_idx=segments.seq_idx, activation=activation)
    from transformers.models.qwen3_5 import modeling_qwen3_5

    return torch.cat(
        [
            modeling_qwen3_5.causal_conv1d_fn(states[:, :, start:end], weight, bias, activation=activation)
            for start, end in segments.bounds()
        ],
        dim=2,
    )


def _segment_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    segments: PackedSegments,
) -> torch.Tensor:
    """Gated delta rule [1, N_pad, H, *] -> [1, N_pad, H_v, V] with a zero state at every segment start."""
    if query.is_cuda:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        if segments.cu_seqlens is None or segments.cu_seqlens_cpu is None:
            raise ValueError("the fla varlen path needs cu_seqlens and cu_seqlens_cpu")
        output, _ = chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=segments.cu_seqlens,
            cu_seqlens_cpu=segments.cu_seqlens_cpu,
        )
        return output
    from transformers.models.qwen3_5 import modeling_qwen3_5

    pieces = [
        modeling_qwen3_5.torch_chunk_gated_delta_rule(
            query[:, start:end],
            key[:, start:end],
            value[:, start:end],
            g=g[:, start:end],
            beta=beta[:, start:end],
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
        )[0]
        for start, end in segments.bounds()
    ]
    return torch.cat(pieces, dim=1)
