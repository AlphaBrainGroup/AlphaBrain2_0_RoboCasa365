"""FAST action-tokenizer adapters.

The production adapter loads the processor from a configured local path or Hub identifier. Tests
can use :class:`DeterministicFastActionTokenizer`, which implements the same interface without network or GPU use.
Both implement :class:`ActionTargetEncoder`, the contract that ``FastActionSupervision`` relies on.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class ActionTargetEncoder(Protocol):
    """Contract between an action-target encoder and ``FastActionSupervision``.

    The supervision component hands ``encode`` one chunk per training row: a float block of shape [H, A_valid] that
    is already restricted to first-step valid action dimensions and their contiguous valid time prefix, then clipped
    to [-1, 1]. H is the selected prefix length, which may be shorter than the model's action horizon.
    An encoder must return token ids in [0, vocab_size) and must not truncate: a chunk whose token list is longer
    than ``max_tokens`` is dropped by the caller. ``decode`` inverts ``encode`` for a known [H, A_valid] shape.
    Implementations take no part in dimension selection, padding masks or the Qwen vocabulary offset.
    """

    vocab_size: int

    def encode(self, actions: np.ndarray) -> list[int]:
        """Encode actions [H, A_valid] in [-1, 1] into token ids in [0, vocab_size), untruncated."""
        ...

    def decode(self, tokens: list[int], time_horizon: int, action_dim: int) -> np.ndarray:
        """Decode token ids back to actions [time_horizon, action_dim]."""
        ...


class FastActionTokenizer:
    """Adapter around the universal FAST+ ``AutoProcessor``; implements :class:`ActionTargetEncoder`."""

    def __init__(self, path: str | Path = "physical-intelligence/fast", vocab_size: int = 2048, processor: Any = None):
        if type(vocab_size) is not int or vocab_size <= 0:
            raise ValueError(f"FAST vocab_size must be a positive integer, got {vocab_size!r}")
        self.path = str(path)
        self.vocab_size = vocab_size
        if processor is None:
            from transformers import AutoProcessor

            processor = AutoProcessor.from_pretrained(self.path, trust_remote_code=True)
        self.processor = processor
        advertised = getattr(processor, "vocab_size", None)
        if advertised is None:
            tokenizer = getattr(processor, "bpe_tokenizer", None) or getattr(processor, "tokenizer", None)
            advertised = getattr(tokenizer, "vocab_size", None)
            if advertised is None and tokenizer is not None and hasattr(tokenizer, "get_vocab_size"):
                advertised = tokenizer.get_vocab_size()
        if advertised is None:
            raise ValueError("FAST processor does not expose a vocabulary size")
        if int(advertised) != vocab_size:
            raise ValueError(f"FAST processor vocabulary is {advertised}, expected configured vocab_size={vocab_size}")

    def encode(self, actions: np.ndarray) -> list[int]:
        values = _actions(actions)
        tokens = self.processor(np.clip(values, -1.0, 1.0)[None])[0]
        if any(not isinstance(token, (int, np.integer)) or isinstance(token, bool) for token in tokens):
            raise ValueError("FAST processor emitted a non-integer token id")
        result = [int(token) for token in tokens]
        if any(token < 0 or token >= self.vocab_size for token in result):
            raise ValueError(f"FAST processor emitted token outside [0, {self.vocab_size}): {result}")
        return result

    def decode(self, tokens: list[int], time_horizon: int, action_dim: int) -> np.ndarray:
        if type(time_horizon) is not int or type(action_dim) is not int or time_horizon <= 0 or action_dim <= 0:
            raise ValueError("time_horizon and action_dim must be positive integers")
        if any(type(token) is not int or token < 0 or token >= self.vocab_size for token in tokens):
            raise ValueError("FAST tokens must be integer ids in the configured vocabulary")
        decoded = self.processor.decode([tokens], time_horizon=time_horizon, action_dim=action_dim)
        result = np.asarray(decoded, dtype=np.float32)
        if result.ndim == 3 and result.shape[0] == 1:
            result = result[0]
        expected = (time_horizon, action_dim)
        if result.shape != expected or not np.isfinite(result).all():
            raise ValueError(f"FAST processor decoded shape {result.shape}, expected {expected}")
        return result


class DeterministicFastActionTokenizer:
    """Small CPU-only test double with deterministic scalar quantization; implements :class:`ActionTargetEncoder`."""

    def __init__(self, vocab_size: int = 2048, bins_per_value: int | None = None):
        if type(vocab_size) is not int or vocab_size < 2:
            raise ValueError(f"vocab_size must be an integer >= 2, got {vocab_size!r}")
        self.vocab_size = vocab_size
        self.bins_per_value = bins_per_value or vocab_size
        if self.bins_per_value > vocab_size:
            raise ValueError("bins_per_value cannot exceed vocab_size")

    def encode(self, actions: np.ndarray) -> list[int]:
        values = np.clip(_actions(actions), -1.0, 1.0)
        return np.rint((values.reshape(-1) + 1.0) * 0.5 * (self.bins_per_value - 1)).astype(np.int64).tolist()

    def decode(self, tokens: list[int], time_horizon: int, action_dim: int) -> np.ndarray:
        if type(time_horizon) is not int or type(action_dim) is not int or time_horizon <= 0 or action_dim <= 0:
            raise ValueError("time_horizon and action_dim must be positive integers")
        if any(type(token) is not int or token < 0 or token >= self.bins_per_value for token in tokens):
            raise ValueError("FAST tokens must be integer ids in the configured vocabulary")
        expected = time_horizon * action_dim
        if len(tokens) != expected:
            raise ValueError(f"deterministic FAST test double expects {expected} tokens, got {len(tokens)}")
        values = np.asarray(tokens, dtype=np.float32) / (self.bins_per_value - 1) * 2.0 - 1.0
        return values.reshape(time_horizon, action_dim)


def _actions(actions: np.ndarray) -> np.ndarray:
    values = np.asarray(actions, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError(f"actions must be finite with shape [H, A], got {values.shape}")
    return values
