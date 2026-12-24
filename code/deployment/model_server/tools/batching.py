"""V2 request batching for examples payloads.

Requests whose batch_key agrees are collated into one predict_action call; split_result hands each its rows back.
The key separates demonstration requests (every example demo true) from action requests (no example demo true):
BatchPolicy runs a batch of one kind only. A request mixing
both kinds, or a demo value that is neither bool nor null, is refused when it is submitted.
"""

from collections.abc import Mapping

try:
    import numpy as np
except ImportError:  # list-only CPU/runtime tests do not require numpy
    np = None


def request_size(payload):
    batch_types = (list, tuple) if np is None else (list, tuple, np.ndarray)
    if not isinstance(payload, dict) or not isinstance(payload.get("examples"), batch_types):
        raise ValueError("Inference requires an examples batch")
    if not len(payload["examples"]):
        raise ValueError("Inference requires a nonempty batch")
    return len(payload["examples"])


def _constant(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return (type(value).__name__, value)
    if isinstance(value, (tuple, list)):
        return (type(value).__name__, tuple(_constant(v) for v in value))
    if isinstance(value, Mapping):
        return ("dict", tuple(sorted((k, _constant(v)) for k, v in value.items())))
    raise ValueError(f"Undeclared request argument: {type(value).__name__}")


def _structure(value):
    if np is not None and isinstance(value, np.ndarray):
        return ("array", value.shape, value.dtype.str)
    if isinstance(value, Mapping):
        return ("dict", tuple(sorted((k, _structure(v)) for k, v in value.items())))
    if isinstance(value, (list, tuple)):
        return ("sequence", tuple(_structure(v) for v in value))
    return type(value).__name__


def _demonstration(examples):
    """True when every example of a request is a demonstration frame (demo true), False when none is (demo absent,
    null or false); a mixed request or a non-bool demo raises ValueError."""
    flags = set()
    for example in examples:
        demo = example.get("demo") if isinstance(example, Mapping) else None
        if demo is not None and not isinstance(demo, bool):
            raise ValueError("demo must be bool or null")
        flags.add(bool(demo))
    if len(flags) > 1:
        raise ValueError("A request may not mix demonstration frames (demo true) with action requests")
    return flags.pop()


def _without_demo(example):
    """The example without its demo field: an absent, null or false demo give the same structure."""
    if not isinstance(example, Mapping):
        return example
    return {key: value for key, value in example.items() if key != "demo"}


def batch_key(payload):
    """Equal keys may share one predict_action call: the same constant arguments, the same structure of the first
    example (demo field aside) and the same kind, demonstration frames or action requests."""
    request_size(payload)
    demo = _demonstration(payload["examples"])
    fields = tuple(
        (
            key,
            "samples" if key == "examples" else "constant",
            _structure(_without_demo(value[0])) if key == "examples" else _constant(value),
        )
        for key, value in sorted(payload.items())
    )
    return (*fields, ("demo", demo))


def collate_requests(payloads):
    if not payloads or any(batch_key(p) != batch_key(payloads[0]) for p in payloads[1:]):
        raise ValueError("Cannot collate incompatible requests")
    result = dict(payloads[0])
    result["examples"] = [example for payload in payloads for example in payload["examples"]]
    return result


def split_result(result, sizes):
    if not isinstance(result, dict):
        raise ValueError("predict_action must return a dict")
    total = sum(sizes)

    def select(value, start, end):
        if isinstance(value, dict):
            return {key: select(item, start, end) for key, item in value.items()}
        array_types = (list, tuple) if np is None else (np.ndarray, list, tuple)
        if isinstance(value, array_types):
            if np is not None and isinstance(value, np.ndarray) and value.ndim == 0:
                return value.item()
            if len(value) != total:
                raise ValueError(f"Model output has {len(value)} samples, expected {total}")
            return value[start:end]
        return value

    outputs, start = [], 0
    for size in sizes:
        outputs.append(select(result, start, start + size))
        start += size
    return outputs
