"""Native action space of the V2 q01/q99 path: absolute commands, or deltas against the current state.

Each chunk uses the current state as the reference for all masked dimensions.
Unmasked dimensions stay absolute. The normalization statistics must match
delta_action_mask. clip_normalized controls clipping to [-1, 1].

Configuration helpers stay NumPy-free (configuration inspection runs without it); encode/decode import it.
"""

KEYS = ("delta_action_mask", "clip_normalized")
DEFAULTS = {"delta_action_mask": None, "clip_normalized": True}


def make_bool_mask(spec):
    """openpi make_bool_mask: [7, -1] -> (True,) * 7 + (False,); None stays None (absolute actions)."""
    if spec is None:
        return None
    if not isinstance(spec, (list, tuple)) or not spec or any(type(n) is not int or n == 0 for n in spec):
        raise ValueError(
            f"delta_action_mask must be null or a list of nonzero integers (openpi make_bool_mask), got {spec!r}"
        )
    mask = tuple(flag for n in spec for flag in [n > 0] * abs(n))
    if not any(mask):
        raise ValueError(f"delta_action_mask {list(spec)} selects no dimension")
    return mask


def settings(adapter):
    """Validated action-space settings of framework.data_engine_adapter (a mapping or None), defaults filled in."""
    adapter = adapter or {}
    clip = adapter.get("clip_normalized", DEFAULTS["clip_normalized"])
    if type(clip) is not bool:
        raise ValueError(f"framework.data_engine_adapter.clip_normalized must be boolean, got {clip!r}")
    spec = adapter.get("delta_action_mask", DEFAULTS["delta_action_mask"])
    if spec is not None and not isinstance(spec, (str, bytes, dict)) and hasattr(spec, "__iter__"):
        spec = list(spec)  # OmegaConf ListConfig
    make_bool_mask(spec)
    return {"delta_action_mask": spec, "clip_normalized": clip}


def configured(adapter):
    """Settings a recipe moved away from the defaults; exactly what the CPU processor config receives."""
    return {key: value for key, value in settings(adapter).items() if value != DEFAULTS[key]}


def require_defaults(adapter, where):
    """A consumer that does not implement the switches refuses a recipe that sets them (at build time)."""
    changed = configured(adapter)
    if changed:
        raise ValueError(
            f"{where} does not implement framework.data_engine_adapter {sorted(changed)}; "
            "use the AlphaVLA processor and BatchPolicy"
        )


def check_usable(adapter, *, normalization="v2", norm_stats_path=None, slot_map=None):
    """Recipe-level preconditions of the switches (torch- and NumPy-free, for --check-config)."""
    changed = configured(adapter)
    if not changed:
        return
    if normalization != "v2" or not norm_stats_path:
        raise ValueError(
            f"framework.data_engine_adapter {sorted(changed)} needs normalization=v2 with a norm_stats_path "
            "(the delta and the clip act on V2's own q01/q99 transform)"
        )
    if slot_map != "panda_joint" or settings(adapter)["delta_action_mask"] not in (None, [7, -1]):
        raise ValueError("Action-space switches require slot_map panda_joint with delta_action_mask null or [7, -1]")


def check_statistics(stats, spec, horizon=None):
    """The statistics must be fitted in the recipe's action space; widths must hold the mask."""
    recorded = stats.get("delta_action_mask")
    recorded = None if recorded is None else [int(n) for n in recorded]
    wanted = None if spec is None else [int(n) for n in spec]
    if recorded != wanted:
        raise ValueError(
            f"norm_stats_path was fitted with delta_action_mask {recorded}, the configuration specifies {wanted}. "
            "Use statistics with the matching delta_action_mask."
        )
    if wanted is not None and horizon is not None and stats.get("delta_horizon") != horizon:
        raise ValueError(f"Delta statistics horizon {stats.get('delta_horizon')} differs from action horizon {horizon}")
    mask = make_bool_mask(wanted)
    if mask is not None:
        for kind in ("action", "state"):
            if len(stats[kind]["q01"]) < len(mask):
                raise ValueError(f"delta_action_mask covers {len(mask)} dims; the {kind} statistics have fewer")


def _offset(state, mask, batch_shape):
    import numpy as np

    state = np.asarray(state, dtype=np.float32)
    dims = len(mask)
    if state.ndim < 1 or state.shape[:-1] != batch_shape or state.shape[-1] < dims:
        raise ValueError(f"Delta actions need a native state [..., >={dims}] per chunk, got {state.shape}")
    # [..., 1, dims]: the same current state for every step of the chunk (openpi expand_dims(axis=-2)).
    return np.where(np.asarray(mask), state[..., :dims], 0).astype(np.float32)[..., None, :]


def encode(actions, state, spec, valid=None, state_valid=None):
    """Native target chunk [..., H, A] -> the model's action space, given the native current state [..., S].

    valid [..., H, A] and state_valid [..., S] (booleans) are checked together: a valid delta-dim target needs a
    valid state in that dim. Absolute recipes (spec None) return the float32 chunk unchanged.
    """
    import numpy as np

    actions = np.asarray(actions, dtype=np.float32)
    mask = make_bool_mask(spec)
    if mask is None:
        return actions
    if actions.ndim < 2 or actions.shape[-1] < len(mask):
        raise ValueError(f"Delta actions need a chunk [..., H, >={len(mask)}], got {actions.shape}")
    offset = _offset(state, mask, actions.shape[:-2])
    if valid is not None and state_valid is not None:
        need = np.asarray(valid, dtype=bool)[..., : len(mask)] & np.asarray(mask)
        missing = need & ~np.asarray(state_valid, dtype=bool)[..., None, : len(mask)]
        if missing.any():
            raise ValueError("Delta actions need a valid current state in every delta dimension of a valid target")
    result = actions.copy()
    result[..., : len(mask)] -= offset
    return result


def decode(actions, state, spec):
    """encode's inverse at inference: model-space chunk [..., H, A] (denormalized) + native state [..., S]."""
    import numpy as np

    actions = np.asarray(actions, dtype=np.float32)
    mask = make_bool_mask(spec)
    if mask is None:
        return actions
    if state is None:
        raise ValueError("A delta-action model needs the native state of the observation to decode its chunk")
    if actions.ndim < 2 or actions.shape[-1] < len(mask):
        raise ValueError(f"Delta actions need a chunk [..., H, >={len(mask)}], got {actions.shape}")
    offset = _offset(state, mask, actions.shape[:-2])
    if not np.isfinite(offset).all():
        raise ValueError("Non-finite state in a delta dimension")
    result = actions.copy()
    result[..., : len(mask)] += offset
    return result
