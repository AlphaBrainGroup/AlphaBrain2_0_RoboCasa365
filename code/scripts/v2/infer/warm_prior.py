"""Runtime alignment of normalized WarmPrior previews; no global prediction cache."""

import math


def enabled(core):
    return getattr(getattr(core, "action_model", None), "warm_prior_mode", "off") == "preview"


def partition(horizon, execution_steps, warm_steps):
    """Resolve explicit E/K or K='remaining', refusing unavailable forecast positions."""
    if type(horizon) is not int or horizon < 1:
        raise ValueError("WarmPrior prediction horizon must be positive")
    if type(execution_steps) is not int or not 1 <= execution_steps <= horizon:
        raise ValueError("WarmPrior execution steps must be within the prediction horizon")
    count = horizon - execution_steps if warm_steps == "remaining" else warm_steps
    if type(count) is not int or not 0 <= count <= horizon - execution_steps:
        raise ValueError("WarmPrior requires K >= 0 and E + K <= prediction horizon")
    return execution_steps, count


def parse_steps(value):
    if value is None or value == "remaining":
        return value
    if type(value) is int:
        return value
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            pass
    raise ValueError("WarmPrior steps must be a nonnegative integer or 'remaining'")


def evaluation_settings(framework, execution_steps, requested_steps=None):
    """Training/runtime partitions to bind before launching an evaluation (stdlib only)."""
    action = framework.get("action_model") or {}
    setting = action.get("warm_prior") or {}
    if setting.get("mode", "off") == "off":
        if requested_steps is not None:
            raise ValueError("A WarmPrior steps override requires a WarmPrior-trained policy")
        return None
    if setting.get("mode") != "preview":
        raise ValueError("Unsupported WarmPrior mode")
    horizon = action["action_horizon"]
    trained_execution = framework["execution_horizon"]
    trained_count = partition(horizon, trained_execution, setting.get("warm_steps", "remaining"))[1]
    execution, count = remaining_partition(horizon, execution_steps, requested_steps)
    sigma = float(setting.get("sigma", 1.0))
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("WarmPrior sigma must be finite and positive")
    return {"mode": "preview", "sigma": sigma, "prediction_horizon": horizon,
            "execution_steps": execution, "runtime_warm_steps": count,
            "training_execution_steps": trained_execution, "training_warm_steps": trained_count,
            "training_mode": "preview", "source_partition_matches_training": count == trained_count,
            "requires_query_index": True, "space": "normalized_model_actions",
            "alignment": "previous_prediction[previous_executed_steps:previous_executed_steps+K]"}


def runtime(core, execution_steps=None, warm_steps=None):
    steps = int(core.execution_horizon) if execution_steps is None else execution_steps
    return remaining_partition(int(core.action_horizon), steps, warm_steps)


def remaining_partition(horizon, execution_steps, legacy_steps=None):
    """Execution is the only runtime control: reuse the complete remaining forecast."""
    execution, count = partition(horizon, execution_steps, "remaining")
    if legacy_steps is not None:
        supplied = partition(horizon, execution_steps, parse_steps(legacy_steps))[1]
        if supplied != count:
            raise ValueError("WarmPrior automatically reuses T-E steps; change execution steps instead of K")
    return execution, count


def metadata(core, training_framework=None):
    if not enabled(core):
        return None
    execution, count = runtime(core)
    head = core.action_model
    trained_execution = getattr(head, "warm_prior_execution_horizon", int(core.execution_horizon))
    trained_count = getattr(head, "warm_prior_horizon", count)
    trained_mode = "preview"
    if training_framework is not None:
        action = training_framework.get("action_model") or {}
        original = action.get("warm_prior") or {}
        trained_mode = original.get("mode", "off")
        trained_execution = training_framework.get("execution_horizon", trained_execution)
        trained_count = (partition(int(action.get("action_horizon", core.action_horizon)), trained_execution,
                                   original.get("warm_steps", "remaining"))[1]
                         if trained_mode == "preview" else 0)
    sigma = float(head.warm_prior_sigma)
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("WarmPrior sigma must be finite and positive")
    return {"mode": "preview", "sigma": sigma, "prediction_horizon": int(core.action_horizon),
            "execution_steps": execution, "runtime_warm_steps": count,
            "training_execution_steps": trained_execution, "training_warm_steps": trained_count,
            "training_mode": trained_mode,
            "source_partition_matches_training": trained_mode == "preview" and count == trained_count,
            "requires_query_index": True, "space": "normalized_model_actions",
            "alignment": "previous_prediction[previous_executed_steps:previous_executed_steps+K]"}


def validate_metadata(value, horizon, execution_steps):
    """A simulator may choose E; the remaining T-E forecast is reused automatically."""
    if value is None:
        return None
    if not isinstance(value, dict) or value.get("mode") != "preview":
        raise ValueError("Invalid WarmPrior policy metadata")
    if value.get("prediction_horizon") != horizon:
        raise ValueError("WarmPrior prediction horizon differs from the action contract")
    remaining_partition(horizon, value.get("execution_steps"), value.get("runtime_warm_steps"))
    execution, count = remaining_partition(horizon, execution_steps)
    return {**value, "execution_steps": execution, "runtime_warm_steps": count,
            "source_partition_matches_training": value.get("training_mode") == "preview"
                                                   and count == value.get("training_warm_steps")}


def preview_options(core, previous, executed, counts, dimensions, *, device, dtype):
    """Build the batch's explicit normalized means and masks, including mixed cold/warm rows.

    Offsets are the actions executed from the cached prediction, never the new query's upcoming execution count.
    None rows remain cold. Invalid embodiment dimensions remain cold even when strict_dim_mask is disabled.
    """
    import numpy as np
    import torch

    horizon, width = int(core.action_horizon), int(core.action_model.action_dim)
    if not (len(previous) == len(executed) == len(counts)):
        raise ValueError("WarmPrior batch metadata lengths differ")
    if not counts or not max(counts) or not any(value is not None for value in previous):
        return {}
    dims = np.asarray(dimensions)
    if dims.shape != (width,) or dims.dtype != np.bool_:
        raise ValueError(f"WarmPrior needs a boolean embodiment action_dim_mask [{width}]")
    size = max(counts)
    means = np.zeros((len(previous), size, width), dtype=np.float32)
    masks = np.zeros(means.shape, dtype=bool)
    for row, (value, offset, count) in enumerate(zip(previous, executed, counts, strict=True)):
        if value is None or not count:
            continue
        value = np.asarray(value)
        if value.shape != (horizon, width) or not np.isfinite(value).all():
            raise ValueError("Cached WarmPrior prediction has an invalid shape or nonfinite values")
        partition(horizon, offset, count)
        means[row, :count] = value[offset:offset + count]
        masks[row, :count] = dims
    return {"warm_prior_actions": torch.as_tensor(means, device=device, dtype=dtype),
            "warm_prior_mask": torch.as_tensor(masks, device=device, dtype=torch.bool)}
