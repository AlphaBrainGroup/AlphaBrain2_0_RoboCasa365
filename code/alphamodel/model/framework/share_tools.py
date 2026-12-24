# Adapted from starVLA `starVLA/model/framework/share_tools.py` (MIT License, Copyright (c) StarVLA Team).
# Kept the config merge and the discretized-state prompt; dropped the AccessTrackedConfig and legacy-key handling.
# 2026-10-20: the state binning is written with np.searchsorted over the lower bin edges (same bins as before).
"""Config merging and prompt helpers shared by frameworks."""

import dataclasses

import numpy as np
from omegaconf import DictConfig, OmegaConf


def merge_framework_config(default_config_cls: type, cfg: DictConfig) -> DictConfig:
    """Fill `cfg.framework` with the framework's documented defaults; YAML values win on conflicts.

    Args:
        default_config_cls: dataclass whose fields document every framework option.
        cfg: full run config with a `framework` section.

    Returns:
        The same `cfg`, with `cfg.framework` replaced by the merged section.
    """
    defaults = OmegaConf.create(dataclasses.asdict(default_config_cls()))
    cfg.framework = OmegaConf.merge(defaults, cfg.framework)
    return cfg


def state_to_text(state: np.ndarray, num_bins: int = 256) -> str:
    """Quantize a normalized state vector in [-1, 1] into `num_bins` uniform bins (π0.5 convention).

    Example: [-0.5, 0.1, 0.8] -> "64 140 230".
    """
    lower_edges = np.linspace(-1, 1, num_bins + 1)[:-1]  # [num_bins], left edge of each bin
    indices = np.searchsorted(lower_edges, state, side="right") - 1  # last edge <= value; -1 below the range
    indices = np.clip(indices, 0, num_bins - 1)  # values outside [-1, 1] take the end bins, never "-1"
    return " ".join(str(index) for index in indices)


def add_state_to_instruction(instruction: str, state: np.ndarray) -> str:
    """Append a discretized state snapshot [S] to an instruction: `<instruction> [STATE] <bins> [ACTION]`."""
    return f"{instruction} [STATE] {state_to_text(state)} [ACTION]"
