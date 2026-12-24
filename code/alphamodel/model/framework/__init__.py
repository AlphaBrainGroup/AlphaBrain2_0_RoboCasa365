"""Framework entry point: `build_framework(cfg)` builds the framework named by `cfg.framework.name`."""

from alphamodel.model.framework import alphavla  # registers AlphaVLA
from alphamodel.model.framework.base_framework import BaseFramework
from alphamodel.model.tools import FRAMEWORK_REGISTRY


def build_framework(cfg) -> BaseFramework:
    """Build the framework registered under `cfg.framework.name` (the single build entry, as in starVLA)."""
    return FRAMEWORK_REGISTRY[cfg.framework.name](cfg)
