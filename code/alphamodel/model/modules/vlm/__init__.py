"""Slow-branch VLM: `get_vlm_model(cfg.framework.qwenvl)` builds the Qwen wrapper."""

from alphamodel.model.modules.vlm.graphed_language_model import GraphedLanguageModel
from alphamodel.model.modules.vlm.graphed_vision import GraphedVision
from alphamodel.model.modules.vlm.qwen_vl import QwenVLInterface


def get_vlm_model(qwenvl_cfg) -> QwenVLInterface:
    """Build the Qwen VLM named in `qwenvl_cfg` (`family`: "qwen3_vl" | "qwen3_5")."""
    return QwenVLInterface(qwenvl_cfg)
