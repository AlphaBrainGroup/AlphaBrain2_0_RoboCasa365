"""Inference-only model construction and strict loading of the released bf16 tensors.

The core model, module names and tensor coverage rules match the original policy.
This module has no trainer, optimizer, training recipe or distributed assembly dependency.
"""

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class LoadedModel:
    """A model ready for inference: cfg is the resolved configuration actually used to build it."""

    cfg: dict
    wrapper: object  # inference nn.Module; .model is the AlphaVLA core
    stats: dict | None  # native q01/q99 statistics, None without normalization
    info: dict = field(default_factory=dict)

    @property
    def core(self):
        return self.wrapper.model


def read_config(path, overrides=()):
    """Read the package's resolved inference JSON; no training recipe loader is used."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        if overrides:
            raise ValueError("--set applies to YAML recipes; a run's JSON configuration is already resolved")
        cfg = json.loads(path.read_text(encoding="utf-8"))
        if cfg.get("schema_version") != 2:
            raise ValueError(f"Not a V2 configuration: {path}")
        return cfg
    raise ValueError("The inference package accepts a resolved JSON model configuration")


def _stats_content(path):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    return {key: value for key, value in document.items() if key != "norm_stats_path"}


def use_checkpoint_statistics(cfg, checkpoint):
    """Point the configuration at the checkpoint's norm_stats.json and load it; returns (stats, info)."""
    from inference_support.dataloader.normalization import load_norm_stats

    adapter = cfg["framework"].setdefault("data_engine_adapter", {})
    configured = adapter.get("norm_stats_path")
    info = {"configured": configured, "used": None, "matches_config": None}
    if checkpoint is None:
        if not configured:
            return None, info
        info["used"] = str(configured)
        return load_norm_stats(configured), info
    path = Path(checkpoint) / "norm_stats.json"
    if not path.is_file():
        if configured:
            raise ValueError("The configuration normalizes actions but the checkpoint has no norm_stats.json")
        return None, info
    if not configured:
        raise ValueError("The checkpoint has norm_stats.json but the configuration has no norm_stats_path")
    if Path(configured).is_file():
        info["matches_config"] = _stats_content(configured) == _stats_content(path)
    stats = load_norm_stats(path)
    resolved = str(path.resolve())
    adapter["norm_stats_path"] = resolved
    engine = cfg.get("datasets", {}).get("vla_data", {}).get("data_engine") or {}
    processor = engine.get("overrides", {}).get("preprocessing", {}).get("config")
    if isinstance(processor, dict) and "norm_stats_path" in processor:
        processor["norm_stats_path"] = resolved
    info["used"] = resolved
    return stats, info


def model_configuration(cfg):
    """Resolve only model architecture fields, using the same core defaults and validation."""
    from omegaconf import OmegaConf
    from alphamodel.model.framework.alphavla import AlphaVLA, AlphaVLADefaultConfig
    from alphamodel.model.framework.config_checks import validate_framework_config
    from alphamodel.model.framework.share_tools import merge_framework_config

    framework = copy.deepcopy(cfg["framework"])
    for key in ("alphamodel", "data_engine_adapter", "flow_matching"):
        framework.pop(key, None)
    framework["name"] = "AlphaVLA"
    action = framework["action_model"]
    future = action.pop("future_action_window_size", action["action_horizon"] - 1)
    past = action.pop("past_action_window_size", 0)
    if type(past) is not int or past != 0 or future + 1 != action["action_horizon"]:
        raise ValueError("The released policy requires past=0 and action_horizon=future+1")
    resolved = merge_framework_config(
        AlphaVLADefaultConfig, OmegaConf.create({"framework": framework})
    )
    resolved.framework.action_model.num_inference_timesteps = resolved.framework.num_inference_steps
    resolved.framework.qwenvl.gradient_checkpointing = False
    validate_framework_config(resolved.framework)
    return AlphaVLA, resolved


def build_model(cfg):
    """Build the original core under the same ``model.*`` state-dict namespace."""
    from torch import nn

    cls, resolved = model_configuration(cfg)

    class InferenceModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cls(resolved)
            backbone = self.model.qwen_vl_interface.model
            backbone.config.use_cache = False
            backbone.config.text_config.use_cache = False

    return InferenceModel()


def strip_wrapper_prefix(weights, own):
    """Preserve the original coverage-aware DDP/compile prefix handling."""
    while weights and not set(weights) & own:
        prefix = next((p for p in ("module.", "_orig_mod.") if all(k.startswith(p) for k in weights)), None)
        if prefix is None:
            break
        weights = {k[len(prefix):]: value for k, value in weights.items()}
    return weights


def load_weights(model, checkpoint):
    """Strictly load the released bf16 safetensors, including the original tied-weight exception."""
    from safetensors.torch import load_file

    checkpoint = Path(checkpoint)
    metadata = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
    if not (checkpoint / "COMPLETE").is_file() or metadata.get("state_format") != "weights.bf16.v1":
        raise ValueError(f"Expected a complete released bf16 checkpoint: {checkpoint}")
    file = checkpoint / "model.safetensors"
    if not file.is_file():
        raise ValueError(f"Missing released weights: {file}")
    own = model.state_dict()
    weights = strip_wrapper_prefix(load_file(str(file), device="cpu"), set(own))
    matching = set(weights) & set(own)
    if not matching:
        raise ValueError(f"Checkpoint weights match no model keys: {file}")
    result = model.load_state_dict(weights, strict=False)
    loaded = {own[key].data_ptr() for key in matching if own[key].numel()}
    tied = [key for key in result.missing_keys if own[key].numel() and own[key].data_ptr() in loaded]
    missing = [key for key in result.missing_keys if key not in tied]
    if missing or result.unexpected_keys:
        raise ValueError(
            f"Checkpoint does not match the model: missing {missing[:10]}, "
            f"unexpected {list(result.unexpected_keys)[:10]}"
        )
    return {
        "file": str(file),
        "format": "v2_export_bf16",
        "updates": metadata.get("updates"),
        "matched_keys": len(matching),
        "tied_missing_keys": tied,
    }


def load_model(config, checkpoint=None, device="cuda", overrides=()):
    """Configuration, statistics and strict weights; the model is in eval mode without gradients on device."""
    cfg = read_config(config, overrides)
    checkpoint = None if checkpoint is None else Path(checkpoint)
    metadata = None
    if checkpoint is not None:
        if not (checkpoint / "COMPLETE").is_file():
            raise ValueError(f"Incomplete checkpoint: {checkpoint}")
        metadata = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
    stats, stats_info = use_checkpoint_statistics(cfg, checkpoint)
    model = build_model(cfg).eval().requires_grad_(False)
    weights = {"format": "untrained"} if checkpoint is None else load_weights(model, checkpoint)
    model = model.to(device)
    info = {
        "config": str(config),
        "checkpoint": None if checkpoint is None else str(checkpoint),
        "checkpoint_update": None if metadata is None else metadata.get("updates"),
        "weights": weights,
        "norm_stats": stats_info,
        "memory_enabled": model.model.memory is not None,
    }
    return LoadedModel(cfg=cfg, wrapper=model, stats=stats, info=info)
