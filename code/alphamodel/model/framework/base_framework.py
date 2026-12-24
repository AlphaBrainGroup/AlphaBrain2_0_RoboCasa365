# Adapted from starVLA `starVLA/model/framework/base_framework.py` (MIT License, Copyright (c) StarVLA Team).
# Kept the forward / predict_action contract; own-run loading requires complete weight coverage.
"""Base class of alphamodel frameworks: the training and inference contract shared with starVLA and AlphaBrain.

A framework receives `examples: list[dict]` (the starVLA / AlphaBrain sample convention), returns a loss dict from
`forward` and normalized actions from `predict_action`. Devices and optimizers belong to the trainer.
"""

from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf
from transformers import PretrainedConfig, PreTrainedModel

from alphamodel.model.framework.checkpoint import CoverageReport, load_weights, read_run_config


class BaseFramework(PreTrainedModel):
    """Common parent of all frameworks; subclasses build their modules in `__init__`."""

    def __init__(self) -> None:
        super().__init__(PretrainedConfig())

    def forward(self, examples: list[dict]) -> dict[str, torch.Tensor]:
        """Training forward.

        Args:
            examples: B dicts; each has at least `image` (list[PIL.Image], one per view), `lang` (str) and
                `action` (np.ndarray [T, A], normalized).

        Returns:
            `action_loss` and `total_loss` (scalar tensors) plus per-term losses for logging. The AlphaBrain trainer
            backpropagates `total_loss`.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement forward(examples)")

    def predict_action(self, examples: list[dict]) -> dict:
        """Synchronous inference.

        Returns:
            `normalized_actions`: np.ndarray [B, H, A] in the normalized action space.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement predict_action(examples)")

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        config_overrides: dict[str, Any] | DictConfig | None = None,
    ) -> tuple["BaseFramework", CoverageReport]:
        """Rebuild an own-run framework and require exact parameter coverage.

        Args:
            checkpoint_path: `<run>/checkpoints/<name>.pt`, containing a flat tensor state_dict.
            config_overrides: nested run-config mapping merged over config.yaml before construction,
                e.g. {"framework": {"qwenvl": {"base_vlm": "model_assets"}}}.

        Returns:
            (model, report), with dataset normalization statistics attached as `model.norm_stats`.
            Every checkpoint tensor must have the model parameter/buffer shape; otherwise ValueError
            includes the complete coverage summary. The model's predict_action returns normalized
            actions [B, H, A]; attaching statistics does not denormalize them or change train/eval mode.
        """
        from alphamodel.model.framework import build_framework

        # Step 1: restore run metadata, then apply explicit overrides before building any modules.
        if Path(checkpoint_path).suffix != ".pt":
            raise ValueError(f"from_checkpoint expects a .pt state_dict, got {checkpoint_path}")
        config, norm_stats = read_run_config(checkpoint_path)
        if config_overrides is not None:
            config = OmegaConf.merge(config, config_overrides)

        # Step 2: use the registered framework and original keys for our own checkpoints.
        model = build_framework(config)
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        report = load_weights(model, state_dict)

        # Step 3: reject incomplete coverage before exposing a usable model to the caller.
        if report.missing or report.unexpected or report.shape_mismatch:
            raise ValueError(f"Checkpoint does not match the model:\n{report.summary()}")
        model.norm_stats = norm_stats
        return model, report
