# Run-directory reading adapted from starVLA `starVLA/model/framework/share_tools.py` @ 985c223.
# MIT License, Copyright (c) StarVLA Team.
"""Read run metadata and load tensor weights with an explicit coverage report.

Inputs are local run paths or state dictionaries; outputs are config/statistics and loading diagnostics.
Model construction, device placement, and acceptance of partial coverage belong to the caller.
"""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

STARVLA_QWENPI_V3_DROP_REASON = "QwenPI_v3 writes the state into the prompt; the head's state MLP is unused"


@dataclass
class CoverageReport:
    """Describe loaded keys and every excluded or absent weight.

    Components:
        loaded_keys: number of model state entries loaded, including persistent buffers.
        missing: model keys absent after mapping (shape mismatches are listed separately).
        unexpected: mapped keys absent from the model.
        shape_mismatch: (mapped key, model shape, checkpoint shape) entries.
        dropped: original checkpoint keys and the mapping rule's reason for dropping them.
    """

    loaded_keys: int = 0
    missing: list[str] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)
    shape_mismatch: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = field(default_factory=list)
    dropped: dict[str, str] = field(default_factory=dict)

    def summary(self) -> str:
        """Return a multiline report with counts, key names, shapes, and drop reasons."""
        lines = [f"Loaded keys: {self.loaded_keys}"]
        for label, keys in (("Missing", self.missing), ("Unexpected", self.unexpected)):
            lines.append(f"{label}: {len(keys)}")
            lines.extend(f"  {key}" for key in keys)
        lines.append(f"Shape mismatch: {len(self.shape_mismatch)}")
        lines.extend(
            f"  {key}: model={model_shape}, checkpoint={checkpoint_shape}"
            for key, model_shape, checkpoint_shape in self.shape_mismatch
        )
        lines.append(f"Dropped: {len(self.dropped)}")
        lines.extend(f"  {key}: {reason}" for key, reason in self.dropped.items())
        return "\n".join(lines)


def load_weights(
    model: nn.Module,
    state_dict: Mapping[str, torch.Tensor],
    key_map: Callable[[str], str | None] | None = None,
    drop_reason: str = "discarded by key_map",
) -> CoverageReport:
    """Load only weights whose mapped names and shapes match the model.

    Args:
        model: destination module; parameter and persistent-buffer shapes define the contract.
        state_dict: flat checkpoint mapping of names to tensors of the corresponding parameter shapes.
        key_map: maps a source name to a model name, or None to explicitly discard it.
        drop_reason: reason recorded for every key the map discards.

    Returns:
        Coverage report; the caller must inspect it before accepting the loaded model. Matching tensors
        use PyTorch's normal dtype conversion. Missing and mismatched tensors retain their previous values.
        Mapping collisions raise ValueError before any weights are changed.
    """
    # Step 1: rename or explicitly drop external checkpoint keys before comparing coverage.
    report = CoverageReport()
    mapped = {}
    sources = {}
    for source, tensor in state_dict.items():
        target = source if key_map is None else key_map(source)
        if target is None:
            report.dropped[source] = drop_reason
            continue
        if target in mapped:
            raise ValueError(f"Key mapping collision: {sources[target]!r} and {source!r} both map to {target!r}")
        mapped[target] = tensor
        sources[target] = source

    # Step 2: separate absent, unused, and incompatible keys without loading incompatible tensors.
    model_state = model.state_dict()
    report.missing = sorted(model_state.keys() - mapped.keys())
    report.unexpected = sorted(mapped.keys() - model_state.keys())
    compatible = {}
    for key in sorted(model_state.keys() & mapped.keys()):
        model_shape, checkpoint_shape = tuple(model_state[key].shape), tuple(mapped[key].shape)
        if model_shape != checkpoint_shape:
            report.shape_mismatch.append((key, model_shape, checkpoint_shape))
        else:
            compatible[key] = mapped[key]

    # Step 3: partial loading is intentional; all exclusions are returned to the caller.
    model.load_state_dict(compatible, strict=False)
    report.loaded_keys = len(compatible)
    return report


def starvla_qwenpi_v3_key_map(key: str) -> str | None:
    """Map QwenPI_v3 weights to AlphaVLA's reference configuration (state mode A).

    Args:
        key: original checkpoint state key.

    Returns:
        None for the unused action-head state MLP; otherwise the original name. Source inspection at
        starVLA 985c223 confirms identical qwen_vl_interface, project_layers, action_model.model,
        action_encoder, action_decoder, future_tokens, and position_embedding names. Unknown keys remain
        visible as unexpected entries.
    """
    return None if key.startswith("action_model.state_encoder.") else key


def read_run_config(checkpoint_path: str | Path) -> tuple[DictConfig, dict[str, Any]]:
    """Read config and normalization statistics adjacent to a run's checkpoints directory.

    Args:
        checkpoint_path: existing `<run>/checkpoints/<name>.pt` or `.safetensors` file. This function
            reads metadata only; the caller chooses the weight-file reader.

    Returns:
        OmegaConf run config and the dataset-keyed normalization statistics from dataset_statistics.json.
        No legacy starVLA configuration migration or default statistics are applied.
    """
    checkpoint = Path(checkpoint_path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {checkpoint}")
    if checkpoint.parent.name != "checkpoints" or checkpoint.suffix not in {".pt", ".safetensors"}:
        raise ValueError(f"Expected <run>/checkpoints/<name>.pt or .safetensors, got {checkpoint}")
    run_dir = checkpoint.parent.parent
    config = OmegaConf.load(run_dir / "config.yaml")
    if not isinstance(config, DictConfig):
        raise ValueError(f"Expected a mapping in {run_dir / 'config.yaml'}, got {type(config).__name__}")
    with (run_dir / "dataset_statistics.json").open(encoding="utf-8") as stream:
        norm_stats = json.load(stream)
    if not isinstance(norm_stats, dict):
        raise ValueError(f"Expected a mapping in {run_dir / 'dataset_statistics.json'}")
    return config, norm_stats
