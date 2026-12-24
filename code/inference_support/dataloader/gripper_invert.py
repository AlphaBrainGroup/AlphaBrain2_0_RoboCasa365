"""Gripper direction conversion for framework.data_engine_adapter.gripper_action_invert.

For configured inputs, invert the valid gripper entries of the normalized 80D action
vector (left at 16, right at 45). Inference reverses this transform before
denormalization. The evaluation override accepts auto, on and off.

The DataLoader maps the gripper affinely, lower -> -1 and upper -> +1, then clips to +-1.5; negating the native value
and negating the normalized value agree exactly when lower == -upper. Loader build checks this for every listed
source on the statistics it binds (check_loader_statistics); inference checks the checkpoint's statistics group.
Absent or empty, nothing changes anywhere: no processor key, no check, the same batches.

Configuration helpers stay NumPy- and torch-free (configuration inspection runs without them).
"""

import json
from pathlib import Path

KEY = "gripper_action_invert"
DIMS = (16, 45)  # action gripper of the left and the right arm in the DataLoader's 80D layout
WIDTH = 80
OVERRIDES = ("auto", "on", "off")  # evaluation: the checkpoint's recipe, always, never
PROCESSORS = (
    "inference_support.integrations.alphavla_rc1:AlphaVLAProcessor",
    "inference_support.integrations.alphavla_rc1:AlphaVLAHarnessProcessor",
    "inference_support.dataloader.processors.alphavla:AlphaVLAProcessor",
    "inference_support.dataloader.processors.alphavla_harness:AlphaVLAHarnessProcessor",
)


def names(adapter):
    """The validated dataset names of framework.data_engine_adapter (a mapping or None); [] when the key is absent."""
    value = (adapter or {}).get(KEY, [])
    if not isinstance(value, (str, bytes, dict)) and hasattr(value, "__iter__"):
        value = list(value)  # OmegaConf ListConfig
    if (
        not isinstance(value, list)
        or any(not isinstance(name, str) or not name.strip() for name in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(f"framework.data_engine_adapter.{KEY} must be a list of distinct dataset names, got {value!r}")
    return value


def check_usable(adapter, *, normalization, action_dim):
    """Recipe-level preconditions (--check-config): the switch acts on DataLoader-normalized 80D actions only."""
    listed = names(adapter)
    if listed and (normalization != "data_engine" or action_dim != WIDTH):
        raise ValueError(
            f"framework.data_engine_adapter.{KEY} is implemented for normalization data_engine with 80D actions "
            f"(got normalization {normalization!r}, action_dim {action_dim!r})"
        )
    return listed


def install(cfg, raw):
    """Pass the names to the CPU processor of the loading recipe `raw`; a strict no-op when the list is empty.

    Every name must be a top-level source id of the recipe without a group, so that its window samples' dataset_name
    and its sequence rows' dataset_id are the same string.
    """
    listed = names(cfg["framework"].get("data_engine_adapter", {}))
    if not listed:
        return
    sources = {source.get("id"): source for source in raw.get("sources") or () if isinstance(source, dict)}
    for name in listed:
        if name not in sources:
            raise ValueError(f"{KEY} names {name!r}, not a source id of the loading recipe ({sorted(sources)})")
        if sources[name].get("group", name) != name:
            group = sources[name]["group"]
            raise ValueError(f"{KEY} source {name!r} belongs to group {group!r}; list ungrouped sources")
    processor = raw.get("preprocessing", {})
    if processor.get("factory") not in PROCESSORS:
        raise ValueError(f"{KEY} requires the AlphaVLA CPU processor")
    processor.setdefault("config", {})[KEY] = list(listed)


def delivery_statistics(resolved):
    """{source id: normalization setting} of a resolved loading config, the rule checkpoint.save_delivery_normalization
    copies the statistics by: per-source settings, else the shared core.normalization for every source."""
    sources = resolved.get("source_normalization") or {}
    if not sources:
        core = resolved.get("core", {})
        sources = {source["id"]: core.get("normalization") for source in core.get("sources", [])}
    return sources


def check_group(group, name):
    """A DataLoader statistics group: its action gripper ranges must be symmetric about zero for an exact negation."""
    action = group["fields"]["action"]
    for dim in DIMS:
        if action["count"][dim] > 0 and action["lower"][dim] != -action["upper"][dim]:
            raise ValueError(
                f"{KEY}: source {name!r} has action gripper dim {dim} range "
                f"[{action['lower'][dim]}, {action['upper'][dim]}], not symmetric about zero; negating it would not "
                "invert the normalized value exactly"
            )


def check_loader_statistics(cfg, resolved):
    """Loader build: every listed source is normalized by the DataLoader and each of its statistics groups passes
    check_group. resolved is the resolved loading config as a dict. No-op without the switch."""
    listed = names(cfg["framework"].get("data_engine_adapter", {}))
    if not listed:
        return
    settings = delivery_statistics(resolved)
    for name in listed:
        setting = settings.get(name)
        if not setting or not setting.get("enabled", True) or not setting.get("stats_path"):
            raise ValueError(f"{KEY}: source {name!r} has no DataLoader normalization statistics")
        document = json.loads(Path(setting["stats_path"]).read_text(encoding="utf-8"))
        groups = [group for group in (document.get("groups") or {}).values() if group["identity"].get("source") == name]
        if not groups:
            raise ValueError(f"{KEY}: {setting['stats_path']} has no statistics group of source {name!r}")
        for group in groups:
            check_group(group, name)


def inference_inverts(cfg, source, override="auto"):
    """Whether evaluation negates the gripper dims back: auto follows the checkpoint's recipe `cfg` for its benchmark
    source (a recipe without the key: no), on and off force it."""
    if override not in OVERRIDES:
        raise ValueError(f"gripper_invert must be one of {OVERRIDES}, got {override!r}")
    if override != "auto":
        return override == "on"
    return source in names((cfg.get("framework") or {}).get("data_engine_adapter"))


# Batches (torch) ---------------------------------------------------------------------------------------------------


def _negated(values, valid, rows):
    """values [B, ..., 80] with dims DIMS negated where valid [B, ..., 80] (bool) and rows [B] (bool) both hold."""
    import torch

    if values.shape[-1] != WIDTH or valid.shape != values.shape:
        raise ValueError(f"{KEY} needs 80D actions with a mask of the same shape, got {tuple(values.shape)}")
    flip = torch.zeros_like(valid)
    flip[..., list(DIMS)] = valid[..., list(DIMS)]
    flip &= rows.reshape(-1, *([1] * (valid.ndim - 1)))
    return torch.where(flip, -values, values)


def invert_window(batch, listed):
    """Negate the action gripper of the listed samples of a normalized window batch in place (batch.target["action"]
    [B, H, 80] is replaced); returns how many samples were listed."""
    import torch

    target = batch.target
    samples = (batch.meta or {}).get("samples")
    if not isinstance(samples, (list, tuple)) or len(samples) != target["action"].shape[0]:
        raise ValueError(f"{KEY} needs batch.meta.samples with one entry per window sample")
    rows = torch.tensor([sample.get("dataset_name", sample.get("dataset_id")) in listed for sample in samples])
    if not bool(rows.any()):
        return 0
    valid = target["action_mask"] & target["action_row_mask"][..., None]  # [B, H, 80]
    present = target.get("present")
    if present is not None:
        valid = valid & present[:, None, None]
    target["action"] = _negated(target["action"], valid, rows.to(valid.device))
    return int(rows.sum())


def invert_sequence(batch, listed):
    """A view of a normalized [B, T] sequence batch whose actions [B, T, H, 80] have the action gripper of the listed
    rows negated in their valid entries (action_mask, action_row_mask, valid); the batch itself when none is listed."""
    import dataclasses
    from types import SimpleNamespace

    import torch

    meta = batch.meta or {}
    refs, sample_meta = meta.get("sequence_refs"), meta.get("sample_meta") or []
    size = batch.valid.shape[0]
    if not isinstance(refs, (list, tuple)) or len(refs) != size:
        raise ValueError(f"{KEY} needs meta.sequence_refs with one entry per sequence row")
    rows = torch.tensor(
        [
            ((sample_meta[row] if row < len(sample_meta) else None) or {}).get("dataset_name", refs[row]["dataset_id"])
            in listed
            for row in range(size)
        ]
    )
    if not bool(rows.any()):
        return batch
    valid = batch.action_mask & batch.valid[:, :, None, None]  # [B, T, H, 80]
    row_mask = getattr(batch, "action_row_mask", None)
    if row_mask is not None:
        valid = valid & row_mask[..., None]
    actions = _negated(batch.actions, valid, rows.to(valid.device))
    if dataclasses.is_dataclass(batch):
        return dataclasses.replace(batch, actions=actions)  # meta stays the same object: the loader commits through it
    return SimpleNamespace(**{**vars(batch), "actions": actions})


def flip(values):
    """Inference: a model-space chunk [..., 80] (NumPy-convertible) with dims DIMS negated, as a new float32 array."""
    import numpy as np

    values = np.array(values, dtype=np.float32)
    if values.shape[-1] != WIDTH:
        raise ValueError(f"{KEY} flips 80D model actions, got {values.shape}")
    values[..., list(DIMS)] = -values[..., list(DIMS)]
    return values
