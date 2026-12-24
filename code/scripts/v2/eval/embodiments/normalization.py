"""Training contract and source-specific inference normalization (no model imports).

Numerical transforms use the training helpers or the selected DataLoader QuantileNormalizer.
Normalization.set_gripper_invert negates the model's action gripper back before the DataLoader's inverse transform when
the checkpoint was trained with framework.data_engine_adapter.gripper_action_invert (dataloader/gripper_invert.py).
They are imported at use sites because configuration inspection runs without NumPy/Torch/DataLoader.
"""

import hashlib
import json
import sys
from pathlib import Path

from inference_support.dataloader import action_space, gripper_invert
from inference_support.embodiments import get_slot_map


def training_contract(cfg, report, *, native_action_dim, native_state_dim, native_representation=None):
    """Read resolved training fields, without reopening any training datasets or profiles."""
    framework = cfg["framework"]
    engine = cfg["datasets"]["vla_data"]["data_engine"]
    adapter = framework.get("data_engine_adapter") or {}
    resolved = (report.get("data_engine") or {}).get("resolved_loading_config") or {}
    core = resolved.get("core") or {}
    overrides = engine.get("overrides") or {}
    model_report = report.get("effective_model_config") or {}
    effective = (model_report.get("alphamodel") or framework.get("alphamodel") or {}).get("effective_framework", {})
    action = {**effective.get("action_model", {}), **framework["action_model"]}
    action_dim, horizon = action["action_dim"], action["action_horizon"]
    state = {**effective.get("state", {}), **framework.get("state", {})}
    state_enabled = bool(adapter.get("state", {}).get("enabled", False))
    state_mode = state.get("mode", "A")
    expected_state_dim = native_state_dim if action_dim == native_action_dim else 80
    state_dim = state.get("state_dim", expected_state_dim)
    # Mode A writes the observed state to text; its unused fast-encoder width is immaterial.
    if not state_enabled or state_mode == "A":
        state_dim = expected_state_dim
    if action_dim not in (native_action_dim, 80) or state_dim != expected_state_dim:
        raise ValueError("Checkpoint action/state dimensions do not match the benchmark embodiment")
    if type(horizon) is not int or horizon < 1:
        raise ValueError("Invalid checkpoint action horizon")
    if resolved.get("loader", {}).get("horizon", horizon) != horizon:
        raise ValueError("Checkpoint model horizon differs from its training data horizon")
    representation = core.get("eef_delta_reference")
    if representation is None:
        representation = overrides.get("target", {}).get("action", {}).get("representation")
    slot_name = adapter.get("slot_map")
    space = action_space.settings(adapter)
    if action_space.configured(adapter):
        action_space.check_usable(
            adapter,
            normalization=adapter.get("normalization", "v2"),
            norm_stats_path=adapter.get("norm_stats_path"),
            slot_map=slot_name,
        )
        if slot_name != "panda_joint" or native_action_dim != 8:
            raise ValueError("Action-space switches are implemented only by the panda_joint embodiment")
    if slot_name is not None:
        # EEF reference settings do not transform native joints; the adapter records their delta switch.
        representation = "delta_joint" if space["delta_action_mask"] is not None else "absolute"
    elif representation is None and action_dim == native_action_dim:
        representation = native_representation
    if not isinstance(representation, str) or not representation:
        raise ValueError("Checkpoint training action representation is missing or unsupported")
    unit = resolved.get("unit", overrides.get("read", {}).get("unit", "window"))
    if unit not in ("window", "sequence"):
        raise ValueError(f"Unsupported training read unit: {unit}")
    pixels = core.get("max_image_pixels", overrides.get("runtime", {}).get("max_image_pixels"))
    if unit == "window" and (type(pixels) is not int or pixels <= 0):
        raise ValueError("Window checkpoint must declare runtime.max_image_pixels")
    cameras = list(engine.get("cameras") or [])
    recorded_cameras = resolved.get("preprocessing", {}).get("config", {}).get("cameras", cameras)
    if cameras != recorded_cameras:
        raise ValueError("Configuration cameras differ from build_report training cameras")
    execution = framework.get("execution_horizon", effective.get("execution_horizon", 8))
    if type(execution) is not int or not 1 <= execution <= horizon:
        raise ValueError("execution_horizon must lie within the action horizon")
    return {
        "unit": unit,
        "max_image_pixels": pixels if unit == "window" else None,
        "image_resize": core.get("image_resize", overrides.get("runtime", {}).get("image_resize")),
        "representation": representation,
        "action_dim": action_dim,
        "state_dim": state_dim,
        "horizon": horizon,
        "execution_horizon": execution,
        "cameras": cameras,
        "camera_policy": adapter.get("camera_policy", "all"),
        "state_enabled": state_enabled,
        "state_mode": state_mode,
        "normalization": adapter.get("normalization", "v2"),
        **({"observation_history": dict(core['observation_history'])}
           if core.get('observation_history') is not None else {}),
        **({"slot_map": slot_name} if slot_name is not None else {}),
    }


def select_statistics(checkpoint, source, external=None):
    bundle = Path(checkpoint) / "data_engine_normalization"
    entry = None
    manifest_path = bundle / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format") != "data_engine_normalization.v1":
            raise ValueError("Unknown checkpoint normalization manifest format")
        entry = manifest["sources"].get(source)
    if entry is not None:
        path = (bundle / entry["file"]).resolve()
        if not path.is_relative_to(bundle.resolve()):
            raise ValueError("Normalization file escapes checkpoint bundle")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError("Checkpoint normalization sha256 mismatch")
        origin = "checkpoint"
    elif external is not None:
        path = Path(external).resolve()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        origin = "external"
    else:
        raise ValueError(
            f"Checkpoint has no normalization statistics for {source}; "
            "zero-shot evaluation requires --normalization-stats FILE"
        )
    return path, {"mode": "data_engine", "source": source, "origin": origin, "path": str(path), "sha256": digest}


def validate_native_statistics(path, *, expected_dim=14):
    """Validate a native q01/q99 file without importing numerical dependencies."""
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"Missing native normalization statistics: {path}")
    document = json.loads(path.read_text(encoding="utf-8"))
    widths = [len(document.get(kind, {}).get(key, [])) for kind in ("action", "state") for key in ("q01", "q99")]
    if any(width != expected_dim for width in widths):
        raise ValueError(f"Native normalization statistics must have {expected_dim} dimensions")
    return path


def load_native_statistics(path, *, expected_dim=14, slot_map=None):
    """Load native q01/q99 statistics and optionally lift them into model slots."""
    from inference_support.dataloader.normalization import load_norm_stats

    path = validate_native_statistics(path, expected_dim=expected_dim)
    stats = load_norm_stats(path)
    if slot_map is not None:
        stats = slot_map.lift_stats(stats)
    return stats, hashlib.sha256(path.read_bytes()).hexdigest()


class Normalization:
    @classmethod
    def from_native_stats(cls, stats, info):
        result = cls()
        result.mode = "v2"
        result.clip = True
        result.stats = stats
        result.state_stats = stats
        result.info = info
        result.normalizer = None
        result.action_mask = None
        return result

    @classmethod
    def from_checkpoint(
        cls, cfg, checkpoint, contract, *, source, statistics_group=None, action_mask=None, normalization_stats=None
    ):
        result = cls()
        result.mode = contract["normalization"]
        result.stats = None
        result.state_stats = None
        result.normalizer = None
        result.action_mask = action_mask
        adapter = cfg["framework"].get("data_engine_adapter", {})
        result.clip = action_space.settings(adapter)["clip_normalized"]
        slot_map = None
        if adapter.get("slot_map") is not None:
            slot_map = get_slot_map(adapter["slot_map"])
        if result.mode == "v2":
            if normalization_stats is not None:
                raise ValueError("--normalization-stats is only for data_engine benchmark statistics")
            path = Path(checkpoint) / "norm_stats.json"
            configured = adapter.get("norm_stats_path")
            if path.is_file():
                from inference_support.dataloader.normalization import load_norm_stats

                result.stats = load_norm_stats(path)
                action_space.check_statistics(result.stats, adapter.get("delta_action_mask"), contract.get("horizon"))
                if slot_map is not None:
                    result.stats = slot_map.lift_stats(result.stats)
            elif configured:
                raise ValueError("Checkpoint is missing norm_stats.json")
            result.info = {
                "mode": "v2",
                "source": source,
                "origin": "checkpoint" if result.stats else "none",
                "path": str(path.resolve()) if result.stats else None,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if result.stats else None,
            }
            result.state_stats = result.stats
            if result.stats is None and contract["state_enabled"]:
                from inference_support.dataloader.batch import read_state_bounds

                settings = adapter["state"]
                low, high = read_state_bounds(settings)
                if slot_map is not None:
                    low, _ = slot_map.lift(low)
                    high, _ = slot_map.lift(high)
                result.state_stats = {"state": {"q01": low, "q99": high}}
                result.info["state_statistics"] = {"path": settings["stats_path"], "sha256": settings["stats_sha256"]}
        elif result.mode == "data_engine":
            path, result.info = select_statistics(checkpoint, source, normalization_stats)
            document = json.loads(path.read_text(encoding="utf-8"))
            result.group = statistics_group(document, source, contract["representation"], contract["horizon"])
            result.action_metadata = document["groups"][result.group]["identity"]
            from data_engine.loading.normalization import QuantileNormalizer

            result.normalizer = QuantileNormalizer.from_file(path)
            result.info.update(
                group=result.group,
                stats_id=result.normalizer.stats_id,
                horizon=contract["horizon"],
                representation=contract["representation"],
            )
        else:
            raise ValueError(f"Unknown checkpoint normalization: {result.mode}")
        return result

    def set_gripper_invert(self, cfg, override="auto"):
        """Whether actions() negates the gripper dims 16 and 45 of the model's chunk before denormalizing.

        The default follows gripper_action_invert in the checkpoint. The "on" and "off" settings
        override it. Only DataLoader-normalized checkpoints support this. The statistics group must
        have a gripper range symmetric about zero. info gains "gripper_invert" when it is on or overridden; an "auto"
        evaluation that does not invert keeps info, and so the server metadata, as before. "off" for a checkpoint
        whose recipe lists the source prints a warning to standard error: the simulator then gets the gripper in the
        direction the model was trained on, the reverse of its own.
        """
        data_engine = getattr(self, "mode", None) == "data_engine"
        source = (getattr(self, "action_metadata", None) or {}).get("source") if data_engine else None
        if source is None:
            source = (getattr(self, "info", None) or {}).get("source")
        self.gripper_invert = gripper_invert.inference_inverts(cfg, source, override)
        if override == "off" and gripper_invert.inference_inverts(cfg, source):
            print(
                f"WARNING: gripper_invert off, but the checkpoint was trained with {gripper_invert.KEY} listing "
                f"{source!r}: its action gripper reaches the simulator reversed",
                file=sys.stderr,
                flush=True,
            )
        if self.gripper_invert:
            if not data_engine:
                raise ValueError(f"{gripper_invert.KEY} is implemented for DataLoader-normalized checkpoints only")
            gripper_invert.check_group(self.normalizer.document["groups"][self.group], source)
        if self.gripper_invert or override != "auto":
            self.info["gripper_invert"] = {
                "override": override,
                "applied": self.gripper_invert,
                "dims": list(gripper_invert.DIMS) if self.gripper_invert else [],
            }

    def state(self, values, mask):
        import numpy as np

        if self.normalizer is None:
            if self.state_stats is None:
                return np.where(mask, values, 0).astype(np.float32)
            from inference_support.dataloader.normalization import normalize

            return normalize(values, self.state_stats, "state", mask, clip=self.clip)
        import torch

        return self.normalizer.transform(
            torch.as_tensor(values)[None], torch.as_tensor(mask)[None], [self.group], "state"
        )[0].numpy()

    def actions(self, values):
        if getattr(self, "gripper_invert", False):
            values = gripper_invert.flip(values)  # back to the source's own gripper direction (set_gripper_invert)
        if self.normalizer is None:
            if self.stats is None:
                return values
            from inference_support.dataloader.normalization import denormalize_action

            return denormalize_action(values, self.stats, clip=self.clip)
        import torch

        tensor = torch.as_tensor(values)
        mask = self.action_mask(tensor)
        return self.normalizer.transform(tensor, mask, [self.group] * len(tensor), "action", inverse=True).numpy()
