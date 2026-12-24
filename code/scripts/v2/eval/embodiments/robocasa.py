"""RoboCasa camera80 observations and contextual controller conversion.

The batch server cannot know the base yaw before a future physical step. Its
12-column ``robocasa_camera_targets`` payload therefore carries unmodified
camera-frame targets, NOT ready-to-execute native commands. ``commands_from_chunk``
decodes the full chunk in the worker using the measured yaw before each step.
This preserves cumulative rotations and defers clipping until after rotation.
Numerical imports stay in worker methods so CPU configuration tools remain dependency-free.
"""

from .normalization import Normalization, gripper_invert, select_statistics

CAMERA_VIEWS = ("agentview_left", "agentview_right", "wrist")
CAMERA_KEYS = ("observation.images.robot0_agentview_left", "observation.images.robot0_agentview_right",
               "observation.images.robot0_eye_in_hand")
NATIVE_SCHEMA = "robocasa.native80.v1"
NATIVE_ACTION_SPACE = "robocasa_native_commands"


def camera_mapping(roles):
    """Explicit role selection; never infer wrist identity from an 80D arm slot."""
    if roles is None:
        return dict(zip(CAMERA_VIEWS, CAMERA_KEYS))
    if (
        not isinstance(roles, dict)
        or not roles
        or not set(roles) <= set(CAMERA_VIEWS)
        or any(not isinstance(value, str) or not value.strip() for value in roles.values())
        or len(set(roles.values())) != len(roles)
    ):
        raise ValueError("camera_roles must map RoboCasa views to distinct nonempty training camera keys")
    return dict(roles)


def _chunk(values, width):
    import numpy as np

    values = np.asarray(values, dtype=np.float32)
    if (values.ndim not in (2, 3) or values.shape[-1] != width or values.shape[-2] == 0
            or not np.isfinite(values).all()):
        raise ValueError(f"RoboCasa actions must be finite nonempty [H,{width}] or [B,H,{width}] chunks")
    return values


def commands_from_chunk(chunk, R_base_camera, *, representation, base_yaw_since_anchor):
    """Full wire chunk -> native base4/mode/arm6/gripper commands with measured yaw.

    Column 4 is reserved (zero); mode is reconstructed by DataLoader. The worker
    calls this with the current yaw minus the observation's anchor yaw, then
    executes only the corresponding row. No prediction of future yaw is needed.
    """
    import numpy as np
    from data_engine.shared.adapters.robocasa_commands import commands_from_action80

    wire = _chunk(chunk, 12)
    if (np.any(wire[..., 4] != 0) or base_yaw_since_anchor is None
            or not np.isfinite(base_yaw_since_anchor).all()):
        raise ValueError("Camera-target payload requires a zero reserved column and finite measured yaw")
    values = np.zeros((*wire.shape[:-1], 80), dtype=np.float32)
    values[..., 58:62], values[..., 7:13], values[..., 16] = wire[..., :4], wire[..., 5:11], wire[..., 11]
    return commands_from_action80(values, R_base_camera, representation=representation,
                                  base_yaw_since_anchor=base_yaw_since_anchor).astype(np.float32)


class Embodiment:
    native_action_dim = 12
    native_state_dim = 16
    native_representation = "sequential"
    control_hz = 20

    def __init__(self, action_dim, *, representation, cameras, camera_policy="all", camera_roles=None):
        if action_dim != 80:
            raise ValueError("RoboCasa evaluation requires camera80 action_dim=80")
        if representation not in ("sequential", "relative_to_current"):
            raise ValueError(f"Unsupported RoboCasa action representation: {representation}")
        if camera_policy not in ("all", "available"):
            raise ValueError("camera_policy must be all or available")
        if (not cameras or any(not isinstance(key, str) or not key for key in cameras)
                or len(set(cameras)) != len(cameras)):
            raise ValueError("Training cameras must be a nonempty ordered list of distinct names")
        if camera_roles is None and not set(cameras) <= set(CAMERA_KEYS):
            raise ValueError("RoboCasa zero-shot cameras require explicit camera_roles")
        roles = camera_mapping(camera_roles)
        indices = {training: CAMERA_VIEWS.index(view) for view, training in roles.items()}
        if camera_policy == "all" and any(camera not in indices for camera in cameras):
            raise ValueError("RoboCasa lacks a required training camera (camera_policy=all)")
        self.camera_order = [camera for camera in cameras if camera in indices]
        if not self.camera_order:
            raise ValueError("RoboCasa has none of the configured training cameras")
        self._camera_indices = [indices[camera] for camera in self.camera_order]
        self.camera_roles = roles
        self.action_dim, self.state_dim, self.representation = action_dim, 80, representation
        self.metadata = {"action_space": "robocasa_camera_targets", "action_dim": 12,
                         "representation": representation, "requires_step_context": True,
                         "camera_order": list(self.camera_order), "camera_roles": dict(roles)}

    def images(self, frames):
        if not isinstance(frames, (list, tuple)) or len(frames) != 3:
            raise ValueError("RoboCasa requests need left agentview, right agentview, wrist images in that order")
        return [frames[index] for index in self._camera_indices]

    def state(self, native):
        """Native state plus episode origin/unwrapped yaw -> camera80 state and mask.

        Context travels inside each example's state, keeping this adapter stateless
        when the server batches different scenes. The worker measures the support
        body's pose, the same body used by the DataLoader conversion.
        """
        import numpy as np

        if native is None:
            return np.zeros(80, np.float32), np.zeros(80, bool)
        if not isinstance(native, dict):
            raise ValueError("RoboCasa state requires the native vector and episode reference context")
        current = np.asarray(native["state"], dtype=np.float64).copy()
        initial = np.asarray(native["initial_state"], dtype=np.float64).copy()
        if current.shape != (16,) or initial.shape != (16,):
            raise ValueError("RoboCasa current and initial states must have shape [16]")
        # The vendor mapper handles nonfinite observations; zero quaternions also
        # denote missing orientation, rather than a finite but invalid rotation.
        for row in (current, initial):
            for part in (slice(3, 7), slice(10, 14)):
                if np.linalg.norm(row[part]) == 0:
                    row[part] = np.nan
        yaw_start, yaw = float(native["yaw_start"]), float(native["yaw"])
        base_valid = (bool(native["base_valid"]) and np.isfinite(current[:7]).all()
                      and np.isfinite(initial[:7]).all() and np.isfinite([yaw_start, yaw]).all())
        from data_engine.loading.semantics.robocasa_camera import map_windows

        mapped = map_windows(
            np.stack([current, current])[None], np.ones((1, 2), bool),
            np.zeros((1, 1, 12)), np.zeros((1, 1, 12), bool), initial[None],
            np.array([yaw_start]), np.array([yaw]), np.array([base_valid]),
            {CAMERA_KEYS[0]: native["mount"]})
        return mapped["state"][0], mapped["state_mask"][0]

    def action_dim_mask(self):
        """[action_dim] bool: the model action dimensions this robot acts on.

        Sampling a checkpoint with action_model.strict_dim_mask keeps every other dimension at zero; training
        took the same mask per row from the data engine, and the inverse normalization reads the same dimensions.
        """
        import torch

        return _action_mask(torch.zeros(1, 80))[0].numpy()

    def actions(self, values):
        """Denormalized camera80 -> lossless 12-column camera-target transport.

        Keep the entire H-row block in its training representation. The unused
        native mode column stays zero until the worker reconstructs commands.
        """
        import numpy as np

        values = _chunk(values, 80)
        wire = np.zeros((*values.shape[:-1], 12), dtype=np.float32)
        wire[..., :4], wire[..., 5:11], wire[..., 11] = values[..., 58:62], values[..., 7:13], values[..., 16]
        return wire

    def warmup_observation(self):
        import numpy as np

        frame = np.full((256, 256, 3), 127, dtype=np.uint8)
        return {"images": [frame, frame, frame], "state": None}


class NativeEmbodiment(Embodiment):
    """Source-ordered state16 and executable command12 inside 80D model tensors."""

    def __init__(self, action_dim, *, representation, **kwargs):
        if representation != "sequential":
            raise ValueError("Native RoboCasa actions require sequential commands")
        super().__init__(action_dim, representation=representation, **kwargs)
        self.metadata.update(action_space=NATIVE_ACTION_SPACE, requires_step_context=False)

    def state(self, native):
        if native is None:
            return super().state(native)
        from data_engine.shared.adapters.robocasa_native import pack_native_state

        return pack_native_state(native["state"] if isinstance(native, dict) else native)

    def action_dim_mask(self):
        import torch

        return _native_action_mask(torch.empty(80)).numpy()

    def actions(self, values):
        from data_engine.shared.adapters.robocasa_commands import native_commands_from_action80

        return native_commands_from_action80(_chunk(values, 80), for_execution=True)


def _robocasa_sources(report):
    sources = (report.get("data_engine") or {}).get("resolved_loading_config", {}).get("core", {}).get("sources", [])
    return [source for source in sources if source.get("adapter") == "robocasa_camera80_v1"]


def select_embodiment(report):
    sources = _robocasa_sources(report)
    native = [source for source in sources if source.get("robocasa_vector_layout") == "native"]
    if native:
        if len(native) != len(sources):
            raise ValueError("Checkpoint mixes native and camera-frame RoboCasa vector layouts")
        return NativeEmbodiment
    return Embodiment


class NativeNormalization(Normalization):
    def set_gripper_invert(self, cfg, override="auto"):
        if override not in ("auto", "off") or gripper_invert.names(cfg["framework"].get("data_engine_adapter")):
            raise ValueError("Native RoboCasa retains its recorded close-positive gripper commands")


def native_statistics_group(document, source, representation, horizon):
    if representation != "sequential" or document.get("horizon") != horizon:
        raise ValueError("Native RoboCasa statistics must match the sequential checkpoint horizon")
    matches = [
        key for key, group in document.get("groups", {}).items()
        if group["identity"].get("source") == source
        and group["identity"].get("canonical_schema") == NATIVE_SCHEMA
        and group["identity"].get("action_reference") == "each_action_row"
        and group["identity"].get("gripper_action_direction") == "close_positive"
        and group["identity"].get("source_gripper_action_direction") == "close_positive"
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one {source} native RoboCasa normalization group, found {len(matches)}")
    return matches[0]


def validate_native_shared_statistics(document, source_ids, horizon):
    shared = document.get("shared_statistics") or {}
    fitted_sources = set(shared.get("sources", []))
    reuse = document.get("scale_reuse") or {}
    reused_sources = set(reuse.get("sources", []))
    active_sources = set(source_ids)
    bound_sources = set((document.get("catalog_binding") or {}).keys())
    if fitted_sources - active_sources and bound_sources == active_sources:
        # Restrict the shared scale to the active bindings.
        fitted_sources &= active_sources
    declared_sources = fitted_sources | reused_sources
    if (shared.get("schema") != "data_engine.shared_numeric_statistics.v1"
            or not fitted_sources or fitted_sources & reused_sources
            or declared_sources - active_sources):
        raise ValueError("Expected shared native RoboCasa statistics for every training source")
    groups = {source: document["groups"][native_statistics_group(document, source, "sequential", horizon)]
              for source in source_ids}
    missing_sources = active_sources - declared_sources
    if missing_sources:
        # Older incremental exports can have a bound copy of the source group
        # but omit its name from scale_reuse.sources. Verify the copied group.
        reference = groups[min(fitted_sources)]
        if (bound_sources != active_sources or not reuse.get("reference") or not reuse.get("sha256")
                or any(groups[source] != {**reference, "identity": {**reference["identity"], "source": source}}
                       for source in missing_sources)):
            raise ValueError("Expected shared native RoboCasa statistics for every training source")
    fields = [group["fields"] for group in groups.values()]
    if any(field != fields[0] for field in fields[1:]):
        raise ValueError("RoboCasa sources have different normalization scales")


def normalization(cfg, checkpoint, report, contract, normalization_stats=None):
    if contract["action_dim"] != 80:
        raise ValueError("RoboCasa normalization requires 80D actions/state")
    matches = [item["id"] for item in _robocasa_sources(report)]
    if select_embodiment(report) is NativeEmbodiment:
        if contract["normalization"] != "data_engine":
            raise ValueError("Native RoboCasa requires DataLoader normalization")
        source = matches[0]
        if len(matches) > 1:
            import json

            if normalization_stats is not None:
                raise ValueError("Mixed RoboCasa evaluation requires the checkpoint's shared native statistics")
            bindings = [select_statistics(checkpoint, name) for name in matches]
            if len({info["sha256"] for _, info in bindings}) != 1:
                raise ValueError("RoboCasa checkpoint sources bind different statistics documents")
            validate_native_shared_statistics(json.loads(bindings[0][0].read_text()), matches, contract["horizon"])
        return NativeNormalization.from_checkpoint(
            cfg, checkpoint, contract, source=source, statistics_group=native_statistics_group,
            action_mask=_native_action_mask, normalization_stats=normalization_stats)
    if len(matches) > 1:
        raise ValueError("Multiple RoboCasa normalization sources in training checkpoint")
    return Normalization.from_checkpoint(
        cfg, checkpoint, contract, source=matches[0] if matches else "policy",
        statistics_group=statistics_group, action_mask=_action_mask, normalization_stats=normalization_stats)


def statistics_group(document, source, representation, horizon):
    if document.get("horizon") != horizon:
        raise ValueError(f"Normalization horizon {document.get('horizon')} differs from checkpoint horizon {horizon}")
    if representation not in ("sequential", "relative_to_current"):
        raise ValueError(f"Unsupported RoboCasa action representation: {representation}")
    relative = representation == "relative_to_current"
    suffix = ".eef_relative_to_current.v1" if relative else ""
    schemas = {"robocasa.camera80.v3" + suffix, "robocasa.camera80.v4" + suffix}
    required = {"source": source, "embodiment": "panda_omron",
                "eef_delta_reference": "relative_to_current" if relative else "recorded_command_rows",
                "eef_delta_frame": "chunk_anchor_agentview_left_optical",
                "camera_frame_convention": "opencv_right_down_forward",
                "gripper_normalization": "separate_state_action"}
    units = {"eef_translation_delta": "m_commanded_osc_offset",
             "eef_rotation_delta": "rad_rotation_vector_0.1_per_command"}
    matches = []
    for key, group in document.get("groups", {}).items():
        identity = group["identity"]
        schema = identity.get("canonical_schema")
        # v4 makes the gripper direction explicit. The simulator inverse consumes
        # close-positive commands; training's optional flip is undone separately.
        if schema == "robocasa.camera80.v4" + suffix and (
            identity.get("gripper_action_direction") != "close_positive"
            or identity.get("source_gripper_action_direction") != "close_positive"
        ):
            continue
        if (schema in schemas
                and all(identity.get(name) == value for name, value in required.items())
                and all(identity.get("units", {}).get(name) == value for name, value in units.items())):
            matches.append(key)
    if len(matches) != 1:
        raise ValueError(
            f"Expected one {source} RoboCasa normalization group for "
            f"{representation}; found {len(matches)}"
        )
    binding = document.get("catalog_binding", {}).get(source)
    if binding is not None and binding.get("eef_delta_reference", "sequential") != representation:
        raise ValueError("Statistics catalog action representation differs from checkpoint")
    return matches[0]


def _action_mask(tensor):
    import torch

    mask = tensor.new_zeros(tensor.shape, dtype=torch.bool)
    mask[..., 7:13] = True
    mask[..., 16] = True
    mask[..., 58:62] = True
    return mask


def _native_action_mask(tensor):
    import torch

    mask = tensor.new_zeros(tensor.shape, dtype=torch.bool)
    mask[..., :12] = True
    return mask
