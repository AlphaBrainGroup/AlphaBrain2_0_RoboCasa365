"""Validate request spatial slots and build the training renderer's Harness package.

This boundary never formats prompts. Goal images traverse the observation resize
function before AlphaVLA's shared renderer and VLM processor consume them.

A 3D goal pose is accepted only when the checkpoint's action frame is established and its goal_pose_frames category
equals the requested frame. Training writes no 3D slot for a source whose action frame it cannot name (no metadata, no
label, an unlisted label), so such a request is refused unless the entry point was built with
allow_unverified_goal_frame=True, which accepts it and logs a warning once per reason.

Inputs: one request example (points, goal_image, goal_image_camera), its processed observation views, and the
policy's resize function. Output: a HarnessConditions package, or None when no spatial field is supplied.
"""

import logging
import math
from collections.abc import Mapping
from numbers import Real

logger = logging.getLogger(__name__)

FIELDS = ("points", "goal_image", "goal_image_camera")
POINT_2D_LIMIT = 1000  # training writes u / width * 1000 with u < width, so valid values lie in [0, 1000)


def supplied(example):
    """Whether a request supplies any spatial field; null and an empty points list both mean absent."""
    for key in FIELDS:
        value = example.get(key)
        if value is None or (key == "points" and isinstance(value, (list, tuple)) and not value):
            continue
        return True
    return False


class ExternalConditions:
    """Recipe-bound validator; action metadata is trusted checkpoint/embodiment metadata."""

    def __init__(self, core, cameras, *, cfg=None, source=None, action_metadata=None, allow_unverified_goal_frame=False):
        self.render = getattr(core, "harness_cfg", None)
        self.cameras = list(cameras or [])
        # Lightweight policy cores may expose only attribute-based supervision config.
        # They need no data-engine settings unless external spatial fields are supplied.
        framework = cfg.get("framework", {}) if isinstance(cfg, Mapping) else {}
        self.settings = (framework.get("data_engine_adapter") or {}).get("harness") or {}
        self.source = source
        self.action_metadata = action_metadata
        self.enabled = getattr(core, "harness_inputs", None)
        self.allow_unverified_goal_frame = bool(allow_unverified_goal_frame)
        self._warned = set()

    def _allow(self, slot):
        if self.render is None or self.render.get("mode") != "steerable":
            raise ValueError(f"{slot} requires a steerable Harness checkpoint")
        if self.enabled is not None and slot not in self.enabled:
            raise ValueError(f"{slot} is disabled by harness.inputs")
        if self.render.get("slot_format") != "fixed":
            raise ValueError("External spatial conditions require harness.slot_format=fixed")

    def _main_camera(self):
        camera = (self.settings.get("main_camera_by_dataset") or {}).get(self.source)
        if camera is None:
            camera = self.settings.get("main_camera")
        if camera is None:
            index = int(self.render.get("main_view", 0))
            camera = self.cameras[index] if index < len(self.cameras) else None
        if camera is None or camera not in self.cameras:
            raise ValueError("External 2D/goal_image requires the recipe's main camera in the observation")
        return camera

    def action_frame_category(self):
        """(category, None) through training's action_frame_label and goal_pose_frames, or (None, reason) when the
        checkpoint's action frame cannot be established; category is base, camera or none."""
        if self.action_metadata is None:
            return None, (
                "the checkpoint has no action_metadata (every normalization: v2 checkpoint, and SequencePolicy / "
                "HarnessPolicy built without action_metadata)"
            )
        from types import SimpleNamespace

        from inference_support.dataloader.processors.action_frame import action_frame_label
        from inference_support.dataloader.processors.frame_map import FrameNames

        batch = SimpleNamespace(meta={"samples": [self.action_metadata]})
        name = action_frame_label(batch, 0)
        if name is None:
            return None, "the normalization identity has no eef_delta_frame (nor eef_action_anchor.frame)"
        category = FrameNames(self.settings.get("goal_pose_frames", {})).category(name, "action", 0, batch)
        if category is None:
            if name == "per_arm":
                return None, (
                    "action frame 'per_arm' has no eef_delta_frame_by_arm, or an arm label is not in the recipe's "
                    "harness.goal_pose_frames"
                )
            return None, f"action frame {name!r} is not in the recipe's harness.goal_pose_frames"
        return category, None

    def _check_frame(self, frame):
        category, reason = self.action_frame_category()
        if category is None:
            if not self.allow_unverified_goal_frame:
                raise ValueError(
                    f"Refusing 3D pose frame {frame!r}: cannot verify the checkpoint's action frame because {reason}. "
                    "Training writes no 3D slot for such a source. Only if the caller guarantees the pose is in the "
                    "trained action frame, build the policy with allow_unverified_goal_frame=True "
                    "(server_policy.py --allow-unverified-goal-frame)"
                )
            if reason not in self._warned:
                self._warned.add(reason)
                logger.warning(
                    "allow_unverified_goal_frame: accepted 3D pose frame %r without a verified action frame (%s)",
                    frame,
                    reason,
                )
            return
        if category != frame:
            raise ValueError(f"3D pose frame {frame!r} does not match checkpoint action frame category {category!r}")

    def prepare(self, example, views, resize):
        """Return HarnessConditions or None; views are processed PIL observations in camera order."""
        if not supplied(example):
            return None
        from alphamodel.model.framework.alphavla import _frame
        from alphamodel.model.interfaces import HarnessConditions, TargetPoint
        from scripts.v2.infer.sequence_policy import _as_chw

        points = example.get("points")
        if points is None:
            points = []
        if not isinstance(points, (list, tuple)):
            raise ValueError("points must be a list of {coords, frame, label?} mappings")
        if self.render is None or self.render.get("mode") != "steerable":
            raise ValueError("External spatial conditions require a steerable Harness checkpoint")
        arms = list(self.render.get("slot_arms", [None]))
        count = (self.settings.get("arms_by_dataset") or {}).get(self.source)
        if count is not None:
            arms = [None] if count == 1 else ["left", "right"]
        result, occupied, pose_frame = [], set(), None
        for point in points:
            if not isinstance(point, Mapping) or set(point) - {"coords", "frame", "label"}:
                raise ValueError("Each points entry must contain coords, frame and optional label")
            frame = point.get("frame")
            if frame not in ("main", "base", "camera"):
                raise ValueError("points.frame must be main (2D), base or camera (3D pose)")
            slot, width = ("point_2d", 2) if frame == "main" else ("point_3d", 9)
            self._allow(slot)
            coords = point.get("coords")
            if not isinstance(coords, (list, tuple)) or len(coords) != width:
                raise ValueError(f"{slot} coords must contain {width} finite numbers")
            if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v) for v in coords):
                raise ValueError(f"{slot} coords must contain {width} finite numbers")
            if frame == "main":
                self._main_camera()
                if any(v < 0 or v >= POINT_2D_LIMIT for v in coords):
                    raise ValueError(f"point_2d coords must be in [0, {POINT_2D_LIMIT})")
            else:
                if (
                    self.render.get("goal_pose_rotation", "rpy") != "rot6d"
                    or self.render.get("pose_route", "text") != "text"
                ):
                    raise ValueError("External 9-number poses require goal_pose_rotation=rot6d and pose_route=text")
                if (self.render.get("goal_pose_orientation") or {}).get(frame) == "omit":
                    raise ValueError(f"Checkpoint omits {frame} pose orientation")
                self._check_frame(frame)
                if pose_frame is not None and pose_frame != frame:
                    raise ValueError("All 3D points must share one pose frame")
                pose_frame = frame
            label = point.get("label")
            if label not in arms or (frame, label) in occupied:
                raise ValueError(f"points.label must name one free arm slot in {arms!r}")
            occupied.add((frame, label))
            # Match the training processor's numeric boundary, including NumPy scalars from msgpack.
            result.append(TargetPoint(tuple(float(value) for value in coords), frame=frame, label=label))
        goal, camera = example.get("goal_image"), example.get("goal_image_camera")
        if goal is None and camera is not None:
            raise ValueError("goal_image_camera requires goal_image")
        if goal is not None:
            self._allow("goal_image")
            if not isinstance(camera, str) or not camera:
                raise ValueError("goal_image requires goal_image_camera")
            if camera != self._main_camera():
                raise ValueError("goal_image_camera must be the recipe's main camera")
            goal = _frame(resize([_as_chw(goal)])[0])  # uint8 [3,H,W] -> training-sized PIL RGB
            if goal.size != views[self.cameras.index(camera)].size:
                raise ValueError("goal_image must have the same processed size as its observation camera")
        return HarnessConditions(points=result, goal_image=goal, arms=arms, pose_frame=pose_frame)
