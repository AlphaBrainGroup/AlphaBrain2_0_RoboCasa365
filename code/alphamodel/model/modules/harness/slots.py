"""Fixed Harness slots (Harness v1): every slot is written, a missing value as null, unless
harness.null_slots is "omit" (below).

    <|repo_name|>
    Speed (s): 14
    Quality: 5
    Mistake: false
    3D pose (base, m, deg, left): [{"pose_3d": [0.42, -0.1, 0.15, 0, 0, 90], "label": "left gripper"}]
    2D point (main, 0-1000, left): [{"point_2d": [550, 562], "label": "left gripper"}]
    3D pose (base, m, deg, right): null
    2D point (main, 0-1000, right): null
    Subgoal image:<image>                         (or "Subgoal image: null")

harness.slot_value_format "json" writes values in Qwen's grounding style (point_2d as in
Qwen3-VL's cookbook, pose_3d after its bbox_3d); "tuple" writes "(0.42, -0.10, 0.15, 0, 0, 90)" and "(550, 562)".
The orientation is whatever the processor computed; Harness v1 writes it relative to a gripper-down reference.
The subgoal image is passed on unchanged: it is the main camera's frame as the data engine delivers views, so the
VLM processor resizes and normalizes it exactly like the observation views; harness.image_size, which
shrinks the goal and trace images, does not apply here.

Optional episode metadata comes first in harness.metadata_fields order; missing values write JSON null. An empty
list preserves the layout without metadata. One 3D and one 2D slot per arm follow, then the subgoal image (the main
view at the segment end). The 3D slot is the target
end-effector pose itself in harness.pose_frame: position in meters (2 decimals) and roll, pitch, yaw in whole degrees
with R = Rz(yaw) Ry(pitch) Rx(roll). harness.pose_route 'adaln' (version B, pose_condition.py) leaves the 3D lines out:
the pose relative to the current end effector then goes to the DiT time modulation instead. Arms come from the package (`HarnessConditions.arms`) or `framework.harness.slot_arms`. The segment is
written even when nothing is
given, so every sample sees the same layout. The subtask is not a slot: it lives in the answer segment
(`subtask_supervision.autoregressive.given_placement: answer`) and a given one replaces the generated one.

harness.null_slots "omit" (default "write" keeps the layout above): a slot or metadata field without
a value leaves its whole line out, so no null is written, and with nothing given the segment is empty, its marker
included, so the prompt equals the one without the Harness segment. No end marker is added. Training, inference and
evaluation all render through here (AlphaVLA._user_turns), so the key is read from the one framework config.

harness.goal_pose_orientation (default {camera: write, base: write} keeps the layout above): per slot
frame, "omit" writes the 3D slot as a position only, parallel to the 2D point line:

    3D point (base, m, left): [{"point_3d": [0.42, -0.1, 0.15], "label": "left gripper"}]
    3D point (base, m, right): null                  (null_slots "write"; "omit" leaves the line out)

The tuple value format writes "(0.42, -0.10, 0.15)". A 6-value pose in such a frame (an inference caller's full
target) is written as its position too. The recipe sets the key once, in framework.data_engine_adapter.harness next to
goal_pose_frames; the adapter copies it here, so the processor, the
training prompt and every inference entry that builds the model from the run's config read the same value.

harness.goal_pose_rotation (default "rpy" keeps the layouts above) "rot6d" writes a full pose's
orientation as the rotation matrix's first two columns, R[:, 0] then R[:, 1], every value to 2 decimals like the
position, as given (no re-orthonormalization after rounding; -0.0 is written 0.0):

    3D pose (base, m, rot6d): [{"pose_3d": [0.42, -0.1, 0.15, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0], "label": "gripper"}]

(one unnamed arm; a named one writes "(base, m, rot6d, left)" and "left gripper").

The tuple value format writes "(0.42, -0.10, 0.15, 0.00, 1.00, 0.00, 1.00, 0.00, 0.00)". Under rot6d a pose takes 9
values or 3 (a position: written as the position line above); 6 values (a roll / pitch / yaw pose) raise. A frame with
goal_pose_orientation "omit" writes the position line for 3 or 9 values. It is copied from the processor's section like
goal_pose_orientation.
"""

import json
import math

from omegaconf import ListConfig

from alphamodel.model.interfaces import HarnessConditions, TargetPoint
from alphamodel.model.modules.harness.metadata import METADATA_FIELDS, metadata_lines

SLOT_FORMATS = ("lines", "fixed")  # "lines": absent conditions write nothing | "fixed": the slots above
POSE_FRAMES = ("base", "camera")  # robot base frame | main camera frame at the observation
VALUE_FORMATS = ("tuple", "json")  # slot values as plain tuples | Qwen-style JSON objects with a label
POSE_ROUTES = ("text", "adaln")  # 3D version A: the 3D pose slot | version B: the DiT time modulation, no 3D slot
NULL_SLOTS = ("write", "omit")  # absent values: write null | leave the line out (fixed slots only)
ORIENTATIONS = ("write", "omit")  # 3D slot per frame: position and roll / pitch / yaw | position only
ORIENTATION_DEFAULT = {"camera": "write", "base": "write"}  # harness.goal_pose_orientation
ROTATIONS = ("rpy", "rot6d")  # harness.goal_pose_rotation: roll / pitch / yaw degrees | R[:, 0] and R[:, 1]


def pose_rotation(cfg) -> str:
    """harness.goal_pose_rotation of a framework.harness config (absent: "rpy"), checked."""
    value = cfg.get("goal_pose_rotation", None) or "rpy"
    if value not in ROTATIONS:
        raise ValueError(f"harness.goal_pose_rotation must be one of {ROTATIONS}, got {value!r}")
    return value


def pose_orientation(cfg) -> dict:
    """harness.goal_pose_orientation of a framework.harness config (absent: ORIENTATION_DEFAULT), checked: both frames
    named, each "write" or "omit"."""
    value = cfg.get("goal_pose_orientation", None)
    value = dict(ORIENTATION_DEFAULT if value is None else value)
    if set(value) != set(POSE_FRAMES) or any(item not in ORIENTATIONS for item in value.values()):
        raise ValueError(
            f"harness.goal_pose_orientation maps both of {POSE_FRAMES} to one of {ORIENTATIONS}, got {value!r}"
        )
    return value


def validate_slot_options(fw) -> None:
    """Check harness.metadata_fields, slot_format, null_slots, goal_pose_orientation, slot_arms, pose_frame,
    slot_value_format and pose_route; fixed slots need
    prompt-only Harness, and version B (pose_route 'adaln') needs fixed slots and the uncaptured layerwise head.

    Args:
        fw: merged framework config.

    Returns:
        None; raises ValueError for an unknown format, a malformed arm list, fixed slots outside harness.mode
        'steerable', or fixed slots with an autoregressive subtask that is not placed in the answer.
    """
    cfg = fw.harness
    if cfg.slot_format not in SLOT_FORMATS:
        raise ValueError(f"harness.slot_format must be one of {SLOT_FORMATS}, got {cfg.slot_format!r}")
    null_slots = cfg.get("null_slots", "write")
    if null_slots not in NULL_SLOTS:
        raise ValueError(f"harness.null_slots must be one of {NULL_SLOTS}, got {null_slots!r}")
    if null_slots == "omit" and cfg.slot_format != "fixed":
        raise ValueError("harness.null_slots 'omit' applies to slot_format 'fixed'; 'lines' writes nothing absent")
    if "omit" in pose_orientation(cfg).values() and (cfg.slot_format != "fixed" or cfg.pose_route != "text"):
        raise ValueError(
            "harness.goal_pose_orientation 'omit' shortens the fixed 3D text slot: it needs slot_format 'fixed' and "
            "pose_route 'text' (version B carries the orientation in harness_delta)"
        )
    if pose_rotation(cfg) == "rot6d" and (cfg.slot_format != "fixed" or cfg.pose_route != "text"):
        raise ValueError(
            "harness.goal_pose_rotation 'rot6d' writes the fixed 3D text slot: it needs slot_format 'fixed' and "
            "pose_route 'text' (version B carries the orientation in harness_delta)"
        )
    fields = cfg.get("metadata_fields", [])
    if (
        not isinstance(fields, (list, ListConfig))
        or any(not isinstance(name, str) or name not in METADATA_FIELDS for name in fields)
        or len(set(fields)) != len(fields)
    ):
        raise ValueError(f"harness.metadata_fields must be a list of unique names from {list(METADATA_FIELDS)}")
    if fields and cfg.slot_format != "fixed":
        raise ValueError("harness.metadata_fields requires harness.slot_format 'fixed'")
    arms = list(cfg.slot_arms)
    names_valid = all(arm is None or (isinstance(arm, str) and arm) for arm in arms)
    if not arms or not names_valid or len(set(arms)) != len(arms) or (None in arms and len(arms) > 1):
        raise ValueError(
            "harness.slot_arms must be [null] (one unnamed arm) or distinct nonempty names, " f"got {arms!r}"
        )
    if cfg.pose_frame not in POSE_FRAMES:
        raise ValueError(f"harness.pose_frame must be one of {POSE_FRAMES}, got {cfg.pose_frame!r}")
    if cfg.slot_value_format not in VALUE_FORMATS:
        raise ValueError(f"harness.slot_value_format must be one of {VALUE_FORMATS}, got {cfg.slot_value_format!r}")
    if cfg.pose_route not in POSE_ROUTES:
        raise ValueError(f"harness.pose_route must be one of {POSE_ROUTES}, got {cfg.pose_route!r}")
    scale = cfg.pose_condition.position_scale
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not (scale > 0 and math.isfinite(scale)):
        raise ValueError(f"harness.pose_condition.position_scale must be a finite positive number, got {scale!r}")
    if cfg.pose_route == "adaln":
        action = fw.action_model
        if (
            cfg.slot_format != "fixed"
            or action.head_type != "layerwise_fm"
            or action.cuda_graph.enabled
            or action.diffusion_model_cfg.norm_type != "ada_norm"
        ):
            raise ValueError(
                "harness.pose_route 'adaln' requires harness.slot_format 'fixed' (no 3D text slot), "
                "action_model.head_type 'layerwise_fm', action_model.cuda_graph.enabled False and "
                "diffusion_model_cfg.norm_type 'ada_norm' (other norms ignore the time embedding)"
            )
    if cfg.slot_format != "fixed":
        return
    if cfg.mode != "steerable":
        raise ValueError(f"harness.slot_format 'fixed' requires harness.mode 'steerable', got {cfg.mode!r}")
    subtask = fw.subtask_supervision
    if subtask.mode == "autoregressive" and subtask.autoregressive.given_placement != "answer":
        raise ValueError(
            "harness.slot_format 'fixed' has no subtask slot: set subtask_supervision.autoregressive."
            f"given_placement 'answer', got {subtask.autoregressive.given_placement!r}"
        )


def render_slots(conditions: HarnessConditions, render_cfg) -> list[dict]:
    """The fixed Harness slots as user-turn items, to append after the segment marker.

    Args:
        conditions: one sample's package after harness.inputs filtering; an empty package writes every slot as null.
        render_cfg: `framework.harness` (uses slot_arms, pose_frame, slot_value_format, pose_route, null_slots,
            goal_pose_orientation and goal_pose_rotation).

    Returns:
        One text item with the point slots and the subgoal-image label, plus the image item when it is given.
        With null_slots "omit" only the lines with a value, the image label only with the image, and [] when nothing
        is given. With goal_pose_orientation "omit" for the package's frame the 3D lines carry the position only; with
        goal_pose_rotation "rot6d" a 9-value pose writes its rotation's first two columns, a 3-value one its position.
    """
    if conditions.subtask is not None:
        raise ValueError("fixed Harness slots carry no subtask; it belongs in the answer segment")
    if conditions.trace_2d is not None:
        raise ValueError("fixed Harness slots have no 2D trace slot")
    arms = list(render_cfg.slot_arms) if conditions.arms is None else list(conditions.arms)
    frame = render_cfg.pose_frame if conditions.pose_frame is None else conditions.pose_frame
    if frame not in POSE_FRAMES:
        raise ValueError(f"pose_frame must be one of {POSE_FRAMES}, got {frame!r}")
    position_only = pose_orientation(render_cfg)[frame] == "omit"
    rot6d = pose_rotation(render_cfg) == "rot6d"
    if rot6d:  # (x, y, z, R[:, 0], R[:, 1]) or a position; never roll / pitch / yaw
        sizes = (3, 9)
    else:  # a position-only frame also takes a full pose and writes its position
        sizes = (3, 6) if position_only else (6,)
    points: dict[tuple[str, str | None], TargetPoint] = {}
    for point in conditions.points:
        if rot6d and point.frame == frame and len(point.coords) == 6:
            raise ValueError(
                "harness.goal_pose_rotation 'rot6d' takes a 3D pose as 9 values (x, y, z, then the rotation matrix's "
                "columns R[:, 0] and R[:, 1]) or a position as 3 (x, y, z); got 6 values, a roll / pitch / yaw pose: "
                f"{point!r}"
            )
        pose = point.frame == frame and len(point.coords) in sizes
        if not (pose or point.frame == "main") or point.render != "text":
            raise ValueError(
                f"fixed Harness slots take {' or '.join(map(str, sizes))}-value {frame} poses and main 2D text points, "
                f"got {point!r}"
            )
        if point.label not in arms or (point.frame, point.label) in points:
            raise ValueError(f"point label {point.label!r} is not one free arm slot of {arms!r}")
        points[point.frame, point.label] = point

    json_values = render_cfg.slot_value_format == "json"
    pose_slot = render_cfg.pose_route == "text"  # version B carries the 3D target outside the prompt
    if not pose_slot and any(point.frame != "main" for point in points.values()):
        raise ValueError("harness.pose_route 'adaln' has no 3D pose slot; the 3D target goes to the DiT")
    omit = render_cfg.get("null_slots", "write") == "omit"
    fields = render_cfg.get("metadata_fields", [])
    if omit:
        fields = [name for name in fields if conditions.metadata.get(name) is not None]
    lines = metadata_lines(conditions.metadata, fields)
    for arm in arms:
        name = "" if arm is None else f", {arm}"
        label = "gripper" if arm is None else f"{arm} gripper"
        pose = points.get((frame, arm))
        short = position_only or (rot6d and pose is not None and len(pose.coords) == 3)
        if short:
            head, key = f"3D point ({frame}, m{name})", "point_3d"
        else:
            head, key = f"3D pose ({frame}, m, {'rot6d' if rot6d else 'deg'}{name})", "pose_3d"
        coords = None if pose is None else (pose.coords[:3] if short else pose.coords)
        if not pose_slot or (omit and pose is None):
            pass
        elif pose is None:
            lines.append(f"{head}: null")
        elif json_values:
            whole = [] if rot6d else coords[3:]  # degrees are whole numbers; rotation columns keep 2 decimals
            numbers = [round(v, 2) + 0.0 for v in coords[: len(coords) - len(whole)]] + [round(v) + 0 for v in whole]
            lines.append(f"{head}: " + json.dumps([{key: numbers, "label": label}]))
        else:
            lines.append(f"{head}: {_pose(coords, rot6d)}")
        point = points.get(("main", arm))
        if omit and point is None:
            continue
        if point is not None and json_values:
            value = json.dumps([{"point_2d": [round(v) + 0 for v in point.coords], "label": label}])
        else:
            value = _point_2d(point, arm, "legacy")  # plain (u, v); point_2d_format is for lines only
        lines.append(f"2D point (main, 0-1000{name}): {value}")
    text = "".join(f"\n{line}" for line in lines)
    if conditions.goal_image is None:
        if omit:
            return [{"type": "text", "text": text}] if lines else []
        return [{"type": "text", "text": text + "\nSubgoal image: null"}]
    return [
        {"type": "text", "text": text + "\nSubgoal image:"},
        {"type": "image", "image": conditions.goal_image},  # same size and processing as the views
    ]


def _pose(coords: tuple[float, ...], rot6d: bool = False) -> str:
    """(x, y, z) to 2 decimals and (roll, pitch, yaw), when given, to whole degrees, without negative zeros; with
    rot6d every value (position and both rotation columns) to 2 decimals."""
    split = len(coords) if rot6d else 3
    parts = [f"{value:.2f}" for value in coords[:split]] + [f"{value:.0f}" for value in coords[split:]]
    return (
        "(" + ", ".join(part[1:] if part.lstrip("-0.") == "" and part.startswith("-") else part for part in parts) + ")"
    )


def _point_2d(point: TargetPoint | None, arm: str | None, point_2d_format: str) -> str:
    if point is None:
        return "null"
    u, v = point.coords
    if point_2d_format == "qwen3vl":
        return json.dumps([{"point_2d": [round(u), round(v)], "label": arm or "target"}])
    return f"({u:.0f}, {v:.0f})"
