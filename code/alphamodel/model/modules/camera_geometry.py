"""One sample's camera geometry relative to its action frame: the frame flag and the views' extrinsics.

The inference entry AlphaVLA._view_geometry applies these rules to the request.

Convention: E_j, the extrinsic of view j relative to the action frame, is a 4x4 homogeneous rigid transform taking
points in the frame the sample's actions are in to camera j's frame, x_cam = E_j @ x_action, translation in meters.
Camera j's frame has forward/left/up axes: origin at the camera, x forward along its optical axis, y to the left of
the image, z up. It is not the optical (OpenCV) frame x right, y down, z forward; an optical-frame pose E_opt becomes
E_j = [Q, 0; 0, 1] @ E_opt with Q = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]. For actions in a camera frame that frame is
the main camera's forward/left/up frame, so the main camera's E is the identity, which the rules below write. The
pose is the one at the window's first frame (the observation the action chunk starts from); the views do not move
within a chunk. Inference requests (AlphaVLA.predict_action camera_extrinsics, or a ViewGeometry) use the same
convention as training (camera_fields.py).
Rules (action_model.frame_flag, action_model.camera_pe):
    actions in a camera frame ("camera"): the main camera's extrinsic is the identity and valid; flag 0
    actions in a base frame ("base"): flag 1 when at least one view has a valid extrinsic, else 2
    a view without a valid extrinsic: identity pose, valid False
    a delivered extrinsic that is not rigid (rigid_extrinsic): within RIGID_REPAIR_TOLERANCE projected onto the
    nearest rigid transform and used; beyond it, non-finite or a reflection, the view is invalid (never an error, so
    one bad calibration does not stop a DataLoader worker); the processors count both per batch
    synthetic poses (action_model.camera_pe.synthetic_poses random, tests and smoke runs only): every view a random
    rigid pose fixed by the sample identity and the camera name (else the view index), valid; flag 1
The flag has three values instead of telling "no extrinsic" from the poses: the identity is also a real pose (an
egocentric sample's main camera relative to its own camera frame).
"""

import hashlib
import logging
from collections.abc import Sequence

import numpy as np

from alphamodel.model.interfaces import ViewGeometry

logger = logging.getLogger(__name__)

ACTION_FRAMES = ("camera", "base")
FLAG_CAMERA, FLAG_BASE_POSED, FLAG_BASE_UNPOSED = 0, 1, 2
SYNTHETIC_POSES = ("off", "random")
SYNTHETIC_TRANSLATION = 1.0  # meters: synthetic translations are uniform in [-1, 1] per axis
# Rigidity error of a delivered extrinsic: max of |R^T R - I| and |bottom row - (0 0 0 1)|. Up to RIGID_TOLERANCE it
# is taken as delivered (float32 export rounding); up to RIGID_REPAIR_TOLERANCE (an unnormalized quaternion or a
# float32 round trip of a composed transform, about 1e-3) it is projected onto the nearest rigid transform; beyond,
# the view counts as without an extrinsic.
RIGID_TOLERANCE = 1e-4
RIGID_REPAIR_TOLERANCE = 1e-2
NON_RIGID_COUNTS = ("repaired", "rejected")  # keys of the counts view_geometry adds to


def synthetic_setting(value: object) -> object:
    """action_model.camera_pe.synthetic_poses, YAML 1.1's bare `off` (read as False) taken as "off"."""
    return "off" if value is False else value


def check_camera_pe_dims(dims: object, head_dim: int) -> int:
    """action_model.camera_pe.dims: an int, a positive multiple of 4, at most the head width."""
    if type(dims) is not int or dims <= 0 or dims % 4 or dims > head_dim:
        raise ValueError(
            f"action_model.camera_pe.dims must be a positive multiple of 4 and at most attention_head_dim "
            f"{head_dim}, got {dims!r}"
        )
    return dims


def rigid_extrinsic(matrix, name: str) -> tuple[np.ndarray | None, str]:
    """A delivered extrinsic as (E float32 [4, 4] or None, status).

    status "exact": rigidity error at most RIGID_TOLERANCE, E as delivered; "repaired": at most RIGID_REPAIR_TOLERANCE,
    E with the rotation projected onto SO(3) (U diag(1, 1, det(U V^T)) V^T from the SVD R = U S V^T, the nearest
    rotation in the Frobenius norm), the translation as delivered and the last row 0 0 0 1; "rejected" (None):
    non-finite, a rotation with determinant <= 0, or a larger error. A matrix that is not 4x4 is a field-layout error
    (read_camera_fields), not a calibration, and raises.
    """
    value = np.asarray(matrix, dtype=np.float64)
    if value.shape != (4, 4):
        raise ValueError(f"{name} must be a 4x4 matrix, got shape {value.shape}")
    if not np.isfinite(value).all():
        return None, "rejected"
    rotation = value[:3, :3]
    error = max(np.abs(value[3] - [0.0, 0.0, 0.0, 1.0]).max(), np.abs(rotation.T @ rotation - np.eye(3)).max())
    if np.linalg.det(rotation) <= 0 or error > RIGID_REPAIR_TOLERANCE:
        return None, "rejected"
    if error <= RIGID_TOLERANCE:
        return value.astype(np.float32), "exact"
    u, _, vt = np.linalg.svd(rotation)
    repaired = np.eye(4)
    repaired[:3, :3] = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt
    repaired[:3, 3] = value[:3, 3]
    return repaired.astype(np.float32), "repaired"


def synthetic_pose(identity: tuple, view: int | str) -> np.ndarray:
    """A random rigid transform [4, 4] float32, fixed by (sample identity, camera name or view index): uniform
    rotation, translation uniform in [-SYNTHETIC_TRANSLATION, SYNTHETIC_TRANSLATION] meters per axis."""
    key = "|".join(str(part) for part in (*identity, view)).encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little"))
    quaternion = rng.standard_normal(4)
    w, x, y, z = quaternion / np.linalg.norm(quaternion)
    pose = np.eye(4)
    pose[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    pose[:3, 3] = rng.uniform(-SYNTHETIC_TRANSLATION, SYNTHETIC_TRANSLATION, 3)
    return pose.astype(np.float32)


def view_geometry(
    num_views: int,
    action_frame: str,
    extrinsics: Sequence | None = None,
    main_view: int | None = None,
    synthetic: tuple | None = None,
    cameras: Sequence[str] | None = None,
    counts: dict | None = None,
) -> ViewGeometry:
    """Frame flag and per-view poses of one sample.

    Args:
        num_views: V, the sample's views in prompt order.
        action_frame: "camera" (the actions are in the main camera's frame) or "base" (a robot base or world frame).
        extrinsics: None (no extrinsic delivered: every view invalid) or V entries, each E_j [4, 4] (x_cam = E_j
            x_action, meters) or None for a view without one.
        main_view: Index of the main camera among the views, or None when the sample has none.
        synthetic: The sample identity (dataset, episode, frame) when action_model.camera_pe.synthetic_poses is
            random; None otherwise.
        cameras: The V camera names, which fix the synthetic poses (so a camera keeps its pose whichever other
            cameras the sample has); None keys them by view index.
        counts: {"repaired": int, "rejected": int} (NON_RIGID_COUNTS) the delivered extrinsics that rigid_extrinsic
            repaired or rejected are added to; None logs a rejection instead (inference requests).

    Returns:
        ViewGeometry with poses [V, 4, 4], valid [V], main and flag.
    """
    if action_frame not in ACTION_FRAMES:
        raise ValueError(f"action frame must be one of {ACTION_FRAMES}, got {action_frame!r}")
    if main_view is not None and not 0 <= main_view < num_views:
        raise ValueError(f"main view {main_view} is not one of the {num_views} views")
    if cameras is not None and len(cameras) != num_views:
        raise ValueError(f"{len(cameras)} camera names for {num_views} views")
    poses = np.tile(np.eye(4, dtype=np.float32), (num_views, 1, 1))  # [V, 4, 4]
    valid = np.zeros(num_views, dtype=bool)
    if synthetic is not None:
        for view in range(num_views):
            poses[view] = synthetic_pose(synthetic, view if cameras is None else cameras[view])
        return ViewGeometry(poses=poses, valid=np.ones(num_views, dtype=bool), main=main_view, flag=FLAG_BASE_POSED)
    if extrinsics is not None:
        if len(extrinsics) != num_views:
            raise ValueError(f"extrinsics hold {len(extrinsics)} entries for {num_views} views")
        for view, matrix in enumerate(extrinsics):
            if matrix is None:
                continue
            name = f"extrinsic of view {view}" if cameras is None else f"extrinsic of camera {cameras[view]}"
            pose, status = rigid_extrinsic(matrix, name)
            if status in NON_RIGID_COUNTS and counts is not None:
                counts[status] += 1
            elif status == "rejected":
                logger.warning("%s is not a rigid transform within %g; the view has no extrinsic", name,
                               RIGID_REPAIR_TOLERANCE)  # fmt: skip
            if pose is not None:
                poses[view] = pose
                valid[view] = True
    if action_frame == "camera":
        if main_view is not None:  # the actions' own camera
            poses[main_view] = np.eye(4, dtype=np.float32)
            valid[main_view] = True
        flag = FLAG_CAMERA
    else:
        flag = FLAG_BASE_POSED if valid.any() else FLAG_BASE_UNPOSED
    return ViewGeometry(poses=poses, valid=valid, main=main_view, flag=flag)
