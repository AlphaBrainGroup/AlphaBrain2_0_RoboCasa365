"""Filter externally supplied Harness conditions at the single model-input boundary.

The filter preserves the condition package metadata and separates 3D base-frame points from 2D main-camera
points.  ``inputs=None`` is the legacy configuration and deliberately returns the original object unchanged.
"""

from collections.abc import Collection

from alphamodel.model.interfaces import HarnessConditions


def select_inputs(conditions: HarnessConditions | None, inputs: Collection[str] | None) -> HarnessConditions | None:
    """Keep only configured Harness condition kinds.

    Args:
        conditions: Optional external condition package.
        inputs: Enabled names from ``subtask``, ``point_3d``, ``point_2d``, ``trace_2d`` and ``goal_image``;
            ``None`` preserves the legacy package byte-for-byte by returning the same object.

    Returns:
        The original package for ``inputs=None``; otherwise a package with disallowed fields removed and its
        version/source preserved.  Points are selected by frame: ``base`` is ``point_3d`` and ``main`` is
        ``point_2d``.
    """
    if conditions is None or inputs is None:
        return conditions
    enabled = set(inputs)
    return HarnessConditions(
        subtask=conditions.subtask if "subtask" in enabled else None,
        goal_image=conditions.goal_image if "goal_image" in enabled else None,
        points=[
            point
            for point in conditions.points
            if (point.frame in ("base", "camera") and "point_3d" in enabled)
            or (point.frame == "main" and "point_2d" in enabled)
        ],
        trace_2d=conditions.trace_2d if "trace_2d" in enabled else None,
        arms=conditions.arms,
        metadata=conditions.metadata,
        pose_frame=conditions.pose_frame,
        version=conditions.version,
        source=conditions.source,
    )
