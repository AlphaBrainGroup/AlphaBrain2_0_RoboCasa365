"""The DataLoader frame label of a sample's actions: one rule for every processor decision that depends on it.

action_frame_label is read by the Harness processor's 3D slot check (a goal pose fills the slot only in the frame
the sample's actions are in, alphavla_harness._goal) and by the action head's camera geometry (the frame flag and the
reference frame of the camera extrinsics, camera_fields.read_camera_fields). Both map the label through the recipe's
harness.goal_pose_frames, so a sample whose 3D slot is named camera has frame flag 0, and a robot sample whose slot is
named base has flag 1 or 2, on window and sequence batches alike.

Inputs: a window CanonicalBatch (meta.samples) or a [B, T] sequence batch (meta.sample_meta), and a cell: a window
row (int or (row,)) or a sequence step (row, step). Output: the label (str), or None when the sample records none.
"""

from .cell_metadata import cell_metadata

RELATIVE_MODE = "eef_relative_to_current"  # coordinate_policy.action_mode of the DataLoader's composed relative actions
EEF_LOCAL_REWRITTEN = "anchor_canonical_spatial"  # coordinate_policy.action_frame of eef_local actions after composing


def action_frame_label(batch, cell) -> str | None:
    """The frame label of the cell's actions, or None.

    A window sample's metadata (meta.samples[row]) names it: eef_delta_frame, else eef_action_anchor.frame (the
    DataLoader writes the anchor's frame as eef_delta_frame, semantics/eef_relative.py). The goal's own frame
    (target_pose_frame) does not stand in: it names where the goal is, and would make the 3D slot check agree with
    itself.

    v0.4.1 delivers per-step labels and anchors: these win over coordinate-policy
    derivation because they describe the actions actually delivered (including per-arm
    rewrites), just as on windows. Only an absent label/anchor falls back to the selected
    coordinate_policy. Older sequences may carry only the row-wide policy summary.
    eef_local actions rewritten to anchor_canonical_spatial require matching canonical
    and motion frames; other relative actions use motion_frame. Unknown delivered names
    are returned unchanged for FrameNames to report, never replaced by a policy label.
    """
    cell = (cell,) if isinstance(cell, int) else tuple(cell)
    sequence = len(cell) == 2
    sample = cell_metadata(batch, cell)
    label = sample.get("eef_delta_frame") or (sample.get("eef_action_anchor") or {}).get("frame")
    if label or not sequence:
        return label or None
    policy = sample.get("coordinate_policy") or {}
    if policy.get("action_mode") != RELATIVE_MODE:
        return None
    if policy.get("action_frame") == EEF_LOCAL_REWRITTEN:
        same = policy.get("canonical_frame") == policy.get("motion_frame")
        return (policy.get("canonical_frame") or None) if same else None
    return policy.get("motion_frame") or None
