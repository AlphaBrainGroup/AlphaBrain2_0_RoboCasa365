"""Named views of the published 80D contract and optional supervised targets."""

import numpy as np
from data_engine.shared.contracts.mobile_base import ACTION_FIELDS


ARM_STARTS = (0, 29)
ARM_FIELD_NAMES = ('joint_position', 'joint_delta', 'eef_pose', 'eef_delta', 'gripper')
TARGET_FIELD_NAMES = (*ARM_FIELD_NAMES, *ACTION_FIELDS)


def resolve_omit_fields(value):
    """target.omit_fields: named batch.target fields that are not published; None when empty."""
    if value is None:
        return None
    if (not isinstance(value, list) or len(set(value)) != len(value)
            or any(name not in TARGET_FIELD_NAMES for name in value)):
        raise ValueError(f'target.omit_fields must be a list of distinct names from {TARGET_FIELD_NAMES}')
    return sorted(value) or None


def omit_target_fields(target, names):
    """Drop omitted named fields and their masks; samples keep them for in-collator consumers."""
    for name in names:
        for key in ('fields', 'fields_valid', 'field_masks'):
            if key in target:
                target[key].pop(name, None)
    return target


def arm_values(vector, start, stop):
    """Return [..., left/right, dimensions] in the declared canonical slot order."""
    return np.stack([vector[..., offset + start:offset + stop] for offset in ARM_STARTS], axis=-2)


def supervision(action, mask, reference_state, reference_mask, absolute_pose, pose_mask):
    """No frame conversion: each producer declares the reference for these targets."""
    joint = arm_values(action, 0, 7)
    joint_mask = arm_values(mask, 0, 7)
    delta_mask = joint_mask & arm_values(reference_mask, 0, 7)
    delta = joint - arm_values(reference_state, 0, 7)
    values = {
        'joint_position': joint,
        'joint_delta': delta,
        'eef_pose': absolute_pose,
        'eef_delta': arm_values(action, 7, 13),
        'gripper': arm_values(action, 16, 17),
    }
    masks = {
        'joint_position': joint_mask,
        'joint_delta': delta_mask,
        'eef_pose': pose_mask,
        'eef_delta': arm_values(mask, 7, 13),
        'gripper': arm_values(mask, 16, 17),
    }
    values.update({name: action[..., start:stop] for name, (start, stop) in ACTION_FIELDS.items()})
    masks.update({name: mask[..., start:stop] for name, (start, stop) in ACTION_FIELDS.items()})
    for key, value in values.items():
        if not np.isfinite(value[masks[key]]).all():
            raise ValueError(f'Nonfinite valid supervision: {key}')
    return {key: np.where(masks[key], value, 0).astype(np.float32) for key, value in values.items()}, masks
