"""Compose sequential EEF targets relative to one observation-time origin.

Local increments use right-composition; spatial increments use left-composition.
Local targets are expressed in the published fixed state axes using the observed
anchor rotation. Joint/gripper/mobile targets and observed future-pose labels
retain their original definitions. Missing links never restart within a window.

rotation='continuous' keeps the composed rotations but writes each as the rotation vector nearest
the previous row's (shared/adapters/rotations.continuous_rotation_vectors), so a window that turns
past pi does not jump to the opposite side. The rotations are unchanged; it is used for recorded
command rows, whose commanded turns can add up past pi within a window.
"""
from copy import deepcopy

import numpy as np

from data_engine.loading.semantics.supervision import ARM_STARTS, arm_values
from data_engine.shared.adapters.rotations import (
    continuous_rotation_vectors, rotation6d_matrices, rotation_matrices, rotation_vectors,
)

SPATIAL_FRAMES = {'canonical_spatial', 'camera_spatial', 'chunk_camera_spatial', 'world_spatial_controller_input'}
ROTATION_REPRESENTATIONS = ('principal', 'continuous')


def relative_eef_actions(action, mask, action_frame, state, state_mask, *, rotation='principal'):
    """Convert [H,80] or [B,H,80]; preserve all other slots exactly."""
    if action_frame not in SPATIAL_FRAMES | {'eef_local'}:
        raise ValueError(f'Unsupported sequential EEF frame: {action_frame}')
    if rotation not in ROTATION_REPRESENTATIONS:
        raise ValueError(f'rotation must be one of {ROTATION_REPRESENTATIONS}')
    if action.shape != mask.shape or action.shape[-1] != 80 or mask.dtype != bool:
        raise ValueError('Expected action values and boolean mask [...,H,80]')
    if not np.isfinite(action[mask]).all():
        raise ValueError('Nonfinite valid sequential EEF action')
    output, valid = action.copy(), mask.copy()
    local = action_frame == 'eef_local'
    horizon = action.shape[-2]
    batch_shape = action.shape[:-2]
    for block in ARM_STARTS:
        translation = action[..., block + 7:block + 10].astype(np.float64)
        translation_mask = mask[..., block + 7:block + 10]
        rotation_mask = mask[..., block + 10:block + 13].all(axis=-1)
        step_rotations = rotation_matrices(np.where(
            rotation_mask[..., None], action[..., block + 10:block + 13], 0))
        cumulative_position = np.zeros((*batch_shape, 3))
        cumulative_rotation = np.broadcast_to(np.eye(3), (*batch_shape, 3, 3)).copy()
        position_valid = np.ones((*batch_shape, 3), dtype=bool)
        rotation_valid = np.ones(batch_shape, dtype=bool)
        vectors = np.zeros((*batch_shape, horizon, 3))
        vectors_valid = np.zeros((*batch_shape, horizon), dtype=bool)
        if local:
            anchor_valid = state_mask[..., block + 10:block + 16].all(axis=-1)
            anchor_rotation = rotation6d_matrices(state[..., block + 10:block + 16], anchor_valid)
        for step in range(horizon):
            delta = np.where(translation_mask[..., step, :], translation[..., step, :], 0)
            if local:
                # A rotated vector needs all source axes and all preceding rotations.
                position_valid &= (translation_mask[..., step, :].all(axis=-1)
                                   & rotation_valid & anchor_valid)[..., None]
                cumulative_position += np.einsum('...ij,...j->...i', cumulative_rotation, delta)
                cumulative_rotation = cumulative_rotation @ step_rotations[..., step, :, :]
                position = np.einsum('...ij,...j->...i', anchor_rotation, cumulative_position)
                orientation = anchor_rotation @ cumulative_rotation @ anchor_rotation.swapaxes(-1, -2)
            else:
                position_valid &= translation_mask[..., step, :]
                cumulative_position += delta
                cumulative_rotation = step_rotations[..., step, :, :] @ cumulative_rotation
                position, orientation = cumulative_position, cumulative_rotation
            rotation_valid &= rotation_mask[..., step]
            orientation_valid = rotation_valid & anchor_valid if local else rotation_valid
            output[..., step, block + 7:block + 10] = np.where(position_valid, position, 0)
            valid[..., step, block + 7:block + 10] = position_valid
            vectors[..., step, :], vectors_valid[..., step] = rotation_vectors(orientation), orientation_valid
        if rotation == 'continuous':
            vectors = continuous_rotation_vectors(vectors, vectors_valid)
        output[..., block + 10:block + 13] = np.where(vectors_valid[..., None], vectors, 0)
        valid[..., block + 10:block + 13] = vectors_valid[..., None]
    return output, valid


def replace_eef_targets(sample, action, mask):
    """Keep the main 80D vector and its named six-dimensional view identical."""
    sample['action'], sample['action_mask'] = action, mask
    sample['supervision']['eef_delta'] = arm_values(action, 7, 13)
    sample['supervision_valid']['eef_delta'] = arm_values(mask, 7, 13)


def anchor_in_action_frame(sample):
    """Express observed anchor state in the same fixed axes as spatial actions."""
    pose = arm_values(sample['state'], 7, 16).copy()
    valid = arm_values(sample['state_mask'], 7, 16).copy()
    transform = sample['meta'].get('T_anchor_camera_published')
    if transform is not None:
        transform = np.asarray(transform, dtype=np.float64)
        position_valid = valid[:, :3].all(axis=-1)
        orientation_valid = valid[:, 3:].all(axis=-1)
        pose[:, :3] = np.where(position_valid[:, None],
                              pose[:, :3] @ transform[:3, :3].T + transform[:3, 3], 0)
        valid[:, :3] = position_valid[:, None]
        for section in (slice(3, 6), slice(6, 9)):
            pose[:, section] = np.where(orientation_valid[:, None],
                                       pose[:, section] @ transform[:3, :3].T, 0)
        valid[:, 3:] = orientation_valid[:, None]
    return pose, valid


def apply_relative_reference(sample, *, anchor_pose=None, anchor_mask=None, rotation='principal'):
    """Adapt one physical sample after source-specific frame conversion.

    rotation='continuous' writes the same composed rotations as rotation vectors that stay continuous
    along the window (module docstring); the schema says so, so its statistics are fitted separately.
    """
    metadata = sample['meta']
    if metadata.get('eef_delta_reference') == 'relative_to_current':
        raise ValueError('Sample already uses relative_to_current EEF actions')
    policy = metadata['coordinate_policy']
    if not policy.get('canonical_frame'):
        raise ValueError('Relative EEF targets require a declared state reference frame')
    frame = policy['action_frame']
    action, mask = relative_eef_actions(sample['action'], sample['action_mask'], frame,
                                        sample['state'], sample['state_mask'], rotation=rotation)
    replace_eef_targets(sample, action, mask)
    metadata['sequential_eef_protocol'] = {
        key: deepcopy(metadata.get(key)) for key in
        ('coordinate_policy', 'action_reference', 'eef_delta_reference', 'eef_delta_frame')}
    policy = dict(policy, action_mode='eef_relative_to_current')
    if frame == 'eef_local':
        policy['action_frame'] = 'anchor_canonical_spatial'
        metadata['eef_delta_frame'] = policy['canonical_frame']
    else:
        metadata['eef_delta_frame'] = metadata.get('eef_delta_frame') or policy['motion_frame']
    metadata.update(coordinate_policy=policy, action_reference='window_anchor',
                    eef_delta_reference='relative_to_current',
                    eef_target_source='composed_sequential_targets')
    if rotation == 'continuous':
        metadata['canonical_schema'] += '.eef_relative_to_current_continuous.v1'
        metadata['eef_rotation_vector'] = 'continuous_along_window'
    else:
        metadata['canonical_schema'] += '.eef_relative_to_current.v1'
    if anchor_pose is None:
        anchor_pose, anchor_mask = anchor_in_action_frame(sample)
    metadata['eef_action_anchor'] = {
        'pose_xyz_rotation6d': np.asarray(anchor_pose).tolist(),
        'valid': np.asarray(anchor_mask, dtype=bool).tolist(),
        'frame': metadata['eef_delta_frame'],
        'position_reconstruction': 'p_future = p_anchor + action_translation',
        'orientation_reconstruction': 'R_future = Exp(action_rotvec) @ R_anchor',
    }
    semantics = metadata.get('action_field_semantics')
    if semantics:
        metadata.setdefault('published_action_field_semantics', deepcopy(semantics))
        for arm in semantics.values():
            if arm and 'eef_action_delta' in arm:
                arm['eef_action_delta'].update(reference='window_anchor',
                                               temporal_reference='relative_to_current',
                                               coordinate_frame=metadata['eef_delta_frame'])
    return sample


def mark_commanded_targets(metadata):
    """The composed rows were recorded controller commands: the targets are commanded poses, not measured ones."""
    metadata['eef_target_source'] = 'composed_recorded_command_rows'
    metadata['eef_action_anchor'].update(
        position_reconstruction='p_commanded = p_anchor + action_translation (composed command offsets)',
        orientation_reconstruction='R_commanded = Exp(action_rotvec) @ R_anchor (any equivalent rotation vector)')
    return metadata
