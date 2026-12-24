"""RoboCasa observations and actions in either native or camera80 layout.

Every action slot comes from the recorded command of its row. The arm's OSC command becomes an offset
(0.05 m and 0.1 rad per unit, shared/contracts/robocasa_camera.py), turned from the base frame of that
row into the left agentview optical frame at the observation time t. The camera is mounted on the
base, so the base pose at t fixes that frame for the whole window; a base turn inside the window
turns later arm offsets in it. relative_to_current composes these offsets from t like the paper's
relative pose (translations add, rotations compose); at 0.1 rad per unit an H16 window stays below pi.
The gripper preserves close-positive source commands by default; base and lift retain their recorded commands.
The native layout copies the 16D observation and the 12D command into separate 80D vectors.
The measured future EEF poses stay available as target.fields.eef_pose.
"""
import numpy as np

from data_engine.shared.adapters.robocasa_native import pack_native_action, pack_native_state
from data_engine.shared.contracts.eef_action import RELATIVE_TO_CURRENT, SEQUENTIAL, validate_eef_reference
from data_engine.shared.contracts.robocasa_camera import (
    ACTION_WIDTH, ADAPTER, ARM_ROTATION_PER_COMMAND, ARM_TRANSLATION_PER_COMMAND, CAMERA_CONVENTION, CAMERA_FRAME,
    CAMERA_OFFSETS, COMMAND_ENCODING, GRIPPER_NORMALIZATION, NATIVE_VECTORS, REFERENCE_CAMERA, ROBOT_TYPE,
    SOURCE_GRIPPER_ACTION_DIRECTION, contract_for_layout, validate_vector_layout,
)
from .eef_relative import apply_relative_reference, mark_commanded_targets, relative_eef_actions
from .supervision import arm_values, supervision

MUJOCO_TO_OPTICAL = np.diag([1.0, -1.0, -1.0])    # MuJoCo cameras: x right, y up, looking along -z


def rotations_xyzw(quaternions):
    """Rotation matrices [..., 3, 3] from quaternions [..., 4] in x, y, z, w order."""
    q = np.asarray(quaternions, dtype=np.float64)
    x, y, z, w = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def rigid(position, quaternion_xyzw):
    transform = np.zeros((*np.shape(position)[:-1], 4, 4))
    transform[..., :3, :3] = rotations_xyzw(quaternion_xyzw)
    transform[..., :3, 3] = position
    transform[..., 3, 3] = 1
    return transform


def base_camera(mount):
    """T_base_camera in the OpenCV optical basis, from the recorded MuJoCo position and wxyz quaternion."""
    w, x, y, z = mount['quaternion_wxyz']
    transform = rigid(np.asarray(mount['position'], dtype=np.float64), [x, y, z, w])
    transform[:3, :3] = transform[:3, :3] @ MUJOCO_TO_OPTICAL
    return transform


def intrinsics(mount):
    """Pinhole K from MuJoCo's vertical field of view, principal point at the image center."""
    focal = mount['height'] / 2 / np.tan(np.radians(mount['fovy_degrees']) / 2)
    return np.array([[focal, 0, (mount['width'] - 1) / 2], [0, focal, (mount['height'] - 1) / 2], [0, 0, 1.0]])


def base_yaw(quaternion_xyzw):
    rotation = rotations_xyzw(quaternion_xyzw)
    return np.arctan2(rotation[..., 1, 0], rotation[..., 0, 0])


IDENTITY_POSE = np.array([0, 0, 0, 0, 0, 0, 1.0])    # position 0 + identity quaternion (x, y, z, w)


def map_windows(window_states, window_inside, commands, command_mask, start_states, yaw_start, yaw_now, base_valid,
                mounts, *, gripper_action_open_positive=False, vector_layout=CAMERA_OFFSETS):
    """Shared state/geometry and per-row actions, for training windows and numeric batches.

    window_states [B, H+1, 16]  source states at t..t+H (rows past the episode end are placeholders)
    window_inside [B, H+1]      rows that belong to the episode
    commands, command_mask [B, H, 12]  recorded commands of the action rows (zero / False past the end)
    start_states [B, 16]        the episode's first state
    yaw_start, yaw_now [B]      unwrapped base yaw at the episode start and at t
    base_valid [B]              every base pose from the episode start to t is finite
    Returns the 80D arrays, named supervision and the measured poses in the observation camera.
    """
    validate_vector_layout(vector_layout, gripper_action_open_positive=gripper_action_open_positive)
    batch = window_states.shape[0]
    base_ok = window_inside & np.isfinite(window_states[..., 0:7]).all(axis=-1)
    eef_ok = window_inside & np.isfinite(window_states[..., 7:14]).all(axis=-1)
    pose_valid = base_ok & eef_ok
    safe = window_states.copy()
    safe[~base_ok, 0:7] = IDENTITY_POSE
    safe[~eef_ok, 7:14] = IDENTITY_POSE
    world_base = rigid(safe[..., 0:3], safe[..., 3:7])
    world_eef = world_base @ rigid(safe[..., 7:10], safe[..., 10:14])
    world_camera = {key: world_base[:, 0] @ base_camera(mount) for key, mount in mounts.items()}       # [B, 4, 4]
    camera_eef = np.linalg.inv(world_camera[REFERENCE_CAMERA])[:, None] @ world_eef                   # [B, H+1, 4, 4]
    position, rotation = camera_eef[..., :3, 3], camera_eef[..., :3, :3]

    current = window_states[:, 0]
    horizon = commands.shape[1]
    if vector_layout == NATIVE_VECTORS:
        state, state_mask = pack_native_state(current)
        action, action_mask = pack_native_action(commands, command_mask)
    else:
        state, state_mask = _camera80_state(current, start_states, yaw_start, yaw_now, base_valid)
        action, action_mask = _camera_offset_actions(
            commands, command_mask, base_ok, world_base, world_camera[REFERENCE_CAMERA],
            gripper_action_open_positive=gripper_action_open_positive)

    pose = np.zeros((batch, horizon, 2, 9), dtype=np.float32)       # measured pose at t+k+1
    pose_mask = np.zeros_like(pose, dtype=bool)
    pose[:, :, 0] = np.concatenate((position[:, 1:], rotation[:, 1:, :, 0], rotation[:, 1:, :, 1]), axis=-1)
    pose_mask[:, :, 0] = (pose_valid[:, 1:] & pose_valid[:, :1])[..., None]
    pose = np.where(pose_mask, pose, 0)
    if vector_layout == NATIVE_VECTORS:
        # The native controller indices have no canonical joint or EEF interpretation.
        fields, field_masks = {'eef_pose': pose}, {'eef_pose': pose_mask}
    else:
        fields, field_masks = supervision(action, action_mask, np.broadcast_to(state[:, None], action.shape),
                                          np.broadcast_to(state_mask[:, None], action_mask.shape), pose, pose_mask)
    anchor = np.zeros((batch, 2, 9), dtype=np.float32)
    anchor[:, 0] = np.concatenate((position[:, 0], rotation[:, 0, :, 0], rotation[:, 0, :, 1]), axis=-1)
    anchor_mask = np.zeros_like(anchor, dtype=bool)
    anchor_mask[:, 0] = pose_valid[:, :1]
    return {'state': state, 'state_mask': state_mask, 'action': action, 'action_mask': action_mask,
            'supervision': fields, 'supervision_valid': field_masks, 'world_camera': world_camera,
            'anchor_pose': np.where(anchor_mask, anchor, 0), 'anchor_mask': anchor_mask, 'anchor_valid': pose_valid[:, 0]}


def _camera80_state(current, start_states, yaw_start, yaw_now, base_valid):
    state = np.zeros((len(current), 80), dtype=np.float32)
    state_mask = np.zeros_like(state, dtype=bool)
    finite = np.isfinite(current)
    state[:, 7:10], state_mask[:, 7:10] = np.where(finite[:, 7:10], current[:, 7:10], 0), finite[:, 7:10]
    orientation_valid = finite[:, 10:14].all(axis=-1)
    local = rotations_xyzw(np.where(orientation_valid[:, None], current[:, 10:14], IDENTITY_POSE[3:]))
    state[:, 10:16] = np.where(orientation_valid[:, None], np.concatenate((local[:, :, 0], local[:, :, 1]), axis=-1), 0)
    state_mask[:, 10:16] = orientation_valid[:, None]
    gripper_valid = finite[:, 14:16].all(axis=-1)
    state[:, 16], state_mask[:, 16] = np.where(gripper_valid, current[:, 14] - current[:, 15], 0), gripper_valid
    cosine, sine = np.cos(yaw_start), np.sin(yaw_start)
    dx, dy = current[:, 0] - start_states[:, 0], current[:, 1] - start_states[:, 1]
    with np.errstate(invalid='ignore'):
        base = np.stack((cosine * dx + sine * dy, -sine * dx + cosine * dy, yaw_now - yaw_start,
                         current[:, 2] - start_states[:, 2]), axis=-1)
    state[:, 58:62] = np.where(base_valid[:, None], base, 0)
    state_mask[:, 58:62] = base_valid[:, None]
    return state, state_mask


def _camera_offset_actions(commands, command_mask, base_ok, world_base, anchor_camera, *, gripper_action_open_positive):
    batch, horizon = commands.shape[:2]
    action = np.zeros((batch, horizon, 80), dtype=np.float32)
    action_mask = np.zeros_like(action, dtype=bool)
    # Arm command rows: the controller clips to [-1, 1] and scales to its output_max; the offsets are in the
    # base frame of row t+k, so turn them by R_camera(t)_base(t+k) (the base pose at t fixes the camera).
    camera_from_base = (np.swapaxes(anchor_camera[:, None, :3, :3], -1, -2)
                        @ world_base[:, :horizon, :3, :3])                                          # [B, H, 3, 3]
    arm = np.clip(commands[..., 5:11], -1, 1)
    arm_valid = command_mask[..., 5:11].all(axis=-1) & base_ok[:, :horizon] & base_ok[:, :1]
    offsets = (np.einsum('bkij,bkj->bki', camera_from_base, ARM_TRANSLATION_PER_COMMAND * arm[..., 0:3]),
               np.einsum('bkij,bkj->bki', camera_from_base, ARM_ROTATION_PER_COMMAND * arm[..., 3:6]))
    for target, value in zip((slice(7, 10), slice(10, 13)), offsets):
        action[..., target] = np.where(arm_valid[..., None], value, 0)
        action_mask[..., target] = arm_valid[..., None]
    for source, target in ((slice(11, 12), slice(16, 17)), (slice(0, 4), slice(58, 62))):
        action[..., target] = np.where(command_mask[..., source], commands[..., source], 0)
        action_mask[..., target] = command_mask[..., source]
    if gripper_action_open_positive:
        action[..., 16] *= -1
    return action, action_mask


def camera80_sample(sample, window_states, window_inside, history_states, mounts, reference=SEQUENTIAL, *,
                    gripper_action_open_positive=False, vector_layout=CAMERA_OFFSETS):
    """Map one native window (training path).

    window_states  [H+1, 16]: source states at t..t+H (rows past the episode end are placeholders)
    window_inside  [H+1]: which of those rows belong to the episode
    history_states [N, 16]: episode history for the camera80 base reference, or None for native
    mounts: catalog camera mounts by video key
    reference: sequential (the offset of each command row) or relative_to_current (offsets composed from t),
               same frame
    """
    validate_eef_reference(reference)
    if vector_layout == NATIVE_VECTORS and reference != SEQUENTIAL:
        raise ValueError('RoboCasa native requires sequential action rows')
    contract = contract_for_layout(vector_layout, gripper_action_open_positive=gripper_action_open_positive)
    commands, command_mask = sample['action'], sample['action_mask']
    horizon = commands.shape[0]
    if window_states.shape != (horizon + 1, 16) or commands.shape[-1] != ACTION_WIDTH:
        raise ValueError('RoboCasa mapping requires state[H+1,16] and action[H,12]')
    known = sample['state_mask']                    # the decoded row may be float32-rounded
    if not np.allclose(window_states[0][known], sample['state'][known], rtol=1e-6, atol=1e-6):
        raise ValueError('RoboCasa window does not start at the current state')
    history = (None, None, None, None)
    if vector_layout == CAMERA_OFFSETS:
        if history_states is None or history_states.shape[-1] != 16:
            raise ValueError('RoboCasa camera80 requires history[N,16]')
        with np.errstate(invalid='ignore'):
            yaw = np.unwrap(base_yaw(history_states[:, 3:7]))
        history = (history_states[:1], yaw[:1], yaw[-1:], np.isfinite(history_states[:, :7]).all()[None])
    mapped = map_windows(window_states[None], window_inside[None], commands[None], command_mask[None],
                         *history, mounts,
                         gripper_action_open_positive=gripper_action_open_positive, vector_layout=vector_layout)
    world_camera = {key: value[0] for key, value in mapped['world_camera'].items()}
    calibration = {}
    for key, mount in mounts.items():
        calibration[key] = {
            'intrinsics': intrinsics(mount), 'intrinsics_valid': True,
            'T_world_camera': world_camera[key], 'T_world_camera_valid': bool(mapped['anchor_valid'][0]),
            'camera_frame_convention': CAMERA_CONVENTION,
            'source': 'camera mount x base pose at t, MuJoCo fovy',
        }
    metadata = {
        **sample['meta'], 'canonical_schema': contract['schema'], 'physical_canonical': False,
        'action_reference': 'each_action_row', 'eef_delta_reference': 'recorded_command_rows',
        'eef_delta_frame': CAMERA_FRAME, 'eef_delta_encoding': 'translation_m_rotvec_rad',
        'eef_action_source': 'recorded_osc_arm_commands', 'eef_action_space': 'camera_frame_delta',
        'arm_command_scale': {'translation_m': ARM_TRANSLATION_PER_COMMAND, 'rotation_rad': ARM_ROTATION_PER_COMMAND},
        'camera_frame_convention': CAMERA_CONVENTION, 'target_pose_frame': CAMERA_FRAME,
        'T_world_anchor_camera': world_camera[REFERENCE_CAMERA].tolist(),
        'source_arm': 'robot0_right', 'arm_slot': 'left', 'robot_type': ROBOT_TYPE,
        'value_space': 'source_native', 'robocasa_contract': contract,
        'gripper_normalization': GRIPPER_NORMALIZATION,
        'gripper_action_direction': contract['gripper_action_direction'],
        'source_gripper_action_direction': SOURCE_GRIPPER_ACTION_DIRECTION,
        'units': {'eef_position': 'm', 'eef_rotation': 'rotation_6d', 'eef_translation_delta': 'm_commanded_osc_offset',
                  'eef_rotation_delta': 'rad_rotation_vector_0.1_per_command', 'gripper_state': 'm_joint_separation',
                  'gripper_action': COMMAND_ENCODING, 'base_state': 'm_m_rad', 'base_action': COMMAND_ENCODING,
                  'lift_state': 'm', 'lift_action': COMMAND_ENCODING},
        'mobile_base_protocol': {
            'state': 'x forward, y left, yaw counterclockwise (unwrapped) in the episode-start base frame',
            'action': 'recorded commands forward, left, yaw in [-1, 1], robot frame of each action row',
            'lift_state': 'height change since the episode start, m', 'lift_action': 'recorded command in [-1, 1]',
        },
        'coordinate_policy': {
            'canonical_frame': 'robocasa_base', 'motion_frame': CAMERA_FRAME,
            'canonicalization_strategy': ADAPTER, 'action_frame': 'chunk_camera_spatial',
            'action_mode': 'recorded_commands',
            'coordinate_policy_applied': 'anchor_camera_optical',
            'camera_frame_mode': 'frozen_at_observation', 'reference_camera_id': REFERENCE_CAMERA,
        },
    }
    if vector_layout == NATIVE_VECTORS:
        for key in ('eef_delta_reference', 'eef_delta_frame', 'eef_delta_encoding', 'eef_action_source',
                    'eef_action_space', 'arm_command_scale', 'arm_slot', 'gripper_normalization',
                    'mobile_base_protocol'):
            metadata.pop(key)
        metadata.update(action_value_space='source_native', state_value_space='source_native',
                        units={'eef_position': 'm', 'state': 'recorded_observation_state',
                               'action': COMMAND_ENCODING})
        metadata['coordinate_policy'].update(canonical_frame='robocasa_native_state', motion_frame=None,
                                              action_frame='native_controller_input',
                                              action_mode='recorded_native_commands',
                                              coordinate_policy_applied='none', camera_frame_mode='not_used')
    current = window_states[0]
    result = {
        **sample, 'state': mapped['state'][0], 'state_mask': mapped['state_mask'][0],
        'action': mapped['action'][0], 'action_mask': mapped['action_mask'][0],
        'camera_calibration': calibration, 'meta': metadata,
        'source_state': {'values': current.astype(np.float32), 'mask': np.isfinite(current)},
        'supervision': {key: value[0] for key, value in mapped['supervision'].items()},
        'supervision_valid': {key: value[0] for key, value in mapped['supervision_valid'].items()},
    }
    if reference == RELATIVE_TO_CURRENT:
        # Compose the per-row offsets from the anchor in the same camera frame (translations add, rotations
        # left-compose), as the paper's relative pose.
        apply_relative_reference(result, anchor_pose=mapped['anchor_pose'][0], anchor_mask=mapped['anchor_mask'][0])
        mark_commanded_targets(result['meta'])
    return result


def camera80_episode_batch(states, actions, offsets, horizon, mounts, reference, template, *,
                           gripper_action_open_positive=False, vector_layout=CAMERA_OFFSETS):
    """Numeric fitting path: the selected anchors of one episode in one vectorized call.

    states [L, 16], actions [L, 12]: the whole episode; offsets [B]: anchor frames in the episode;
    template: camera80_sample's result for one of these anchors; its metadata (the normalization
    group identity) is reused for the batch. Values equal camera80_sample's for every anchor.
    """
    validate_eef_reference(reference)
    if vector_layout == NATIVE_VECTORS and reference != SEQUENTIAL:
        raise ValueError('RoboCasa native requires sequential action rows')
    contract = contract_for_layout(vector_layout, gripper_action_open_positive=gripper_action_open_positive)
    if template['meta']['robocasa_contract'] != contract:
        raise ValueError('RoboCasa numeric template has a different action layout or gripper direction')
    length, count = len(states), len(offsets)
    window = np.asarray(offsets)[:, None] + np.arange(horizon + 1)
    inside = window < length
    rows = inside[:, :horizon]
    commands = actions[np.minimum(window[:, :horizon], length - 1)]
    command_mask = rows[..., None] & np.isfinite(commands)
    history = (None, None, None, None)
    if vector_layout == CAMERA_OFFSETS:
        with np.errstate(invalid='ignore'):
            yaw = np.unwrap(base_yaw(states[:, 3:7]))  # Prefix-consistent with the window reader.
        base_valid = np.logical_and.accumulate(np.isfinite(states[:, :7]).all(axis=-1))
        history = (np.broadcast_to(states[0], (count, 16)), np.full(count, yaw[0]), yaw[offsets], base_valid[offsets])
    mapped = map_windows(states[np.minimum(window, length - 1)], inside, np.where(command_mask, commands, 0),
                         command_mask, *history, mounts,
                         gripper_action_open_positive=gripper_action_open_positive, vector_layout=vector_layout)
    action, action_mask = mapped['action'], mapped['action_mask']
    fields, field_masks = mapped['supervision'], mapped['supervision_valid']
    if reference == RELATIVE_TO_CURRENT:
        action, action_mask = relative_eef_actions(action, action_mask, 'chunk_camera_spatial',
                                                   mapped['state'], mapped['state_mask'])
        fields['eef_delta'], field_masks['eef_delta'] = arm_values(action, 7, 13), arm_values(action_mask, 7, 13)
    return {**template, 'images': {}, 'camera_calibration': {}, 'meta': template['meta'],
            'state': mapped['state'], 'state_mask': mapped['state_mask'], 'action': action, 'action_mask': action_mask,
            'action_row_mask': rows, 'supervision': fields, 'supervision_valid': field_masks}
