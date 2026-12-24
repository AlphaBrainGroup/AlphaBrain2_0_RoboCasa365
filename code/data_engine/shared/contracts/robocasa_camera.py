"""Versioned RoboCasa365 80D mapping: recorded arm, gripper and base commands; arm commands in the camera frame.

Input layout
  state[0:3]   base position in the MuJoCo world, m (the camera-mount body, includes the torso lift)
  state[3:7]   base orientation, quaternion xyzw (yaw only)
  state[7:10]  EEF position relative to the base, m
  state[10:14] EEF orientation relative to the base, quaternion xyzw
  state[14:16] the two finger joint positions, m
  action[0:4]  base forward, left, yaw and torso commands in [-1, 1], robot frame
  action[4]    control mode: -1 arm, +1 base (the other part's commands are then zero)
  action[5:11] OSC arm commands in [-1, 1], base frame
  action[11]   gripper command: +1 close, -1 open

The arm controller uses OSC_POSE, input_type
delta, input_ref_frame base, input [-1, 1] clipped and scaled to output_max 0.05 m / 0.5 rad. A command
row asks for that offset from the current pose (rotation as a left-multiplied rotation vector).

The 80D rotation slots scale a command unit by 0.1 rad, not the controller's 0.5 rad: the arm turns about
0.09-0.10 rad per unit per step (OSC lag), and 16 composed rows then stay below pi (16 * 0.1 * sqrt(3) =
2.77 rad), so relative_to_current needs no wrap handling. Translations keep the controller's 0.05 m; a
constant per-axis scale does not change normalized values. Every value is still the recorded command.
"""

from copy import deepcopy

from .gripper_direction import ACTION_OPEN_POSITIVE, action_direction

ADAPTER = 'robocasa_camera80_v1'
SCHEMA = 'robocasa.camera80.v4'
VECTOR_LAYOUT = 'robocasa_vector_layout'
CAMERA_OFFSETS = 'camera_offsets'
NATIVE_VECTORS = 'native'
NATIVE_VECTORS_SCHEMA = 'robocasa.native80.v1'
NATIVE_IDENTITY_COLUMNS = {'state': (3, 4, 5, 6, 10, 11, 12, 13), 'action': (4, 11)}
ROBOT_TYPE = 'PandaOmron'
STATE_WIDTH, ACTION_WIDTH = 16, 12
FPS = 20
REFERENCE_CAMERA = 'observation.images.robot0_agentview_left'
MOUNTED_CAMERAS = {           # video key -> camera name
    'observation.images.robot0_agentview_left': 'robot0_agentview_left',
    'observation.images.robot0_agentview_right': 'robot0_agentview_right',
}
MOUNT_PARENT = 'mobilebase0_support'
CAMERA_FRAME = 'chunk_anchor_agentview_left_optical'
CAMERA_CONVENTION = 'opencv_right_down_forward'
BASE_FRAME = 'episode_start_base'
COMMAND_ENCODING = 'recorded_normalized_command'
# Per unit of an arm command row: the controller's commanded translation, and a rotation scale near the
# measured per-step turn that keeps a composed H16 window below pi (module docstring).
ARM_TRANSLATION_PER_COMMAND = 0.05      # m, OSC_POSE output_max
ARM_ROTATION_PER_COMMAND = 0.1          # rad (rotation vector); the controller's output_max is 0.5
# Opening in m (state) and a +-1 command (action) are different quantities: separate ranges.
GRIPPER_NORMALIZATION = 'separate_state_action'
GRIPPER_ACTION_DIRECTION = 'close_positive'
SOURCE_GRIPPER_ACTION_DIRECTION = 'close_positive'

CONTRACT = {
    'schema': SCHEMA,
    'source_arm': 'robot0_right',
    'arm_slot': 'left',
    'state_position': 'state80[7:10] = source_state[7:10] (base frame)',
    'state_orientation': 'state80[10:16] = columns_0_1(R_xyzw(source_state[10:14])) (base frame)',
    'state_gripper': 'state80[16] = source_state[14] - source_state[15]',
    'state_base': 'state80[58:61] = x, y, yaw of the base in the episode-start base frame; yaw unwrapped',
    'state_lift': 'state80[61] = source_state[2] - source_state_at_episode_start[2]',
    'action_translation': 'action80[7:10] = R_camera(t)_base(t+k) @ (0.05 * clip(source_action[t+k][5:8], -1, 1)), '
                          'the commanded OSC offset in the left agentview optical frame at the anchor t '
                          '(camera frozen for the window)',
    'action_rotation': 'action80[10:13] = R_camera(t)_base(t+k) @ (0.1 * clip(source_action[t+k][8:11], -1, 1)) '
                       '(rotation vector, left-multiplied) in the same frame',
    'action_relative_to_current': 'translations add and rotations compose from the anchor (paper eq. 5)',
    'action_gripper': 'action80[16] = source_action[t+k][11]',
    'gripper_action_direction': GRIPPER_ACTION_DIRECTION,
    'source_gripper_action_direction': SOURCE_GRIPPER_ACTION_DIRECTION,
    'action_base': 'action80[58:61] = source_action[t+k][0:3]',
    'action_lift': 'action80[61] = source_action[t+k][3]',
    'action_reference': 'each_action_row',
    'eef_values': 'recorded_osc_command_offsets_m_rad',
    'arm_command_scale': {'translation_m': ARM_TRANSLATION_PER_COMMAND, 'rotation_rad': ARM_ROTATION_PER_COMMAND},
    'command_values': COMMAND_ENCODING,
}


def contract_for_gripper(*, gripper_action_open_positive=False):
    """Describe the selected mapping; source command direction is the default."""
    direction = action_direction(gripper_action_open_positive)
    contract = deepcopy(CONTRACT)
    if gripper_action_open_positive:
        contract.update(action_gripper='action80[16] = -source_action[t+k][11]',
                        gripper_action_direction=direction)
    return contract


def validate_vector_layout(layout, *, gripper_action_open_positive=False):
    if layout not in (CAMERA_OFFSETS, NATIVE_VECTORS):
        raise ValueError(f'{VECTOR_LAYOUT} must be {CAMERA_OFFSETS} or {NATIVE_VECTORS}')
    action_direction(gripper_action_open_positive)
    if layout == NATIVE_VECTORS and gripper_action_open_positive:
        raise ValueError('RoboCasa native preserves the recorded gripper direction')
    return layout


def source_vector_layout(source):
    layout = validate_vector_layout(source.get(VECTOR_LAYOUT, CAMERA_OFFSETS),
                                    gripper_action_open_positive=source.get(ACTION_OPEN_POSITIVE, False))
    if layout == NATIVE_VECTORS and source.get('eef_state_reference'):
        raise ValueError('RoboCasa native preserves the recorded state and disallows eef_state_reference')
    return layout


def contract_for_layout(layout, *, gripper_action_open_positive=False):
    if layout == CAMERA_OFFSETS:
        return contract_for_gripper(gripper_action_open_positive=gripper_action_open_positive)
    validate_vector_layout(layout, gripper_action_open_positive=gripper_action_open_positive)
    return {
        'schema': NATIVE_VECTORS_SCHEMA,
        'source_arm': 'robot0_right',
        'vector_layout': NATIVE_VECTORS,
        'state_values': 'recorded_observation_state',
        'state_slots': [0, STATE_WIDTH],
        'state_padding_slots': [STATE_WIDTH, 80],
        'state_fields': {'base_position_world': [0, 3], 'base_quaternion_xyzw': [3, 7],
                         'eef_position_base': [7, 10], 'eef_quaternion_xyzw_base': [10, 14],
                         'finger_joint_positions': [14, 16]},
        'action_reference': 'each_action_row',
        'command_values': COMMAND_ENCODING,
        'command_slots': [0, ACTION_WIDTH],
        'action_padding_slots': [ACTION_WIDTH, 80],
        'action_columns': ['base_forward', 'base_left', 'base_yaw', 'lift', 'mode',
                           'arm_x', 'arm_y', 'arm_z', 'arm_rx', 'arm_ry', 'arm_rz', 'gripper'],
        'mode': {'arm': -1, 'base': 1},
        'gripper_action_direction': SOURCE_GRIPPER_ACTION_DIRECTION,
        'source_gripper_action_direction': SOURCE_GRIPPER_ACTION_DIRECTION,
    }
