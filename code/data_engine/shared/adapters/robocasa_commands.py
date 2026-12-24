"""RoboCasa closed-loop evaluation: robocasa_camera80_v1 actions -> the 12 RoboCasa commands.

The 80D arm targets are the recorded OSC commands as offsets (0.05 m / 0.1 rad per unit) in the left
agentview optical frame at the anchor t (per row, or composed from the anchor when the loader used
relative_to_current); RoboCasa executes OSC commands in [-1, 1] in the current base frame. Per row k:

    d_base(t)   = R_base_camera @ d_camera               (fixed mount; rotation vectors rotate the same way)
    d_base(t+k) = Rz(yaw_k).T @ d_base(t)                 (yaw_k: base yaw change since t, if the base turned)
    command     = clip(d_base(t+k) / per_command, -1, 1)  (0.05 m / 0.1 rad per unit, as the loader scaled it)

This inverts the loader's mapping exactly, up to clipping. relative_to_current targets compose the rows
from the anchor, so each row is first recovered with rotation matrices (shared/adapters/relative_rows.py). Inside a
window the base turns only on base rows, so measure yaw_k on the robot before executing row k. Gripper,
base and lift slots already hold recorded commands; the gripper direction follows the loader option and is snapped to +-1. Recorded data never
moves the arm and the base in the same step, so the step is a base step (mode +1, arm commands 0) when a
base command exceeds `base_threshold`, otherwise an arm step (mode -1, base 0). The inputs must be
unnormalized mapped values: undo normalization first. R_base_camera is base_camera(mount)[:3, :3] for the left
agentview mount (data_engine.loading.semantics.robocasa_camera).
"""
import numpy as np

from data_engine.shared.adapters.relative_rows import rows_from_relative
from data_engine.shared.contracts.eef_action import RELATIVE_TO_CURRENT, validate_eef_reference
from data_engine.shared.contracts.gripper_direction import action_direction
from data_engine.shared.contracts.robocasa_camera import (
    ACTION_WIDTH, ARM_ROTATION_PER_COMMAND, ARM_TRANSLATION_PER_COMMAND,
)

COMMANDS = ACTION_WIDTH
ARM_TRANSLATION, ARM_ROTATION = slice(5, 8), slice(8, 11)
BASE, LIFT, MODE, GRIPPER = slice(0, 3), 3, 4, 11


def native_commands_from_action80(action80, *, for_execution=False):
    """Extract predictions from the RoboCasa native 80D layout in controller order.

    Extraction preserves the first 12 values and ignores the model's padded tail.
    For execution, bound model outputs and choose the sign of mode and gripper.
    """
    values = np.asarray(action80)
    if values.ndim == 0 or values.shape[-1] != 80 or not np.issubdtype(values.dtype, np.floating):
        raise ValueError('Expected floating RoboCasa native actions [...,80]')
    commands = values[..., :COMMANDS].copy()
    if not np.isfinite(commands).all():
        raise ValueError('Nonfinite RoboCasa native command')
    if for_execution:
        np.clip(commands, -1.0, 1.0, out=commands)
        for index in (MODE, GRIPPER):
            commands[..., index] = np.where(commands[..., index] > 0, 1.0, -1.0)
    return commands


def commands_from_action80(action80, R_base_camera, *, representation='sequential', base_yaw_since_anchor=None,
                           base_threshold=1e-3, gripper_action_open_positive=False):
    """Unnormalized mapped [H,80] or [B,H,80] actions -> RoboCasa commands.

    representation: the loader's target.action.representation; relative_to_current targets are
    first turned back into per-row offsets, which is what each command asks for.
    gripper_action_open_positive must match the source's loading option.
    """
    action_direction(gripper_action_open_positive)
    action80 = np.asarray(action80, dtype=np.float64)
    if action80.shape[-1] != 80:
        raise ValueError('Expected 80D actions')
    rotation = np.asarray(R_base_camera, dtype=np.float64)
    if rotation.shape != (3, 3) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
        raise ValueError('R_base_camera must be a 3x3 rotation matrix')
    arm_camera = action80[..., 7:13]
    if validate_eef_reference(representation) == RELATIVE_TO_CURRENT:
        arm_camera = rows_from_relative(arm_camera)
    translation_camera, rotvec_camera = arm_camera[..., 0:3], arm_camera[..., 3:6]
    translation = np.einsum('ij,...j->...i', rotation, translation_camera)
    rotvec = np.einsum('ij,...j->...i', rotation, rotvec_camera)
    if base_yaw_since_anchor is not None:
        yaw = np.broadcast_to(np.asarray(base_yaw_since_anchor, dtype=np.float64), action80.shape[:-1])
        cosine, sine = np.cos(yaw), np.sin(yaw)
        undo = np.zeros((*yaw.shape, 3, 3))
        undo[..., 0, 0], undo[..., 0, 1], undo[..., 1, 0], undo[..., 1, 1] = cosine, sine, -sine, cosine
        undo[..., 2, 2] = 1                                  # Rz(yaw).T
        translation = np.einsum('...ij,...j->...i', undo, translation)
        rotvec = np.einsum('...ij,...j->...i', undo, rotvec)
    commands = np.zeros((*action80.shape[:-1], COMMANDS))
    commands[..., ARM_TRANSLATION] = np.clip(translation / ARM_TRANSLATION_PER_COMMAND, -1, 1)
    commands[..., ARM_ROTATION] = np.clip(rotvec / ARM_ROTATION_PER_COMMAND, -1, 1)
    commands[..., BASE] = np.clip(action80[..., 58:61], -1, 1)
    commands[..., LIFT] = np.clip(action80[..., 61], -1, 1)
    source_gripper = -action80[..., 16] if gripper_action_open_positive else action80[..., 16]
    commands[..., GRIPPER] = np.where(source_gripper > 0, 1.0, -1.0)  # Preserve the zero->open tie.
    base_step = np.abs(commands[..., BASE]).max(axis=-1) > base_threshold
    commands[..., MODE] = np.where(base_step, 1.0, -1.0)
    commands[..., 5:11] = np.where(base_step[..., None], 0, commands[..., 5:11])
    commands[..., 0:4] = np.where(base_step[..., None], commands[..., 0:4], 0)
    return commands
