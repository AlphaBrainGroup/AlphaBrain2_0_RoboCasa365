"""Pack and recover RoboCasa's controller vectors in the native 80D layout."""

import numpy as np

from data_engine.shared.contracts.robocasa_camera import ACTION_WIDTH, STATE_WIDTH


def _pad(values, width, mask=None):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 0 or values.shape[-1] != width:
        raise ValueError(f'Expected a RoboCasa vector with {width} columns')
    valid = np.isfinite(values)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != values.shape or mask.dtype != bool:
            raise ValueError('RoboCasa vector mask must be boolean and match the values')
        valid &= mask
    packed = np.zeros((*values.shape[:-1], 80), dtype=np.float32)
    packed_mask = np.zeros(packed.shape, dtype=bool)
    packed[..., :width] = np.where(valid, values, 0)
    packed_mask[..., :width] = valid
    return packed, packed_mask


def pack_native_state(state16):
    """Copy the 16 source observation columns into 80D and return a validity mask."""
    return _pad(state16, STATE_WIDTH)


def pack_native_action(action12, mask=None):
    """Copy the twelve controller columns, with optional episode-row validity."""
    return _pad(action12, ACTION_WIDTH, mask)
