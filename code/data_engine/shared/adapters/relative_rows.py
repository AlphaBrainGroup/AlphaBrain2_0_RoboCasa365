"""Per-row offsets back from relative_to_current targets composed in a spatial frame.

The loader composes rows from the anchor: p_k = p_{k-1} + d_k and R_k = Exp(w_k) R_{k-1}, with
p_{-1} = 0 and R_{-1} = I. Equivalent rotation vectors of R_k work here
because only Exp(.) of each row is used. Inputs keep
the loader's [..., H, 6] layout (translation, rotation vector) and must be source-native values:
undo normalization first.
"""
import numpy as np

from data_engine.shared.adapters.rotations import rotation_matrices, rotation_vectors


def rows_from_relative(arm):
    """[..., H, 6] targets from the anchor -> [..., H, 6] per-row (d_k, w_k), w_k principal (|w_k| <= pi)."""
    arm = np.asarray(arm, dtype=np.float64)
    if arm.ndim < 2 or arm.shape[-1] != 6:
        raise ValueError('relative_to_current arm targets need the whole [H, 6] window')
    translation = np.diff(arm[..., 0:3], axis=-2, prepend=np.zeros_like(arm[..., :1, 0:3]))
    rotation = rotation_matrices(arm[..., 3:6])
    before = np.concatenate((np.broadcast_to(np.eye(3), rotation[..., :1, :, :].shape), rotation[..., :-1, :, :]),
                            axis=-3)
    return np.concatenate((translation, rotation_vectors(rotation @ np.swapaxes(before, -1, -2))), axis=-1)
