"""NumPy SO(3) conversions for scalar and batched physical action targets."""
import numpy as np


def rotation_matrices(vectors):
    """Rodrigues exponential; vectors are axis-angle radians [...,3]."""
    vectors = np.asarray(vectors, dtype=np.float64)
    angle = np.linalg.norm(vectors, axis=-1)
    x, y, z = np.moveaxis(vectors, -1, 0)
    skew = np.zeros((*vectors.shape[:-1], 3, 3))
    skew[..., 0, 1], skew[..., 0, 2] = -z, y
    skew[..., 1, 0], skew[..., 1, 2] = z, -x
    skew[..., 2, 0], skew[..., 2, 1] = -y, x
    # sinc avoids division by zero and preserves the small-angle limit.
    a = np.sinc(angle / np.pi)
    b = .5 * np.sinc(angle / (2 * np.pi)) ** 2
    return np.eye(3) + a[..., None, None] * skew + b[..., None, None] * (skew @ skew)


def rotation_vectors(matrices):
    """Principal SO(3) logarithm, stable at identity and near 180 degrees."""
    matrices = np.asarray(matrices, dtype=np.float64)
    flat = matrices.reshape(-1, 3, 3)
    cosine = np.clip((np.trace(flat, axis1=1, axis2=2) - 1) / 2, -1, 1)
    angle = np.arccos(cosine)
    skew = np.stack((flat[:, 2, 1] - flat[:, 1, 2], flat[:, 0, 2] - flat[:, 2, 0],
                     flat[:, 1, 0] - flat[:, 0, 1]), axis=-1)
    result = .5 * skew
    regular = (angle >= 1e-7) & (np.pi - angle >= 1e-5)
    result[regular] = skew[regular] * (angle[regular] / (2 * np.sin(angle[regular])))[:, None]
    for index in np.flatnonzero(np.pi - angle < 1e-5):
        symmetric = (flat[index] + np.eye(3)) / 2
        axis = np.sqrt(np.maximum(np.diag(symmetric), 0))
        largest = int(np.argmax(axis))
        if axis[largest] < 1e-8:
            raise ValueError('Cannot recover pi rotation axis')
        for other in range(3):
            if other != largest:
                axis[other] = symmetric[largest, other] / axis[largest]
        axis /= np.linalg.norm(axis)
        if np.dot(axis, skew[index]) < 0:
            axis = -axis
        result[index] = axis * angle[index]
    return result.reshape((*matrices.shape[:-2], 3))


def continuous_rotation_vectors(principal, valid=None):
    """[..., H, 3] principal rotation vectors of a rotation sequence -> the same rotations, continuous along H.

    A rotation of angle theta about n is also represented by (theta + 2 pi m) n for every integer m. Each
    row takes the representation nearest the previous row's (the first row: nearest zero), so a path that
    turns past pi keeps growing instead of jumping to the opposite side; Exp(result) == Exp(principal).
    Invalid rows keep their input and do not move the reference.
    """
    principal = np.asarray(principal, dtype=np.float64)
    if principal.ndim < 2 or principal.shape[-1] != 3:
        raise ValueError('Expected rotation vectors [..., H, 3]')
    valid = (np.ones(principal.shape[:-1], dtype=bool) if valid is None
             else np.broadcast_to(np.asarray(valid, dtype=bool), principal.shape[:-1]))
    result = principal.copy()
    previous = np.zeros((*principal.shape[:-2], 3))
    for step in range(principal.shape[-2]):
        vector = principal[..., step, :]
        angle = np.linalg.norm(vector, axis=-1, keepdims=True)
        reference = np.linalg.norm(previous, axis=-1, keepdims=True)
        # Candidates are vector + 2 pi m * axis. Near identity the rotation has no reliable axis, so whole
        # turns follow the previous direction; m = 0 returns the input unchanged.
        small = angle <= 1e-6
        direction = np.where(small, previous / np.maximum(reference, 1e-12), vector / np.maximum(angle, 1e-12))
        along = (previous * direction).sum(axis=-1, keepdims=True)
        turns = np.round(np.where(small, along, along - angle) / (2 * np.pi))
        candidate = vector + 2 * np.pi * turns * direction
        keep = valid[..., step, None]
        result[..., step, :] = np.where(keep, candidate, vector)
        previous = np.where(keep, candidate, previous)
    return result


def rotation6d_matrices(values, valid):
    """Decode declared matrix columns; missing rotations stay masked identity."""
    values = np.asarray(values, dtype=np.float64)
    safe = np.where(valid[..., None], values, [1, 0, 0, 0, 1, 0])
    first, second = safe[..., :3], safe[..., 3:]
    matrices = np.stack((first, second, np.cross(first, second)), axis=-1)
    orthogonal = matrices.swapaxes(-1, -2) @ matrices
    if (not np.isfinite(matrices).all()
            or not np.allclose(orthogonal, np.eye(3), atol=2e-5, rtol=0)
            or not np.allclose(np.linalg.det(matrices), 1, atol=2e-5, rtol=0)):
        raise ValueError('Invalid valid anchor rotation6d')
    # Remove only serialization roundoff from the explicitly declared columns.
    first = first / np.linalg.norm(first, axis=-1, keepdims=True)
    second = second - np.sum(first * second, axis=-1, keepdims=True) * first
    second = second / np.linalg.norm(second, axis=-1, keepdims=True)
    return np.stack((first, second, np.cross(first, second)), axis=-1)
