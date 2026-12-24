"""Control-step selection and RGB sizing shared by RoboCasa training and rollout."""

import hashlib
import json
import math
import random

from .observation_history import history_indices


DEFAULT_CAMERA = 'observation.images.robot0_agentview_left'
QWEN_SPATIAL_FACTOR = 32  # Qwen3-VL patch size 16, spatial merge 2
DEFAULTS = {
    'camera': DEFAULT_CAMERA,
    'num_frames': 16,
    'interval': 25,
    'max_image_pixels': 16385,
    'jitter_steps': 5,
    'frame_dropout_prob': 0.10,
    'dropout_prob': 0.20,
    'seed': 42,
    'include_initial_frame': False,
}


def resolve_sparse_history(value):
    if not isinstance(value, dict) or set(value) - DEFAULTS.keys():
        raise ValueError(f'observation_history.sparse accepts {", ".join(DEFAULTS)}')
    setting = {**DEFAULTS, **value}
    if not isinstance(setting['camera'], str) or not setting['camera'].strip():
        raise ValueError('Sparse history requires a camera name')
    for key, minimum in (('num_frames', 1), ('interval', 1), ('max_image_pixels', QWEN_SPATIAL_FACTOR**2 + 1),
                         ('jitter_steps', 0), ('seed', 0)):
        if type(setting[key]) is not int or setting[key] < minimum:
            raise ValueError(f'observation_history.sparse.{key} must be an integer >= {minimum}')
    for key in ('frame_dropout_prob', 'dropout_prob'):
        if type(setting[key]) not in (int, float) or not 0 <= setting[key] <= 1:
            raise ValueError(f'observation_history.sparse.{key} must be a probability in [0, 1]')
    if type(setting['include_initial_frame']) is not bool:
        raise ValueError('observation_history.sparse.include_initial_frame must be a bool')
    return setting


def select_history(step, setting, *, sample_key=None):
    """Return near and sparse episode-local control indices. A training draw enables augmentation."""
    if type(step) is not int or step < 0:
        raise ValueError('History requires a nonnegative episode-local control step')
    near = tuple(history_indices(step, 0, setting['length'], setting['interval'],
                                 episode_first=setting.get('episode_first', False)))
    sparse = setting.get('sparse')
    if sparse is None or near[0] == 0:
        return near, ()
    rng = None
    if sample_key is not None:
        key = json.dumps([sparse['seed'], step, *sample_key], separators=(',', ':')).encode()
        rng = random.Random(int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), 'big'))
        if rng.random() < sparse['dropout_prob']:
            return near, ()
    frames = set()
    include_init = bool(sparse.get('include_initial_frame', False))
    n_periodic = sparse['num_frames'] - 1 if include_init else sparse['num_frames']
    if include_init and 0 < near[0]:
        frames.add(0)
    for k in range(n_periodic, 0, -1):
        jitter = rng.randint(-sparse['jitter_steps'], sparse['jitter_steps']) if rng is not None else 0
        frame = step - k * sparse['interval'] + jitter
        if 0 <= frame < near[0] and (rng is None or rng.random() >= sparse['frame_dropout_prob']):
            frames.add(frame)
    return near, tuple(sorted(frames))


def sparse_image_size(height, width, max_pixels):
    """Keep the area below the configured bound even after Qwen patch alignment."""
    factor = QWEN_SPATIAL_FACTOR
    max_cells = (max_pixels - 1) // factor**2
    scale = min(1.0, math.sqrt((max_pixels - 1) / (height * width)))
    h, w = height * scale / factor, width * scale / factor
    rows, cols = max(1, round(h)), max(1, round(w))
    if rows * cols > max_cells:
        rows, cols = max(1, int(h)), max(1, int(w))
        if rows >= cols:
            rows = min(rows, max_cells // cols)
        else:
            cols = min(cols, max_cells // rows)
    return rows * factor, cols * factor


def resize_sparse_rgb(frame, max_pixels):
    """Resize one uint8 HWC observation using the same interpolation on both paths."""
    import numpy as np
    from PIL import Image

    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
        raise ValueError('Sparse history requires uint8 HWC RGB')
    height, width = sparse_image_size(*frame.shape[:2], max_pixels)
    return np.asarray(Image.fromarray(frame).resize((width, height), Image.Resampling.BILINEAR))
