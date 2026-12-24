"""Causal, episode-bounded observation windows, independent of action horizons."""


def resolve_observation_history(value):
    if value is None:
        return None
    fields = {'length', 'interval', 'padding', 'sparse', 'episode_first', 'media_type', 'fps', 'camera_order'}
    if not isinstance(value, dict) or set(value) - fields:
        raise ValueError(f'read.observation_history accepts {", ".join(sorted(fields))}')
    length, interval = value.get('length', 4), value.get('interval', 2)
    if type(length) is not int or not 2 <= length <= 64:
        raise ValueError('read.observation_history.length must be an integer in [2,64]')
    if type(interval) is not int or not 1 <= interval <= 1000:
        raise ValueError('read.observation_history.interval must be an integer in [1,1000]')
    if value.get('padding', 'repeat_first') != 'repeat_first':
        raise ValueError('read.observation_history.padding must be repeat_first')
    result = {'length': length, 'interval': interval, 'padding': 'repeat_first'}
    episode_first = value.get('episode_first', False)
    if type(episode_first) is not bool or (episode_first and length < 3):
        raise ValueError('episode_first requires a boolean and room for the current and recent frames')
    if episode_first:
        result['episode_first'] = True
    media_type = value.get('media_type', 'video')
    if media_type not in ('video', 'image'):
        raise ValueError('Observation history media_type must be video or image')
    if media_type == 'image':
        result['media_type'] = media_type
    if 'fps' in value:
        import math

        fps = value['fps']
        if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
            raise ValueError('Observation history fps must be finite and positive')
        result['fps'] = fps
    if 'camera_order' in value:
        cameras = value['camera_order']
        if (not isinstance(cameras, (list, tuple)) or not cameras
                or any(not isinstance(camera, str) or not camera.startswith('observation.images.')
                       for camera in cameras) or len(set(cameras)) != len(cameras)):
            raise ValueError('Observation history camera_order must list unique RGB camera keys')
        result['camera_order'] = list(cameras)
    if 'sparse' in value:
        if episode_first or media_type == 'image':
            raise ValueError('The separate sparse image stream requires the rolling video window')
        from .sparse_history import resolve_sparse_history

        result['sparse'] = resolve_sparse_history(value['sparse'])
    return result


def history_indices(anchor, episode_start, length, interval, *, episode_first=False):
    rolling_length = length - int(episode_first)
    indices = [max(episode_start, anchor - k * interval) for k in range(rolling_length - 1, -1, -1)]
    return [episode_start, *indices] if episode_first else indices


def source_fps(dataset, ref):
    """Return the publication FPS used by the native RGB/timestamp reader."""
    native = dataset.dataset._readers[ref.dataset_id]
    fps = float(native._ensure_reader()._meta.fps)
    import math

    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('Observation history requires a positive source frame rate')
    expected = dataset.observation_history.get('fps')
    if expected is not None and not math.isclose(fps, expected):
        raise ValueError(f'Observation history expected {expected} Hz, received {fps} Hz')
    return fps


def attach_placeholder_history(dataset, ref, sample):
    """Preserve the causal history envelope when a planned RGB read is masked."""
    import numpy as np
    import torch

    setting = dataset.observation_history
    start, _, _ = dataset._window_bounds(ref)
    indices = np.asarray(history_indices(ref.anchor_id, start, setting['length'], setting['interval'],
                                         episode_first=setting.get('episode_first', False)),
                         dtype=np.int64) - start
    fps = source_fps(dataset, ref)
    sample['observation_history'] = {
        'images': {camera: torch.zeros((setting['length'], *image.shape), dtype=torch.uint8)
                   for camera, image in sample['images'].items()},
        'state': np.zeros((setting['length'], 80), dtype=np.float32),
        'state_mask': np.zeros((setting['length'], 80), dtype=bool),
        'relative_time': ((indices - indices[-1]) / fps).astype(np.float32),
        'frame_index': indices, 'fps': fps, 'setting': dict(setting),
    }
    if 'sparse' in setting:
        sample['observation_history']['sparse'] = {
            'camera': setting['sparse']['camera'], 'frame_index': (), 'images': (),
        }
    sample['meta']['observation_history'] = dict(setting)
