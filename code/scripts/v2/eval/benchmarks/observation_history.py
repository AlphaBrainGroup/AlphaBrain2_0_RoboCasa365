"""Bounded per-environment history, updated on every physical simulator step."""
from collections import deque


CAMERA_OBS_KEYS = {
    'observation.images.robot0_agentview_left': 'video.robot0_agentview_left',
    'observation.images.robot0_agentview_right': 'video.robot0_agentview_right',
    'observation.images.robot0_eye_in_hand': 'video.robot0_eye_in_hand',
}


class ObservationHistory:
    def __init__(self, setting, *, fps=20.0):
        self.setting = dict(setting)
        self.length, self.interval = setting['length'], setting['interval']
        if (type(self.length) is not int or self.length < 2 or type(self.interval) is not int
                or self.interval < 1 or setting.get('padding') != 'repeat_first' or fps <= 0):
            raise ValueError('Invalid observation history contract')
        self.fps = float(fps)
        self.rows = deque(maxlen=(self.length - 1) * self.interval + 1)
        self.sparse = setting.get('sparse')
        self.sparse_key = None
        self.sparse_frames = None
        self.sparse_initial_frame = None
        if self.sparse is not None:
            cam = self.sparse['camera']
            if cam not in CAMERA_OBS_KEYS:
                raise ValueError(f'Unsupported sparse_history camera: {cam!r}')
            self.sparse_key = CAMERA_OBS_KEYS[cam]
            # Keep every step up to num_frames * interval back, already resized to 32-aligned low-res RGB.
            max_span = int(self.sparse['num_frames']) * int(self.sparse['interval']) + 1
            self.sparse_frames = deque(maxlen=max_span)

    def append(self, observation, state, step):
        import numpy as np
        keys = ('video.robot0_agentview_left', 'video.robot0_agentview_right', 'video.robot0_eye_in_hand')
        if self.rows and step != self.rows[-1][0] + 1:
            raise ValueError('Observation history must be updated at every simulator step')
        self.rows.append((int(step), [np.asarray(observation[key], dtype=np.uint8).copy() for key in keys],
                          np.asarray(state, dtype=np.float32).copy()))
        if self.sparse is not None:
            from data_engine.loading.sparse_history import resize_sparse_rgb

            frame = np.asarray(observation[self.sparse_key], dtype=np.uint8)
            resized = resize_sparse_rgb(frame, int(self.sparse['max_image_pixels']))
            step_int = int(step)
            if step_int == 0 and self.sparse_initial_frame is None:
                self.sparse_initial_frame = resized
            self.sparse_frames.append((step_int, resized))

    def payload(self):
        import numpy as np
        if not self.rows:
            raise ValueError('Observation history is empty')
        rows = list(self.rows)
        positions = [max(0, len(rows) - 1 - (self.length - 1 - i) * self.interval)
                     for i in range(self.length)]
        selected = [rows[index] for index in positions]
        indices = np.asarray([row[0] for row in selected], dtype=np.int64)
        out = {
            'images': [np.stack([row[1][camera] for row in selected]) for camera in range(3)],
            'state': np.stack([row[2] for row in selected]),
            'frame_index': indices,
            'relative_time': ((indices - indices[-1]) / self.fps).astype(np.float32),
            'fps': self.fps,
        }
        if self.sparse is not None:
            from data_engine.loading.sparse_history import select_history, sparse_image_size

            current_step = int(indices[-1])
            _, sparse_indices = select_history(current_step, self.setting, sample_key=None)
            by_step = dict(self.sparse_frames)
            if self.sparse_initial_frame is not None and 0 not in by_step:
                by_step[0] = self.sparse_initial_frame
            if sparse_indices:
                images = np.stack([by_step[int(i)] for i in sparse_indices])
            else:
                sample_shape = self.sparse_frames[-1][1].shape
                sh, sw = sparse_image_size(sample_shape[0], sample_shape[1], int(self.sparse['max_image_pixels']))
                images = np.zeros((0, sh, sw, 3), dtype=np.uint8)
            s_idx = np.asarray(sparse_indices, dtype=np.int64)
            out['sparse'] = {
                'camera': self.sparse['camera'],
                'images': images,
                'frame_index': s_idx,
                'relative_time': ((s_idx - current_step) / self.fps).astype(np.float32),
            }
        return out
