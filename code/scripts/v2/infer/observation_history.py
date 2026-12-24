"""Validate and normalize causal RoboCasa video/state windows (with optional sparse_history) on the inference boundary."""


def observations(policy, examples):
    import numpy as np
    from PIL import Image
    import torch
    from alphamodel.model.framework.alphavla import _frame
    from alphamodel.model.interfaces import FastObservation, SlowObservation
    from scripts.v2.infer.sequence_policy import _as_chw

    setting = policy.contract['observation_history']
    length = setting['length']
    sparse_cfg = setting.get('sparse')
    if policy.benchmark != 'robocasa' or policy.contract['state_mode'] != 'C':
        raise ValueError('Historical inference currently requires RoboCasa native state mode C')
    if getattr(policy.embodiment, 'metadata', {}).get('requires_step_context') is not False:
        raise ValueError('Historical inference requires native RoboCasa commands')
    images, states, valid, times, metadata, instructions = [], [], [], [], [], []
    sparse_list = [] if sparse_cfg is not None else None
    for example in examples:
        history = example.get('observation_history')
        if not isinstance(history, dict):
            raise ValueError('This checkpoint requires observation_history on every request')
        instruction = example.get('instruction')
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError('instruction must be a nonempty string')
        views = policy.embodiment.images(history.get('images'))
        clips = []
        for view in views:
            if len(view) != length:
                raise ValueError('Historical video length differs from the checkpoint')
            frames = policy._resize_frames([_as_chw(frame) for frame in view])
            clips.append([_frame(frame) for frame in frames])
        native, mask = policy.embodiment.state(history.get('state'))
        native, mask = np.asarray(native, np.float32), np.asarray(mask, bool)
        if native.shape != (length, policy.contract['state_dim']) or native.shape != mask.shape:
            raise ValueError('Historical state shape differs from the checkpoint')
        relative = np.asarray(history.get('relative_time'), dtype=np.float32)
        indices = np.asarray(history.get('frame_index'), dtype=np.int64)
        fps = float(history.get('fps', 0))
        if (relative.shape != (length,) or indices.shape != (length,) or not np.isfinite(relative).all()
                or not np.isfinite(fps) or fps <= 0 or (relative > 0).any() or relative[-1] != 0
                or (np.diff(indices) < 0).any() or (indices < 0).any()):
            raise ValueError('Historical observations need causal indices, times and a positive source fps')
        if not np.allclose(relative, (indices - indices[-1]) / fps, atol=1e-5, rtol=0):
            raise ValueError('Historical state timestamps disagree with the video frame indices')
        expected = np.maximum(0, indices[-1] - np.arange(length - 1, -1, -1) * setting['interval'])
        if not np.array_equal(indices, expected):
            raise ValueError('Historical frames differ from the configured interval or repeat-first padding')

        if sparse_cfg is not None:
            from data_engine.loading.sparse_history import select_history, sparse_image_size

            sparse = history.get('sparse')
            if not isinstance(sparse, dict):
                raise ValueError('This checkpoint requires observation_history.sparse on every request')
            if sparse.get('camera') != sparse_cfg['camera']:
                raise ValueError(
                    f"Sparse history camera mismatch: got {sparse.get('camera')!r}, expected {sparse_cfg['camera']!r}"
                )
            _, expected_sparse = select_history(int(indices[-1]), setting, sample_key=None)
            s_idx = np.asarray(sparse.get('frame_index', ()), dtype=np.int64)
            s_rel = np.asarray(sparse.get('relative_time', ()), dtype=np.float32)
            if not np.array_equal(s_idx, np.asarray(expected_sparse, dtype=np.int64)):
                raise ValueError(
                    f"Sparse history frame_index {s_idx.tolist()} differs from deterministic schedule {list(expected_sparse)}"
                )
            if s_rel.shape != s_idx.shape or (len(s_idx) and not np.allclose(s_rel, (s_idx - indices[-1]) / fps, atol=1e-5, rtol=0)):
                raise ValueError('Sparse history timestamps disagree with frame_index')
            raw_imgs = sparse.get('images')
            if raw_imgs is None:
                raw_imgs = []
            pil_imgs = []
            exp_h, exp_w = sparse_image_size(256, 256, int(sparse_cfg['max_image_pixels']))
            if len(raw_imgs) != len(expected_sparse):
                raise ValueError(f'Sparse history image count {len(raw_imgs)} != expected {len(expected_sparse)}')
            for frame in raw_imgs:
                arr = np.asarray(frame)
                if arr.ndim != 3 or arr.shape[-1] != 3 or arr.dtype != np.uint8:
                    raise ValueError('Sparse history images must be uint8 HWC RGB')
                if arr.shape[0] != exp_h or arr.shape[1] != exp_w:
                    raise ValueError(
                        f'Sparse history frame size {arr.shape[:2]} differs from expected {(exp_h, exp_w)}'
                    )
                pil_imgs.append(Image.fromarray(arr))
            sparse_list.append({
                'camera': sparse_cfg['camera'],
                'images': pil_imgs,
                'frame_index': s_idx,
                'relative_time': s_rel,
            })

        if policy.contract['state_enabled']:
            normalized = np.asarray(policy.normalizer.state(native, mask), dtype=np.float32)
        else:
            normalized, mask = np.zeros_like(native), np.zeros_like(mask)
        normalized[~mask] = 0
        states.append(normalized)
        valid.append(mask.any(axis=-1))
        times.append(relative)
        indices = (indices - indices[0]).tolist()
        metadata.append({'fps': fps, 'total_num_frames': indices[-1] + 1,
                         'frames_indices': indices, 'duration': (indices[-1] + 1) / fps})
        images.append(clips)
        instructions.append(instruction)
    slow = SlowObservation(
        images=images,
        instructions=instructions,
        video_metadata=metadata,
        sparse_history=sparse_list,
    )
    fast = FastObservation(
        state=torch.as_tensor(np.stack(states), dtype=torch.float32, device=policy.device),
        state_relative_time=torch.as_tensor(np.stack(times), dtype=torch.float32, device=policy.device),
        state_valid=torch.as_tensor(np.stack(valid), dtype=torch.bool, device=policy.device))
    return slow, fast


def warmup_observation(policy, observation):
    import numpy as np

    setting = policy.contract.get('observation_history')
    if setting is None:
        return observation
    length, interval = setting['length'], setting['interval']
    sparse_cfg = setting.get('sparse')
    if sparse_cfg is None:
        indices = np.arange(length, dtype=np.int64) * interval
        return {**observation, 'observation_history': {
            'images': [np.stack([frame] * length) for frame in observation['images']],
            'state': np.zeros((length, 16), dtype=np.float32),
            'relative_time': ((indices - indices[-1]) / 20).astype(np.float32),
            'frame_index': indices, 'fps': 20.0}}

    from data_engine.loading.sparse_history import select_history, sparse_image_size

    # Warm up at the full sparse-history capacity (step = num_frames * sparse_interval + near_span).
    step = int(sparse_cfg['num_frames']) * int(sparse_cfg['interval']) + (length - 1) * interval
    near, sparse_idx = select_history(step, setting, sample_key=None)
    near_arr = np.asarray(near, dtype=np.int64)
    sparse_arr = np.asarray(sparse_idx, dtype=np.int64)
    sh, sw = sparse_image_size(256, 256, int(sparse_cfg['max_image_pixels']))
    return {**observation, 'observation_history': {
        'images': [np.stack([frame] * length) for frame in observation['images']],
        'state': np.zeros((length, 16), dtype=np.float32),
        'relative_time': ((near_arr - near_arr[-1]) / 20.0).astype(np.float32),
        'frame_index': near_arr,
        'fps': 20.0,
        'sparse': {
            'camera': sparse_cfg['camera'],
            'images': np.zeros((len(sparse_arr), sh, sw, 3), dtype=np.uint8),
            'frame_index': sparse_arr,
            'relative_time': ((sparse_arr - near_arr[-1]) / 20.0).astype(np.float32),
        },
    }}
