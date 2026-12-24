"""Fixed 4-frame, 3-camera RoboCasa multiscale (256/384) helper, fully compatible with optional sparse_history."""
from PIL import Image
import math

GRID_PAIR = ((1, 16, 16), (1, 24, 24))


def pair_items(views, video_metadata):
    """Split each 4-frame camera clip into [frames 0-1 @ 256x256] + [frames 2-3 @ 384x384]."""
    if len(views) != 3 or not video_metadata:
        raise ValueError("The 256/384 release expects three four-frame videos with timestamps")
    fps = float(video_metadata["fps"])
    indices = list(video_metadata["frames_indices"])
    if len(indices) != 4 or not math.isfinite(fps) or fps <= 0 or indices != sorted(indices):
        raise ValueError("Invalid multiscale video timestamps")
    if indices[0] < 0 or indices[-1] >= int(video_metadata["total_num_frames"]):
        raise ValueError("Clip timestamps exceed the declared video extent")
    result = []
    for view in views:
        if not isinstance(view, (tuple, list)) or len(view) != 4:
            raise ValueError("Historical camera must have exactly four causal frames")
        for start, edge in ((0, 256), (2, 384)):
            clip = []
            for frame in view[start : start + 2]:
                if not isinstance(frame, Image.Image) or frame.mode != "RGB":
                    raise ValueError("The 256/384 release expects RGB PIL frames")
                clip.append(
                    frame
                    if frame.size == (edge, edge)
                    else frame.resize((edge, edge), resample=Image.Resampling.BICUBIC)
                )
            meta = {**video_metadata, "frames_indices": indices[start : start + 2]}
            result.append(dict(type="video", video=clip, video_metadata=meta))
    return result


def camera_grids(grids, rows):
    """Coalesce each 256/384 pair of Qwen video grids into one logical 2-run camera view."""
    if len(grids) != 6 * rows:
        raise ValueError(f"Expected 6 video grids per row (got {len(grids)} for {rows} rows)")
    logical = []
    for i in range(0, len(grids), 2):
        pair = (tuple(grids[i]), tuple(grids[i + 1]))
        if pair != GRID_PAIR:
            raise ValueError(f"Unexpected multiscale Qwen grids for camera {i // 2}: {pair}")
        logical.append([2, None, None])
    return logical
