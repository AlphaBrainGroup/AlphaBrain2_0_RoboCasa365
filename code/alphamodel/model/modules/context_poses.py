"""Pose of every context position the action head reads (action_model.camera_pe): which camera each token belongs to.

The map is built from the VLM input ids of the call whose states form the context, so it follows the context through
every later step: the prompt-only crop is a column slice, the packed language model scatters its states back to the
same [B, L] layout, the frozen-VLM cache slices rows of the joined call, and masking a position (padding, an answer
hidden from the DiT) only changes the attention mask. In the Qwen prompt each image is one run of image placeholder
tokens between vision markers, in the order of the user turn's image items: the sample's views first (AlphaVLA
_user_turns), then the Harness images, which are all main-camera images (the subgoal image, goal and trace
images). So the k-th run of a row is view k for k < V, and the main camera after the views. Text, padding and the
vision markers take the identity, as do views without a valid extrinsic.

Inputs: input ids [B, L] and the rows' ViewGeometry. Outputs: [B, L, 4, 4] float32 poses, or None when no row has a
valid pose other than the identity (the plain path).
"""

import numpy as np
import torch
import torch.nn.functional as F

from alphamodel.model.interfaces import ViewGeometry
from alphamodel.model.modules.host_transfer import to_device


def image_ordinals(input_ids: torch.Tensor, image_token_id: int) -> torch.Tensor:
    """[B, L] long: the 0-based index, within its row, of the image a position belongs to; -1 at every other token.

    An image is a maximal run of image_token_id; Qwen separates consecutive images by vision markers.
    """
    image = input_ids == image_token_id  # [B, L]
    starts = image & ~F.pad(image[:, :-1], (1, 0), value=False)  # first token of each run
    return torch.where(image, starts.long().cumsum(dim=1) - 1, -1)


def video_image_ordinals(input_ids, image_token_id, video_token_id, video_grid_thw):
    """Map every temporal patch of one video to the same camera ordinal.

    Qwen3-VL places one separated placeholder run per temporal patch. The
    video grid's T dimension tells how many runs belong to each logical view.
    Image-only calls retain image_ordinals' existing device-vectorized path.
    """
    rows = input_ids.detach().cpu().tolist()
    grids = (video_grid_thw.detach().cpu().tolist() if torch.is_tensor(video_grid_thw)
             else np.asarray(video_grid_thw).tolist())
    from alphamodel.model.modules.vlm.paired_video import camera_grids
    grids = camera_grids(grids, len(rows))
    output, video = [], 0
    for row in rows:
        values, camera, remaining, current, row_video_start = [-1] * len(row), -1, 0, -1, video
        previous = None
        for index, token in enumerate(row):
            if token not in (image_token_id, video_token_id):
                previous = None
                continue
            if token != previous:
                if token == image_token_id:
                    if remaining:
                        raise ValueError('Image interrupts a partially encoded video')
                    camera += 1
                    current = camera
                else:
                    if remaining == 0:
                        if video >= len(grids) or int(grids[video][0]) < 1:
                            raise ValueError('Video token runs differ from video_grid_thw')
                        remaining = int(grids[video][0])
                        video += 1
                        camera += 1
                        current = camera
                    remaining -= 1
            values[index] = current
            previous = token
        if remaining:
            raise ValueError('A video is missing temporal placeholder runs')
        if video - row_video_start != 3:
            raise ValueError(f"Multiscale video camera ordinals must cover exactly three cameras per row (got {video - row_video_start})")
        output.append(values)
    if video != len(grids):
        raise ValueError('Unused video grids in the camera-token mapping')
    return torch.tensor(output, dtype=torch.long, device=input_ids.device)


def image_pose_table(rows: list[ViewGeometry]) -> tuple[np.ndarray, np.ndarray] | None:
    """Per row the pose of each image slot, or None when every valid pose is the identity.

    Returns:
        table [B, V_max + 2, 4, 4] float32: slots 0 .. V_b - 1 the row's views (identity where invalid), slot V_b the
        main camera (images after the views), the last slot the identity (non-image tokens); and views [B] int64 V_b.
    """
    views = np.array([len(row.valid) for row in rows], dtype=np.int64)
    width = int(views.max()) + 2
    table = np.tile(np.eye(4, dtype=np.float32), (len(rows), width, 1, 1))
    for index, row in enumerate(rows):
        count = len(row.valid)
        table[index, :count][row.valid] = row.poses[row.valid]
        if row.main is not None and row.valid[row.main]:
            table[index, count] = row.poses[row.main]
    if np.array_equal(table, np.broadcast_to(np.eye(4, dtype=np.float32), table.shape)):
        return None
    return table, views


def context_poses(ordinals: torch.Tensor, rows: list[ViewGeometry], device: torch.device) -> torch.Tensor | None:
    """[B, L, 4, 4] float32 pose of every context position on `device`, or None when every pose is the identity.

    Args:
        ordinals: [B, L] image_ordinals of the context's input ids (any device).
        rows: B ViewGeometry, aligned with the prompt's views.
        device: Device of the context.
    """
    built = image_pose_table(rows)
    if built is None:
        return None
    table, views = built
    table, views = to_device((torch.from_numpy(table), torch.from_numpy(views)), device)  # [B, S, 4, 4], [B]
    ordinals = ordinals.to(device)
    last = table.shape[1] - 1  # identity slot
    slot = torch.where(ordinals < 0, last, torch.minimum(ordinals, views[:, None]))  # [B, L]
    return table[torch.arange(table.shape[0], device=device)[:, None], slot]  # [B, L, 4, 4]
