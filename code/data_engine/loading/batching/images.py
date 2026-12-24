"""Resize image groups and align calibration without inventing missing cameras."""
from dataclasses import dataclass
from collections import defaultdict

from .image_resize import output_image_size
from .tensor_storage import packed_tensor_list


@dataclass
class ImageBatch:
    observations: dict
    transforms: list
    batch_indices: dict


def _calibration(sample, key, height, width, output_hw):
    import torch

    calibration = sample.get('camera_calibration', {}).get(key)
    has_intrinsics = bool(
        calibration is not None and calibration.get('intrinsics_valid', False)
    )
    has_world_camera = bool(
        calibration is not None and calibration.get('T_world_camera_valid', False)
    )
    if has_intrinsics:
        intrinsic = torch.as_tensor(
            calibration['intrinsics'], dtype=torch.float64
        ).clone()
        if intrinsic.shape != (3, 3) or not torch.isfinite(intrinsic).all():
            raise ValueError('Expected finite camera intrinsics [3,3]')
        scale = torch.tensor([
            [output_hw[1] / width, 0.0, 0.0],
            [0.0, output_hw[0] / height, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=torch.float64)
        intrinsic = scale @ intrinsic
    else:
        intrinsic = torch.zeros((3, 3), dtype=torch.float64)
    if has_world_camera:
        world_camera = torch.as_tensor(
            calibration['T_world_camera'], dtype=torch.float64
        ).clone()
        if world_camera.shape != (4, 4) or not torch.isfinite(world_camera).all():
            raise ValueError('Expected finite T_world_camera [4,4]')
    else:
        world_camera = torch.zeros((4, 4), dtype=torch.float64)
    return intrinsic, world_camera, has_intrinsics, has_world_camera


def _resize_images(source_images, output_sizes, profile_stages, interpolation='bilinear', patch_aligned=False):
    import torch
    from torchvision.transforms import InterpolationMode

    if patch_aligned:
        # Match the current processor's uint8 interpolation, including rounding.
        from torchvision.transforms.v2.functional import resize
    else:
        from torchvision.transforms.functional import resize

    mode = {'bilinear': InterpolationMode.BILINEAR, 'bicubic': InterpolationMode.BICUBIC}[interpolation]

    # Group equal shapes and flatten sample/time dimensions to NCHW.
    # The legacy bilinear backend accepts only one leading batch axis.
    # Restore those axes after one resize, preserving sample/frame order.
    resized = [None] * len(source_images)
    resize_groups = defaultdict(list)
    for index, (image, output_hw) in enumerate(zip(
        source_images, output_sizes, strict=True,
    )):
        height, width = image.shape[-2:]
        if output_hw == (height, width):
            resized[index] = image
        else:
            resize_groups[(tuple(image.shape), output_hw)].append(index)
    for (_, output_hw), indices in resize_groups.items():
        stacked = torch.stack([source_images[index] for index in indices])
        leading_shape = stacked.shape[:-3]
        stacked = stacked.reshape(-1, *stacked.shape[-3:])
        if profile_stages:
            from data_engine.loading.instrumentation import measure_stage

            with measure_stage('collate_resize'):
                batch = resize(
                    stacked,
                    list(output_hw),
                    interpolation=mode,
                    antialias=True,
                )
        else:
            batch = resize(
                stacked,
                list(output_hw),
                interpolation=mode,
                antialias=True,
            )
        batch = batch.reshape(*leading_shape, *batch.shape[-3:])
        for index, image in zip(indices, batch.unbind(0), strict=True):
            resized[index] = image
    return resized


def collate_images(samples, max_image_pixels, profile_stages=False, image_resize=None):
    import torch

    # Camera availability is source-specific. Keep each camera under its
    # original semantic key and record which batch positions contributed to
    # its image list. This avoids inventing images or conflating unlike
    # viewpoints when heterogeneous sources share a batch.
    keys = set().union(*(sample['images'] for sample in samples))
    images, transforms = {}, [{} for _ in samples]
    camera_intrinsics, world_cameras = {}, {}
    intrinsics_valid, world_cameras_valid = {}, {}
    image_batch_indices = {}
    for key in sorted(keys):
        source_images, output_sizes, positions = [], [], []
        key_intrinsics, key_world_cameras = [], []
        key_intrinsics_valid, key_world_cameras_valid = [], []
        for position, sample in enumerate(samples):
            if key not in sample['images']:
                continue
            image = sample['images'][key]
            if image.dtype != torch.uint8 or image.ndim != 3 or image.shape[0] != 3:
                raise ValueError('Expected uint8 CHW RGB image')
            height, width = image.shape[-2:]
            output_hw = output_image_size(height, width, max_image_pixels, image_resize)
            source_images.append(image)
            output_sizes.append(output_hw)
            intrinsic, world_camera, has_intrinsics, has_world_camera = _calibration(
                sample, key, height, width, output_hw)
            key_intrinsics.append(intrinsic)
            key_world_cameras.append(world_camera)
            key_intrinsics_valid.append(has_intrinsics)
            key_world_cameras_valid.append(has_world_camera)
            transforms[position][key] = {
                'original_hw': [height, width], 'output_hw': list(output_hw),
                'scale_xy': [output_hw[1] / width, output_hw[0] / height],
                'method': 'aspect_fit_bilinear_antialias',
                'calibration_valid': has_intrinsics and has_world_camera,
                'max_pixels_exclusive': max_image_pixels,
            }
            if image_resize is not None:
                transform = transforms[position][key]
                transform.pop('max_pixels_exclusive')
                transform.update(method='patch_aligned_' + image_resize['interpolation'] + '_antialias',
                                 max_pixels=max_image_pixels, image_resize=dict(image_resize))
            positions.append(position)
        interpolation = image_resize['interpolation'] if image_resize is not None else 'bilinear'
        resized = _resize_images(source_images, output_sizes, profile_stages, interpolation,
                                 patch_aligned=image_resize is not None)
        # Keep batch order without padding or stretching unlike resolutions.
        images[key] = resized
        camera_intrinsics[key] = packed_tensor_list(key_intrinsics)
        world_cameras[key] = packed_tensor_list(key_world_cameras)
        intrinsics_valid[key] = torch.tensor(key_intrinsics_valid, dtype=torch.bool)
        world_cameras_valid[key] = torch.tensor(
            key_world_cameras_valid, dtype=torch.bool
        )
        image_batch_indices[key] = positions

    return ImageBatch(
        observations={'images': images, 'camera_intrinsics': camera_intrinsics,
                      'T_world_camera': world_cameras, 'camera_intrinsics_valid': intrinsics_valid,
                      'T_world_camera_valid': world_cameras_valid},
        transforms=transforms, batch_indices=image_batch_indices,
    )
