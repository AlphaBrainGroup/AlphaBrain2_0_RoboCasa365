"""Model-independent image size policies, compiled once before collation."""
import math

from data_engine.loading.image_geometry import bounded_image_size


def resolve_image_resize(settings, max_pixels):
    """Opt into a patch grid without changing the historical default path.

    ``multiple`` is supplied by the model adapter (patch size times merge size
    for Qwen). No model name, processor import or model resource is needed here.
    The selected policy is part of the loader's distributed/resume contract.
    """
    if settings is None:
        return None
    fields = {'mode', 'multiple', 'min_pixels', 'interpolation'}
    if not isinstance(settings, dict) or set(settings) - fields:
        raise ValueError('image_resize accepts mode, multiple, min_pixels and interpolation')
    if settings.get('mode') != 'patch_aligned':
        raise ValueError('image_resize.mode must be patch_aligned')
    multiple = settings.get('multiple')
    minimum = settings.get('min_pixels')
    if type(multiple) is not int or multiple <= 0:
        raise ValueError('image_resize.multiple must be a positive integer')
    if type(minimum) is not int or not multiple * multiple <= minimum <= max_pixels:
        raise ValueError('image_resize.min_pixels must be between multiple squared and max_image_pixels')
    interpolation = settings.get('interpolation', 'bicubic')
    if interpolation not in ('bilinear', 'bicubic'):
        raise ValueError('image_resize.interpolation must be bilinear or bicubic')
    return {'mode': 'patch_aligned', 'multiple': multiple,
            'min_pixels': minimum, 'interpolation': interpolation}


def output_image_size(height, width, max_pixels, policy=None):
    """Choose the final size from the original image, before any interpolation.

    Patch alignment uses nearest-grid rounding, then isotropic floor/ceil when
    the area leaves the configured range. This matches Qwen smart_resize while
    allowing other models to declare their own grid and pixel limits.
    """
    if policy is None:
        return bounded_image_size(height, width, max_pixels)
    if min(height, width) <= 0 or max(height, width) / min(height, width) > 200:
        raise ValueError('patch_aligned requires positive dimensions and aspect ratio at most 200')
    multiple, minimum = policy['multiple'], policy['min_pixels']
    out_height = round(height / multiple) * multiple
    out_width = round(width / multiple) * multiple
    if out_height * out_width > max_pixels:
        scale = math.sqrt(height * width / max_pixels)
        out_height = max(multiple, math.floor(height / scale / multiple) * multiple)
        out_width = max(multiple, math.floor(width / scale / multiple) * multiple)
    elif out_height * out_width < minimum:
        scale = math.sqrt(minimum / (height * width))
        out_height = math.ceil(height * scale / multiple) * multiple
        out_width = math.ceil(width * scale / multiple) * multiple
    if not minimum <= out_height * out_width <= max_pixels:
        raise ValueError('No patch-aligned size fits the configured pixel range for this aspect ratio')
    return out_height, out_width
