"""Image geometry shared by readers and batch collation; no decoding or I/O."""
import math


# One public-reader default; model-specific minimums remain explicit policies.
DEFAULT_MAX_IMAGE_PIXELS = 90_000


def bounded_image_size(height: int, width: int, max_pixels: int) -> tuple[int, int]:
    """Shrink isotropically; integer rounding stays strictly below the budget.

    No upscaling or cropping. Integer pixel sizes approximate the aspect ratio
    to within one pixel; a dimension can never become smaller than one pixel.
    """
    if height <= 0 or width <= 0:
        raise ValueError('Image dimensions must be positive')
    if type(max_pixels) is not int or max_pixels <= 1:
        raise ValueError('max_pixels must be an integer greater than one')
    if height * width < max_pixels:
        return height, width
    scale = math.sqrt((max_pixels - 1) / (height * width))
    out_height = max(1, math.floor(height * scale))
    out_width = max(1, math.floor(width * scale))
    # Extremely thin images may hit the one-pixel minimum on one axis.
    if out_height * out_width >= max_pixels:
        if out_height >= out_width:
            out_height = (max_pixels - 1) // out_width
        else:
            out_width = (max_pixels - 1) // out_height
    return out_height, out_width
