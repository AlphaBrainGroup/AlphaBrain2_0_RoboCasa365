"""Images that keep their own size in one Qwen image-processor call (framework.history past frames).

The Qwen2-VL family image processor (smart_resize) scales every image of a call into [shortest_edge, longest_edge]
pixels on the patch_size * merge_size grid; Qwen3-VL-4B's shortest_edge is 65536, so a 110x147 past frame was raised
to 224x320 (70 visual tokens, like a view). An image item with OWN_SIZE: True should instead cost the tokens of its
own size. One call has one size setting, so own_size_contents rewrites the call:

    the call's shortest_edge becomes OWN_SIZE_MIN_PIXELS (longest_edge stays), so OWN_SIZE images keep their size
    rounded to the grid (110x147 -> 96x160, 15 tokens);
    every other image is resized first to the size the processor gives it under its own bounds, with the processor's
    resize (torchvision: uint8 tvF.resize with antialias, on the call's device; PIL: Image.resize), so the processor
    leaves it unchanged (a same-size resize is a no-op) and it gets the size, tokens and pixels of a call without
    OWN_SIZE images.

A call without OWN_SIZE items is returned untouched (no size override), so history off is bit for bit as before.

Inputs: an image processor (size, patch_size, merge_size, resample) and the per-sample user-turn items of
QwenVLInterface.build_inputs. Outputs: the items with OWN_SIZE keys removed and the other images pre-resized, and the
size override of the call (None when nothing is OWN_SIZE).
"""

OWN_SIZE = "own_size"  # image item key, the same string as modules/image_history.OWN_SIZE
OWN_SIZE_MIN_PIXELS = 1024  # one merged Qwen3-VL token


def processor_bounds(image_processor) -> tuple[int, int, int]:
    """(shortest_edge, longest_edge, factor) of a Qwen2-VL family image processor; raises for another kind."""
    size = getattr(image_processor, "size", None)
    get = (lambda key: size.get(key)) if isinstance(size, dict) else (lambda key: getattr(size, key, None))
    low, high = get("shortest_edge"), get("longest_edge")
    patch, merge = getattr(image_processor, "patch_size", None), getattr(image_processor, "merge_size", None)
    if not all(type(value) is int and value > 0 for value in (low, high, patch, merge)):
        raise ValueError(
            "framework.history past frames need a Qwen2-VL family image processor (size shortest_edge / longest_edge, "
            f"patch_size, merge_size), got {type(image_processor).__name__}"
        )
    return low, high, patch * merge


def target_size(height: int, width: int, image_processor) -> tuple[int, int]:
    """(height, width) the processor gives an image of that size under its own bounds (Qwen2-VL smart_resize)."""
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    low, high, factor = processor_bounds(image_processor)
    return smart_resize(height, width, factor=factor, min_pixels=low, max_pixels=high)


def _torchvision_backend(image_processor) -> bool:
    """True for a tensor (torchvision) image processor, False for a PIL one."""
    for module, name in (
        ("transformers.image_processing_backends", "TorchvisionBackend"),  # transformers 5.x
        ("transformers.image_processing_utils_fast", "BaseImageProcessorFast"),  # transformers 4.x fast
    ):
        try:
            backend = getattr(__import__(module, fromlist=[name]), name)
        except (ImportError, AttributeError):
            continue
        if isinstance(image_processor, backend):
            return True
    return False


def resize_like_processor(image, image_processor, device=None):
    """PIL `image` at target_size, resized as the processor resizes (module docstring); already that size: as is."""
    import numpy as np
    from PIL import Image

    if not isinstance(image, Image.Image):
        raise ValueError(f"framework.history needs PIL images in the VLM prompt, got {type(image).__name__}")
    height, width = target_size(image.height, image.width, image_processor)
    if image.size == (width, height):
        return image
    resample = getattr(image_processor, "resample", None)
    resample = Image.Resampling.BICUBIC if resample is None else resample
    if not _torchvision_backend(image_processor):
        return image.convert("RGB").resize((width, height), resample=Image.Resampling(int(resample)))
    import torch
    from torchvision.transforms.v2 import functional as tvF
    from transformers.image_utils import pil_torch_interpolation_mapping

    interpolation = (
        resample if isinstance(resample, tvF.InterpolationMode) else pil_torch_interpolation_mapping[resample]
    )
    pixels = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).contiguous()  # [3, H, W] uint8
    if device is not None:
        pixels = pixels.to(device)
    resized = tvF.resize(pixels, [height, width], interpolation=interpolation, antialias=True)  # [3, h, w] uint8
    return Image.fromarray(resized.permute(1, 2, 0).cpu().numpy())


def own_size_contents(image_processor, contents: list[list[dict]], device=None):
    """(contents, size override or None) for one processor call (module docstring)."""
    if not any(item.get(OWN_SIZE) for content in contents for item in content):
        return contents, None
    low, high, _ = processor_bounds(image_processor)
    rewritten = []
    for content in contents:
        items = []
        for item in content:
            if item.get(OWN_SIZE):
                items.append({key: value for key, value in item.items() if key != OWN_SIZE})
            elif item.get("type") == "image":
                items.append({**item, "image": resize_like_processor(item["image"], image_processor, device)})
            else:
                items.append(item)
        rewritten.append(items)
    return rewritten, {"shortest_edge": min(OWN_SIZE_MIN_PIXELS, low), "longest_edge": high}
