"""Evaluation image preparation using the active DataLoader version."""


# This is the only adapter module allowed to call upstream private image helpers.
# Select the delivery with upstream.api(settings) before using these lazy wrappers.
def resize_like_training(*args, **kwargs):
    from data_engine.loading.batching.images import _resize_images
    return _resize_images(*args, **kwargs)


def bounded_image_size(*args, **kwargs):
    from data_engine.loading.image_geometry import bounded_image_size as upstream_size
    return upstream_size(*args, **kwargs)
