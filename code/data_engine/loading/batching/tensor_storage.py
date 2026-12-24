"""Compact storage for homogeneous tensor lists without changing their interface."""


def packed_tensor_list(tensors):
    """Return disjoint views of one storage, preserving list order and values.

    Multiprocessing transfers each distinct Torch storage separately. Camera
    matrices are tiny, so one storage per matrix makes handle transfer expensive.
    Stacking once keeps list[Tensor] callers unchanged and needs only one handle
    per camera/field. Each list element still occupies a separate, mutable slice.
    """
    if not tensors:
        return []
    import torch

    return list(torch.stack(tensors).unbind(0))
