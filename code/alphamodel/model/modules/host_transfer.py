"""Copy host-built training inputs to the model device without a host synchronization.

Input: a tensor, or dicts, lists and tuples of them (a BatchFeature counts as a dict), built on the host.
Output: the same structure on the device. A pageable host-to-device copy waits for the device stream to drain;
CUDA copies here go from pinned memory with non_blocking=True, so the CPU keeps queueing work. A tensor shared by
several inputs (e.g. pixel_values of a prompt and its packed extension) is copied once and stays shared. On any
other device this is Tensor.to, which returns tensors already there unchanged, as the original .to(device) did.
The recursion is a module-level function with the copies passed in: a nested function calling itself through its
closure sat in a reference cycle with the copies, which then stayed on the device until the next garbage collection
(with runtime.gc_freeze, the end of the update).
"""

from collections.abc import Mapping

import torch


def to_device(value, device: torch.device | str):
    """Return value with every tensor on device: values are bit for bit the host tensors, dtypes unchanged."""
    return _move(value, torch.device(device), {})


def _move(item, device: torch.device, copies: dict[int, torch.Tensor]):
    """item with its tensors on device; copies maps id(host tensor) to its device copy for one to_device call."""
    if isinstance(item, torch.Tensor):
        if id(item) not in copies:
            if device.type == "cuda" and item.device.type == "cpu":
                copies[id(item)] = item.pin_memory().to(device, non_blocking=True)
            else:
                copies[id(item)] = item.to(device)
        return copies[id(item)]
    if isinstance(item, Mapping):
        moved = {key: _move(entry, device, copies) for key, entry in item.items()}
        return moved if type(item) is dict else type(item)(moved)
    if isinstance(item, (list, tuple)):
        return type(item)(_move(entry, device, copies) for entry in item)
    return item
