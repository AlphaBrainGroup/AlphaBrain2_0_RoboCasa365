"""Vocabulary logits for only the union of supervised suffix positions."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from alphamodel.model.modules.host_transfer import to_device


@dataclass
class SupervisedLogits:
    values: torch.Tensor  # [N, V], in mask row-major order, including N=0
    mask: torch.Tensor  # [B, L], shifted suffix positions projected by the head

    def rows(self, start: int, end: int) -> "SupervisedLogits":
        """Slice joined cache-fill steps without reading token counts back to the CPU."""
        rows = torch.repeat_interleave(
            torch.arange(self.mask.shape[0], device=self.mask.device),
            self.mask.sum(1),
            output_size=self.values.shape[0],
        )
        return SupervisedLogits(self.values[(rows >= start) & (rows < end)], self.mask[start:end])

    def known_rows(self, start: int, end: int, positions: "KnownPositions") -> "SupervisedLogits":
        """rows(start, end) of logits projected inside known_positions(positions): the rows' values are one slice,
        bounded by the host counts of positions, so the selection reads nothing back from the device (the same
        elements: values follow the row-major order of the positions, rows ascending)."""
        counts = positions.host.sum(1)  # [B] on the host
        first, last = int(counts[:start].sum()), int(counts[:end].sum())
        return SupervisedLogits(self.values[first:last], self.mask[start:end])


@dataclass(frozen=True)
class KnownPositions:
    """Supervised positions of [B, L] labels, found on the host before the labels moved to the device.

    host: bool [B, L] on the host, True where any of the labels is not -100.
    index: (rows, columns) long [N] each on the device, the row-major order of host.nonzero, which is the order a
        boolean mask selects in; integer indexing with them selects the same elements without a device nonzero.
    rows: long [R] on the device, the rows with at least one supervised position, ascending.
    """

    host: torch.Tensor
    index: tuple[torch.Tensor, torch.Tensor]
    rows: torch.Tensor

    @classmethod
    def of(cls, *labels: torch.Tensor, device: torch.device | str) -> "KnownPositions":
        """Positions of host labels [B, L] (their union for several), with the indices copied to device."""
        host = labels[0].ne(-100)
        for target in labels[1:]:
            host = host | target.ne(-100)
        return cls.of_mask(host, device)

    @classmethod
    def of_mask(cls, host: torch.Tensor, device: torch.device | str) -> "KnownPositions":
        index, rows = to_device((host.nonzero(as_tuple=True), host.any(1).nonzero().flatten()), device)
        return cls(host, index, rows)

    def any(self) -> bool:
        """Whether any position is supervised, read on the host."""
        return bool(self.host.any())

    def where(self, rows: torch.Tensor) -> "KnownPositions":
        """The positions of the host rows selected by bool [B], e.g. given or absent subtasks."""
        return self.of_mask(self.host & rows.to(self.host.device)[:, None], self.index[0].device)


_known = ContextVar("known_supervised_positions", default=None)


@contextmanager
def known_positions(positions: KnownPositions | None):
    """Let project_supervised select the host-known union of the labels it is given (None: as without this)."""
    token = _known.set(positions)
    try:
        yield
    finally:
        _known.reset(token)


def project_supervised(hidden: torch.Tensor, head, *labels: torch.Tensor) -> SupervisedLogits:
    """Select before projection; the empty matmul keeps both hidden states and the head in autograd.

    Inside known_positions the host-known union of the labels selects the same rows by integer index.
    """
    mask = labels[0].ne(-100)
    for target in labels[1:]:
        mask = mask | target.ne(-100)
    suffix = hidden[:, -(mask.shape[1] + 1) : -1]
    known = _known.get()
    if known is None:
        return SupervisedLogits(head(suffix[mask]), mask)
    if known.host.shape != mask.shape:
        raise ValueError(f"known positions {tuple(known.host.shape)} differ from the labels {tuple(mask.shape)}")
    return SupervisedLogits(head(suffix[known.index]), mask)


def zero_loss(logits: SupervisedLogits | torch.Tensor) -> torch.Tensor:
    values = logits.values if isinstance(logits, SupervisedLogits) else logits
    return values.float().sum() * 0


def supervised_ce(
    logits: SupervisedLogits | torch.Tensor, labels: torch.Tensor, positions: KnownPositions | None = None
):
    """Return small [B, L] CE/correct tensors, preserving the original row reduction order.

    Dense logits remain accepted by standalone callers. Only [N, V] ever enters cross entropy.
    positions: the host-known positions of labels; they replace the device nonzero and the masked scatter, whose
    backward reads the mask size back too, by integer indexing of the same elements.
    """
    valid = labels.ne(-100) if positions is None else None
    # Compact once in row-major order, then reuse integer indices for logits and targets.
    # Boolean indexing on CUDA would otherwise synchronize for each dynamic output size.
    index = valid.nonzero(as_tuple=True) if positions is None else positions.index
    if isinstance(logits, SupervisedLogits):
        packed_indices = (logits.mask.flatten().cumsum(0) - 1).view_as(logits.mask)
        selected = logits.values[packed_indices[index]]
    else:
        selected = logits[index]
    targets = labels[index]
    ce = F.cross_entropy(selected.float(), targets, reduction="none")
    correct = selected.detach().argmax(-1).eq(targets)
    if positions is not None:
        return (
            selected.new_zeros(labels.shape, dtype=torch.float32).index_put(index, ce),
            torch.zeros(labels.shape, dtype=torch.bool, device=labels.device).index_put(index, correct),
        )
    return (
        selected.new_zeros(labels.shape, dtype=torch.float32).masked_scatter(valid, ce),
        torch.zeros_like(valid).masked_scatter(valid, correct),
    )
