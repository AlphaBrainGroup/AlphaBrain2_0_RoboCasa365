"""Compute order logits from memory readouts at a row's fork step.

The batch supplies scene and order keys. Skip rows with no matching scene
in the fork table or a fork step outside the sequence.
"""

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from alphamodel.model.modules.memory.aux_rules.base import AuxRule, AuxSequence, ReadOnly, StepResult
from alphamodel.model.modules.memory.drivers.base import StepInfo
from alphamodel.model.modules.memory.fork_table import fork_steps, load_fork_table

LABELS = {"A": 1.0, "B": -1.0}
DEFAULTS = {"fork_table": None, "scene_key": "scene", "order_key": "order", "rms_eps": 1e-6}


def _option(aux_cfg: Any, name: str):
    """A key of memory.aux, or its default when the recipe leaves it out."""
    value = aux_cfg.get(name) if aux_cfg is not None else None
    return DEFAULTS[name] if value is None else value


class OrderHead(AuxRule):
    """Linear order head on the fork-step action readouts of every memory block.

    Components:
        head: Linear(num_blocks * H_m * d -> 1) applied to the summary scaled by 1 / sqrt(width), normal(0, 1)
            weight and zero bias, so the logit starts at unit scale and one Adam update of the memory parameter
            group (learning rate lr) moves it by at most about lr * sqrt(width) instead of lr * width (the unscaled
            head reached a logit of 78 at the third update of the GPU smoke).
        fork_table: {scene: k*}.
    """

    name = "order_head"

    def __init__(self, aux_cfg: Any, memory_cfg: Any, hidden_dim: int, blocks: tuple[int, ...]) -> None:
        super().__init__(aux_cfg, memory_cfg, hidden_dim, blocks)
        self.fork_table = load_fork_table(str(_option(aux_cfg, "fork_table")))
        self.scene_key, self.order_key = str(_option(aux_cfg, "scene_key")), str(_option(aux_cfg, "order_key"))
        self.eps = float(_option(aux_cfg, "rms_eps"))
        width = len(self.blocks) * self.num_heads * self.head_dim
        self.head = nn.Linear(width, 1)
        self.summary_scale = 1.0 / math.sqrt(width)
        nn.init.normal_(self.head.weight, std=1.0)
        nn.init.zeros_(self.head.bias)
        self._record = False
        self._fork_pos: torch.Tensor | None = None  # [R] step position of the fork step, -1 for unusable rows
        self._label: torch.Tensor | None = None  # [R] +1 / -1
        self._active: torch.Tensor | None = None  # [R] rows at their fork step in the current control step
        self._readouts: dict[int, torch.Tensor] = {}

    @classmethod
    def validate_config(cls, aux_cfg: Any, memory_cfg: Any) -> None:
        table = _option(aux_cfg, "fork_table")
        if not isinstance(table, str) or not table:
            raise ValueError(f"memory.aux.fork_table must be the path of a fork table json, got {table!r}")
        if not Path(table).is_file():
            raise ValueError(f"memory.aux.fork_table does not exist: {table}")
        for name in ("scene_key", "order_key"):
            value = _option(aux_cfg, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"memory.aux.{name} must be a nonempty string, got {value!r}")
        eps = _option(aux_cfg, "rms_eps")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not eps > 0:
            raise ValueError(f"memory.aux.rms_eps must be a positive number, got {eps!r}")

    def begin_sequence(self, sequence: AuxSequence) -> None:
        self._record = sequence.record
        rows = sequence.rows
        extras = sequence.extras
        if extras is None or self.scene_key not in extras or self.order_key not in extras:
            raise ValueError(
                f"order_head needs batch extras {self.scene_key!r} and {self.order_key!r} per row "
                f"(read.sequence.extras of the recipe), got {sorted(extras) if extras else None}"
            )
        scenes, orders = list(extras[self.scene_key]), list(extras[self.order_key])
        if len(scenes) != len(orders) or not scenes or rows % len(scenes):
            raise ValueError(f"extras hold {len(scenes)} rows, the sequence {rows}: rows must be a multiple")
        index, _ = fork_steps(sequence.kind, sequence.valid, scenes, self.fork_table, "order_head")
        fork_pos = torch.full((rows,), -1, dtype=torch.long)
        label = torch.zeros(rows)
        pos = sequence.pos.cpu()
        for r in range(rows):
            order = orders[r % len(scenes)]
            if index[r] < 0 or order not in LABELS:
                continue
            fork_pos[r], label[r] = pos[r, index[r]], LABELS[order]
        device = sequence.kind.device
        self._fork_pos, self._label = fork_pos.to(device), label.to(device)
        self._active, self._readouts = None, {}

    def begin_step(self, step: StepInfo) -> None:
        if self._fork_pos is None:
            raise RuntimeError("begin_sequence must precede begin_step")
        self._active = step.valid & (self._fork_pos >= 0) & (step.pos == self._fork_pos)
        self._readouts = {}

    def observe(
        self,
        block: int,
        x_reg: torch.Tensor,
        readout_minus_q: torch.Tensor,
        *,
        step: StepInfo,
        read_only: ReadOnly,
    ) -> None:
        if self._active is None or not bool(self._active.any()):
            return
        self._readouts[block] = readout_minus_q.float().mean(dim=1).flatten(start_dim=1)  # [R, H_m * d]

    def end_step(self) -> StepResult:
        active, readouts = self._active, self._readouts
        self._active, self._readouts = None, {}
        if active is None or not bool(active.any()) or not readouts:
            return None, {}
        if set(readouts) != set(self.blocks):
            raise RuntimeError(f"order_head saw blocks {sorted(readouts)}, expected {list(self.blocks)}")
        # Only the rows at their fork step are normalized and projected.
        x = torch.stack([readouts[block][active] for block in self.blocks], dim=1)  # [N, L, H_m * d]
        x = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.eps)  # per-block RMS normalization
        logit = self.head(x.flatten(start_dim=1) * self.summary_scale)[:, 0]  # [N]
        label = self._label[active]  # [N]
        ce = F.softplus(-label * logit)
        loss = ce.mean()
        metrics = {
            "aux/order_n": active.sum().float(),
            "aux/order_sum": ce.detach().sum(),
            "aux/order_correct": (label * logit > 0).sum().float(),
            "aux/order_logit_abs_sum": logit.detach().abs().sum(),
        }
        return loss, metrics

    def abort_step(self) -> None:
        self._active, self._readouts = None, {}

    def reduce(self, results: list[StepResult]) -> StepResult:
        """Fork-sample mean over the sequence forward: steps weigh by their number of rows at the fork step."""
        steps = [(loss, metrics) for loss, metrics in results if loss is not None]
        if not steps:
            return None, {}
        counts = torch.stack([metrics["aux/order_n"] for _, metrics in steps])
        total = counts.sum()
        loss = torch.stack([loss * metrics["aux/order_n"] for loss, metrics in steps]).sum() / total
        metrics = {"aux/order_n": total}
        if self._record:
            metrics["aux/order_loss"] = torch.stack([m["aux/order_sum"] for _, m in steps]).sum() / total
            metrics["aux/order_acc"] = torch.stack([m["aux/order_correct"] for _, m in steps]).sum() / total
            metrics["aux/order_logit_abs"] = torch.stack([m["aux/order_logit_abs_sum"] for _, m in steps]).sum() / total
        return loss, metrics
