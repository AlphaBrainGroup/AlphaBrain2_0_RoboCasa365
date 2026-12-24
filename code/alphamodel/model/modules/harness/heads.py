"""Predict condition and training-only auxiliary targets from Harness tokens (methods 1 and 3).

Each head pools the K_h tokens with one learnable query and maps the result with an MLP:

    head        output       label at the subtask segment end               loss     step
    point_3d    [B, 3]       gripper position, base frame, meters           L1       2
    subtask     [B, D_s]     frozen sentence embedding of the subtask       cosine   2
    goal_image  [B, D_g]     frozen vision feature of the goal frame        cosine   2
    point_2d    [B, 2]       gripper position projected to the main camera  L1       3 (needs calibration)
    trace_2d    [B, N, 2]    gripper path projected to the main camera      L1       3 (needs calibration)

Labels exist whether or not the condition was given in the input: with the condition the heads only reconstruct it,
without it they predict; report the two errors separately.
Auxiliary targets use configured shapes and losses, without condition diagnostics or runtime readout.
These heads supervise tokens; they do not construct or replace action context.
"""

from dataclasses import dataclass
from math import prod
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from alphamodel.model.interfaces import AuxLabels, HarnessLabels, HarnessReadout

HEAD_NAMES = ("point_3d", "subtask", "goal_image", "point_2d", "trace_2d")
HEAD_GROUPS = {
    "subtask": "subtask",
    "point_3d": "spatial",
    "point_2d": "spatial",
    "trace_2d": "spatial",
    "goal_image": "goal_image",
}


@dataclass(frozen=True)
class HeadSpec:
    """Describe one pooled prediction head and its weighted supervision objective."""

    name: str  # parameter and loss-key name
    shape: tuple[int, ...]  # output axes after the batch axis; CE uses (num_classes,)
    loss: str  # l1 | mse | cosine | ce
    weight: float = 1.0  # nonnegative multiplier of the valid-sample mean error


def condition_head_specs(harness_cfg: Any) -> list[HeadSpec]:
    """Build fixed condition specifications in the configured head order.

    Args:
        harness_cfg: Harness subtree with enabled heads, feature dimensions and optional per-head weights.

    Returns:
        Specifications preserving the condition shapes, objectives and default weight of 1.0.
    """
    unknown = set(harness_cfg.heads) - set(HEAD_NAMES)
    if unknown:
        raise ValueError(f"unknown Harness heads {sorted(unknown)}; choose from {HEAD_NAMES}")
    shapes = {
        "point_3d": (3,),
        "point_2d": (2,),
        "trace_2d": (harness_cfg.trace_points, 2),
        "subtask": (harness_cfg.subtask_dim,),
        "goal_image": (harness_cfg.goal_image_dim,),
    }
    return [
        HeadSpec(
            name,
            shapes[name],
            "cosine" if name in ("subtask", "goal_image") else "l1",
            harness_cfg.head_loss_weights.get(name, 1.0),
        )
        for name in harness_cfg.heads
    ]


def aux_head_specs(harness_cfg: Any) -> list[HeadSpec]:
    """Read auxiliary specifications from the validated Harness configuration.

    Args:
        harness_cfg: Harness subtree with aux_heads mapping names to shape, loss and weight.

    Returns:
        Specifications in configuration order; an empty mapping yields no heads.
    """
    return [HeadSpec(name, tuple(spec.shape), spec.loss, spec.weight) for name, spec in harness_cfg.aux_heads.items()]


class HarnessHeads(nn.Module):
    """Pool Harness tokens with one learned query and predict enabled target representations.

    Components:
        one learned query and MLP per target head.
        groups: optional head-to-token ranges; auxiliary heads use all tokens.
        head_given_weight: condition-loss multiplier for valid samples with supplied conditions.
    """

    def __init__(
        self,
        specs: list[HeadSpec],
        vlm_hidden_dim: int,
        head_hidden_dim: int = 256,
        groups: dict[str, tuple[int, int]] | None = None,
        head_given_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.specs = list(specs)
        self.head_names = [spec.name for spec in specs]
        self.groups = groups
        self.head_given_weight = head_given_weight
        self.vlm_hidden_dim = vlm_hidden_dim
        self.loss_weights = {spec.name: spec.weight for spec in specs}
        self.loss_types = {spec.name: spec.loss for spec in specs}
        self.output_shapes = {spec.name: spec.shape for spec in specs}
        self.queries = nn.ParameterDict({name: nn.Parameter(torch.randn(vlm_hidden_dim)) for name in self.head_names})
        self.mlps = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(vlm_hidden_dim, head_hidden_dim),
                    nn.GELU(),
                    nn.Linear(head_hidden_dim, prod(self.output_shapes[name])),
                )
                for name in self.head_names
            }
        )

    def loss(self, harness_tokens: torch.Tensor, labels: HarnessLabels) -> dict[str, torch.Tensor]:
        """Compute per-head losses and detached diagnostics.

        Args:
            harness_tokens: Last-layer Harness states, shaped ``[B, K_h, D_vlm]``.
            labels: Batch labels with explicit ``valid`` and ``given`` masks.

        Returns:
            Scalar losses averaged over valid samples, downweighting given rows without changing the denominator.
            Detached ``err_given``/``err_absent`` diagnostics retain the unweighted errors.
        """
        # Step 1: predict each target once from the shared Harness states.
        predictions = self(harness_tokens)
        losses: dict[str, torch.Tensor] = {}
        for name in self.head_names:
            target = getattr(labels, name)
            # A zero loss keeps the head's parameters in the graph (DDP expects every parameter to get a gradient).
            if target is None:
                losses[f"harness_{name}_loss"] = predictions[name].sum() * 0.0
                continue
            # Step 2: select valid samples before arithmetic so invalid labels cannot contaminate gradients.
            valid = labels.valid[name].to(device=predictions[name].device, dtype=torch.bool)
            if not bool(valid.any()):
                losses[f"harness_{name}_loss"] = predictions[name].sum() * 0.0
                continue
            target = target.to(device=predictions[name].device, dtype=predictions[name].dtype)
            prediction = predictions[name][valid]
            selected_target = target[valid]
            error = self._error(self.loss_types[name], prediction, selected_target)
            given = labels.given[name].to(device=predictions[name].device, dtype=torch.bool)
            weighted_error = error
            if self.head_given_weight != 1.0:
                weights = torch.ones_like(error).masked_fill(given[valid], self.head_given_weight)
                weighted_error = error * weights
            losses[f"harness_{name}_loss"] = weighted_error.mean() * self.loss_weights.get(name, 1.0)
            # Step 3: report unweighted reconstruction/prediction errors only for nonempty groups.
            for suffix, selection in (("given", given), ("absent", ~given)):
                group = selection[valid]  # [B_valid]
                if bool(group.any()):
                    losses[f"harness_{name}_err_{suffix}"] = error.detach()[group].mean()
        return losses

    def aux_loss(self, harness_tokens: torch.Tensor, labels: AuxLabels) -> dict[str, torch.Tensor]:
        """Supervise auxiliary predictions using only valid rows, without condition diagnostics.

        Args:
            harness_tokens: Predicted floating Harness states [B, K_h, D_h], before replacement.
            labels: Float32 targets [B, *shape] or long CE indices [B], with bool validity masks [B].

        Returns:
            Weighted scalar harness_aux_<name>_loss entries; empty heads retain zero gradients in the graph.
        """
        # Step 1: pool all predicted Harness tokens for each auxiliary target.
        predictions = self(harness_tokens)
        losses = {}
        for spec in self.specs:
            prediction = predictions[spec.name]  # [B, *shape]
            valid = labels.valid[spec.name].to(device=prediction.device, dtype=torch.bool)  # [B]
            key = f"harness_aux_{spec.name}_loss"
            if not bool(valid.any()):
                losses[key] = prediction.sum() * 0.0
                continue
            # Step 2: exclude padding before arithmetic and preserve integer CE targets.
            dtype = torch.long if spec.loss == "ce" else prediction.dtype
            target = labels.values[spec.name].to(device=prediction.device, dtype=dtype)
            error = self._error(spec.loss, prediction[valid], target[valid])  # [B_valid]
            losses[key] = error.mean() * spec.weight
        return losses

    @torch.no_grad()
    def readout(self, harness_tokens: torch.Tensor, context_version: int) -> HarnessReadout:
        """Return detached goal predictions and the context version for the Harness.

        Args:
            harness_tokens: Last-layer floating states [B, K_h, D_vlm].
            context_version: Version assigned by the context publisher.

        Returns:
            HarnessReadout with enabled predictions and None for disabled heads.
        """
        predictions = self(harness_tokens)
        return HarnessReadout(
            point_3d=predictions.get("point_3d"),
            point_2d=predictions.get("point_2d"),
            trace_2d=predictions.get("trace_2d"),
            subtask=predictions.get("subtask"),
            goal_image=predictions.get("goal_image"),
            context_version=context_version,
        )

    def forward(self, harness_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predict each enabled head from its token group, or all tokens when groups are absent.

        Args:
            harness_tokens: Last-layer Harness states, shaped ``[B, K_h, D_vlm]``.

        Returns:
            Mapping from head name to floating predictions shaped ``[B, *spec.shape]``.
        """
        predictions = {}
        for name in self.head_names:
            # Step 1: single-query attention pooling within the head's configured group.
            query = self.queries[name]
            tokens = harness_tokens
            if self.groups is not None:
                start, end = self.groups[name]
                tokens = tokens[:, start:end]  # [B, G, D_h]
            tokens = tokens.to(dtype=query.dtype)  # [B, K_h or G, D_h]
            scores = torch.einsum("bkd,d->bk", tokens, query) / self.vlm_hidden_dim**0.5  # [B, K_h]
            weights = scores.softmax(dim=-1)  # [B, K_h]
            pooled = torch.bmm(weights.unsqueeze(1), tokens).squeeze(1)  # [B, D_vlm]
            # Step 2: predict the target representation and restore trace axes when enabled.
            prediction = self.mlps[name](pooled)  # [B, product(target_shape)]
            predictions[name] = prediction.reshape(prediction.shape[0], *self.output_shapes[name])
        return predictions

    @staticmethod
    def _error(loss: str, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if loss == "l1":
            return F.l1_loss(prediction, target, reduction="none").flatten(1).mean(dim=1)
        if loss == "mse":
            return F.mse_loss(prediction, target, reduction="none").flatten(1).mean(dim=1)
        if loss == "ce":
            return F.cross_entropy(prediction, target, reduction="none")
        if loss == "cosine":
            error = 1.0 - F.cosine_similarity(prediction, target, dim=-1)
            # Cosine compares the final feature axis; auxiliary spatial axes are averaged per sample.
            return error if error.ndim == 1 else error.flatten(1).mean(dim=1)
        raise ValueError(f"head loss must be l1, mse, cosine or ce, got {loss!r}")
