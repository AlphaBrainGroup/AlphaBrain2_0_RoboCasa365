"""Predict grouped Harness tokens from VLM states and encode condition values into DiT tokens.

Inputs are selected VLM hidden states with a padding mask, or label-space condition features. Outputs have the
DiT width for context or plugin routing. This module does not render prompts or run DiT.
"""

from math import prod
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from alphamodel.model.interfaces import HarnessLabels


class HarnessAggregationLayer(nn.Module):
    """Update queries by cross-attention, self-attention and a feed-forward residual.

    Components:
        pre-norm MultiheadAttention for each attention step and a pre-norm GELU MLP.
    """

    def __init__(self, hidden_dim: int, num_heads: int) -> None:
        super().__init__()
        self.cross_norm = nn.LayerNorm(hidden_dim)
        self.cross_attention = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.self_norm = nn.LayerNorm(hidden_dim)
        self.self_attention = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.feed_forward = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Linear(4 * hidden_dim, hidden_dim),
        )

    def forward(
        self,
        queries: torch.Tensor,
        memory: torch.Tensor,
        padding_mask: torch.Tensor,
        group_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Read VLM memory and mix the grouped queries.

        Args:
            queries: Floating query tokens [B, K_h, D_h].
            memory: Projected VLM states [B, L_read, D_h].
            padding_mask: Bool [B, L_read], True for unreadable padding.
            group_mask: Optional bool [K_h, K_h], True for blocked query-to-query attention.

        Returns:
            Updated floating tokens [B, K_h, D_h].
        """
        # Step 1: cross-attend to the selected VLM layers.
        queries = (
            queries
            + self.cross_attention(
                self.cross_norm(queries), memory, memory, key_padding_mask=padding_mask, need_weights=False
            )[0]
        )  # [B, K_h, D_h]
        # Step 2: mix queries within the permitted condition groups.
        normalized = self.self_norm(queries)
        queries = (
            queries
            + self.self_attention(normalized, normalized, normalized, attn_mask=group_mask, need_weights=False)[0]
        )
        # Step 3: transform each token without changing its group.
        return queries + self.feed_forward(queries)


class HarnessModule(nn.Module):
    """Aggregate VLM features and support independent condition-group replacement.

    Components:
        queries: learned tokens in condition-group order, followed by the optional text subtask group.
        projections: one LayerNorm + Linear per selected VLM layer.
        layers: cross-attention / self-attention / feed-forward aggregation blocks.
        encoders: one label-feature MLP per condition group.
        null_values: explicit unheaded groups' learned label-space values, absent when every group has a predictor.
        group_mask: optional nonpersistent self-attention mask isolating condition queries.
    """

    def __init__(
        self, harness_cfg: Any, vlm_hidden_dim: int, dit_hidden_dim: int, subtask_text_dim: int | None = None
    ) -> None:
        super().__init__()
        cfg = harness_cfg.module
        self.hidden_dim = dit_hidden_dim  # Harness tokens join the DiT context directly
        self.tokens_per_condition = cfg.tokens_per_condition
        self.read_layers = tuple(cfg.read_layers)
        names = list(harness_cfg.heads if cfg.condition_groups is None else cfg.condition_groups)
        self.unheaded_groups = tuple(name for name in names if name not in harness_cfg.heads)
        if subtask_text_dim is not None:
            names.append("subtask")
        if len(set(names)) != len(names):
            raise ValueError(f"harness.heads must not repeat a head, got {names}")
        self.groups = {
            name: (i * self.tokens_per_condition, (i + 1) * self.tokens_per_condition) for i, name in enumerate(names)
        }
        self.num_tokens = self.tokens_per_condition * len(names)
        group_mask = None
        if cfg.group_mask:
            group_ids = torch.arange(len(names)).repeat_interleave(self.tokens_per_condition)  # [K_h]
            group_mask = group_ids[:, None] != group_ids[None, :]  # [K_h, K_h], True blocks attention
        self.register_buffer("group_mask", group_mask, persistent=False)
        self.queries = nn.Parameter(torch.randn(self.num_tokens, self.hidden_dim) * 0.02)
        self.projections = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(vlm_hidden_dim), nn.Linear(vlm_hidden_dim, self.hidden_dim))
            for _ in self.read_layers
        )
        self.layers = nn.ModuleList(
            HarnessAggregationLayer(self.hidden_dim, cfg.num_heads) for _ in range(cfg.num_layers)
        )
        self.feature_shapes = {
            "point_3d": (3,),
            "point_2d": (2,),
            "trace_2d": (harness_cfg.trace_points, 2),
            "subtask": (harness_cfg.subtask_dim,),
            "goal_image": (harness_cfg.goal_image_dim,),
        }
        if subtask_text_dim is not None:
            self.feature_shapes["subtask"] = (subtask_text_dim,)
        self.encoders = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(prod(self.feature_shapes[name]), self.hidden_dim),
                    nn.GELU(),
                    nn.Linear(self.hidden_dim, self.tokens_per_condition * self.hidden_dim),
                )
                for name in names
            }
        )
        if self.unheaded_groups and cfg.replace_space == "explicit":
            self.null_values = nn.ParameterDict(
                {name: nn.Parameter(torch.zeros(self.feature_shapes[name])) for name in self.unheaded_groups}
            )

    def forward(self, hidden_states: tuple[torch.Tensor, ...], attention_mask: torch.Tensor) -> torch.Tensor:
        """Predict tokens using only unpadded states from the configured VLM layers.

        Args:
            hidden_states: Embedding output followed by VLM layer states, each floating [B, L, D_vlm].
            attention_mask: Bool [B, L], True for real input positions.

        Returns:
            Predicted floating Harness tokens [B, K_h, D_h] in condition-group order.
        """
        # Step 1: project each selected layer and concatenate along the memory sequence.
        memory = torch.cat(
            [
                projection(hidden_states[layer].to(dtype=self.queries.dtype))
                for projection, layer in zip(self.projections, self.read_layers, strict=True)
            ],
            dim=1,
        )  # [B, L * num_read_layers, D_h]
        padding_mask = ~attention_mask.bool().repeat(1, len(self.read_layers))  # [B, L * num_read_layers]
        # Step 2: refine shared learned queries for each sample.
        queries = self.queries.unsqueeze(0).expand(memory.shape[0], -1, -1)  # [B, K_h, D_h]
        for layer in self.layers:
            queries = layer(queries, memory, padding_mask, self.group_mask)
        return queries

    def encode_conditions(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Encode label-space features into independent token groups.

        Args:
            features: Name to floating [B, *target_shape]: 3D meters, 2D/trace in [0, 1], or frozen embeddings.

        Returns:
            Name to floating [B, G, D_h] tokens on the module's device and in its parameter dtype.
        """
        encoded = {}
        for name, values in features.items():
            values = values.to(device=self.queries.device, dtype=self.queries.dtype)
            encoded[name] = self.encoders[name](values.flatten(1)).reshape(
                values.shape[0], self.tokens_per_condition, self.hidden_dim
            )  # [B, G, D_h]
        return encoded

    def replace_groups(
        self,
        tokens: torch.Tensor,
        features: dict[str, torch.Tensor],
        given: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Replace only the selected samples of supplied condition groups, preserving all other tokens.

        Args:
            tokens: Current floating tokens [B, K_h, D_h].
            features: Label-space floating features [B, *target_shape] keyed by enabled group name.
            given: Optional bool [B] selection per supplied group; None replaces every row of supplied groups.
                An omitted feature may only have an all-False selection.

        Returns:
            New tokens [B, K_h, D_h], with gradients to selected encoders and unreplaced predictions.
        """
        # Step 1: validate the external feature and selection boundary.
        batch_size = tokens.shape[0]
        for name, values in features.items():
            self._validate_feature(name, values)
            if values.shape[0] != batch_size:
                raise ValueError(f"Harness feature {name} must have batch {batch_size}, got {values.shape[0]}")
        if given is not None:
            for name, mask in given.items():
                if name not in self.groups:
                    raise ValueError(f"unknown Harness group {name!r}; expected one of {tuple(self.groups)}")
                if mask.shape != (batch_size,) or mask.dtype != torch.bool:
                    raise ValueError(f"Harness given.{name} must be bool [{batch_size}], got {mask.shape}, {mask.dtype}")
                if name not in features and bool(mask.any()):
                    raise ValueError(f"Harness given.{name} selects samples but no feature was supplied")
        # Step 2: encode selected rows only; absent rows may carry invalid/NaN label padding.
        parts = []
        for name, (start, end) in self.groups.items():
            group = tokens[:, start:end]  # [B, G, D_h]
            if name in features:
                selected = (
                    torch.ones(batch_size, dtype=torch.bool, device=tokens.device)
                    if given is None
                    else given[name].to(device=tokens.device)
                )
                indices = selected.nonzero(as_tuple=True)[0]
                if indices.numel():
                    values = features[name].to(device=tokens.device)[selected]
                    encoded = self.encode_conditions({name: values})[name].to(dtype=tokens.dtype)
                    group = group.index_copy(0, indices, encoded)  # [B, G, D_h]
            parts.append(group)
        return torch.cat(parts, dim=1)  # [B, K_h, D_h]

    def alignment_loss(self, predictions: torch.Tensor, labels: HarnessLabels) -> torch.Tensor:
        """Align valid predicted tokens to detached encodings of their labels.

        Args:
            predictions: Floating predicted tokens [B, K_h, D_h], before replacement.
            labels: Label-space targets and bool [B] validity masks, independent of condition dropout.

        Returns:
            Scalar mean 1-cosine over all valid tokens; encoders receive no gradients from this loss.
        """
        total = predictions.sum() * 0.0
        count = 0
        for name, (start, end) in self.groups.items():
            target = getattr(labels, name)
            if target is None:
                continue
            valid = labels.valid[name].to(device=predictions.device, dtype=torch.bool)
            if not bool(valid.any()):
                continue
            # Step 1: select before encoding so invalid labels never enter arithmetic.
            with torch.no_grad():
                encoded = self.encode_conditions({name: target.to(device=predictions.device)[valid]})[name]
            # Step 2: average over valid tokens, giving each labeled group/sample the same weight.
            error = 1.0 - F.cosine_similarity(predictions[valid, start:end].float(), encoded.float(), dim=-1)
            total = total + error.sum()
            count += error.numel()
        return total / count if count else total

    def _validate_feature(self, name: str, values: torch.Tensor) -> None:
        if name not in self.groups:
            raise ValueError(f"unknown Harness group {name!r}; expected one of {tuple(self.groups)}")
        expected = self.feature_shapes[name]
        if values.ndim != len(expected) + 1 or tuple(values.shape[1:]) != expected:
            raise ValueError(f"Harness feature {name} must have shape [B, {expected}], got {tuple(values.shape)}")
