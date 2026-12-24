"""Assemble the three Harness methods behind the framework's prompt, context and supervision interface.

Inputs are conditions, VLM states and label-space targets; outputs are DiT context parts, losses and readouts.
The existing token, head and aggregation modules own the computations; these methods do not run the VLM or DiT.
"""

from dataclasses import replace
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn

from alphamodel.model.interfaces import AuxLabels, HarnessConditions, HarnessLabels, HarnessReadout, TaskContext
from alphamodel.model.modules.harness.attention import harness_position_mask
from alphamodel.model.modules.harness.heads import HEAD_GROUPS, HarnessHeads, aux_head_specs, condition_head_specs
from alphamodel.model.modules.harness.module import HarnessModule
from alphamodel.model.modules.harness.prompt import render_conditions
from alphamodel.model.modules.harness.slots import render_slots
from alphamodel.model.modules.harness.tokens import HarnessTokens, single_token_id


class HarnessMethod(nn.Module):
    """Define Harness integration with action-only defaults for the steerable method.

    Components:
        cfg: Harness configuration subtree.
        marker_id, placeholder_id: reserved token ids resolved by attach.
        aux_heads: optional training-only supervision, absent for action-only methods.
    """

    def __init__(self, harness_cfg: Any) -> None:
        super().__init__()
        self.cfg = harness_cfg
        self.marker_id: int | None = None
        self.placeholder_id: int | None = None
        self.aux_heads: HarnessHeads | None = None

    def attach(self, vlm: nn.Module) -> None:
        """Resolve the reserved strings with the selected VLM's tokenizer.

        Args:
            vlm: Qwen interface exposing processor.tokenizer and, for method 1, model.get_input_embeddings().
        """
        tokenizer = vlm.processor.tokenizer
        self.marker_id = single_token_id(tokenizer, self.cfg.segment_marker, "harness.segment_marker")
        self.placeholder_id = single_token_id(tokenizer, self.cfg.placeholder, "harness.placeholder")

    def prompt_items(self, conditions: HarnessConditions | None, views: list[Image.Image]) -> list[dict]:
        """Render optional conditions after the observation and instruction.

        Args:
            conditions: One sample's conditions after data-side dropout, or None when absent.
            views: Original camera views; the renderer copies the main view for trace marks.

        Returns:
            User-turn items, prefixed by a segment marker only when conditions render to nonempty items.
            With harness.slot_format 'fixed' every slot is written, null when absent (harness/slots.py); with
            harness.null_slots 'omit' absent slots are left out, and a package with nothing given renders no segment.
        """
        fixed = self.cfg.get("slot_format", "lines") == "fixed"
        if conditions is None:
            if not fixed:
                return []
            conditions = HarnessConditions()
        items = render_slots(conditions, self.cfg) if fixed else render_conditions(conditions, views, self.cfg)
        return [{"type": "text", "text": self.cfg.segment_marker}, *items] if items else []

    def build_context(
        self,
        inputs: dict[str, torch.Tensor],
        hidden_states: tuple[torch.Tensor, ...],
        layer_features: list[torch.Tensor | None],
        attention_mask: torch.Tensor,
        *,
        labels: HarnessLabels | None = None,
        subtask_texts: list[str | None] | None = None,
        subtask_given: torch.Tensor | None = None,
    ) -> TaskContext:
        """Select the context visible to DiT and retain predicted Harness tokens for supervision.

        Args:
            inputs: VLM input_ids (long) and attention_mask, each [B, L].
            hidden_states: Embedding output followed by VLM layers, each floating [B, L, D_vlm].
            layer_features: Projected floating [B, L, D_e] per cross-attention block, otherwise None.
            attention_mask: Bool [B, L], including the framework's padding-visibility policy.
            labels: Optional numeric targets; action-only methods ignore them.
            subtask_texts: Optional B text targets, consumed only by the text-value method.
            subtask_given: Optional bool [B] external-presence flags for text targets.

        Returns:
            TaskContext with layer features, visibility mask, predicted tokens [B, K_h, D_h], optional
            group ranges and per-block plugin conditions [B, N, D_e]. The framework supplies versions.
        """
        return TaskContext(layer_features=layer_features, attention_mask=attention_mask)

    def validate_text_targets(self, texts: list[str | None], given: list[bool]) -> None:
        """Leave text validation to supervision when Harness does not consume explicit text values.

        Args:
            texts: B optional subtask strings.
            given: B bool flags indicating externally supplied subtask values.

        Returns:
            None; methods without a text-value group add no input validation.
        """

    def inference_targets(
        self, examples: list[dict], conditions: list[HarnessConditions | None] | None, device: torch.device
    ) -> tuple[HarnessLabels | None, list[str | None] | None, torch.Tensor | None]:
        """Return replacement targets for synchronous inference; ungrouped methods ignore them.

        Args:
            examples: B samples; optional harness_labels contain numeric replacement features.
            conditions: Optional B external condition packages.
            device: Destination for replacement masks and numeric targets.

        Returns:
            Numeric labels, B external text values and bool [B] presence flags, all None when unused.
        """
        return None, None, None

    def subtask_prefix(self, context: TaskContext) -> torch.Tensor:
        """Select the predicted subtask group that register-text supervision decodes.

        Args:
            context: Context retaining the original predicted Harness tokens [B, K_h, D_h].

        Returns:
            Floating [B, G, D_h] subtask states before any value replacement.
        """
        raise ValueError(f"register_text requires harness.mode 'h_token' or 'module', got {self.cfg.mode!r}")

    def prediction_prefix(
        self, inputs: dict[str, torch.Tensor], hidden_states: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Predict the subtask group from VLM states alone, for on-demand decoding.

        Args:
            inputs: VLM input_ids and padding mask [B, L].
            hidden_states: Floating [B, L, D_vlm] embedding output and VLM layers.

        Returns:
            Floating [B, G, D_h] subtask states, identical to subtask_prefix of the full context.
        """
        raise ValueError(f"register_text requires harness.mode 'h_token' or 'module', got {self.cfg.mode!r}")

    def collate_labels(self, examples: list[dict], device: torch.device) -> HarnessLabels | None:
        """Convert sample targets into the shared supervision interface.

        Args:
            examples: B samples with harness_labels containing targets and per-head valid/given flags.
            device: Destination device for label tensors.

        Returns:
            Fp32 [B, *target_shape] labels and bool [B] flags, or None for action-only methods.
        """
        return None

    def collate_aux_labels(self, examples: list[dict], device: torch.device) -> AuxLabels | None:
        """Validate and pad training-only auxiliary targets from external samples.

        Args:
            examples: B samples with an aux_labels dictionary when auxiliary heads are configured.
                Missing head names or None values mark invalid rows; target time and normalization are data-defined.
            device: Destination device for label tensors.

        Returns:
            Float32 [B, *shape] targets or long CE indices [B], with bool [B] masks; None without auxiliary heads.
        """
        if self.aux_heads is None:
            return None
        # Step 1: require the sample field only on the auxiliary training path.
        rows = [example["aux_labels"] for example in examples]
        labels = AuxLabels(values={}, valid={})
        for spec in self.aux_heads.specs:
            expected_shape = () if spec.loss == "ce" else spec.shape
            dtype = torch.long if spec.loss == "ce" else torch.float32
            values = []
            valid = []
            # Step 2: validate each supplied label before casting or padding.
            for row in rows:
                value = row.get(spec.name)
                valid.append(value is not None)
                if value is None:
                    values.append(torch.zeros(expected_shape, dtype=dtype, device=device))
                    continue
                tensor = torch.as_tensor(value, device=device)
                if tuple(tensor.shape) != expected_shape:
                    raise ValueError(
                        f"aux_labels.{spec.name} must have shape {expected_shape}, got {tuple(tensor.shape)}"
                    )
                if spec.loss == "ce":
                    if tensor.is_floating_point() or tensor.is_complex() or tensor.dtype == torch.bool:
                        raise ValueError(
                            f"aux_labels.{spec.name} must be a scalar integer class index, got dtype {tensor.dtype}"
                        )
                    if not 0 <= tensor.item() < spec.shape[0]:
                        raise ValueError(f"aux_labels.{spec.name} must be in [0, {spec.shape[0]}), got {tensor.item()}")
                values.append(tensor.to(dtype=dtype))
            # Step 3: keep unlabeled rows as zeros with an explicit validity mask.
            labels.values[spec.name] = torch.stack(values)  # [B, *shape] or CE [B]
            labels.valid[spec.name] = torch.tensor(valid, dtype=torch.bool, device=device)  # [B]
        return labels

    def apply_labels(
        self,
        context: TaskContext,
        labels: HarnessLabels | None,
        *,
        subtask_texts: list[str | None] | None = None,
        subtask_given: torch.Tensor | None = None,
    ) -> TaskContext:
        """Apply given label features to context.

        Args:
            context: Differentiable context with predicted Harness tokens [B, K_h, D_h].
            labels: Collated targets and bool [B] valid/given masks, or None for action-only methods.
            subtask_texts: Optional B text targets; ignored by methods without a text-value group.
            subtask_given: Optional bool [B] external-presence flags.

        Returns:
            Context with selected groups replaced; methods without replacement return the original context.
        """
        return context

    def losses(
        self, context: TaskContext, labels: HarnessLabels | None, aux_labels: AuxLabels | None
    ) -> dict[str, torch.Tensor]:
        """Supervise predicted Harness tokens before replacement.

        Args:
            context: Context retaining predicted floating tokens [B, K_h, D_h].
            labels: Collated head targets, or None for action-only methods.
            aux_labels: Collated training-only targets, or None without auxiliary heads.

        Returns:
            Scalar auxiliary losses and detached diagnostics, or an empty dict for action-only methods.
        """
        return {}

    def readout(self, context: TaskContext) -> HarnessReadout:
        """Read predicted goals from context.

        Args:
            context: Cached context retaining predicted floating tokens [B, K_h, D_h] and its version.

        Returns:
            Detached predictions in meters, normalized image coordinates or feature space. Methods without
            heads return only the context version.
        """
        return HarnessReadout(context_version=context.context_version)

    def replace(
        self,
        context: TaskContext,
        features: dict[str, torch.Tensor | list[str]],
        given: dict[str, torch.Tensor] | None = None,
    ) -> TaskContext:
        """Replace supplied token groups without rerunning the VLM; unsupported methods raise ValueError.

        Args:
            context: Cached context with predicted Harness tokens [B, K_h, D_h].
            features: Floating [B, *target_shape] per supplied group, in the training label feature space.
            given: Bool [B] per supplied group; None replaces all rows of supplied groups.

        Returns:
            New context preserving prediction tokens, masks, group metadata and versions.
        """
        raise ValueError(f"replace_harness_groups requires harness.mode 'module', got {self.cfg.mode!r}")

    def _collate_labels(
        self,
        examples: list[dict],
        device: torch.device,
        shapes: dict[str, tuple[int, ...]],
        require_given_features: bool,
    ) -> HarnessLabels:
        """Share target-shape validation and padding between the two supervised methods."""
        # Step 1: preserve per-sample supervision and condition-presence flags.
        rows = [example["harness_labels"] for example in examples]
        labels = HarnessLabels()
        for name, expected_shape in shapes.items():
            valid = [row["valid"][name] for row in rows]
            labels.valid[name] = torch.tensor(valid, dtype=torch.bool, device=device)  # [B]
            given = (
                [row["given"][name] for row in rows]
                if self.cfg.inputs is None or name in self.cfg.inputs
                else [False] * len(rows)
            )
            labels.given[name] = torch.tensor(given, dtype=torch.bool, device=device)  # [B]
            # Step 2: validate external target shapes before padding unlabeled rows.
            if any(valid):
                for row, is_valid in zip(rows, valid, strict=True):
                    if is_valid and np.shape(row[name]) != expected_shape:
                        raise ValueError(
                            f"harness_labels.{name} must have shape {expected_shape}, got {np.shape(row[name])}"
                        )
                # Only valid targets are required; masked rows carry padding, never supervision.
                prototype = next(row[name] for row, is_valid in zip(rows, valid, strict=True) if is_valid)
                values = [
                    row[name] if is_valid else np.zeros_like(prototype)
                    for row, is_valid in zip(rows, valid, strict=True)
                ]
                setattr(
                    labels, name, torch.as_tensor(np.stack(values), dtype=torch.float32, device=device)
                )  # [B, *shape]

            # Step 3: external values are independent of supervision and never fall back to targets.
            if require_given_features and any(given):
                values = []
                for row, supplied in zip(rows, given, strict=True):
                    if not supplied:
                        values.append(np.zeros(expected_shape, dtype=np.float32))
                        continue
                    value = row.get("given_values", {}).get(name)
                    if value is None:
                        raise ValueError(f"harness_labels.given_values.{name}: given=True requires a supplied value")
                    if np.shape(value) != expected_shape:
                        raise ValueError(
                            f"harness_labels.given_values.{name} must have shape {expected_shape}, got {np.shape(value)}"
                        )
                    values.append(value)
                labels.given_values[name] = torch.as_tensor(
                    np.stack(values), dtype=torch.float32, device=device
                )  # [B, *shape]
        return labels


class SteerableHarness(HarnessMethod):
    """Render conditions into VLM input and train only through action loss (method 2).

    Components:
        Shared prompt rendering and reserved token ids; no trainable Harness parameters.
    """


class HTokenHarness(HarnessMethod):
    """Summarize prompt conditions with learned H tokens and intermediate supervision (method 1).

    Components:
        tokens: HarnessTokens, learned VLM-width embeddings and their replacement hook.
        heads: HarnessHeads, pooled predictions from each head's group, or all H tokens without grouping.
        aux_heads: optional HarnessHeads reading all final H token states during training.
    """

    def __init__(self, harness_cfg: Any, vlm_hidden_dim: int) -> None:
        super().__init__(harness_cfg)
        self.tokens = HarnessTokens(
            harness_cfg.h_token.num_tokens,
            vlm_hidden_dim,
            harness_cfg.placeholder,
            harness_cfg.segment_marker,
            groups=harness_cfg.h_token.groups,
        )
        self.heads = HarnessHeads(
            condition_head_specs(harness_cfg),
            vlm_hidden_dim,
            head_hidden_dim=harness_cfg.head_hidden_dim,
            groups=(
                {name: self.tokens.group_ranges[HEAD_GROUPS[name]] for name in harness_cfg.heads}
                if self.tokens.group_ranges is not None
                else None
            ),
            head_given_weight=harness_cfg.head_given_weight,
        )
        specs = aux_head_specs(harness_cfg)
        self.aux_heads = (
            HarnessHeads(specs, vlm_hidden_dim, head_hidden_dim=harness_cfg.head_hidden_dim) if specs else None
        )

    def attach(self, vlm: nn.Module) -> None:
        """Resolve reserved token ids and install the H embedding replacement hook."""
        super().attach(vlm)
        self.tokens.attach(vlm)

    def prompt_items(self, conditions: HarnessConditions | None, views: list[Image.Image]) -> list[dict]:
        """Append K_h placeholders after the optional condition segment, including when no conditions are given."""
        return [*super().prompt_items(conditions, views), self.tokens.placeholder_item()]

    def build_context(
        self,
        inputs: dict[str, torch.Tensor],
        hidden_states: tuple[torch.Tensor, ...],
        layer_features: list[torch.Tensor | None],
        attention_mask: torch.Tensor,
        *,
        labels: HarnessLabels | None = None,
        subtask_texts: list[str | None] | None = None,
        subtask_given: torch.Tensor | None = None,
    ) -> TaskContext:
        """Route projected H states to DiT context or S2, retaining final H states for supervision.

        Args:
            inputs: VLM input_ids and padding mask [B, L].
            hidden_states: Floating [B, L, D_vlm] embedding output and VLM layers.
            layer_features: Floating [B, L, D_e] per cross-attention block, otherwise None.
            attention_mask: Bool [B, L] under the framework's padding-visibility policy.
            labels: Optional numeric targets; H-token replacement does not consume them.
            subtask_texts: Optional B text targets; H-token context does not consume them.
            subtask_given: Optional bool [B] external-presence flags; unused here.

        Returns:
            TaskContext with predicted H [B, K_h, D_vlm] and, for S2, per-block H [B, K_h, D_e].
        """
        # Step 1: keep the legacy condition/tail mask unless the mask setting explicitly exposes them.
        input_ids = inputs["input_ids"]
        placeholders = input_ids == self.tokens.placeholder_id  # [B, L]
        if self.cfg.h_token.mask_conditions_from_dit:
            segment_mask = harness_position_mask(input_ids, self.tokens.marker_id, self.tokens.placeholder_id)
            # Template suffix tokens also see the conditions; only H may expose that information.
            after_first_h = placeholders.long().cumsum(dim=1) > 0  # [B, L]
            attention_mask = attention_mask & ~segment_mask & (~after_first_h | placeholders)
        else:
            attention_mask = inputs["attention_mask"].bool()  # [B, L], padding remains unreadable

        # Step 2: each S2 block reads H from its own projected VLM layer, never through the main softmax.
        condition_tokens = None
        if self.cfg.dit_route == "plugin":
            condition_tokens = [
                (
                    None
                    if value is None
                    else value[placeholders].reshape(value.shape[0], self.tokens.embeddings.shape[0], value.shape[-1])
                )
                for value in layer_features
            ]  # per block: [B, K_h, D_e] or None
            attention_mask = attention_mask & ~placeholders

        # Step 3: keep final-layer predictions unchanged for supervision and runtime readout.
        harness_tokens = self.tokens.gather(hidden_states[-1], input_ids)  # [B, K_h, D_vlm]
        return TaskContext(
            layer_features=layer_features,
            attention_mask=attention_mask,
            harness_tokens=harness_tokens,
            condition_tokens=condition_tokens,
        )

    def subtask_prefix(self, context: TaskContext) -> torch.Tensor:
        """Select the final-layer subtask H group [B, G, D_vlm] retained in the context."""
        start, end = self.tokens.group_ranges["subtask"]
        return context.harness_tokens[:, start:end]

    def prediction_prefix(
        self, inputs: dict[str, torch.Tensor], hidden_states: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Gather the subtask H group [B, G, D_vlm] exactly as build_context does, without projecting layers."""
        start, end = self.tokens.group_ranges["subtask"]
        return self.tokens.gather(hidden_states[-1], inputs["input_ids"])[:, start:end]

    def collate_labels(self, examples: list[dict], device: torch.device) -> HarnessLabels:
        """Collate fp32 head targets and bool [B] valid/given flags, including partially labeled batches."""
        return self._collate_labels(examples, device, self.heads.output_shapes, require_given_features=False)

    def losses(
        self, context: TaskContext, labels: HarnessLabels | None, aux_labels: AuxLabels | None
    ) -> dict[str, torch.Tensor]:
        """Supervise predicted H states with scalar head losses and detached given/absent errors."""
        losses = self.heads.loss(context.harness_tokens, labels)
        if self.aux_heads is not None:
            losses.update(self.aux_heads.aux_loss(context.harness_tokens, aux_labels))
        return losses

    def readout(self, context: TaskContext) -> HarnessReadout:
        """Read detached head predictions in meters, normalized image coordinates or feature space."""
        return self.heads.readout(context.harness_tokens, context.context_version)


class ModuleHarness(HarnessMethod):
    """Predict grouped tokens after the VLM and replace given condition groups in DiT context (method 3).

    Components:
        aggregator: HarnessModule, VLM aggregation and label-feature encoders.
        heads: HarnessHeads, pooled predictions only for the enabled heads before replacement.
        aux_heads: optional HarnessHeads reading all predicted groups during training.
        _text_decoder: optional frozen-LM text decoder for the subtask value group, owned by the framework.
    """

    def __init__(
        self,
        harness_cfg: Any,
        vlm_hidden_dim: int,
        dit_hidden_dim: int,
        text_decoder: nn.Module | None = None,
    ) -> None:
        super().__init__(harness_cfg)
        # A plain reference: the framework registers the decoder as `subtask_decoder`; registering it here too
        # would duplicate its state_dict keys.
        object.__setattr__(self, "_text_decoder", text_decoder)
        text_dim = None if text_decoder is None else text_decoder.model.config.hidden_size
        self.aggregator = HarnessModule(harness_cfg, vlm_hidden_dim, dit_hidden_dim, text_dim)
        self.heads = HarnessHeads(
            condition_head_specs(harness_cfg),
            self.aggregator.hidden_dim,
            head_hidden_dim=harness_cfg.head_hidden_dim,
            groups=self.aggregator.groups,
            head_given_weight=harness_cfg.head_given_weight,
        )
        specs = aux_head_specs(harness_cfg)
        self.aux_heads = (
            HarnessHeads(specs, self.aggregator.hidden_dim, head_hidden_dim=harness_cfg.head_hidden_dim)
            if specs
            else None
        )

    @property
    def label_shapes(self) -> dict[str, tuple[int, ...]]:
        """Label-space shapes in head order, then unheaded numeric groups; the text-value subtask group is excluded."""
        shapes = dict(self.heads.output_shapes)
        for name in self.aggregator.groups:
            if name not in shapes and (name != "subtask" or self._text_decoder is None):
                shapes[name] = self.aggregator.feature_shapes[name]
        return shapes

    def prompt_items(self, conditions: HarnessConditions | None, views: list[Image.Image]) -> list[dict]:
        """Keep external conditions out of VLM input; replacement happens after aggregation."""
        return []

    def build_context(
        self,
        inputs: dict[str, torch.Tensor],
        hidden_states: tuple[torch.Tensor, ...],
        layer_features: list[torch.Tensor | None],
        attention_mask: torch.Tensor,
        *,
        labels: HarnessLabels | None = None,
        subtask_texts: list[str | None] | None = None,
        subtask_given: torch.Tensor | None = None,
    ) -> TaskContext:
        """Route latent predictions or encoded explicit values to the context tail or per-block S2 conditions.

        Args:
            inputs: VLM input_ids and padding mask [B, L].
            hidden_states: Floating [B, L, D_vlm] embedding output and VLM layers.
            layer_features: Floating [B, L, D_e] per cross-attention block, otherwise None.
            attention_mask: Bool [B, L] under the framework's padding-visibility policy.
            labels: Numeric targets, applied before optional text-value selection.
            subtask_texts: B text targets, or None to decode all predictions during a slow refresh.
            subtask_given: Bool [B] external-presence flags accompanying text targets.

        Returns:
            TaskContext retaining predictions [B, K_h, D_e] and group ranges under either route.
        """
        # Step 1: always mask VLM padding, independently of the DiT reference-compatibility switch.
        harness_tokens = self.aggregator(hidden_states, inputs["attention_mask"])  # [B, K_h, D_h]
        harness_groups = self.aggregator.groups
        # Step 2: detach explicit predictions so action loss trains encoders, not the predictor.
        active_tokens = harness_tokens
        if self.cfg.module.replace_space == "explicit":
            predictions = self.heads(harness_tokens)
            values = {name: value.detach() for name, value in predictions.items()}
            for name in self.aggregator.unheaded_groups:
                values[name] = (
                    self.aggregator.null_values[name]
                    .unsqueeze(0)
                    .expand(harness_tokens.shape[0], *self.aggregator.feature_shapes[name])
                )  # [B, *target_shape], including [B, N, 2] traces
            encoded = self.aggregator.encode_conditions(values)
            if self._text_decoder is not None:
                start, end = harness_groups["subtask"]
                # Keep the prefix until apply_labels resolves every text row before returning context.
                encoded["subtask"] = harness_tokens[:, start:end].detach()
            active_tokens = torch.cat([encoded[name] for name in harness_groups], dim=1)  # [B, K_h, D_h]
        # Step 3: share active tokens across cross-attention blocks; self-attention blocks have no context.
        context = self._route_context(harness_tokens, active_tokens, layer_features, attention_mask)
        if self._text_decoder is not None:
            context = self.apply_labels(context, labels, subtask_texts=subtask_texts, subtask_given=subtask_given)
        elif labels is not None:
            context = self.apply_labels(context, labels)
        return context

    def validate_text_targets(self, texts: list[str | None], given: list[bool]) -> None:
        """Reject malformed explicit text values before aggregation, only when the decoder is present.

        Args:
            texts: B optional subtask strings; supplied rows require a string.
            given: B bool flags indicating externally supplied subtask values.

        Returns:
            None when targets are valid or no text-value group is configured.
        """
        if self._text_decoder is None:
            return
        for text, supplied in zip(texts, given, strict=True):
            if text is not None and not isinstance(text, str):
                raise ValueError(f"subtask_text must be str or None, got {text!r}")
            if supplied and text is None:
                raise ValueError("subtask_given=True requires a string subtask_text, got None")

    def inference_targets(
        self, examples: list[dict], conditions: list[HarnessConditions | None] | None, device: torch.device
    ) -> tuple[HarnessLabels | None, list[str | None] | None, torch.Tensor | None]:
        """Collect given numeric values and external text, excluding absent training text labels.

        Args:
            examples: B samples with optional harness_labels containing numeric replacement targets.
            conditions: Optional B external condition packages, including subtask strings.
            device: Destination for replacement masks and numeric targets.

        Returns:
            Numeric labels, optional B text values and bool [B] presence flags for the text-value group.
        """
        texts, given = None, None
        if self._text_decoder is not None:
            texts = [None if item is None else item.subtask for item in (conditions or [None] * len(examples))]
            if self.cfg.inputs is not None and "subtask" not in self.cfg.inputs:
                texts = [None] * len(examples)
            given = torch.tensor([text is not None for text in texts], dtype=torch.bool, device=device)
        labels = self.collate_labels(examples, device) if "harness_labels" in examples[0] else None
        return labels, texts, given

    def subtask_prefix(self, context: TaskContext) -> torch.Tensor:
        """Select the original module subtask group before value replacement.

        Args:
            context: Context retaining predicted Harness tokens and group ranges.

        Returns:
            Floating [B, G, D_e] subtask predictions for text supervision.
        """
        start, end = context.harness_groups["subtask"]
        return context.harness_tokens[:, start:end]

    def prediction_prefix(
        self, inputs: dict[str, torch.Tensor], hidden_states: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """Aggregate subtask predictions without constructing active values.

        Args:
            inputs: VLM input_ids and padding mask [B, L].
            hidden_states: Floating [B, L, D_vlm] embedding output and VLM layers.

        Returns:
            Floating [B, G, D_e] subtask predictions; no value replacement or text decoding is performed.
        """
        tokens = self.aggregator(hidden_states, inputs["attention_mask"])  # [B, K_h, D_e]
        start, end = self.aggregator.groups["subtask"]
        return tokens[:, start:end]

    def _route_context(
        self,
        harness_tokens: torch.Tensor,
        active_tokens: torch.Tensor,
        layer_features: list[torch.Tensor | None],
        attention_mask: torch.Tensor,
    ) -> TaskContext:
        """Place active values on the configured route while retaining the original predictions."""
        harness_groups = self.aggregator.groups
        if self.cfg.dit_route == "plugin":
            return TaskContext(
                layer_features=layer_features,
                attention_mask=attention_mask,
                harness_tokens=harness_tokens,
                harness_groups=harness_groups,
                condition_tokens=[None if value is None else active_tokens for value in layer_features],
            )
        layer_features = [
            None if value is None else torch.cat((value, active_tokens.to(dtype=value.dtype)), dim=1)
            for value in layer_features
        ]  # per block: [B, L + K_h, D_e] or None
        attention_mask = torch.cat(
            (attention_mask, attention_mask.new_ones(harness_tokens.shape[:2])), dim=1
        )  # [B, L + K_h]
        return TaskContext(
            layer_features=layer_features,
            attention_mask=attention_mask,
            harness_tokens=harness_tokens,
            harness_groups=harness_groups,
        )

    def collate_labels(self, examples: list[dict], device: torch.device) -> HarnessLabels:
        """Collate head/group targets and independent external values with bool [B] valid/given flags."""
        return self._collate_labels(examples, device, self.label_shapes, require_given_features=True)

    def apply_labels(
        self,
        context: TaskContext,
        labels: HarnessLabels | None,
        *,
        subtask_texts: list[str | None] | None = None,
        subtask_given: torch.Tensor | None = None,
    ) -> TaskContext:
        """Select target encodings for explicit training and supplied-value encodings for given rows.

        Args:
            context: Predicted tokens and active condition encodings under the configured DiT route.
            labels: Independent label-space targets/given_values and bool [B] validity/presence masks.
            subtask_texts: Optional B text labels; None selects predicted text for the whole batch.
            subtask_given: Bool [B] flags; given text rows always use their labels.

        Returns:
            Context with selected rows replaced; unsupplied invalid rows keep their active encodings.
            Intermediate mixing probabilities draw torch.rand([B]) per available group, in head order,
            from the current RNG on the labels' device. Endpoints consume no RNG. Inference mode
            bypasses mixing even when predict_action is called on a model still in training mode.
        """
        # Step 1: retain head-order mixing draws; unheaded groups only accept supplied values.
        if labels is not None:
            features, selected = {}, {}
            mix_targets = (
                self.cfg.module.replace_space == "explicit" and self.training and not torch.is_inference_mode_enabled()
            )
            for name in self.label_shapes:
                values = getattr(labels, name)
                given = labels.given[name]
                selection = given
                if values is not None and mix_targets and name in self.heads.head_names:
                    selection = (
                        _mix_rows(labels.valid[name], given, self.cfg.module.pred_mix_prob, values.device) | given
                    )
                # Step 2: merge sources before encoding, preserving a single encoder call per selected group.
                if bool(given.any()):
                    supplied = labels.given_values[name]
                    values = (
                        supplied
                        if values is None
                        else torch.where(given.reshape(-1, *([1] * (values.ndim - 1))), supplied, values)
                    )  # [B, *target_shape]
                if values is not None:
                    features[name], selected[name] = values, selection
            context = self.replace(context, features, selected)
        # Step 3: resolve text after numeric groups, retaining the original RNG order.
        if self._text_decoder is not None:
            context = self._apply_subtask_text(context, subtask_texts, subtask_given)
        return context

    def _apply_subtask_text(
        self, context: TaskContext, texts: list[str | None] | None, given: torch.Tensor | None
    ) -> TaskContext:
        """Resolve every text value with at most one batched generation, then use the shared encoder."""
        # Step 1: select text labels after numeric groups, using the same mixing and inference policy.
        start, end = self.aggregator.groups["subtask"]
        prefix = context.harness_tokens[:, start:end]  # [B, G, D_e]
        values = [None] * prefix.shape[0] if texts is None else list(texts)
        use_label = torch.zeros(prefix.shape[0], dtype=torch.bool, device=prefix.device)
        if texts is not None:
            valid = torch.tensor([text is not None for text in texts], dtype=torch.bool, device=prefix.device)
            use_label = given
            if self.training and not torch.is_inference_mode_enabled():
                probability = self.cfg.module.pred_mix_prob
                use_label = _mix_rows(valid, given, probability, prefix.device)

        # Step 2: generate only missing or selected predicted values; given rows never need generation.
        indices = (~use_label).nonzero(as_tuple=True)[0]
        if indices.numel():
            predicted = self._text_decoder.decode(prefix[indices])
            for index, text in zip(indices.tolist(), predicted, strict=True):
                values[index] = text
        # Step 3: frozen pooling detaches text values; only the group MLP receives action gradients.
        return self.replace(context, {"subtask": values})

    def losses(
        self, context: TaskContext, labels: HarnessLabels | None, aux_labels: AuxLabels | None
    ) -> dict[str, torch.Tensor]:
        """Supervise original predictions, retaining token alignment only for the latent comparison."""
        losses = self.heads.loss(context.harness_tokens, labels)
        if self.cfg.module.replace_space == "latent":
            losses["harness_alignment_loss"] = self.cfg.module.alignment_weight * self.aggregator.alignment_loss(
                context.harness_tokens, labels
            )
        if self.aux_heads is not None:
            losses.update(self.aux_heads.aux_loss(context.harness_tokens, aux_labels))
        return losses

    def readout(self, context: TaskContext) -> HarnessReadout:
        """Read detached predictions from the original tokens, preserving readout across replacements."""
        return self.heads.readout(context.harness_tokens, context.context_version)

    def replace(
        self,
        context: TaskContext,
        features: dict[str, torch.Tensor | list[str]],
        given: dict[str, torch.Tensor] | None = None,
    ) -> TaskContext:
        """Replace active groups in the selected route, preserving omitted groups and prediction tokens.

        Args:
            context: Cached context with predictions [B, K_h, D_e] and active tokens in the selected route.
            features: Floating [B, *target_shape] per supplied group, in the training label feature space.
                In module register_text mode, subtask is a list of B strings.
            given: Bool [B] per supplied group; None replaces all rows of supplied groups.

        Returns:
            New context with updated tails or per-block conditions; readout and metadata stay unchanged.
        """
        # Step 1: validate external text before using the same frozen pooling as predicted values.
        if self._text_decoder is not None and "subtask" in features:
            texts = features["subtask"]
            batch_size = context.harness_tokens.shape[0]
            if not isinstance(texts, list) or len(texts) != batch_size or any(not isinstance(t, str) for t in texts):
                raise ValueError(f"Harness feature subtask must be a list of {batch_size} strings, got {texts!r}")
            features = {**features, "subtask": self._text_decoder.encode_text(texts)}
        # Step 2: replace currently active groups, preserving earlier independent edits.
        if self.cfg.dit_route == "plugin":
            current = next(value for value in context.condition_tokens if value is not None)
            tokens = self.aggregator.replace_groups(current, features, given)  # [B, K_h, D_e]
            return replace(
                context,
                condition_tokens=[None if value is None else tokens for value in context.condition_tokens],
            )
        count = self.aggregator.num_tokens
        current = next(value for value in context.layer_features if value is not None)[:, -count:]
        tokens = self.aggregator.replace_groups(current, features, given)  # [B, K_h, D_h]
        # Step 3: share the updated tail across cross-attention blocks; self-attention blocks have no context.
        return replace(
            context,
            layer_features=[
                None if value is None else torch.cat((value[:, :-count], tokens.to(dtype=value.dtype)), dim=1)
                for value in context.layer_features
            ],  # per block: [B, L + K_h, D_e] or None
        )


def _mix_rows(valid: torch.Tensor, given: torch.Tensor, probability: float, device: torch.device) -> torch.Tensor:
    """Select bool [B] label rows, drawing once per group only for intermediate prediction probabilities."""
    if probability == 0:
        return valid
    if probability == 1:
        return given
    use_prediction = torch.rand(valid.shape, device=device) < probability  # [B]
    return given | (valid & ~use_prediction)


def get_harness_method(
    harness_cfg: Any,
    vlm: nn.Module,
    dit_hidden_dim: int,
    text_decoder: nn.Module | None = None,
) -> HarnessMethod | None:
    """Build and attach the selected Harness method, or return None when disabled.

    Args:
        harness_cfg: Validated Harness configuration subtree, including mode and method-specific settings.
        vlm: Qwen interface exposing hidden_size, processor.tokenizer and its input-embedding layer.
        dit_hidden_dim: DiT context width D_e, also used by method 3's aggregator.
        text_decoder: Framework-owned RegisterTextDecoder for method 3's text-value subtask group, or None.

    Returns:
        Attached HarnessMethod with only the selected method's parameters, or None.
    """
    # Step 1: construct parameters in the same order as the original framework.
    if harness_cfg.mode is None:
        return None
    if harness_cfg.mode == "steerable":
        method = SteerableHarness(harness_cfg)
    elif harness_cfg.mode == "h_token":
        method = HTokenHarness(harness_cfg, vlm.hidden_size)
    elif harness_cfg.mode == "module":
        method = ModuleHarness(harness_cfg, vlm.hidden_size, dit_hidden_dim, text_decoder)
    # Step 2: attach once without keeping a second registered reference to the VLM.
    method.attach(vlm)
    return method
