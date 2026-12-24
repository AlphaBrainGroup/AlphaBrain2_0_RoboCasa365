"""Pack training-only FAST targets after each row's answer, and reduce their token cross entropy.

The caller keeps the original prompt/answer inputs for DiT context. This component owns no model parameters and
never changes the VLM attention mask beyond ordinary right padding.
"""

import numpy as np
import torch

from alphamodel.model.modules.action_tokens.tokenizer import ActionTargetEncoder
from alphamodel.model.modules.subtask.text_supervision import SubtaskTextSupervision
from alphamodel.model.modules.supervised_logits import KnownPositions, SupervisedLogits, supervised_ce, zero_loss
from alphamodel.model.modules.token_counts import count_supervised_tokens

def valid_fast_prefix(
    actions: np.ndarray, mask: np.ndarray | None = None, min_prefix_steps: int = 1
) -> np.ndarray | None:
    """Select first-step action dimensions and their contiguous valid time prefix, without clipping.

    A later fully valid step after an invalid step is a hole, so the row is dropped. Non-finite values matter
    only inside the selected prefix; embodiment padding and the invalid tail never enter the encoder.
    """
    if actions.ndim != 2:
        raise ValueError(f"FAST actions must have shape [H, A], got {actions.shape}")
    if mask is not None:
        if mask.shape != actions.shape:
            raise ValueError(f"FAST action_mask must have shape {actions.shape}, got {mask.shape}")
        if not actions.shape[0]:
            return None
        mask = mask.astype(bool, copy=False)
        columns = mask[0]
        if not columns.any():
            return None
        steps = mask[:, columns].all(axis=1)
        length = int(steps.sum())
        if not steps[:length].all():
            return None
        actions = actions[:length, columns]
    if actions.shape[0] < min_prefix_steps or not actions.shape[1] or not np.isfinite(actions).all():
        return None
    return actions


class FastActionSupervision:
    """Teacher forcing for the same normalized action chunk the flow head regresses."""

    def __init__(self, cfg, action_tokenizer: ActionTargetEncoder, qwen_interface, answer_supervision) -> None:
        self.cfg = cfg
        self.action_tokenizer = action_tokenizer
        self.token_ids = qwen_interface.fast_token_ids
        self.tokenizer = qwen_interface.processor.tokenizer
        self.answer = answer_supervision
        self.marker_ids = self.tokenizer.encode("Action: ", add_special_tokens=False)

    def append_actions(
        self, inputs: dict, answer_inputs: dict, answer_labels: torch.Tensor, examples: list[dict], horizon: int
    ) -> tuple[dict, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pack [answer_i, marker, FAST_i, end] before padding, with independent text and FAST labels.

        inputs holds the unchanged left-padded prompt; answer_inputs adds the old right-padded answer, if any.
        Both returned label tensors cover only the packed suffix, with -100 outside their own targets. Invalid
        or overlength chunks add no segment. A truncated subtask gets an unsupervised end before the marker;
        this closing token is outside the original DiT context, just like the FAST segment itself.
        The final scalar counts successfully encoded shortened prefixes in this call, including no dropped rows.
        """
        ids = inputs["input_ids"]
        prefix = ids.shape[1]
        rows, text_targets, fast_targets = [], [], []
        prefix_count = 0
        lengths = answer_inputs["attention_mask"][:, prefix:].sum(1).tolist()
        for row, (example, length) in enumerate(zip(examples, lengths, strict=True)):
            answer = answer_inputs["input_ids"][row, prefix : prefix + length].tolist()
            text = answer_labels[row, :length].tolist()
            fast = [-100] * length
            actions = example["action"]
            if isinstance(actions, torch.Tensor):
                actions = actions.detach().float().cpu().numpy()
            actions = np.asarray(actions, dtype=np.float32)[-horizon:]
            if actions.ndim != 2 or actions.shape[0] != horizon:
                raise ValueError(f"FAST actions must contain a full [{horizon}, A] chunk, got {actions.shape}")
            mask = example.get("action_mask")
            if isinstance(mask, torch.Tensor):
                mask = mask.detach().cpu().numpy()
            actions = valid_fast_prefix(
                actions, None if mask is None else np.asarray(mask), getattr(self.cfg, "min_prefix_steps", 1)
            )
            tokens = self.action_tokenizer.encode(np.clip(actions, -1, 1)) if actions is not None else None
            if tokens is not None and len(tokens) <= self.cfg.max_tokens:
                prefix_count += int(actions.shape[0] < horizon)
                if not answer:
                    bridge = self.answer.answer_prefix_ids
                else:
                    bridge = [] if answer[-1] == self.answer.turn_end_id else [self.answer.turn_end_id]
                opening = [*bridge, *self.marker_ids]
                target = [*(self.token_ids[token] for token in tokens), self.answer.turn_end_id]
                answer.extend([*opening, *target])
                text.extend([-100] * (len(opening) + len(target)))
                fast.extend([-100] * len(opening) + target)
            rows.append(answer)
            text_targets.append(text)
            fast_targets.append(fast)

        width = max(map(len, rows))
        suffix = ids.new_full((len(rows), width), self.tokenizer.pad_token_id)
        suffix_mask = inputs["attention_mask"].new_zeros(suffix.shape)
        text_labels = ids.new_full(suffix.shape, -100)
        fast_labels = ids.new_full(suffix.shape, -100)
        for row, tokens in enumerate(rows):
            length = len(tokens)
            suffix[row, :length] = ids.new_tensor(tokens)
            suffix_mask[row, :length] = 1
            text_labels[row, :length] = ids.new_tensor(text_targets[row])
            fast_labels[row, :length] = ids.new_tensor(fast_targets[row])
        return (
            SubtaskTextSupervision._append_tokens(inputs, suffix, suffix_mask),
            text_labels,
            fast_labels,
            ids.new_tensor(prefix_count),
        )

    def loss(
        self,
        logits: SupervisedLogits | torch.Tensor,
        labels: torch.Tensor,
        prefix_count: torch.Tensor | None = None,
        positions: KnownPositions | None = None,
    ) -> dict[str, torch.Tensor]:
        """Weighted fp32 CE: mean over each chunk then rows, or over all valid tokens (end included).

        positions: optional host-known positions of labels; the emptiness test then reads the host and the
        row and token selections index by integers, with the same values.
        """
        count_supervised_tokens("fast", labels)
        valid = labels != -100
        counts = valid.sum(1)
        rows = counts > 0
        if positions is not None and positions.any():
            ce, correct = supervised_ce(logits, labels, positions)
            chunks, index = positions.rows, positions.index
            chunk = self.cfg.ce_reduction == "chunk"
            loss = (ce.sum(1)[chunks] / counts[chunks]).mean() if chunk else ce[index].mean()
            accuracy = correct[index].float().mean()
        elif positions is None and rows.any():
            ce, correct = supervised_ce(logits, labels)
            loss = (ce.sum(1)[rows] / counts[rows]).mean() if self.cfg.ce_reduction == "chunk" else ce[valid].mean()
            accuracy = correct[valid].float().mean()
        else:
            loss = zero_loss(logits)  # keep an all-dropped microbatch valid for backward/DDP
            accuracy = loss.detach()
        return {
            "fast_loss": loss * self.cfg.loss_weight,
            "fast_row_count": rows.sum(),
            "fast_token_count": counts.sum(),
            "fast_dropped_count": (~rows).sum(),
            "fast_prefix_count": labels.new_zeros(()) if prefix_count is None else prefix_count.detach(),
            "fast_token_accuracy": accuracy,
        }

    FAST_SUMS = 7  # chunk mean CE, token CE, chunks, tokens, correct tokens, dropped expected rows, shortened prefixes

    def token_sums(
        self,
        logits: SupervisedLogits | torch.Tensor,
        labels: torch.Tensor,
        expected: torch.Tensor,
        prefix_count: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return fp32 [FAST_SUMS] for one control step, retaining gradients through both CE sums.

        Packed logits and labels [B, L] cover the same shifted suffix as loss(). expected [B] marks valid
        execution rows: padding and demonstrations append no FAST segment and never count as dropped chunks.
        """
        count_supervised_tokens("fast", labels)
        valid = labels.ne(-100)  # [B, L]
        counts = valid.sum(1)  # [B]
        rows = counts > 0
        if rows.any():
            ce, correct = supervised_ce(logits, labels)
            chunk_ce = (ce.sum(1)[rows] / counts[rows]).sum()
            token_ce = ce[valid].sum()
        else:
            chunk_ce = token_ce = zero_loss(logits)  # all-dropped ranks still participate in backward
            correct = torch.zeros_like(valid)
        correct = correct.sum()
        return torch.stack(
            [
                chunk_ce,
                token_ce,
                rows.sum().float(),
                counts.sum().float(),
                correct.float(),
                (expected & ~rows).sum().float(),
                labels.new_zeros((), dtype=torch.float32) if prefix_count is None else prefix_count.detach().float(),
            ]
        )

    def loss_from_sums(self, sums: torch.Tensor) -> dict[str, torch.Tensor]:
        """Normalize once over all (row, step) chunks or tokens of a sequence batch, as loss() over a window."""
        chunk_ce, token_ce, chunks, tokens, correct, dropped, prefixes = sums.unbind()
        ce = chunk_ce / chunks.clamp_min(1) if self.cfg.ce_reduction == "chunk" else token_ce / tokens.clamp_min(1)
        return {
            "fast_loss": ce * self.cfg.loss_weight,
            "fast_row_count": chunks.detach(),
            "fast_token_count": tokens.detach(),
            "fast_dropped_count": dropped.detach(),
            "fast_prefix_count": prefixes.detach(),
            "fast_token_accuracy": (correct / tokens.clamp_min(1)).detach(),
        }
