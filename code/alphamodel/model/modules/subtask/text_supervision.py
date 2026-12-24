"""Pack and supervise subtask answers, and decode them with the caller's Qwen interface.

Inputs are processor tensors and optional text labels; outputs are extended tensors, token losses or decoded
strings. This parameter-free component does not build prompts, own the VLM, or construct action context.
"""

from dataclasses import dataclass
from typing import Any

import torch

from alphamodel.model.modules.supervised_logits import KnownPositions, SupervisedLogits, supervised_ce, zero_loss
from alphamodel.model.modules.token_counts import count_supervised_tokens


@dataclass(frozen=True)
class PreparedSubtaskInputs:
    """Host tensors and prefix boundary for a worker-prepared teacher-forced window."""

    host_inputs: dict[str, torch.Tensor]
    labels: torch.Tensor
    prefix_length: int


class SubtaskTextSupervision:
    """Teacher forcing and greedy decoding without adding trainable parameters.

    Components:
        tokenizer: the processor's existing tokenizer
        answer_prefix / answer_prefix_ids: template-derived suffix that closes an empty thinking block the prompt
            left open; empty when the prompt already closes it (QwenVLInterface.chat_template_kwargs of Qwen3.5)
        cfg: only the autoregressive supervision settings
    """

    def __init__(self, cfg: Any, processor: Any, chat_template_kwargs: dict | None = None) -> None:
        """chat_template_kwargs: the extra template variables the VLM interface packs prompts with."""
        self.cfg = cfg
        self.tokenizer = processor.tokenizer
        messages = [{"role": "user", "content": [{"type": "text", "text": "x"}]}]
        prompt_kwargs = dict(chat_template_kwargs or {})
        default = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **prompt_kwargs)
        no_thinking = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **{**prompt_kwargs, "enable_thinking": False}
        )
        if not no_thinking.startswith(default):
            raise ValueError(
                "non-thinking chat template must start with the default generation prompt, "
                f"got default={default!r}, non-thinking={no_thinking!r}"
            )
        self.answer_prefix = no_thinking[len(default) :]
        self.answer_prefix_ids = self.tokenizer.encode(self.answer_prefix, add_special_tokens=False)
        end_ids = self.tokenizer.encode("<|im_end|>", add_special_tokens=False)
        if len(end_ids) != 1:
            raise ValueError(f"Qwen turn end '<|im_end|>' must encode to exactly one token, got {end_ids}")
        self.turn_end_id = end_ids[0]

    def append_answers(
        self, inputs: dict[str, Any], texts: list[str | None], longer: list[bool] | None = None
    ) -> tuple[dict[str, Any], torch.Tensor, int]:
        """Append right-padded teacher-forced answers to an unchanged left-padded prefix.

        Args:
            inputs: processor tensors, including long input_ids and padding mask [B, L_p].
            texts: B subtask labels, with None meaning no supervision for that row.
            longer: optional B flags of rows known to be longer than max_label_tokens (a generation cut at a limit
                >= max_label_tokens, generate_texts); they keep max_label_tokens tokens without the end token.

        Returns:
            Extended inputs [B, L_p + L_a], long labels [B, L_a] (-100 outside text/end tokens), and L_p.
            When every label is None, the original inputs object and empty labels are returned.
        """
        # Step 1: tokenize each component independently, matching the generation boundary.
        answers, targets = [], []
        longer = [False] * len(texts) if longer is None else longer
        for text, cut in zip(texts, longer, strict=True):
            if text is None:
                answers.append([])
                targets.append([])
                continue
            if not isinstance(text, str):
                raise ValueError(f"subtask_text must be str or None, got {text!r}")
            tokens = self.tokenizer.encode(text, add_special_tokens=False)
            truncated = cut or len(tokens) > self.cfg.max_label_tokens
            tokens = tokens[: self.cfg.max_label_tokens]
            if not truncated:
                tokens = [*tokens, self.turn_end_id]
            answers.append([*self.answer_prefix_ids, *tokens])
            targets.append([-100] * len(self.answer_prefix_ids) + tokens)

        # Step 2: append after the common prefix end; only the answer is right padded.
        length = max(map(len, answers))
        ids = inputs["input_ids"]
        answer_ids = ids.new_full((len(texts), length), self.tokenizer.pad_token_id)  # [B, L_a]
        answer_mask = inputs["attention_mask"].new_zeros(answer_ids.shape)
        labels = ids.new_full(answer_ids.shape, -100)
        for row, (answer, target) in enumerate(zip(answers, targets, strict=True)):
            answer_ids[row, : len(answer)] = ids.new_tensor(answer)
            answer_mask[row, : len(answer)] = 1
            labels[row, : len(target)] = ids.new_tensor(target)
        return self._append_tokens(inputs, answer_ids, answer_mask), labels, ids.shape[1]

    def loss(
        self,
        logits: SupervisedLogits | torch.Tensor | None,
        labels: torch.Tensor,
        given: torch.Tensor,
        positions: KnownPositions | None = None,
        given_host: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute weighted fp32 token CE and detached given/absent diagnostics.

        Args:
            logits: packed supervised positions (or dense [B, L_a, V]), shifted to predict each answer token;
                None for an empty answer batch.
            labels: long [B, L_a], with ignored positions equal to -100.
            given: bool [B], indicating whether the label was supplied in the prompt.
            positions: optional host-known positions of labels, with given_host, the host copy of given:
                the emptiness and group tests then read the host and the selections index by integers, with the
                same values.

        Returns:
            Scalar subtask_text_loss plus token CE/accuracy for each group with supervised tokens.
        """
        count_supervised_tokens("text", labels)
        if positions is not None:
            return self._loss_at(logits, labels, positions, given_host)
        valid = labels != -100
        if not valid.any():
            return {
                "subtask_text_loss": zero_loss(logits) if logits is not None else torch.zeros((), device=labels.device)
            }
        ce, correct = supervised_ce(logits, labels)
        result = {"subtask_text_loss": ce[valid].mean() * self.cfg.loss_weight}
        for name, rows in (("given", given), ("absent", ~given)):
            selected = valid & rows[:, None]
            if selected.any():
                result[f"subtask_text_ce_{name}"] = ce[selected].mean().detach()
                result[f"subtask_text_acc_{name}"] = correct[selected].float().mean()
                result[f"subtask_text_tokens_{name}_count"] = selected.sum().float()
        return result

    def _loss_at(
        self,
        logits: SupervisedLogits | torch.Tensor | None,
        labels: torch.Tensor,
        positions: KnownPositions,
        given_host: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """loss() over host-known positions, without reading the device (an empty batch keeps its zero loss)."""
        if not positions.any():
            return {
                "subtask_text_loss": zero_loss(logits) if logits is not None else torch.zeros((), device=labels.device)
            }
        ce, correct = supervised_ce(logits, labels, positions)
        result = {"subtask_text_loss": ce[positions.index].mean() * self.cfg.loss_weight}
        for name, rows in (("given", given_host), ("absent", ~given_host)):
            selected = positions.where(rows)
            if selected.any():
                result[f"subtask_text_ce_{name}"] = ce[selected.index].mean().detach()
                result[f"subtask_text_acc_{name}"] = correct[selected.index].float().mean()
                result[f"subtask_text_tokens_{name}_count"] = selected.host.sum().float()  # host count, no device read
        return result

    # Sequence training sums the answer tokens of every control step before normalizing once per batch.
    TOKEN_SUMS = 6  # ce, tokens, correct, then the same three over given rows

    def token_sums(
        self,
        logits: SupervisedLogits | torch.Tensor | None,
        labels: torch.Tensor,
        given: torch.Tensor,
        positions: KnownPositions | None = None,
        given_host: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sums of one control step's answer cross entropy, for loss_from_sums over a whole sequence batch.

        Args:
            logits: packed supervised positions (or dense [B, L_a, V]) as for loss, or None for an empty answer batch.
            labels: long [B, L_a], -100 where ignored (given rows already masked when given_ce is False).
            given: bool [B].
            positions: optional host-known positions of labels, with given_host, the host copy of given (the
                frozen-VLM cache's runtime.vlm_cache_host_targets): the emptiness test reads the host and the
                selections index by integers, the same elements in the same order, so the sums are bit for bit those
                without them and nothing is read back from the device.

        Returns:
            fp32 [TOKEN_SUMS]: CE sum, supervised tokens, correct argmax tokens, and the same over given rows; the
            CE sums keep their gradient.
        """
        if positions is not None:
            return self._token_sums_at(logits, labels, given, positions, given_host)
        count_supervised_tokens("text", labels)
        valid = labels != -100
        if logits is None or not valid.any():
            zero = zero_loss(logits) if logits is not None else torch.zeros((), device=labels.device)
            return zero.expand(self.TOKEN_SUMS)
        ce, correct = supervised_ce(logits, labels)
        rows = valid & given.to(labels.device)[:, None]
        return torch.stack(
            [
                ce[valid].sum(),
                valid.sum().float(),
                correct.sum().float(),
                ce[rows].sum(),
                rows.sum().float(),
                correct[rows].sum().float(),
            ]
        )

    def _token_sums_at(
        self,
        logits: SupervisedLogits | torch.Tensor | None,
        labels: torch.Tensor,
        given: torch.Tensor,
        positions: KnownPositions,
        given_host: torch.Tensor,
    ) -> torch.Tensor:
        """token_sums over host-known positions: integer indices instead of the boolean masks (and their device
        reads), the counts from device comparisons as before, so every entry is bit for bit token_sums'."""
        count_supervised_tokens("text", labels)
        if logits is None or not positions.any():
            zero = zero_loss(logits) if logits is not None else torch.zeros((), device=labels.device)
            return zero.expand(self.TOKEN_SUMS)
        valid = labels != -100
        ce, correct = supervised_ce(logits, labels, positions)
        rows = valid & given.to(labels.device)[:, None]
        selected = positions.where(given_host)  # the given rows' positions, row-major as ce[rows] selects
        return torch.stack(
            [
                ce[positions.index].sum(),
                valid.sum().float(),
                correct.sum().float(),
                ce[selected.index].sum(),
                rows.sum().float(),
                correct[selected.index].sum().float(),
            ]
        )

    def loss_from_sums(self, sums: torch.Tensor) -> dict[str, torch.Tensor]:
        """subtask_text_loss and diagnostics of loss() from token_sums added over every step and row of a batch.

        The loss is the mean CE over all supervised answer tokens of the batch times loss_weight, as loss() over
        one window batch; given and absent CE and accuracy appear for groups with supervised tokens.
        """
        ce, tokens, correct, ce_given, tokens_given, correct_given = sums.unbind()
        if not tokens.item() > 0:
            return {"subtask_text_loss": ce * 0}
        result = {"subtask_text_loss": ce / tokens * self.cfg.loss_weight}
        groups = (
            ("given", ce_given, tokens_given, correct_given),
            ("absent", ce - ce_given, tokens - tokens_given, correct - correct_given),
        )
        for name, group_ce, count, right in groups:
            if count.item() > 0:
                result[f"subtask_text_ce_{name}"] = (group_ce / count).detach()
                result[f"subtask_text_acc_{name}"] = (right / count).detach()
                result[f"subtask_text_tokens_{name}_count"] = count.detach()
        return result

    def decode(self, inputs: dict[str, Any], qwen_interface: Any, max_new_tokens: int | None = None) -> list[str]:
        """Greedily decode only new subtask text with Qwen's eager KV-cache path.

        Args:
            inputs: left-padded processor inputs [B, L_p] plus vision tensors.
            qwen_interface: caller-owned Qwen wrapper; no module dependency is imported here.
            max_new_tokens: positive generation limit, or None to use the configured limit.

        Returns:
            B strings with the prompt, answer prefix and special tokens removed.
        """
        return self.generate_texts(inputs, qwen_interface, max_new_tokens)[0]

    def generate_texts(
        self, inputs: dict[str, Any], qwen_interface: Any, max_new_tokens: int | None = None
    ) -> tuple[list[str], list[bool]]:
        """decode, plus per row whether the answer ran past the limit (cut, not ended).

        One token beyond the limit is generated to tell an answer of exactly `limit` tokens (its next token is
        <|im_end|>) from a cut one; the texts keep at most `limit` tokens either way.

        Returns:
            B strings as decode returns them and B flags, True where the row had not ended after `limit` tokens.
        """
        limit = self.cfg.max_new_tokens if max_new_tokens is None else max_new_tokens
        if type(limit) is not int or limit <= 0:
            raise ValueError(f"max_new_tokens must be a positive integer, got {limit!r}")
        # Step 1: append the same answer prefix to every row, preserving left padding.
        ids = inputs["input_ids"]
        suffix = ids.new_tensor(self.answer_prefix_ids)[None].expand(ids.shape[0], -1)  # [B, L_a]
        extended = self._append_tokens(inputs, suffix, inputs["attention_mask"].new_ones(suffix.shape))
        # Step 2: generation is explicitly eager, independent of slow-branch CUDA graphs.
        # repetition_penalty is pinned: the base model's generation_config would otherwise apply its own, which
        # penalizes words of the instruction that the subtask usually repeats (training is plain teacher forcing).
        generation = {
            "do_sample": False,
            "num_beams": 1,
            "repetition_penalty": 1.0,
            "use_cache": True,
            "max_new_tokens": limit + 1,
            "eos_token_id": self.turn_end_id,
            "pad_token_id": self.tokenizer.pad_token_id,
            "return_dict_in_generate": False,
        }
        fast_token_ids = tuple(getattr(qwen_interface, "fast_token_ids", ()))
        if fast_token_ids:
            generation["suppress_tokens"] = list(fast_token_ids)
        generated = qwen_interface.model.generate(**extended, **generation)[:, extended["input_ids"].shape[1] :]
        texts, cut = [], []
        for row in generated:  # [<= limit + 1] new ids, pad after the end token
            ends = (row == self.turn_end_id).nonzero()
            length = int(ends[0, 0]) if ends.numel() else row.shape[0]  # text tokens before the end token
            texts.append(row[: min(length, limit)])
            cut.append(length > limit)
        return self.tokenizer.batch_decode(texts, skip_special_tokens=True), cut

    @staticmethod
    def _append_tokens(inputs: dict[str, Any], ids: torch.Tensor, mask: torch.Tensor) -> dict[str, Any]:
        """Extend every [B, L] token tensor; vision pixels and grid metadata retain their original storage."""
        if ids.shape[1] == 0:
            return inputs
        extended = dict(inputs)
        vision_keys = {"pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw"}
        for key, value in inputs.items():
            if key in vision_keys or not isinstance(value, torch.Tensor) or value.shape != inputs["input_ids"].shape:
                continue
            if key == "input_ids":
                suffix = ids
            elif key == "attention_mask":
                suffix = mask
            else:
                suffix = value.new_zeros(ids.shape)  # text modality for mm_token_type_ids / token_type_ids
            extended[key] = torch.cat((value, suffix), dim=1)  # [B, L_p + L_a]
        return extended
