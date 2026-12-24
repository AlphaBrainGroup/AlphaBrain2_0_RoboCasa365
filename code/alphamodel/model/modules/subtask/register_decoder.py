"""Decode subtask H states through a trainable projection and a frozen small causal LM.

Inputs are H or module register states and text; outputs are token losses, decoded strings or frozen text features.
This module does not build VLM context or action inputs. Frozen LM parameters are registered normally
and saved in framework checkpoints together with the projection; the tokenizer comes from decoder_path.
Explicit conditions use mean-pooled final text states. Empty text uses its EOS state.
Ordinary text excludes EOS and padding.
"""

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


class RegisterTextDecoder(nn.Module):
    """Supervise the subtask register group with teacher-forced text.

    Components:
        model: frozen bf16 causal LM, kept in eval mode even during framework training.
        tokenizer: the decoder's own local tokenizer, independent of the VLM vocabulary.
        projection: trainable Linear from the input register width to D_dec. The input is D_vlm for
            the h_token path and D_e for the module path.
    """

    def __init__(self, cfg: Any, vlm_hidden_dim: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.decoder_path, local_files_only=True)
        if self.tokenizer.eos_token_id is None or self.tokenizer.pad_token_id is None:
            raise ValueError("register_text decoder tokenizer must define eos_token_id and pad_token_id")
        self.model = AutoModelForCausalLM.from_pretrained(cfg.decoder_path, dtype=torch.bfloat16, local_files_only=True)
        self.model.requires_grad_(False)
        self.model.eval()
        self.projection = nn.Linear(vlm_hidden_dim, self.model.config.hidden_size)

    def train(self, mode: bool = True) -> "RegisterTextDecoder":
        """Set projection training mode while keeping the frozen decoder in eval mode.

        Args:
            mode: whether the projection follows framework training mode.

        Returns:
            This module, with the frozen LM still in eval mode.
        """
        super().train(mode)
        self.model.eval()
        return self

    def loss(self, prefix_states: torch.Tensor, texts: list[str | None], given: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute weighted token CE and detached given/absent diagnostics.

        Args:
            prefix_states: floating [B, G, D_vlm or D_e] states of the original subtask prediction group.
            texts: B text labels; None rows contribute no targets.
            given: bool [B], indicating whether the subtask was already supplied in the input.

        Returns:
            Scalar subtask_text_loss (mean valid-token CE times loss_weight) and detached CE/accuracy
            for each group with targets. An all-None batch returns a differentiable zero.
        """
        # Step 1: tokenize labels independently of the VLM; even truncated text ends with EOS.
        answers = []
        for text in texts:
            if text is None:
                answers.append([])
                continue
            if not isinstance(text, str):
                raise ValueError(f"subtask_text must be str or None, got {text!r}")
            ids = self.tokenizer.encode(text, add_special_tokens=False)[: self.cfg.max_label_tokens]
            answers.append([*ids, self.tokenizer.eos_token_id])
        prefix = self._project(prefix_states)  # [B, G, D_dec]
        answer_length = max(map(len, answers))
        if answer_length == 0:
            return {"subtask_text_loss": prefix.float().sum() * 0.0}

        # Step 2: right-pad [prefix embeddings | text embeddings | EOS]; only text/EOS have targets.
        batch_size, prefix_length = prefix.shape[:2]
        ids = torch.full(
            (batch_size, answer_length), self.tokenizer.pad_token_id, dtype=torch.long, device=prefix.device
        )  # [B, L_a]
        labels = ids.new_full((batch_size, prefix_length + answer_length), -100)
        mask = ids.new_zeros(labels.shape)
        mask[:, :prefix_length] = 1
        for row, answer in enumerate(answers):
            length = len(answer)
            ids[row, :length] = ids.new_tensor(answer)
            labels[row, prefix_length : prefix_length + length] = ids[row, :length]
            mask[row, prefix_length : prefix_length + length] = 1
        embeddings = torch.cat((prefix, self.model.get_input_embeddings()(ids)), dim=1)  # [B, G+L_a, D_dec]

        # Step 3: retain autograd through the frozen LM so CE reaches the projection, H and VLM.
        logits = self.model(inputs_embeds=embeddings, attention_mask=mask, use_cache=False, return_dict=True).logits[
            :, :-1
        ]  # [B, G+L_a-1, V]; the last prefix position predicts the first text token.
        targets = labels[:, 1:]  # [B, G+L_a-1]
        valid = targets != -100
        ce = F.cross_entropy(logits.float().transpose(1, 2), targets, ignore_index=-100, reduction="none")
        result = {"subtask_text_loss": ce[valid].mean() * self.cfg.loss_weight}
        correct = logits.detach().argmax(dim=-1) == targets
        for name, rows in (("given", given), ("absent", ~given)):
            selected = valid & rows[:, None]
            if selected.any():
                result[f"subtask_text_ce_{name}"] = ce[selected].mean().detach()
                result[f"subtask_text_acc_{name}"] = correct[selected].float().mean()
                result[f"subtask_text_tokens_{name}_count"] = selected.sum().float()
        return result

    @torch.inference_mode()
    def decode(self, prefix_states: torch.Tensor, max_new_tokens: int | None = None) -> list[str]:
        """Greedily decode text from the register prefix using the frozen LM's KV cache.

        Args:
            prefix_states: floating [B, G, D_vlm or D_e] states of the original subtask prediction group.
            max_new_tokens: positive token limit, or None for the configured limit.

        Returns:
            B generated strings with special tokens removed.
        """
        limit = self.cfg.max_new_tokens if max_new_tokens is None else max_new_tokens
        if type(limit) is not int or limit <= 0:
            raise ValueError(f"max_new_tokens must be a positive integer, got {limit!r}")
        # Step 1: reuse the same projected prefix as teacher forcing, without text labels.
        prefix = self._project(prefix_states)  # [B, G, D_dec]
        mask = torch.ones(prefix.shape[:2], dtype=torch.long, device=prefix.device)  # [B, G]
        # Step 2: inputs_embeds-only generation returns new token ids, with no prompt ids to remove.
        generated = self.model.generate(
            inputs_embeds=prefix,
            attention_mask=mask,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            max_new_tokens=limit,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            return_dict_in_generate=False,
        )
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)

    @torch.no_grad()
    def encode_text(self, texts: list[str]) -> torch.Tensor:
        """Encode complete text strings as mean-pooled frozen decoder states.

        Args:
            texts: B decoded or externally supplied subtask strings. Text is tokenized in full without
                truncation; the decoder EOS token is appended to every row.

        Returns:
            Frozen decoder representations [B, D_dec]. Non-empty rows average only their text tokens;
            padding and EOS are excluded. An empty string uses the EOS token's actual final hidden state,
            which is the convention for greedy generations that contain only EOS.
        """
        # Step 1: retain every text token and append EOS so even an empty string has a real decoder state.
        answers = []
        text_lengths = []
        for text in texts:
            if not isinstance(text, str):
                raise ValueError(f"subtask text must be str, got {text!r}")
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            text_lengths.append(len(ids))
            answers.append([*ids, self.tokenizer.eos_token_id])

        # Step 2: right-pad the full token sequences on the decoder device.
        batch_size = len(answers)
        sequence_length = max(map(len, answers), default=0)
        device = self.model.get_input_embeddings().weight.device
        ids = torch.full((batch_size, sequence_length), self.tokenizer.pad_token_id, dtype=torch.long, device=device)
        attention_mask = torch.zeros_like(ids)
        for row, answer in enumerate(answers):
            length = len(answer)
            ids[row, :length] = ids.new_tensor(answer)
            attention_mask[row, :length] = 1

        if batch_size == 0:
            return self.model.get_input_embeddings().weight.new_empty((0, self.model.config.hidden_size))

        # Step 3: run the frozen LM and pool only valid text positions.
        hidden = self.model(
            input_ids=ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        ).hidden_states[-1]
        pooled = hidden.new_empty((batch_size, hidden.shape[-1]))
        for row, text_length in enumerate(text_lengths):
            if text_length == 0:
                pooled[row] = hidden[row, 0]
                continue
            pooled[row] = hidden[row, :text_length].mean(dim=0)
        return pooled

    def _project(self, prefix_states: torch.Tensor) -> torch.Tensor:
        """Bridge the VLM, trainable projection and frozen decoder dtypes without detaching."""
        projected = self.projection(prefix_states.to(dtype=self.projection.weight.dtype))  # [B, G, D_dec]
        return projected.to(dtype=self.model.get_input_embeddings().weight.dtype)
