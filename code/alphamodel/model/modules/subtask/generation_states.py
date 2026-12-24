"""Harness v1 inference in one generation pass: the subtask and the VLM states of prompt + answer together.

encode_context_with_subtask (alphavla.py) generates the missing subtasks, then by default runs prompt + answer
through the VLM a second time. With subtask_supervision.autoregressive.reuse_generation_states it reads every
layer's hidden states directly from generation:

    generate(prompt + answer prefix)      Qwen's own positions and KV cache; output_hidden_states
      given row      forced to its answer tokens, tokenized as append_answers does
      other rows     greedy; a row still open after max_new_tokens is closed with <|im_end|>; as in
                     append_answers, more than max_label_tokens text tokens keep only those, without the end;
                     so does a row cut at a limit >= max_label_tokens whose own next token was not the end
                     (its label would be longer than max_label_tokens)
      every row      forced to pad after its last answer token; pad is the stopping token, so generation stops one
                     step after the last row's final token was fed, and that token's states exist
    states           step 0 covers [B, L_p + L_x]; each later step adds the position it fed -> [B, L_p + L_x + L_a]

The answer layout equals append_answers (prompt left padded, answer right padded, mask 0 after the end). Generated
rows keep their own token ids; the default path decodes and re-tokenizes them.
"""

import torch
from transformers import LogitsProcessor, LogitsProcessorList


class ForcedAnswers(LogitsProcessor):
    """Per-row forcing on top of greedy decoding; it reads the tokens made so far from input_ids.

    Args:
        start: prompt width; tokens from here on are the answer.
        forced: per row the answer tokens to force, or None to decode greedily.
        limit: free tokens before a greedy row is closed with end_id.
        end_id / pad_id: Qwen's <|im_end|> and the pad (stopping) token.

    Components:
        overflow: per row, True when a greedy row reached the limit and its own best token there (pad excluded)
            was not end_id: the answer was cut, not ended.
    """

    def __init__(self, start: int, forced: list[list[int] | None], limit: int, end_id: int, pad_id: int) -> None:
        self.start, self.forced, self.limit, self.end_id, self.pad_id = start, forced, limit, end_id, pad_id
        self.overflow = [False] * len(forced)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        made = input_ids[:, self.start :]  # [B, s]
        step = made.shape[1]
        for row, tokens in enumerate(self.forced):
            ended = step >= len(tokens) if tokens is not None else bool((made[row] == self.end_id).any())
            if ended:
                choice = self.pad_id
            elif tokens is not None:
                choice = tokens[step]
            elif step == self.limit:
                own = scores[row].clone()
                own[self.pad_id] = -torch.inf  # an open row cannot stop without its end token
                self.overflow[row] = int(own.argmax()) != self.end_id
                choice = self.end_id
            else:
                scores[row, self.pad_id] = -torch.inf  # an open row cannot stop without its end token
                continue
            value = scores[row, choice].clamp_min(0.0) + 1.0  # finite and above every other score
            scores[row] = -torch.inf
            scores[row, choice] = value
        return scores


def generate_with_states(
    model,
    prompt: dict,
    forced: list[list[int] | None],
    limit: int,
    end_id: int,
    pad_id: int,
    max_label: int | None = None,
    suppressed_ids: tuple[int, ...] = (),
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...], list[torch.Tensor | None]]:
    """One greedy generation that also returns every layer's states of prompt + answer.

    Args:
        model: Qwen's generation model (`QwenVLInterface.model`), or anything with the same `generate`.
        prompt: processor tensors [B, L_p + L_x] that already end with the answer prefix, plus vision tensors.
        forced, limit, end_id, pad_id: as in ForcedAnswers.
        max_label: subtask_supervision.autoregressive.max_label_tokens; a generated answer with more text tokens
            reads only the first max_label of them, without the end token (append_answers' truncation), and so
            does one cut at a limit >= max_label (ForcedAnswers.overflow), whose label would be longer.
        suppressed_ids: training-only action ids; a forced answer containing one is rejected before generation.

    Returns:
        answer ids long [B, L_a] (pad after each row's end), answer mask [B, L_a] like prompt's attention_mask,
        num_layers + 1 hidden states [B, L_p + L_x + L_a, D_vlm], and per greedy row its whole generated text ids
        (before the end token, also when the context keeps only max_label of them; None for forced rows).
    """
    if suppressed_ids:
        blocked = set(suppressed_ids)
        if any(blocked.intersection(tokens) for tokens in forced if tokens is not None):
            raise ValueError("given subtask answers must not contain FAST action tokens")
    start = prompt["input_ids"].shape[1]
    budget = max([limit + 1] + [len(tokens) for tokens in forced if tokens is not None]) + 1
    processor = ForcedAnswers(start, forced, limit, end_id, pad_id)
    with torch.autocast("cuda", dtype=torch.bfloat16):  # as QwenVLInterface's eager forward
        out = model.generate(
            **prompt,
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.0,  # not the base model's generation_config value (teacher-forced training)
            use_cache=True,
            max_new_tokens=budget,
            eos_token_id=pad_id,
            pad_token_id=pad_id,
            logits_processor=LogitsProcessorList([processor]),
            return_dict_in_generate=True,
            output_hidden_states=True,
            **({"suppress_tokens": list(suppressed_ids)} if suppressed_ids else {}),
        )
    steps = out.hidden_states  # n steps of num_layers + 1 tensors: [B, start, D], then [B, 1, D] each
    answer = out.sequences[:, start:-1].clone()  # [B, n - 1]: every token whose states exist; the last is a pad
    hidden = tuple(
        torch.cat([steps[0][layer], *(step[layer] for step in steps[1:])], dim=1) for layer in range(len(steps[0]))
    )
    mask = prompt["attention_mask"].new_zeros(answer.shape)
    generated = []
    for row, tokens in enumerate(forced):
        if tokens is not None:
            length = len(tokens)
            generated.append(None)
        else:
            text = int((answer[row] == end_id).nonzero()[0, 0])  # text tokens before the end token
            longer = max_label is not None and (text > max_label or (processor.overflow[row] and text >= max_label))
            length = max_label if longer else text + 1
            generated.append(answer[row, :text].clone())
        mask[row, :length] = 1
        answer[row, length:] = pad_id
    width = int(mask.sum(1).max())  # right padding to the longest answer, as append_answers
    return answer[:, :width], mask[:, :width], tuple(h[:, : start + width] for h in hidden), generated
