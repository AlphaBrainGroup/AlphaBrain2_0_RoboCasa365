"""Qwen vocabulary extension for FAST action tokens."""

from __future__ import annotations

import torch


def fast_token_names(vocab_size: int) -> list[str]:
    if type(vocab_size) is not int or vocab_size <= 0:
        raise ValueError(f"FAST vocab_size must be a positive integer, got {vocab_size!r}")
    return [f"<robot_action_{index}>" for index in range(vocab_size)]


def add_fast_special_tokens(tokenizer, vocab_size: int) -> tuple[dict[int, int], set[str]]:
    """Register the FAST names as special tokens; returns FAST id -> tokenizer id and the names that were new."""
    names = fast_token_names(vocab_size)
    existing = tokenizer.get_vocab()
    missing = [name for name in names if name not in existing]
    if missing:
        # Keep the existing special tokens. The flag is positional: Transformers 4.x names it
        # replace_additional_special_tokens, 5.x replace_extra_special_tokens (and maps the dict key itself).
        tokenizer.add_special_tokens({"additional_special_tokens": missing}, False)
    return {index: int(tokenizer.convert_tokens_to_ids(name)) for index, name in enumerate(names)}, set(missing)


def extend_qwen_vocabulary(model, tokenizer, vocab_size: int) -> dict[int, int]:
    """Add FAST special tokens and deterministically initialize the new embedding rows."""
    names = fast_token_names(vocab_size)
    old_size = model.get_input_embeddings().weight.shape[0]
    mapping, added = add_fast_special_tokens(tokenizer, vocab_size)
    existing = {name for name in names if name not in added}
    ids = list(mapping.values())
    target_size = max(old_size, len(tokenizer), max(ids) + 1)
    devices = sorted({parameter.device.index for parameter in model.parameters() if parameter.device.type == "cuda"})
    with torch.random.fork_rng(devices=devices):
        old_input_mean = model.get_input_embeddings().weight.detach().mean(dim=0).clone()
        output_before = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        old_output_mean = output_before.weight.detach().mean(dim=0).clone() if output_before is not None else None
        old_bias_mean = (
            output_before.bias.detach().mean().clone()
            if output_before is not None and getattr(output_before, "bias", None) is not None
            else None
        )
        if target_size > old_size:
            model.resize_token_embeddings(target_size, mean_resizing=False)
        with torch.no_grad():
            input_embedding = model.get_input_embeddings().weight
            for token_id in (mapping[index] for index, name in enumerate(names) if name not in existing):
                input_embedding[token_id].copy_(old_input_mean)
            output = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
            if (
                output is not None
                and old_output_mean is not None
                and output.weight.data_ptr() != input_embedding.data_ptr()
            ):
                output_mean = old_output_mean.to(output.weight)
                for token_id in (mapping[index] for index, name in enumerate(names) if name not in existing):
                    output.weight[token_id].copy_(output_mean)
                    if old_bias_mean is not None:
                        output.bias.data[token_id].copy_(old_bias_mean.to(output.bias))
    if len(set(ids)) != vocab_size or any(token_id >= target_size for token_id in ids):
        raise ValueError("FAST token ids are not unique or exceed resized Qwen vocabulary")
    return mapping
