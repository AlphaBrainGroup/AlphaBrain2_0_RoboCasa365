"""Answer-segment rules of the Harness v1 subtask path.

Inputs are the merged framework config, a SlowObservation, teacher-forcing labels or a context mask; outputs are
validation errors, a SlowObservation without given subtasks, the given texts of an inference batch, labels without the
given rows, or the context mask with hidden answers turned off.
This module holds no parameters and never builds prompts: AlphaVLA keeps the prompt order and the VLM calls.

    [views] <instruction> [Harness segment]  <answer prefix> <subtask> <|im_end|>
                                             └ given_placement "answer": a given subtask is teacher-forced here,
                                               given_ce False keeps its tokens out of the cross entropy,
                                               dit_reads_answer True lets the DiT read through <|im_end|>,
                                               a hidden row (subtask_hidden) keeps it out of the DiT's mask
"""

from dataclasses import replace

import torch

from alphamodel.model.interfaces import SlowObservation
from alphamodel.model.modules.harness.inputs import select_inputs

ANSWER_PLACEMENTS = ("harness", "answer")
ANSWER_OPTION_DEFAULTS = {
    "given_placement": "harness",
    "given_ce": True,
    "dit_reads_answer": False,
    "reuse_generation_states": False,
}
# Methods 1 and 3 read H or module tokens at prefix positions; only prompt-only Harness keeps a plain context.
ANSWER_HARNESS_MODES = (None, "steerable")


def validate_answer_options(fw) -> None:
    """Check the answer options of subtask_supervision.autoregressive.

    Args:
        fw: merged framework config.

    Returns:
        None; raises ValueError for an unknown placement, a non-bool flag, a changed option outside the
        autoregressive mode, a changed option with Harness methods 1 and 3, or reuse_generation_states with an
        attention override (generation runs Qwen's own causal mask).
    """
    cfg = fw.subtask_supervision.autoregressive
    if cfg.given_placement not in ANSWER_PLACEMENTS:
        raise ValueError(
            f"subtask_supervision.autoregressive.given_placement must be one of {ANSWER_PLACEMENTS}, "
            f"got {cfg.given_placement!r}"
        )
    for name in ("given_ce", "dit_reads_answer", "reuse_generation_states"):
        if type(cfg[name]) is not bool:
            raise ValueError(f"subtask_supervision.autoregressive.{name} must be bool, got {cfg[name]!r}")
    changed = [name for name, default in ANSWER_OPTION_DEFAULTS.items() if cfg[name] != default]
    if not changed:
        return
    if fw.subtask_supervision.mode != "autoregressive":
        raise ValueError(
            f"subtask_supervision.autoregressive.{changed[0]} applies only to subtask_supervision.mode "
            f"'autoregressive', got {fw.subtask_supervision.mode!r}"
        )
    if fw.harness.mode not in ANSWER_HARNESS_MODES:
        raise ValueError(
            f"subtask_supervision.autoregressive.{changed[0]} requires harness.mode None or 'steerable', "
            f"got {fw.harness.mode!r}"
        )
    if cfg.reuse_generation_states and (fw.qwenvl.bidirectional_blocks or fw.harness.h_token.group_mask):
        raise ValueError(
            "subtask_supervision.autoregressive.reuse_generation_states needs the plain causal VLM: "
            "qwenvl.bidirectional_blocks empty and harness.h_token.group_mask False"
        )


def without_given_subtasks(slow_obs: SlowObservation) -> SlowObservation:
    """Return the observation with every condition package's subtask removed (it moves to the answer).

    Args:
        slow_obs: batched observation; `harness` may be None or hold None entries.

    Returns:
        The same object when no package carries a subtask, otherwise a copy whose packages have subtask None
        and keep every other field, version and source.
    """
    if slow_obs.harness is None or all(c is None or c.subtask is None for c in slow_obs.harness):
        return slow_obs
    packages = [None if c is None else replace(c, subtask=None) for c in slow_obs.harness]
    return replace(slow_obs, harness=packages)


def given_texts(slow_obs: SlowObservation, examples: list[dict], harness_inputs) -> list[str | None]:
    """Collect the subtask each inference row was given, or None where the model must generate one.

    A Harness package's subtask (after harness.inputs filtering) wins; without one, a row's own
    `subtask_text` counts only when its `subtask_given` is True.

    Args:
        slow_obs: batched observation with optional Harness packages.
        examples: the B samples of predict_action.
        harness_inputs: allowed condition names, or None for all.

    Returns:
        B strings or None.
    """
    packages = slow_obs.harness or [None] * len(examples)
    enabled = harness_inputs is None or "subtask" in harness_inputs  # as training clears given without it
    texts = []
    for package, example in zip(packages, examples, strict=True):
        package = select_inputs(package, harness_inputs)
        if package is not None and package.subtask is not None:
            texts.append(package.subtask)
        elif enabled and example.get("subtask_given") is True and example.get("subtask_text") is not None:
            texts.append(example["subtask_text"])
        else:
            texts.append(None)
    return texts


def mask_given_labels(labels: torch.Tensor, given: torch.Tensor) -> torch.Tensor:
    """Exclude given rows from the answer cross entropy.

    Args:
        labels: long [B, L_a] teacher-forcing labels, -100 where ignored.
        given: bool [B], True where the subtask was supplied.

    Returns:
        long [B, L_a] labels with every position of a given row set to -100.
    """
    return labels.masked_fill(given.to(labels.device)[:, None], -100)


def hide_answers(attention_mask: torch.Tensor, prefix_length: int, hidden: torch.Tensor | None) -> torch.Tensor:
    """Turn the answer positions of hidden rows off in the DiT's context mask (processor subtask_hide_prob).

    A hidden row's DiT then reads its prompt only, as a row without a subtask annotation does (its answer positions
    are padding). The VLM call, the text and FAST cross entropy were computed before and do not change.

    Args:
        attention_mask: [B, L] context mask (bool or 0/1): the prompt, then from prefix_length on the answer.
        prefix_length: L_p, the prompt width of the batch.
        hidden: bool [B], True where the DiT must not read the answer, or None.

    Returns:
        The mask with [hidden rows, L_p:] set to 0, same dtype; the same object when hidden is None.
    """
    if hidden is None:
        return attention_mask
    answer = torch.arange(attention_mask.shape[1], device=attention_mask.device) >= prefix_length  # [L]
    return attention_mask.masked_fill(hidden.to(attention_mask.device)[:, None] & answer, 0)  # [B, L]
