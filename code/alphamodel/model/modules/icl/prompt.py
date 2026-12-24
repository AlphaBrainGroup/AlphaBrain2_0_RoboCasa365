"""Reserve rendering of ICL demonstrations into slow-side user-turn items.

Inputs are typed demonstrations and the ICL config; outputs will be image/text items between task text and
Harness conditions. Frame selection, token-budget allocation and action rendering remain undecided.
This module does not tokenize inputs, define attention blocks or update execution memory.
"""

from typing import Any

from alphamodel.model.interfaces import ICLDemo


def render_demonstrations(demos: list[ICLDemo], icl_cfg: Any) -> list[dict]:
    """Reserve the conversion of one sample's demonstrations into Qwen user-turn items.

    Args:
        demos: Time-ordered frames per demonstration, with optional instruction, frame times in seconds
            [T] and normalized actions [T, A] in [-1, 1].
        icl_cfg: ICL section containing enabled, max_demos, max_frames_per_demo, frame_size (pixels)
            and token_budget. Future rendering will enforce these limits.

    Returns:
        Image/text item dictionaries to insert after task text and before Harness conditions and H tokens.
        No items are produced until demonstration rendering is implemented.

    Raises:
        NotImplementedError: demonstration rendering is reserved, including for an empty demonstration list.
    """
    raise NotImplementedError("ICL demonstrations: not implemented")
