"""Where the execution memory sits in the model (contract v1 section 2.4).

action_expert: the DiT passes its memory provider to every selected block, which calls
driver.block_delta(block_index, pre, out) after attention and final dropout and adds the delta before the residual
(cross_attention_dit.DiTBlock, plugin_delta hook). TTT shells read the attention output `out` (RoboTTT: in series
after each attention layer); the norm1 input `pre` stays in the hook signature shared with the DiT plugins. This
module resolves the selected blocks. interface (memory between the VLM context and the action expert, called once as
block_delta(-1, ctx, ctx)) is a reserved name and is rejected when a model is built.
"""

from dataclasses import dataclass

PLACEMENTS = ("action_expert",)
RESERVED_PLACEMENTS = ("interface",)


@dataclass(frozen=True)
class ActionExpertPlacement:
    """Memory inside the action expert's DiT blocks.

    Components:
        blocks: Selected zero-based DiT block indices, ascending.
    """

    blocks: tuple[int, ...]


def build_placement(name: str, blocks: list[int] | None, num_blocks: int) -> ActionExpertPlacement:
    """Resolve memory.placement and memory.blocks.

    Args:
        name: memory.placement.
        blocks: memory.blocks; None selects every DiT block.
        num_blocks: DiT depth.

    Returns:
        The placement; NotImplementedError for reserved placements, ValueError for unknown names.
    """
    if name in RESERVED_PLACEMENTS:
        raise NotImplementedError(f"memory.placement={name!r} is reserved (contract v1 section 2.4), not implemented")
    if name not in PLACEMENTS:
        raise ValueError(f"memory.placement must be one of {PLACEMENTS}, got {name!r}")
    return ActionExpertPlacement(tuple(range(num_blocks)) if blocks is None else tuple(sorted(blocks)))
