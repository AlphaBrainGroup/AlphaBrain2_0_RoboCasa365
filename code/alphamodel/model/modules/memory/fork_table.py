"""Look up each row's fork step.

Add the number of leading demonstration steps to the scene's table entry.
Both the order head and the sequence loss use this lookup.
"""

import json
from pathlib import Path

import torch

from alphamodel.model.modules.memory.drivers.base import DEMO


def load_fork_table(path: str) -> dict[int, int]:
    """{scene: k*} of a fork table json ({"kstar": {"<scene>": k}}); scenes without a fork (null) are left out."""
    data = json.loads(Path(path).read_text())
    table = data["kstar"] if isinstance(data, dict) and "kstar" in data else data
    return {int(scene): int(k) for scene, k in table.items() if k is not None}


def fork_steps(
    kind: torch.Tensor, valid: torch.Tensor, scenes: list, table: dict[int, int], owner: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sequence index of each row's fork step and the row's number of leading demonstration steps.

    Args:
        kind: [R, T] step kinds (EXEC or DEMO).
        valid: [R, T] bool, False on padded steps.
        scenes: Scene ids; row r takes scenes[r % len(scenes)], so rows tiled for noise repetitions share them.
        table: {scene: k*} from load_fork_table.
        owner: Config name of the caller, for the error when a row's demonstration steps do not all lead.

    Returns:
        index: long [R] on CPU, -1 where the scene is None or not in the table, or the fork step falls outside the
            sequence or on padding.
        leading: long [R] on CPU, leading demonstration steps per row.
    """
    demo = (kind == DEMO) & valid
    leading = demo.long().cumprod(dim=1).sum(dim=1)
    if not torch.equal(leading, demo.sum(dim=1)):
        raise ValueError(f"{owner} expects every demonstration step before the execution steps of its row")
    leading, valid = leading.cpu(), valid.cpu()
    rows, steps = kind.shape
    index = torch.full((rows,), -1, dtype=torch.long)
    for r in range(rows):
        scene = scenes[r % len(scenes)]
        if scene is None or int(scene) not in table:
            continue
        t = int(leading[r]) + table[int(scene)]
        if t < steps and bool(valid[r, t]):
            index[r] = t
    return index, leading
