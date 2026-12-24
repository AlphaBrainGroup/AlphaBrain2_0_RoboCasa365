"""The recipe's frame map, harness.goal_pose_frames: DataLoader frame names to base | camera | none.

The Harness processor looks every frame name of a sample up here: the frame label of its actions
(action_frame.action_frame_label) and the frame of its DataLoader goal
(meta.goal_conditions[...].branches.primary.frame). Each name maps to a category; "none" means the name is known but
gives no 3D slot, and its frame flag is base
without extrinsics. A goal fills the 3D slot only when both names are listed, in the same category, and that category
is not none; the slot is named after it. The two names need not be equal: DataLoader 0.3.2 names the goal frame
arm_base_forward_left_up_current while the actions keep first_frame_left_base_aligned_eef, both base.
DataLoader v0.4.1's aggregate ``per_arm`` label is resolved using its concrete arm labels. All present arms must
share one category; missing arms are ignored, unknown concrete names are still reported, and mixed categories give none.

A name the map does not list is unknown: that sample gets no 3D slot and frame flag base without extrinsics, and the
batch reports the name in its meta (UNKNOWN_FRAMES). The training loader checks those reports on the main process
(FrameNameCheck): a recipe_purpose formal run stops in its first CHECK_BATCHES batches per rank, through the update
loop's error agreement, on every rank; afterwards, and in every other run, each name is warned about once, on rank 0
only (the same line from each of 192 ranks adds nothing). The adapter adds the per-batch count to the update metrics
of every rank as UNKNOWN_METRIC (a summed *_count metric).

Inputs: the processor's goal_pose_frames and one batch's lookups (name, role "action" | "goal", cell, source id).
Outputs: categories, the 3D slot frame, and the batch's report {count, names: {name: {roles, sources}}} or None.
"""

import logging
import os

from .cell_metadata import cell_metadata, padded_cell

logger = logging.getLogger(__name__)

CATEGORIES = ("base", "camera", "none")  # a listed name's frame; "none": known, no 3D slot, flag base unposed
SLOT_FRAMES = ("base", "camera")  # the categories a 3D slot and a frame flag can take
UNKNOWN_FRAMES = "v2_alphavla_unknown_frames"  # processor meta key of a batch with unlisted names
UNKNOWN_METRIC = "unknown_frame_name_count"  # summed update metric: samples (or sequence steps) with an unlisted name
CHECK_BATCHES = 8  # a formal run refuses unlisted names in the first batches each rank reads


def check_frames(frames) -> dict:
    """harness.goal_pose_frames as a dict, checked: nonempty names, each mapped to one of CATEGORIES."""
    frames = dict(frames or {})
    if not all(isinstance(name, str) and name and value in CATEGORIES for name, value in frames.items()):
        raise ValueError(f"harness.goal_pose_frames maps DataLoader frame ids to one of {CATEGORIES}, got {frames!r}")
    return frames


def source_of(batch, cell: tuple) -> str:
    """The dataset id of a window row ((row,)) or a sequence step ((row, step)), for reports; "?" when unrecorded."""
    meta = getattr(batch, "meta", None) or {}
    if len(cell) == 2 and meta.get("sequence_refs") is not None:
        rows = meta["sequence_refs"]
    else:
        rows = meta.get("samples") or meta.get("sample_meta") or ()
    row = rows[cell[0]] if cell[0] < len(rows) else None
    return str((row or {}).get("dataset_id", "?"))


def global_rank() -> int:
    """This process's rank: torch.distributed's once initialized, else the launcher's RANK (0 without one)."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", "0"))


class FrameNames:
    """One batch's lookups of harness.goal_pose_frames, recording the names the map does not list."""

    def __init__(self, frames: dict):
        self.frames = frames
        self.unknown: dict[str, dict[str, set]] = {}
        self.cells: set[tuple] = set()

    def category(self, name: str | None, role: str, cell, batch=None) -> str | None:
        """The listed category of `name`, or None: no name (nothing recorded) or an unlisted one (recorded with
        `role` and the cell's source)."""
        if name is None or padded_cell(batch, cell):
            return None
        if name == "per_arm" and role == "action" and batch is not None:
            # v0.4.1 names each arm's actual reference separately. The aggregate
            # label is a container, not a new physical frame. Keep checking every
            # concrete name against the recipe, including unknown-name reporting.
            sample = cell_metadata(batch, cell)
            labels = (
                sample.get("eef_delta_frame_by_arm")
                or (sample.get("coordinate_policy") or {}).get("motion_frame_by_arm")
                or {}
            )
            labels = [label for label in labels.values() if label is not None]
            if labels and "per_arm" not in labels:
                categories = [self.category(label, role, cell, batch) for label in labels]
                if None in categories:
                    return None
                return categories[0] if len(set(categories)) == 1 else "none"
        category = self.frames.get(name)
        if category is None:
            cell = (cell,) if isinstance(cell, int) else tuple(cell)
            entry = self.unknown.setdefault(name, {"roles": set(), "sources": set()})
            entry["roles"].add(role)
            entry["sources"].add(source_of(batch, cell))
            self.cells.add(cell)
        return category

    def slot_frame(self, goal: str | None, action: str | None, cell, batch=None) -> str | None:
        """The 3D slot frame of a goal in frame `goal` for actions in frame `action`: their common category when
        both are listed, agree and are not none; else None."""
        goal_category = self.category(goal, "goal", cell, batch)
        action_category = self.category(action, "action", cell, batch)
        return goal_category if goal_category in SLOT_FRAMES and goal_category == action_category else None

    def report(self) -> dict | None:
        """{count, names} of this batch's unlisted names (count: distinct cells), or None when every name is listed."""
        if not self.unknown:
            return None
        names = {
            name: {"roles": sorted(entry["roles"]), "sources": sorted(entry["sources"])}
            for name, entry in sorted(self.unknown.items())
        }
        return {"count": len(self.cells), "names": names}


class FrameNameCheck:
    """The training loader's main-process check of UNKNOWN_FRAMES, called on every batch of one rank.

    recipe_purpose formal: a report in one of the first `batches` batches raises, on whichever rank reads it (the
    update loop's v2-supervision agreement then stops every rank before the model runs). Otherwise each reported name
    is logged once, by rank 0 only; the other ranks still count it in UNKNOWN_METRIC (the adapter, not here).
    resumed (the run starts from checkpoint.resume_from, source.resumed_start; the same frozen config on every rank):
    the formal stop is off and the run only warns and counts. The fresh start already checked its first batches; a
    resumed run replays the batches after its checkpoint, so a stray name there would stop every automatic resume at
    the same batch until the attempt limit.
    """

    def __init__(self, purpose: str | None, batches: int = CHECK_BATCHES, resumed: bool = False):
        self.formal = purpose == "formal" and not resumed
        self.batches = batches
        self.seen = 0
        self.warned: set[str] = set()

    def __call__(self, batch) -> None:
        self.seen += 1
        report = (getattr(batch, "meta", None) or {}).get(UNKNOWN_FRAMES)
        if not report:
            return
        names = report["names"]
        described = "; ".join(
            f"{name} ({'/'.join(entry['roles'])} frame, sources {', '.join(entry['sources'])})"
            for name, entry in names.items()
        )
        if self.formal and self.seen <= self.batches:
            raise ValueError(
                f"recipe_purpose formal: batch {self.seen} of this rank has frame names that "
                f"framework.data_engine_adapter.harness.goal_pose_frames does not list: {described}. List each as "
                "base, camera or none (none: known, no 3D slot, frame flag base without extrinsics)"
            )
        if global_rank() != 0:
            return
        for name in sorted(set(names) - self.warned):
            entry = names[name]
            logger.warning(
                "Frame name %s (%s frame, sources %s) is not in harness.goal_pose_frames: those samples get no 3D slot "
                "and frame flag base without extrinsics; counted in %s",
                name, "/".join(entry["roles"]), ", ".join(entry["sources"]), UNKNOWN_METRIC,
            )  # fmt: skip
            self.warned.add(name)
