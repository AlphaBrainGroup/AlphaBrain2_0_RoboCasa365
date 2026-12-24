"""Select physical and annotation metadata for one window row or sequence step.

Sequence metadata includes lists for STEP_METADATA and TEMPORAL_METADATA.
episode_text contains the episode description when used to fill a missing instruction.
CanonicalSequenceDataset also emits quality_valid and normalization_group_keys per step.
Row-wide fields are sequence_ref, task, value_space, image_transforms (camera -> sizes),
coordinate_policy (the first anchor's summary), curation, demo_episode_id and pair.
normalization_group_keys is legitimately None when normalization is disabled. These
summaries are preserved; coordinate_policies[step], when present, overrides coordinate_policy.

Camera metadata lists are action_camera_frames and camera_models. Calibration matrices
are outside sample_meta: camera_calibration[T] becomes obs matrices [B,T,...]. In particular,
v0.4.1 does not stack the legacy R_action_camera or camera_frame_convention metadata.

The collator leaves metadata lists at the row's real length; padded cells have no entry.
Return an empty mapping for padding before indexing, but reject malformed real cells with
field/row/step/length diagnostics. Window metadata is returned unchanged.
"""

# Keep independent of the selected delivery's import lifetime. Tests check this table
# against v0.4.1's TEMPORAL_METADATA as well as the two canonical-reader additions.
STEP_FIELDS = frozenset(
    (
        "eef_delta_frame",
        "eef_delta_frame_by_arm",
        "eef_action_anchor",
        "eef_action_axes",
        "eef_action_axes_by_arm",
        "eef_action_frames",
        "eef_tool_axes",
        "source_axes_contract",
        "action_camera_frames",
        "camera_models",
        "instruction_supplement",
        "episode_text",  # None where no description was used
        "language",
        "language_variants",
        "coordinate_policies",
        "timestamps_s",
        "timestamps_ns",
        "target_indices",
        "subtask_segments",
        "semantic_annotations",
        "reuse_qualitys",
        "eef_completions",
        "state_reference_contracts",
        "eef_state_references",
        "state_frames",
        "read_errors",
        "quality_valid",
        "normalization_group_keys",
    )
)


def padded_cell(batch, cell) -> bool:
    """Whether a (row, step) cell is padding in the collator's bool[B,T] valid mask."""
    indices = (cell,) if isinstance(cell, int) else tuple(cell)
    valid = getattr(batch, "valid", None)
    return len(indices) == 2 and valid is not None and not bool(valid[indices[0], indices[1]])


def cell_metadata(batch, cell) -> dict:
    """Return samples[row], or a step-selected sample_meta[row]; never mutate the batch.

    Missing optional fields stay absent, and None entries inside lists stay None. Only
    normalization_group_keys may itself be None; all other present STEP_FIELDS must be lists.
    A sequence's row-wide coordinate_policy is retained only without coordinate_policies.
    """
    indices = (cell,) if isinstance(cell, int) else tuple(cell)
    sequence = len(indices) == 2
    if padded_cell(batch, indices):
        return {}
    meta = getattr(batch, "meta", None) or {}
    rows = meta.get("sample_meta" if sequence else "samples")
    rows = rows if isinstance(rows, (list, tuple)) else ()
    sample = (rows[indices[0]] if indices[0] < len(rows) else None) or {}
    if not sequence:
        return sample
    row, step = indices
    lengths = meta.get("lengths")
    row_length = int(lengths[row]) if lengths is not None else "unrecorded"
    selected = dict(sample)
    for field in STEP_FIELDS.intersection(sample):
        value = sample[field]
        if field == "normalization_group_keys" and value is None:
            continue
        length = len(value) if isinstance(value, (list, tuple)) else "scalar"
        if length == "scalar" or step >= length:
            raise ValueError(
                f"Sequence metadata field {field!r}, row {row}, step {step}: "
                f"field length={length}, row length={row_length}, required length>={step + 1}"
            )
        selected[field] = value[step]
    if "coordinate_policies" in selected:
        selected["coordinate_policy"] = selected["coordinate_policies"]
    return selected
