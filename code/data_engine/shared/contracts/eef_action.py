"""Versioned temporal references for the six EEF action dimensions only."""

SEQUENTIAL = 'sequential'
RELATIVE_TO_CURRENT = 'relative_to_current'


def validate_eef_reference(value):
    if value not in (SEQUENTIAL, RELATIVE_TO_CURRENT):
        raise ValueError('eef_delta_reference must be sequential or relative_to_current')
    return value


def configure_eef_reference(config, catalog):
    """Bind nondefault action semantics without changing historical identities."""
    from .eef_rotation import validate_rotation_reference

    mode = validate_eef_reference(config.get('eef_delta_reference', SEQUENTIAL))
    for entry in catalog.values():
        validate_rotation_reference(entry.get('eef_rotation_vector', 'principal'), mode)
    if mode != SEQUENTIAL:
        for entry in catalog.values():
            entry['eef_delta_reference'] = mode
    return mode
