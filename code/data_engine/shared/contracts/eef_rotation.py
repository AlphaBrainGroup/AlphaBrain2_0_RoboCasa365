"""Opt-in rotation-vector branches for Ego relative-to-current action chunks."""

PRINCIPAL = 'principal'
CONTINUOUS = 'continuous'


def validate_rotation_vector(value):
    if value not in (PRINCIPAL, CONTINUOUS):
        raise ValueError('eef_rotation_vector must be principal or continuous')
    return value


def validate_rotation_reference(rotation, reference):
    """Unwrapping follows the composed future chunk, never adjacent commands."""
    mode = validate_rotation_vector(rotation)
    if mode == CONTINUOUS and reference != 'relative_to_current':
        raise ValueError('eef_rotation_vector=continuous requires relative_to_current actions')
    return mode


def bind_rotation_vector(source, entry, identity):
    """Keep omitted/explicit principal publications and checkpoint hashes unchanged."""
    mode = validate_rotation_vector(source.get('eef_rotation_vector', PRINCIPAL))
    if mode != PRINCIPAL:
        entry['eef_rotation_vector'] = identity['eef_rotation_vector'] = mode
