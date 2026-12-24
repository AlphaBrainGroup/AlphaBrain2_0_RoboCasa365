"""Episode metadata lines at the head of the fixed Harness segment."""

import json

METADATA_FIELDS = {"speed": "Speed (s)", "quality": "Quality", "mistake": "Mistake"}


def metadata_lines(values: dict, fields: list[str]) -> list[str]:
    """Configured fields in recipe order; absent values write JSON null."""
    return [f"{METADATA_FIELDS[name]}: {json.dumps(values.get(name))}" for name in fields]
