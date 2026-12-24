"""Reversible native-vector to 80D slot maps.

Dual-arm vectors have six joints and one gripper per arm. The single-arm
mapping uses seven joint positions and one gripper.
"""

from dataclasses import dataclass


STATE_ACTION_WIDTH = 80
SLOT_MAPS = {
    "aloha-agilex": (0, 1, 2, 3, 4, 5, 16, 29, 30, 31, 32, 33, 34, 45),
    "arx_x5": (0, 1, 2, 3, 4, 5, 16, 29, 30, 31, 32, 33, 34, 45),
    "panda_joint": (0, 1, 2, 3, 4, 5, 6, 16),
}


@dataclass(frozen=True)
class SlotMap:
    """A reversible native-vector mapping shared by training and evaluation."""

    name: str
    native_to_80: tuple[int, ...]
    width: int = STATE_ACTION_WIDTH

    @property
    def native_dim(self):
        return len(self.native_to_80)

    def lift(self, native, mask=None):
        """Place ``[..., native_dim]`` values into ``[..., 80]`` and return values plus a boolean mask."""
        import numpy as np

        values = np.asarray(native)
        if values.ndim == 0 or values.shape[-1] != self.native_dim:
            raise ValueError(f"{self.name} expects native width {self.native_dim}, got {values.shape}")
        if mask is None:
            valid = np.ones(values.shape, dtype=bool)
        else:
            valid = np.asarray(mask)
            if valid.dtype != bool or valid.shape != values.shape:
                raise ValueError("native mask must be boolean and match native values")
        lifted = np.zeros(values.shape[:-1] + (self.width,), dtype=values.dtype)
        lifted_mask = np.zeros(lifted.shape, dtype=bool)
        for source, target in enumerate(self.native_to_80):
            lifted[..., target] = values[..., source]
            lifted_mask[..., target] = valid[..., source]
        lifted[~lifted_mask] = 0
        return lifted, lifted_mask

    def lower(self, values80):
        """Extract native values from ``[..., 80]`` in the source's original order."""
        import numpy as np

        values = np.asarray(values80)
        if values.ndim == 0 or values.shape[-1] != self.width:
            raise ValueError(f"{self.name} expects 80D values, got {values.shape}")
        native = np.empty(values.shape[:-1] + (self.native_dim,), dtype=values.dtype)
        for source, target in enumerate(self.native_to_80):
            native[..., source] = values[..., target]
        return native

    def lift_stats(self, stats):
        """Lift native q01/q99 statistics while preserving metadata and source identity."""
        if not isinstance(stats, dict):
            raise ValueError("normalization statistics must be a mapping")
        result = dict(stats)
        for kind in ("state", "action"):
            if not isinstance(stats.get(kind), dict):
                raise ValueError(f"normalization statistics require {kind}")
            section = dict(stats[kind])
            low, high = section.get("q01"), section.get("q99")
            if not isinstance(low, (list, tuple)) or not isinstance(high, (list, tuple)):
                raise ValueError(f"{kind} q01/q99 must be native lists")
            if len(low) != self.native_dim or len(high) != self.native_dim:
                raise ValueError(f"{kind} statistics width must be {self.native_dim}")
            lifted_low = [0.0] * self.width
            lifted_high = [0.0] * self.width
            for source, target in enumerate(self.native_to_80):
                lifted_low[target] = low[source]
                lifted_high[target] = high[source]
            section["q01"], section["q99"] = lifted_low, lifted_high
            result[kind] = section
        return result


def get_slot_map(name):
    """Return a registered map by name."""
    try:
        slots = SLOT_MAPS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown embodiment slot_map: {name!r}; expected one of {sorted(SLOT_MAPS)}") from exc
    return SlotMap(name, slots)
