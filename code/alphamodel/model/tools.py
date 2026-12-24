# Adapted from starVLA `starVLA/model/tools.py` (MIT License, Copyright (c) StarVLA Team).
# Kept only the framework registry; duplicate keys now raise instead of being silently overwritten.
"""Framework registry: maps `cfg.framework.name` to a framework class."""


class Registry:
    """Name-to-class table filled by the `register` decorator."""

    def __init__(self, name: str) -> None:
        self.name = name
        self._registry: dict[str, type] = {}

    def register(self, key: str):
        """Decorator that registers a class under `key`."""

        def decorator(cls: type) -> type:
            if key in self._registry:
                raise KeyError(f"{key!r} is already registered in {self.name}")
            self._registry[key] = cls
            return cls

        return decorator

    def __getitem__(self, key: str) -> type:
        if key not in self._registry:
            raise KeyError(f"{key!r} is not registered in {self.name}; available: {sorted(self._registry)}")
        return self._registry[key]


FRAMEWORK_REGISTRY = Registry("frameworks")
