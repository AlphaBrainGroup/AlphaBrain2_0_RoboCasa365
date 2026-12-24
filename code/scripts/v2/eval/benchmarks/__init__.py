"""Discover paired benchmark/embodiment modules without importing simulators."""

import importlib
from pkgutil import iter_modules

from scripts.v2.eval import embodiments


def names():
    def modules(paths):
        return {entry.name for entry in iter_modules(paths)
                if not entry.ispkg and entry.name.isidentifier() and not entry.name.startswith("_")}

    return sorted(modules(__path__) & modules(embodiments.__path__))


def _load(package, name):
    if name not in names():
        raise ValueError(f"Unknown benchmark {name!r}; available: {', '.join(names())}")
    return importlib.import_module(f"{package}.{name}")


def load(name):
    return _load(__name__, name)


def load_embodiment(name):
    return _load(embodiments.__name__, name)
