"""Select the bundled inference transforms without a training loader or process group."""
import importlib
import os
import sys
from pathlib import Path


def root(settings, check=None, recipe_purpose=None):
    selected = Path(settings["project_root"]).expanduser().resolve(strict=True)
    if not (selected / "data_engine/loading/__init__.py").is_file():
        raise ValueError(f"Missing bundled inference transforms: {selected}")
    return selected, {"mode": "bundled_inference", "root": str(selected)}


def import_delivery(root):
    root = Path(root).expanduser().resolve(strict=True)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    existing = sys.modules.get("data_engine")
    if existing is not None and not Path(existing.__file__).resolve().is_relative_to(root):
        raise ValueError(f"Wrong data_engine already imported from {existing.__file__}; start a fresh process")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    api = importlib.import_module("data_engine.loading")
    if not Path(api.__file__).resolve().is_relative_to(root):
        raise ValueError(f"Wrong inference transforms imported: {api.__file__}")
    return api


def api(settings):
    selected, _ = root(settings)
    return import_delivery(selected)
