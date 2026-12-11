"""Load the frozen YAML configs in configs/ (System Specification Sections 4-6)."""

from pathlib import Path
from typing import Any, Dict

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


def load_config(name: str) -> Dict[str, Any]:
    """Load configs/{name}.yaml, e.g. load_config("architecture")."""
    path = CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"no such config: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
