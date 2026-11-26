"""Shared helpers: config loading and path utilities."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path="configs/default.yaml"):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(cfg_path_value):
    """Resolve a path from the config relative to the project root."""
    p = Path(cfg_path_value)
    return p if p.is_absolute() else ROOT / p
