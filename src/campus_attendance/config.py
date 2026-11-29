"""Configuration loading and path resolution.

A single YAML file (``conf/config.yaml``) drives every stage of the pipeline so
that runs are reproducible and nothing is hard-coded inside notebooks.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import yaml

# ``src/campus_attendance/config.py`` -> parents[2] is the repository root.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "conf" / "config.yaml"


class ConfigError(RuntimeError):
    """Raised when the configuration file is missing or malformed."""


@dataclass(frozen=True)
class Config:
    """Thin, read-only wrapper around the parsed YAML document."""

    data: dict[str, Any]
    root: Path = PROJECT_ROOT

    # -- generic access ----------------------------------------------------
    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def get(self, dotted_key: str, default: Any = None) -> Any:
        """Fetch ``a.b.c`` from the config, returning ``default`` if absent."""
        node: Any = self.data
        for part in dotted_key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, dotted_key: str) -> Any:
        value = self.get(dotted_key, _MISSING)
        if value is _MISSING:
            raise ConfigError(f"Missing required configuration key: {dotted_key!r}")
        return value

    # -- convenience accessors --------------------------------------------
    @property
    def seed(self) -> int:
        return int(self.require("project.seed"))

    @property
    def cutoff_date(self) -> str:
        return str(self.require("project.cutoff_date"))

    @property
    def target(self) -> str:
        return str(self.require("modeling.target"))

    @property
    def leakage_columns(self) -> list[str]:
        return list(self.get("modeling.leakage_columns", []))

    @property
    def id_columns(self) -> list[str]:
        return list(self.get("modeling.id_columns", []))

    def path(self, name: str, *, create: bool = False) -> Path:
        """Resolve a key from the ``paths`` section into an absolute path."""
        raw = self.require(f"paths.{name}")
        resolved = (self.root / str(raw)).resolve()
        if create:
            if resolved.suffix:  # looks like a file -> create its parent
                resolved.parent.mkdir(parents=True, exist_ok=True)
            else:
                resolved.mkdir(parents=True, exist_ok=True)
        return resolved

    def ensure_directories(self) -> None:
        for key in ("raw", "interim", "processed", "manifests", "reports", "figures", "models"):
            self.path(key, create=True)

    def as_dict(self) -> dict[str, Any]:
        return self.data


_MISSING = object()


@lru_cache(maxsize=4)
def load_config(path: str | Path | None = None) -> Config:
    """Load and cache the project configuration."""
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise ConfigError(
            f"Configuration file not found at {config_path}. "
            "Run commands from the repository root."
        )
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ConfigError("Configuration root must be a mapping.")
    cfg = Config(data=data)
    cfg.ensure_directories()
    return cfg


def missing_columns(frame_columns: Iterable[str], required: Iterable[str]) -> list[str]:
    """Return the required columns that are absent from ``frame_columns``."""
    present = set(frame_columns)
    return [column for column in required if column not in present]
