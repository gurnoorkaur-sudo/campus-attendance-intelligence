"""Shared fixtures for the focused campus-attendance test suite.

Every generated file is written under pytest's ``tmp_path`` / ``tmp_path_factory``
directories; the committed ``data/raw`` extracts are never modified.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from campus_attendance.acquire import flatten_sessions, load_csv_tables, load_sessions_file
from campus_attendance.clean import clean_all
from campus_attendance.config import Config, load_config
from campus_attendance.generate_data import generate

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_YAML_PATH = PROJECT_ROOT / "conf" / "config.yaml"
SCHEMA_PATH = PROJECT_ROOT / "conf" / "schema.yaml"


@pytest.fixture(scope="session")
def cfg() -> Config:
    return load_config()


@pytest.fixture(scope="session")
def schema_path() -> Path:
    return SCHEMA_PATH


@pytest.fixture(scope="session")
def config_yaml_data() -> dict:
    """Raw YAML mapping, used to build configs rooted in temporary directories."""
    return yaml.safe_load(CONFIG_YAML_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def validation_params(cfg: Config) -> dict:
    """Parameters referenced by the ``@cutoff``/``@launch``/``@horizon`` rules."""
    horizon = pd.Timestamp(cfg.cutoff_date) + pd.Timedelta(
        days=int(cfg.get("project.label_window_days", 30))
    )
    return {
        "cutoff": cfg.cutoff_date,
        "launch": cfg.get("project.launch_date"),
        "horizon": str(horizon),
    }


@pytest.fixture(scope="session")
def small_raw_tables(tmp_path_factory: pytest.TempPathFactory, cfg: Config):
    """Generate one small raw extract and acquire all six tables in a temp dir."""
    raw_dir = tmp_path_factory.mktemp("small_raw")
    paths = generate(cfg, n_students=150, output_dir=raw_dir)
    tables = load_csv_tables(cfg, raw_dir=raw_dir)
    tables["lms_sessions"] = flatten_sessions(
        load_sessions_file(cfg, path=paths["web_sessions"])
    )
    return paths, tables


@pytest.fixture(scope="session")
def small_cleaned_tables(small_raw_tables, cfg: Config):
    """Clean the small generated extract once and share it across tests."""
    _, tables = small_raw_tables
    cleaned, log = clean_all(tables, cfg)
    return cleaned, log
