"""The YAML contract drives the whole pipeline; verify the headline values."""

from __future__ import annotations

from campus_attendance.config import Config


def test_config_loads_expected_cutoff_seed_target_and_threshold(cfg: Config) -> None:
    assert cfg.cutoff_date == "2025-03-31"
    assert cfg.seed == 42
    assert cfg.target == "at_risk"
    assert cfg.get("project.attendance_threshold") == 0.75
    assert cfg.get("project.label_window_days") == 30
