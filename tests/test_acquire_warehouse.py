"""Nested REST flattening and the cutoff-safe student-level warehouse view."""

from __future__ import annotations

import gc
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine

from campus_attendance.acquire import flatten_sessions
from campus_attendance.config import Config
from campus_attendance.warehouse import TABLES, build_student_base


def _session_record(session_id: str, student_id: str, program: str, minutes: list[int], score: float) -> dict:
    return {
        "session_id": session_id,
        "student": {"student_id": student_id, "program": program},
        "device": {"type": "Mobile", "browser": "Chrome"},
        "started_at": "2025-01-15T10:30:00",
        "events": [
            {"event_type": "video_watch", "minutes": value} for value in minutes
        ],
        "quiz_score": score,
    }


def test_flatten_sessions_preserves_duplicate_session_ids() -> None:
    records = [
        _session_record("SES000001", "STU00001", "Business", [10, 5], 80.0),
        # The API replayed the same session id for a different student.
        _session_record("SES000001", "STU00002", "Arts", [7], 60.0),
    ]

    flat = flatten_sessions(records)

    assert len(flat) == 2, "one tidy row per raw record, not per nested event"
    assert flat["session_id"].tolist() == ["SES000001", "SES000001"]
    assert flat["student_id"].tolist() == ["STU00001", "STU00002"]
    assert flat["program_raw"].tolist() == ["Business", "Arts"]
    assert flat["device_type"].tolist() == ["Mobile", "Mobile"]
    assert flat["browser"].tolist() == ["Chrome", "Chrome"]
    assert flat["event_count"].tolist() == [2, 1]
    assert flat["study_minutes"].tolist() == [15, 7]
    assert "_row" not in flat.columns


def test_flatten_sessions_handles_empty_payload() -> None:
    flat = flatten_sessions([])
    assert flat.empty
    assert {"session_id", "student_id", "study_minutes"}.issubset(flat.columns)


def test_build_student_base_is_one_row_per_student_and_cutoff_safe(
    tmp_path: Path,
    small_cleaned_tables,
    cfg: Config,
    config_yaml_data: dict,
) -> None:
    cleaned, _ = small_cleaned_tables
    temp_cfg = Config(data=config_yaml_data, root=tmp_path)
    db_path = temp_cfg.path("warehouse", create=True)

    engine = create_engine(f"sqlite:///{db_path}")
    try:
        with engine.begin() as connection:
            for name in TABLES:
                cleaned[name].to_sql(name, connection, if_exists="replace", index=False)
    finally:
        engine.dispose()

    base = build_student_base(temp_cfg, warehouse_path=db_path)

    assert len(base) == len(cleaned["students"])
    assert base["student_id"].is_unique

    cutoff = pd.Timestamp(cfg.cutoff_date)
    date_columns = [
        "enrollment_date",
        "first_class_date",
        "last_class_date",
        "last_lms_date",
        "last_note_date",
    ]
    for column in date_columns:
        values = pd.to_datetime(base[column], errors="coerce")
        assert not values.isna().all(), f"{column} should contain parsed dates"
        assert values.max() <= cutoff, f"{column} leaks records after {cutoff.date()}"

    gc.collect()  # release SQLite handles before pytest removes the temp directory
