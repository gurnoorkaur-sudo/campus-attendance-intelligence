"""Generation determinism, seeded defects, and the cleaning/validation contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from campus_attendance.config import Config
from campus_attendance.generate_data import generate
from campus_attendance.validate import run_validation

LEGACY_DATE_PATTERNS = (
    r"^\d{2}-\d{2}-\d{4}$",
    r"^\d{2} [A-Z][a-z]{2} \d{4}$",
    r"^\d{4}/\d{2}/\d{2} \d{2}:\d{2}$",
)


def _sha256_files(directory: Path) -> dict[str, str]:
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(directory.iterdir())
        if path.is_file()
    }


def _has_legacy_dates(values: pd.Series) -> bool:
    text = values.astype(str)
    return any(text.str.match(pattern).any() for pattern in LEGACY_DATE_PATTERNS)


def test_generate_is_deterministic_for_same_seed(tmp_path: Path, cfg: Config) -> None:
    first_dir = tmp_path / "run_a"
    second_dir = tmp_path / "run_b"

    generate(cfg, n_students=60, output_dir=first_dir)
    generate(cfg, n_students=60, output_dir=second_dir)

    first_hashes = _sha256_files(first_dir)
    second_hashes = _sha256_files(second_dir)
    assert set(first_hashes) == {
        "students.csv",
        "courses.csv",
        "attendance_events.csv",
        "web_sessions.json",
        "counseling_notes.csv",
        "exam_marks.csv",
        "_ground_truth.csv",
    }
    assert first_hashes == second_hashes


def test_generated_raw_data_contains_seeded_defects(
    small_raw_tables, cfg: Config
) -> None:
    paths, tables = small_raw_tables
    students = tables["students"]
    attendance = tables["attendance_events"]
    marks = tables["exam_marks"]

    assert students["student_id"].duplicated().any(), "expected duplicated student keys"
    assert (~students["email"].astype(str).str.contains("@", regex=False)).any(), (
        "expected emails with the '@' stripped out"
    )
    assert _has_legacy_dates(students["enrollment_date"])
    assert (pd.to_numeric(students["commute_km"], errors="coerce") == 999).any()

    assert attendance["event_id"].duplicated().any(), "expected duplicated event keys"
    assert _has_legacy_dates(attendance["class_date"])
    assert (pd.to_numeric(attendance["entry_minute"], errors="coerce") == 999).any()
    assert (pd.to_numeric(attendance["session_hours"], errors="coerce") == -1).any()

    numeric_marks = pd.to_numeric(marks["marks"], errors="coerce")
    assert ((numeric_marks < 0) | (numeric_marks > 100)).any(), "expected marks sentinels"

    records = json.loads(paths["web_sessions"].read_text(encoding="utf-8"))
    session_ids = [record["session_id"] for record in records]
    assert len(session_ids) > len(set(session_ids)), "expected duplicated LMS session IDs"


def test_clean_all_repairs_defects_and_validation_has_zero_errors(
    small_raw_tables,
    small_cleaned_tables,
    cfg: Config,
    schema_path: Path,
    validation_params: dict,
) -> None:
    _, raw_tables = small_raw_tables
    cleaned, log = small_cleaned_tables

    raw_report = run_validation(raw_tables, schema_path, params=validation_params)
    assert raw_report.errors, "the seeded defects should break the raw contract"

    report = run_validation(cleaned, schema_path, params=validation_params)
    assert report.errors == [], [error.as_row() for error in report.errors]
    assert report.passed
    assert report.results, "schema rules should actually have been executed"

    students = cleaned["students"]
    attendance = cleaned["attendance_events"]
    assert students["student_id"].is_unique
    assert students["email"].str.match(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$").all()
    assert pd.api.types.is_datetime64_any_dtype(students["enrollment_date"])
    assert students["commute_km"].between(0, 120).all()

    assert attendance["event_id"].is_unique
    assert attendance["status"].isin(["Present", "Absent", "Late", "Excused"]).all()
    assert pd.api.types.is_datetime64_any_dtype(attendance["class_date"])
    assert attendance["entry_minute"].dropna().between(-30, 180).all()
    assert attendance["session_hours"].between(0.5, 6).all()

    assert log.actions, "every repair should be auditable"
