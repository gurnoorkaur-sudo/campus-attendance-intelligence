"""File and REST acquisition for the campus extracts (Unit 1, Sessions 3-4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .config import Config, load_config
from .logging_utils import get_logger

LOGGER = get_logger(__name__)

CSV_FILES = {
    "students": "students.csv",
    "courses": "courses.csv",
    "attendance_events": "attendance_events.csv",
    "counseling_notes": "counseling_notes.csv",
    "exam_marks": "exam_marks.csv",
}
DTYPE_HINTS: dict[str, dict[str, str]] = {
    "students": {"student_id": "string", "first_name": "string", "last_name": "string", "email": "string"},
    "courses": {"course_id": "string", "department": "string", "instructor": "string"},
    "attendance_events": {"student_id": "string", "course_id": "string", "status": "string"},
    "counseling_notes": {"note_id": "string", "student_id": "string", "category": "string", "notes": "string"},
    "exam_marks": {"exam_id": "string", "student_id": "string", "course_id": "string"},
}


def load_csv_tables(cfg: Config | None = None, raw_dir: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """Load every CSV extract with explicit dtype hints."""
    cfg = cfg or load_config()
    directory = Path(raw_dir) if raw_dir else cfg.path("raw")
    tables: dict[str, pd.DataFrame] = {}
    for name, filename in CSV_FILES.items():
        path = directory / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing raw extract: {path}. Run the generate stage first.")
        tables[name] = pd.read_csv(path, dtype=DTYPE_HINTS.get(name))
        LOGGER.info("loaded %-18s %6d rows", name, len(tables[name]))
    return tables


def load_sessions_file(cfg: Config | None = None, path: str | Path | None = None) -> list[dict[str, Any]]:
    """Read the nested JSON session log from disk."""
    cfg = cfg or load_config()
    target = Path(path) if path else cfg.path("raw") / "web_sessions.json"
    records = json.loads(target.read_text(encoding="utf-8"))
    LOGGER.info("loaded %d nested LMS session records", len(records))
    return records


def flatten_sessions(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Flatten nested ``student``/``device``/``events[]`` objects into a tidy frame.

    A private ``_row`` key preserves duplicated session IDs so the validation
    contract can still detect them after flattening.
    """
    tagged = []
    for row_number, record in enumerate(records):
        item = dict(record)
        item["_row"] = row_number
        tagged.append(item)
    if not tagged:
        return pd.DataFrame(
            columns=[
                "session_id", "student_id", "program_raw", "device_type", "browser",
                "started_at", "quiz_score", "event_count", "study_minutes",
            ]
        )

    long = pd.json_normalize(
        tagged,
        record_path="events",
        meta=[
            "_row", "session_id", ["student", "student_id"], ["student", "program"],
            ["device", "type"], ["device", "browser"], "started_at", "quiz_score",
        ],
        errors="ignore",
    )
    long = long.rename(
        columns={
            "student.student_id": "student_id",
            "student.program": "program_raw",
            "device.type": "device_type",
            "device.browser": "browser",
        }
    )
    grouped = long.groupby("_row", sort=True).agg(
        session_id=("session_id", "first"),
        student_id=("student_id", "first"),
        program_raw=("program_raw", "first"),
        device_type=("device_type", "first"),
        browser=("browser", "first"),
        started_at=("started_at", "first"),
        quiz_score=("quiz_score", "first"),
        event_count=("event_type", "size"),
        study_minutes=("minutes", "sum"),
    )
    return grouped.reset_index(drop=True)


def fetch_sessions_from_api(
    cfg: Config | None = None,
    *,
    page_size: int = 2000,
    timeout: float = 5.0,
) -> list[dict[str, Any]]:
    """Fetch all session records from the local mock REST API.

    The fallback to the local JSON dump keeps the pipeline reproducible when the
    API server is not running; the notebook reports which path was used.
    """
    cfg = cfg or load_config()
    endpoint = str(cfg.get("api.attendance_endpoint", "/api/v1/attendance"))
    host = str(cfg.get("api.host", "127.0.0.1"))
    port = int(cfg.get("api.port", 8078))
    url = f"http://{host}:{port}{endpoint}"
    records: list[dict[str, Any]] = []
    try:
        page = 1
        while True:
            response = requests.get(url, params={"page": page, "size": page_size}, timeout=timeout)
            response.raise_for_status()
            payload = response.json()
            batch = payload.get("records", [])
            records.extend(batch)
            if not batch or not payload.get("has_more", False):
                break
            page += 1
        LOGGER.info("fetched %d session records from %s", len(records), url)
        return records
    except (requests.RequestException, ValueError) as error:
        if not bool(cfg.get("api.allow_fallback", True)):
            raise
        LOGGER.warning("API unavailable (%s); using local JSON dump", error)
        return load_sessions_file(cfg)


def acquire_all(cfg: Config | None = None, *, use_api: bool = True) -> dict[str, pd.DataFrame]:
    """Return all six raw tables, including flattened LMS sessions."""
    cfg = cfg or load_config()
    tables = load_csv_tables(cfg)
    if use_api:
        records = fetch_sessions_from_api(cfg)
    else:
        records = load_sessions_file(cfg)
    tables["lms_sessions"] = flatten_sessions(records)
    LOGGER.info("acquired %d tables", len(tables))
    return tables
