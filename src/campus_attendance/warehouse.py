"""SQLite warehouse and cutoff-safe student-level aggregation (Unit 1, Session 4)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

from .config import Config, load_config
from .logging_utils import get_logger

LOGGER = get_logger(__name__)

TABLES = ["students", "courses", "attendance_events", "lms_sessions", "counseling_notes", "exam_marks"]

# The cutoff filter lives INSIDE the SQL. A downstream analyst cannot
# accidentally leak the 30-day label window into the feature table.
STUDENT_BASE_SQL = """
WITH att AS (
    SELECT * FROM attendance_events
    WHERE date(class_date) <= date(:cutoff)
), lms AS (
    SELECT * FROM lms_sessions
    WHERE date(started_at) <= date(:cutoff)
), notes AS (
    SELECT * FROM counseling_notes
    WHERE date(created_at) <= date(:cutoff)
), marks AS (
    SELECT * FROM exam_marks
    WHERE date(exam_date) <= date(:cutoff)
), att_agg AS (
    SELECT
        student_id,
        COUNT(*) AS classes_total,
        SUM(CASE WHEN status != 'Absent' THEN 1 ELSE 0 END) AS classes_attended,
        SUM(CASE WHEN status = 'Absent' THEN 1 ELSE 0 END) AS absences_total,
        SUM(CASE WHEN status = 'Late' THEN 1 ELSE 0 END) AS late_total,
        SUM(CASE WHEN date(class_date) >= date(:cutoff, '-30 days') THEN 1 ELSE 0 END) AS classes_30d,
        SUM(CASE WHEN date(class_date) >= date(:cutoff, '-60 days') THEN 1 ELSE 0 END) AS classes_60d,
        SUM(CASE WHEN date(class_date) >= date(:cutoff, '-90 days') THEN 1 ELSE 0 END) AS classes_90d,
        SUM(CASE WHEN date(class_date) >= date(:cutoff, '-180 days') THEN 1 ELSE 0 END) AS classes_180d,
        MIN(date(class_date)) AS first_class_date,
        MAX(date(class_date)) AS last_class_date
    FROM att GROUP BY student_id
), att_recent AS (
    SELECT
        student_id,
        SUM(CASE WHEN status != 'Absent' THEN 1 ELSE 0 END) AS attended_30d,
        SUM(CASE WHEN date(class_date) >= date(:cutoff, '-60 days')
                  AND date(class_date) < date(:cutoff, '-30 days')
                  AND status != 'Absent' THEN 1 ELSE 0 END) AS attended_prev_30d,
        SUM(CASE WHEN date(class_date) >= date(:cutoff, '-90 days')
                  AND date(class_date) < date(:cutoff, '-60 days')
                  AND status != 'Absent' THEN 1 ELSE 0 END) AS attended_90d_to_60d,
        SUM(CASE WHEN date(class_date) >= date(:cutoff, '-180 days')
                  AND date(class_date) < date(:cutoff, '-90 days')
                  AND status != 'Absent' THEN 1 ELSE 0 END) AS attended_180d_to_90d
    FROM att GROUP BY student_id
), lms_agg AS (
    SELECT
        student_id,
        COUNT(*) AS lms_sessions_total,
        SUM(study_minutes) AS study_minutes_total,
        AVG(quiz_score) AS avg_quiz_score,
        MAX(date(started_at)) AS last_lms_date
    FROM lms GROUP BY student_id
), notes_agg AS (
    SELECT
        student_id,
        COUNT(*) AS notes_total,
        AVG(sentiment_score) AS avg_sentiment,
        AVG(resolution_hours) AS avg_resolution_hours,
        MAX(date(created_at)) AS last_note_date
    FROM notes GROUP BY student_id
), marks_agg AS (
    SELECT
        student_id,
        COUNT(*) AS exams_total,
        AVG(marks) AS avg_marks,
        MIN(marks) AS min_marks
    FROM marks GROUP BY student_id
)
SELECT
    s.student_id,
    s.first_name,
    s.last_name,
    s.email,
    s.enrollment_date,
    s.program,
    s.year_of_study,
    s.hostel_resident,
    s.commute_km,
    s.prior_gpa,
    s.scholarship,
    s.guardian_education,
    s.final_attendance_rate,
    s.disciplinary_action,
    s.withdrawal_status,
    s.advisor_outcome,
    COALESCE(a.classes_total, 0) AS classes_total,
    COALESCE(a.classes_attended, 0) AS classes_attended,
    COALESCE(a.absences_total, 0) AS absences_total,
    COALESCE(a.late_total, 0) AS late_total,
    COALESCE(a.classes_30d, 0) AS classes_30d,
    COALESCE(a.classes_60d, 0) AS classes_60d,
    COALESCE(a.classes_90d, 0) AS classes_90d,
    COALESCE(a.classes_180d, 0) AS classes_180d,
    a.first_class_date,
    a.last_class_date,
    COALESCE(r.attended_30d, 0) AS attended_30d,
    COALESCE(r.attended_prev_30d, 0) AS attended_prev_30d,
    COALESCE(r.attended_90d_to_60d, 0) AS attended_90d_to_60d,
    COALESCE(r.attended_180d_to_90d, 0) AS attended_180d_to_90d,
    COALESCE(l.lms_sessions_total, 0) AS lms_sessions_total,
    COALESCE(l.study_minutes_total, 0) AS study_minutes_total,
    l.avg_quiz_score,
    l.last_lms_date,
    COALESCE(n.notes_total, 0) AS notes_total,
    n.avg_sentiment,
    n.avg_resolution_hours,
    n.last_note_date,
    COALESCE(m.exams_total, 0) AS exams_total,
    m.avg_marks,
    m.min_marks
FROM students s
LEFT JOIN att_agg a ON a.student_id = s.student_id
LEFT JOIN att_recent r ON r.student_id = s.student_id
LEFT JOIN lms_agg l ON l.student_id = s.student_id
LEFT JOIN notes_agg n ON n.student_id = s.student_id
LEFT JOIN marks_agg m ON m.student_id = s.student_id
"""


def write_warehouse(tables: dict[str, pd.DataFrame], cfg: Config | None = None) -> Path:
    """Write cleaned tables into a local SQLite warehouse."""
    cfg = cfg or load_config()
    target = cfg.path("warehouse", create=True)
    engine = create_engine(f"sqlite:///{target}")
    with engine.begin() as connection:
        for name in TABLES:
            tables[name].to_sql(name, connection, if_exists="replace", index=False)
    LOGGER.info("warehouse written: %s (%d tables)", target.name, len(TABLES))
    return target


def build_student_base(cfg: Config | None = None, *, warehouse_path: str | Path | None = None) -> pd.DataFrame:
    """Materialise the cutoff-filtered student-level analysis table."""
    cfg = cfg or load_config()
    path = Path(warehouse_path) if warehouse_path else cfg.path("warehouse")
    engine = create_engine(f"sqlite:///{path}")
    params = {
        "cutoff": str(cfg.cutoff_date),
        "threshold": float(cfg.get("project.attendance_threshold", 0.75)),
    }
    with engine.connect() as connection:
        frame = pd.read_sql(text(STUDENT_BASE_SQL), connection, params=params)
    for column in ("enrollment_date", "first_class_date", "last_class_date", "last_lms_date", "last_note_date"):
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], errors="coerce")
    LOGGER.info("student base built: %d rows x %d columns", len(frame), frame.shape[1])
    return frame


def warehouse_inventory(path: str | Path, cfg: Config | None = None) -> pd.DataFrame:
    """Return table row counts for the evidence report."""
    engine = create_engine(f"sqlite:///{Path(path)}")
    rows = []
    with engine.connect() as connection:
        for table in TABLES:
            count = connection.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()
            rows.append({"table": table, "rows": int(count)})
    return pd.DataFrame(rows)
