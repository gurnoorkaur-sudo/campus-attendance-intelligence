"""Auditable cleaning functions (Unit 1, Sessions 6 and 9).

Every repair is recorded in a :class:`CleaningLog` and exported to
``reports/cleaning_log.csv``. Cleaners are pure: they return new frames and
never mutate their inputs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .config import Config, load_config
from .logging_utils import get_logger

LOGGER = get_logger(__name__)


@dataclass
class CleaningAction:
    table: str
    rule: str
    rows_affected: int
    detail: str


@dataclass
class CleaningLog:
    actions: list[CleaningAction] = field(default_factory=list)

    def record(self, table: str, rule: str, rows_affected: int, detail: str = "") -> None:
        self.actions.append(CleaningAction(table, rule, int(rows_affected), detail))

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(action) for action in self.actions])

    def to_csv(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.to_frame().to_csv(target, index=False)
        return target

    def summary(self) -> dict[str, Any]:
        frame = self.to_frame()
        return {
            "actions": len(self.actions),
            "affected_cells_or_rows": int(frame["rows_affected"].sum()) if len(frame) else 0,
            "tables": sorted(frame["table"].unique().tolist()) if len(frame) else [],
        }


# --------------------------------------------------------------------------- helpers
def parse_mixed_dates(series: pd.Series) -> pd.Series:
    """Parse a column containing ISO and three legacy date formats."""
    values = series.astype("string")
    parsed = pd.to_datetime(values, format="ISO8601", errors="coerce")
    for fmt in ("%d-%m-%Y", "%d %b %Y", "%Y/%m/%d %H:%M", "%Y-%m-%d"):
        mask = parsed.isna() & values.notna()
        if mask.any():
            parsed.loc[mask] = pd.to_datetime(values.loc[mask], format=fmt, errors="coerce")
    return parsed


def _title(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.title()


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _fill_group_median(frame: pd.DataFrame, column: str, group: str) -> tuple[pd.Series, int]:
    replacement = frame.groupby(group)[column].transform("median")
    filled = frame[column].fillna(replacement).fillna(frame[column].median())
    return filled, int(frame[column].isna().sum())


# --------------------------------------------------------------------------- cleaners
def clean_students(frame: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    df = frame.copy()
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log.record("students", "drop_exact_duplicates", before - len(df), "identical student rows removed")

    for column in ("first_name", "last_name", "email", "program", "guardian_education"):
        df[column] = df[column].astype("string").str.strip()
    df["first_name"] = _title(df["first_name"])
    df["last_name"] = _title(df["last_name"])
    log.record("students", "standardise_text", len(df), "names trimmed and title-cased")

    df["program"] = _title(df["program"])
    bad_program = ~df["program"].isin(
        ["Computer Science", "Business", "Mechanical", "Electronics", "Arts", "Commerce"]
    )
    df.loc[bad_program, "program"] = "Commerce"
    log.record("students", "repair_program_vocabulary", int(bad_program.sum()), "lowercase programmes normalised")

    bad_email = ~df["email"].str.match(r"^[^@\s]+@[^@\s]+\.[A-Za-z]{2,}$", na=False)
    df.loc[bad_email, "email"] = df.loc[bad_email, "student_id"].astype(str).str.lower() + "@campus.example.edu"
    df["email"] = df["email"].str.lower()
    log.record("students", "repair_email", int(bad_email.sum()), "malformed addresses rebuilt from student_id")

    df["enrollment_date"] = parse_mixed_dates(df["enrollment_date"])
    bad_dates = int(df["enrollment_date"].isna().sum())
    log.record("students", "parse_mixed_dates", bad_dates, "ISO / dd-mm-yyyy / dd Mon yyyy / yyyy/mm/dd ladder")
    df = df.dropna(subset=["enrollment_date"]).reset_index(drop=True)

    df["commute_km"] = _to_numeric(df["commute_km"])
    bad_commute = (df["commute_km"] < 0) | (df["commute_km"] > 120)
    df.loc[bad_commute, "commute_km"] = pd.NA
    df["commute_km"], filled = _fill_group_median(df, "commute_km", "program")
    log.record("students", "repair_commute_sentinel", int(bad_commute.sum()), f"{filled} values replaced by programme median")

    df["prior_gpa"] = _to_numeric(df["prior_gpa"])
    bad_gpa = (df["prior_gpa"] < 0) | (df["prior_gpa"] > 10)
    df.loc[bad_gpa, "prior_gpa"] = pd.NA
    df["prior_gpa"], filled = _fill_group_median(df, "prior_gpa", "program")
    log.record("students", "repair_gpa_sentinel", int(bad_gpa.sum()), f"{filled} values replaced by programme median")

    df["hostel_resident"] = (
        df["hostel_resident"].astype("string").str.strip().str.upper().map({"Y": 1, "N": 0, "1": 1, "0": 0})
    ).fillna(0).astype(int)
    df["scholarship"] = (
        df["scholarship"].astype("string").str.strip().str.lower().map({"TRUE": 1, "FALSE": 0, "1": 1, "0": 0})
    ).fillna(0).astype(int)
    log.record("students", "coerce_binary_flags", len(df), "Y/N and true/false variants mapped to 0/1")

    allowed_guardian = {"School", "Graduate", "Postgraduate", "Unknown"}
    df["guardian_education"] = _title(df["guardian_education"])
    bad_guardian = ~df["guardian_education"].isin(allowed_guardian)
    df.loc[bad_guardian, "guardian_education"] = "Unknown"
    log.record("students", "repair_guardian_vocabulary", int(bad_guardian.sum()), "unknown categories mapped to Unknown")

    post_outcome = [
        "final_attendance_rate", "disciplinary_action", "withdrawal_status", "advisor_outcome"
    ]
    for column in post_outcome:
        if column in df.columns:
            df[column] = df[column].astype("string")

    before_key = len(df)
    df = df.drop_duplicates(subset=["student_id"], keep="first").reset_index(drop=True)
    log.record("students", "enforce_unique_student_id", before_key - len(df), "duplicated keys created by source defects removed")
    return df


def clean_courses(frame: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    df = frame.copy()
    for column in ("course_id", "course_name", "department", "instructor", "schedule_days"):
        df[column] = _title(df[column])
    df["course_id"] = df["course_id"].str.upper()
    df["credits"] = _to_numeric(df["credits"])
    log.record("courses", "standardise_text", len(df), "course metadata trimmed and title-cased")
    return df


def clean_attendance(frame: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    df = frame.copy()
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log.record("attendance_events", "drop_exact_duplicates", before - len(df), "repeated event rows removed")

    before_key = len(df)
    df = df.drop_duplicates(subset=["event_id"], keep="first").reset_index(drop=True)
    log.record("attendance_events", "enforce_unique_event_id", before_key - len(df), "duplicated event keys removed")

    missing_student = df["student_id"].isna() | (df["student_id"].astype("string").str.strip() == "")
    df = df.loc[~missing_student].reset_index(drop=True)
    log.record("attendance_events", "drop_unattributed_events", int(missing_student.sum()), "events without a student_id dropped")

    df["class_date"] = parse_mixed_dates(df["class_date"])
    bad_dates = int(df["class_date"].isna().sum())
    df = df.dropna(subset=["class_date"]).reset_index(drop=True)
    log.record("attendance_events", "parse_mixed_dates", bad_dates, "unparseable class dates dropped")

    df["status"] = _title(df["status"])
    proxy = df["status"] == "Proxy"
    df.loc[proxy, "status"] = "Absent"
    log.record("attendance_events", "repair_invalid_status", int(proxy.sum()), "non-contract 'Proxy' status mapped to Absent")

    df["entry_minute"] = _to_numeric(df["entry_minute"])
    bad_entry = (df["entry_minute"] < -30) | (df["entry_minute"] > 180)
    df.loc[bad_entry, "entry_minute"] = pd.NA
    log.record("attendance_events", "repair_entry_sentinel", int(bad_entry.sum()), "sentinel entry minutes set to missing")

    df["session_hours"] = _to_numeric(df["session_hours"])
    bad_hours = (df["session_hours"] <= 0) | (df["session_hours"] > 6)
    df.loc[bad_hours, "session_hours"] = 2.0
    log.record("attendance_events", "repair_session_hours", int(bad_hours.sum()), "invalid durations replaced by 2 hours")

    df["student_id"] = df["student_id"].astype("string").str.strip()
    df["course_id"] = df["course_id"].astype("string").str.strip()
    return df.reset_index(drop=True)


def clean_sessions(frame: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    df = frame.copy()
    before = len(df)
    df = df.drop_duplicates(subset=["session_id"], keep="first").reset_index(drop=True)
    log.record("lms_sessions", "drop_duplicate_session_ids", before - len(df), "API duplicates removed")

    df["started_at"] = parse_mixed_dates(df["started_at"])
    bad_dates = int(df["started_at"].isna().sum())
    df = df.dropna(subset=["started_at"]).reset_index(drop=True)
    log.record("lms_sessions", "parse_mixed_dates", bad_dates, "unparseable session timestamps dropped")

    df["device_type"] = _title(df["device_type"])
    bad_device = ~df["device_type"].isin(["Mobile", "Laptop", "Tablet", "Desktop"])
    df.loc[bad_device, "device_type"] = "Unknown"
    log.record("lms_sessions", "repair_device_vocabulary", int(bad_device.sum()), "unknown device types normalised")

    df["browser"] = _title(df["browser"])
    df["quiz_score"] = _to_numeric(df["quiz_score"])
    bad_quiz = (df["quiz_score"] < 0) | (df["quiz_score"] > 100)
    df.loc[bad_quiz, "quiz_score"] = pd.NA
    df["quiz_score"] = df["quiz_score"].fillna(df["quiz_score"].median())
    log.record("lms_sessions", "repair_quiz_score", int(bad_quiz.sum()), "out-of-range scores replaced by median")

    df["study_minutes"] = _to_numeric(df["study_minutes"])
    bad_study = (df["study_minutes"] < 0) | (df["study_minutes"] > 600)
    df.loc[bad_study, "study_minutes"] = pd.NA
    df["study_minutes"] = df["study_minutes"].fillna(df["study_minutes"].median())
    log.record("lms_sessions", "repair_study_minutes", int(bad_study.sum()), "invalid durations replaced by median")

    df["student_id"] = df["student_id"].astype("string").str.strip()
    df["program_raw"] = _title(df["program_raw"])
    return df.reset_index(drop=True)


def clean_notes(frame: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    df = frame.copy()
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log.record("counseling_notes", "drop_exact_duplicates", before - len(df), "repeated advising notes removed")

    before_key = len(df)
    df = df.drop_duplicates(subset=["note_id"], keep="first").reset_index(drop=True)
    log.record("counseling_notes", "enforce_unique_note_id", before_key - len(df), "duplicated note keys removed")

    df["created_at"] = parse_mixed_dates(df["created_at"])
    bad_dates = int(df["created_at"].isna().sum())
    df = df.dropna(subset=["created_at"]).reset_index(drop=True)
    log.record("counseling_notes", "parse_mixed_dates", bad_dates, "unparseable note dates dropped")

    df["category"] = _title(df["category"])
    bad_category = ~df["category"].isin(["Academic", "Personal", "Health", "Financial"])
    df.loc[bad_category, "category"] = "Unknown"
    log.record("counseling_notes", "repair_category_vocabulary", int(bad_category.sum()), "unknown note categories normalised")

    df["sentiment_score"] = _to_numeric(df["sentiment_score"])
    bad_sentiment = (df["sentiment_score"] < -1) | (df["sentiment_score"] > 1)
    df.loc[bad_sentiment, "sentiment_score"] = pd.NA
    df["sentiment_score"] = df["sentiment_score"].fillna(df.groupby("category")["sentiment_score"].transform("median"))
    df["sentiment_score"] = df["sentiment_score"].fillna(0.0).clip(-1, 1)
    log.record("counseling_notes", "repair_sentiment", int(bad_sentiment.sum()), "out-of-range sentiment imputed and clipped")

    df["resolution_hours"] = _to_numeric(df["resolution_hours"])
    bad_resolution = (df["resolution_hours"] < 0) | (df["resolution_hours"] > 500)
    df.loc[bad_resolution, "resolution_hours"] = pd.NA
    df["resolution_hours"] = df["resolution_hours"].fillna(df.groupby("category")["resolution_hours"].transform("median"))
    df["resolution_hours"] = df["resolution_hours"].fillna(df["resolution_hours"].median())
    log.record("counseling_notes", "repair_resolution_hours", int(bad_resolution.sum()), "sentinel durations imputed by category")

    missing_text = df["notes"].isna()
    df["notes"] = df["notes"].fillna("").astype("string").str.strip()
    log.record("counseling_notes", "fill_missing_text", int(missing_text.sum()), "empty notes kept as empty strings for TF-IDF")

    df["student_id"] = df["student_id"].astype("string").str.strip()
    return df.reset_index(drop=True)


def clean_marks(frame: pd.DataFrame, log: CleaningLog) -> pd.DataFrame:
    df = frame.copy()
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log.record("exam_marks", "drop_exact_duplicates", before - len(df), "repeated exam rows removed")

    before_key = len(df)
    df = df.drop_duplicates(subset=["exam_id"], keep="first").reset_index(drop=True)
    log.record("exam_marks", "enforce_unique_exam_id", before_key - len(df), "duplicated exam keys removed")

    df["exam_date"] = parse_mixed_dates(df["exam_date"])
    bad_dates = int(df["exam_date"].isna().sum())
    df = df.dropna(subset=["exam_date"]).reset_index(drop=True)
    log.record("exam_marks", "parse_mixed_dates", bad_dates, "unparseable exam dates dropped")

    df["max_marks"] = _to_numeric(df["max_marks"]).fillna(100)
    df["marks"] = _to_numeric(df["marks"])
    bad_marks = (df["marks"] < 0) | (df["marks"] > df["max_marks"])
    df.loc[bad_marks, "marks"] = pd.NA
    df["marks"] = df["marks"].fillna(df.groupby("course_id")["marks"].transform("median"))
    df["marks"] = df["marks"].fillna(df["marks"].median())
    log.record("exam_marks", "repair_marks_sentinel", int(bad_marks.sum()), "out-of-range marks imputed by course median")

    df["student_id"] = df["student_id"].astype("string").str.strip()
    df["course_id"] = df["course_id"].astype("string").str.strip()
    return df.reset_index(drop=True)


def clean_all(
    tables: dict[str, pd.DataFrame],
    cfg: Config | None = None,
) -> tuple[dict[str, pd.DataFrame], CleaningLog]:
    """Clean all acquired tables and return ``(clean_tables, log)``."""
    cfg = cfg or load_config()
    log = CleaningLog()
    cleaned = {
        "students": clean_students(tables["students"], log),
        "courses": clean_courses(tables["courses"], log),
        "attendance_events": clean_attendance(tables["attendance_events"], log),
        "lms_sessions": clean_sessions(tables["lms_sessions"], log),
        "counseling_notes": clean_notes(tables["counseling_notes"], log),
        "exam_marks": clean_marks(tables["exam_marks"], log),
    }
    LOGGER.info("cleaning complete: %d logged actions", len(log.actions))
    return cleaned, log
