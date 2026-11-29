"""Feature matrix assembly and leakage-safe label construction (Unit 3)."""

from __future__ import annotations

import pandas as pd

from ..config import Config, load_config
from ..logging_utils import get_logger
from .aggregate import window_features
from .datetime_features import add_calendar_features
from .rfm import add_engagement_features

LOGGER = get_logger(__name__)

NUMERIC_FEATURES = [
    "prior_gpa", "classes_total", "classes_attended", "absences_total", "late_total",
    "classes_30d", "classes_60d", "classes_90d", "classes_180d",
    "attended_30d", "attended_prev_30d", "attended_90d_to_60d", "attended_180d_to_90d",
    "attendance_rate_total", "attendance_rate_30d", "attendance_rate_prev_30d",
    "attendance_rate_90d", "attendance_rate_180d", "recent_attendance_trend",
    "absence_rate_30d", "late_rate_total", "classes_per_month", "recency_days",
    "lms_sessions_total", "avg_quiz_score", "lms_sessions_per_month",
    "study_minutes_per_session", "days_since_last_lms",
    "notes_total", "avg_sentiment", "avg_resolution_hours", "notes_per_month",
    "days_since_last_note", "exams_total", "avg_marks", "min_marks", "marks_gap",
    "events_7d", "events_14d", "attendance_rate_7d", "max_consecutive_absences",
    "weekend_class_share", "unique_courses",
    "tenure_days", "enrollment_date_month", "enrollment_date_quarter",
    "enrollment_date_weekday", "enrollment_date_month_sin", "enrollment_date_month_cos",
]
SKEWED_FEATURES = [
    "commute_km", "study_minutes_total", "max_gap_days", "avg_gap_days",
    "mean_entry_minute", "max_entry_minute",
]
BINARY_FEATURES = ["hostel_resident", "scholarship", "enrollment_date_is_weekend"]
CATEGORICAL_FEATURES = ["program", "guardian_education", "email_domain"]
TEXT_FEATURE = "note_text"
ALL_FEATURES = list(
    dict.fromkeys(
        NUMERIC_FEATURES + SKEWED_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES + [TEXT_FEATURE]
    )
)


def compute_labels(events: pd.DataFrame, cfg: Config | None = None) -> pd.DataFrame:
    """Label students whose attendance in the 30 days after cutoff is below threshold."""
    cfg = cfg or load_config()
    cutoff = pd.Timestamp(cfg.cutoff_date)
    horizon = cutoff + pd.Timedelta(days=int(cfg.get("project.label_window_days", 30)))
    threshold = float(cfg.get("project.attendance_threshold", 0.75))
    values = events.copy()
    values["class_date"] = pd.to_datetime(values["class_date"], errors="coerce")
    future = values.loc[(values["class_date"] > cutoff) & (values["class_date"] <= horizon)]
    future = future.assign(attended=(future["status"] != "Absent").astype(int))
    grouped = future.groupby("student_id").agg(
        future_classes=("attended", "size"),
        future_attended=("attended", "sum"),
    )
    grouped["future_attendance_rate"] = (
        grouped["future_attended"] / grouped["future_classes"].replace(0, pd.NA)
    ).astype(float).fillna(0.0)
    target = str(cfg.target)
    grouped[target] = (grouped["future_attendance_rate"] < threshold).astype(int)
    return grouped.reset_index()[["student_id", "future_attendance_rate", target]]


def _note_texts(notes: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    values = notes.copy()
    values["created_at"] = pd.to_datetime(values["created_at"], errors="coerce")
    values = values.loc[values["created_at"] <= cutoff]
    texts = values.groupby("student_id")["notes"].apply(
        lambda series: " ".join(str(value) for value in series.fillna("") if str(value).strip())
    )
    return texts.rename(TEXT_FEATURE).reset_index()


def build_feature_table(
    base: pd.DataFrame,
    events: pd.DataFrame,
    notes: pd.DataFrame,
    cfg: Config | None = None,
) -> pd.DataFrame:
    """Assemble one leakage-safe modelling row per eligible student."""
    cfg = cfg or load_config()
    cutoff = pd.Timestamp(cfg.cutoff_date)
    min_tenure = int(cfg.get("project.min_enrollment_days", 30))
    target = str(cfg.target)

    eligible = base.loc[
        pd.to_datetime(base["enrollment_date"], errors="coerce") <= cutoff - pd.Timedelta(days=min_tenure)
    ].copy()

    frame = eligible.merge(window_features(events, cutoff), on="student_id", how="left", validate="one_to_one")
    frame = add_calendar_features(frame, "enrollment_date", cutoff)
    frame = add_engagement_features(frame, cutoff)
    frame = frame.merge(_note_texts(notes, cutoff), on="student_id", how="left")
    frame[TEXT_FEATURE] = frame[TEXT_FEATURE].fillna("").astype("string")
    frame = frame.merge(compute_labels(events, cfg), on="student_id", how="left")
    frame[target] = frame[target].fillna(1).astype(int)

    leakage = set(cfg.leakage_columns)
    overlap = leakage.intersection(ALL_FEATURES)
    if overlap:
        raise AssertionError(f"Leakage columns reached the feature matrix: {sorted(overlap)}")
    missing = [column for column in ALL_FEATURES if column not in frame.columns]
    if missing:
        raise AssertionError(f"Missing engineered features: {missing}")

    LOGGER.info(
        "feature table built: %d rows x %d columns (%d inputs, base rate %.2f%%)",
        len(frame), frame.shape[1], len(ALL_FEATURES), 100 * frame[target].mean(),
    )
    return frame


def feature_dictionary() -> pd.DataFrame:
    """Human-readable definitions for every model input."""
    descriptions = {
        "prior_gpa": "CGPA on entry, a proxy for prior academic performance.",
        "commute_km": "Distance from campus; heavy-tailed, log-transformed in the pipeline.",
        "classes_total": "Count of scheduled classes before the cutoff.",
        "attendance_rate_30d": "Share of scheduled classes attended in the last 30 days.",
        "attendance_rate_prev_30d": "Attendance rate in the 30 days before the last 30-day window.",
        "recent_attendance_trend": "Last-30-day rate minus previous-30-day rate.",
        "recency_days": "Days since the last observed class attendance.",
        "max_gap_days": "Longest gap between distinct class dates before cutoff.",
        "max_consecutive_absences": "Longest run of consecutive absences.",
        "avg_quiz_score": "Mean LMS quiz score before cutoff.",
        "days_since_last_lms": "Days since the last LMS session.",
        "avg_sentiment": "Mean sentiment of pre-cutoff advising notes.",
        "avg_marks": "Mean internal exam marks before cutoff.",
        "note_text": "Concatenated pre-cutoff advising notes, vectorised with TF-IDF.",
        "program": "Academic programme; one-hot encoded.",
        "guardian_education": "Guardian education band; one-hot encoded.",
        "email_domain": "Campus email domain; one-hot encoded.",
        "enrollment_date_month_sin": "Sinusoidal encoding of enrollment month.",
    }
    groups = {}
    for name, group in (
        ("numeric", NUMERIC_FEATURES), ("skewed", SKEWED_FEATURES),
        ("binary", BINARY_FEATURES), ("categorical", CATEGORICAL_FEATURES),
        ("text", [TEXT_FEATURE]),
    ):
        for feature in group:
            groups[feature] = name
    rows = []
    for feature in ALL_FEATURES:
        description = descriptions.get(
            feature, f"{groups[feature]} feature derived from pre-cutoff records."
        )
        rows.append(
            {
                "feature": feature,
                "group": groups[feature],
                "definition": description,
            }
        )
    return pd.DataFrame(rows)
