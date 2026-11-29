"""Recency, frequency and attendance-rate features (Unit 3, Sessions 25 and 30)."""

from __future__ import annotations

import pandas as pd


def _ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    top = pd.to_numeric(numerator, errors="coerce")
    bottom = pd.to_numeric(denominator, errors="coerce").replace(0, pd.NA)
    return (top / bottom).astype("Float64").fillna(0.0).clip(0, 1)


def add_engagement_features(
    frame: pd.DataFrame,
    cutoff: pd.Timestamp | str,
) -> pd.DataFrame:
    """Add attendance RFM-style and engagement-rate features."""
    out = frame.copy()
    cutoff_ts = pd.Timestamp(cutoff)
    enrollment = pd.to_datetime(out["enrollment_date"], errors="coerce")
    tenure = (cutoff_ts - enrollment).dt.days.clip(lower=1)
    months = tenure / 30.25

    out["attendance_rate_total"] = _ratio(out["classes_attended"], out["classes_total"])
    out["attendance_rate_30d"] = _ratio(out["attended_30d"], out["classes_30d"])
    out["attendance_rate_prev_30d"] = _ratio(
        out["attended_prev_30d"], out["classes_60d"] - out["classes_30d"]
    )
    attended_90 = out["attended_30d"] + out["attended_prev_30d"] + out["attended_90d_to_60d"]
    out["attendance_rate_90d"] = _ratio(attended_90, out["classes_90d"])
    attended_180 = attended_90 + out["attended_180d_to_90d"]
    out["attendance_rate_180d"] = _ratio(attended_180, out["classes_180d"])
    out["recent_attendance_trend"] = (
        out["attendance_rate_30d"] - out["attendance_rate_prev_30d"]
    ).astype("Float64")
    out["absence_rate_30d"] = (1 - out["attendance_rate_30d"]).astype("Float64")
    out["late_rate_total"] = _ratio(out["late_total"], out["classes_total"])
    out["classes_per_month"] = (out["classes_total"] / months).astype("Float64")
    out["recency_days"] = (cutoff_ts - pd.to_datetime(out["last_class_date"], errors="coerce")).dt.days.astype("Float64")

    out["lms_sessions_per_month"] = (out["lms_sessions_total"] / months).astype("Float64")
    out["study_minutes_per_session"] = (
        out["study_minutes_total"] / out["lms_sessions_total"].replace(0, pd.NA)
    ).astype("Float64").fillna(0.0)
    out["days_since_last_lms"] = (
        cutoff_ts - pd.to_datetime(out["last_lms_date"], errors="coerce")
    ).dt.days.astype("Float64")
    out["notes_per_month"] = (out["notes_total"] / months).astype("Float64")
    out["days_since_last_note"] = (
        cutoff_ts - pd.to_datetime(out["last_note_date"], errors="coerce")
    ).dt.days.astype("Float64")
    out["marks_gap"] = (out["avg_marks"] - out["prior_gpa"] * 10).astype("Float64")
    out["email_domain"] = out["email"].astype("string").str.split("@").str[-1].fillna("unknown")
    return out
