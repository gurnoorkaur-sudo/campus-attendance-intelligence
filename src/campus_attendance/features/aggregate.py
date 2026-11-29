"""Rolling-window and sequence features from raw attendance events (Session 30)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _max_streak(flags: pd.Series) -> int:
    if flags.empty:
        return 0
    blocks = (flags != flags.shift()).cumsum()
    return int(flags.groupby(blocks).sum().max())


def window_features(events: pd.DataFrame, cutoff: pd.Timestamp | str) -> pd.DataFrame:
    """Compute event-level features using only records on or before ``cutoff``."""
    cutoff_ts = pd.Timestamp(cutoff)
    frame = events.loc[pd.to_datetime(events["class_date"], errors="coerce") <= cutoff_ts].copy()
    frame["class_date"] = pd.to_datetime(frame["class_date"], errors="coerce")
    frame["attended"] = (frame["status"] != "Absent").astype(int)
    frame["late"] = (frame["status"] == "Late").astype(int)

    recent_7 = frame[frame["class_date"] >= cutoff_ts - pd.Timedelta(days=7)]
    recent_14 = frame[frame["class_date"] >= cutoff_ts - pd.Timedelta(days=14)]

    base = frame.groupby("student_id").agg(
        unique_courses=("course_id", "nunique"),
        weekend_class_share=("class_date", lambda s: (s.dt.dayofweek >= 5).mean()),
        mean_entry_minute=("entry_minute", "mean"),
        max_entry_minute=("entry_minute", "max"),
    )
    base["weekend_class_share"] = base["weekend_class_share"].fillna(0.0)

    counts = pd.DataFrame(
        {
            "events_7d": recent_7.groupby("student_id").size(),
            "events_14d": recent_14.groupby("student_id").size(),
            "attended_7d": recent_7.groupby("student_id")["attended"].sum(),
        }
    )
    base = base.join(counts).fillna(0.0)
    denominator = pd.to_numeric(base["events_7d"], errors="coerce").replace(0, np.nan)
    base["attendance_rate_7d"] = (pd.to_numeric(base["attended_7d"], errors="coerce") / denominator).fillna(0.0)

    gaps = []
    streaks = []
    for student_id, group in frame.sort_values("class_date").groupby("student_id", sort=False):
        dates = group["class_date"].drop_duplicates().sort_values()
        gap = dates.diff().dt.days.dropna()
        gaps.append(
            {
                "student_id": student_id,
                "max_gap_days": float(gap.max()) if len(gap) else 0.0,
                "avg_gap_days": float(gap.mean()) if len(gap) else 0.0,
            }
        )
        streaks.append(
            {
                "student_id": student_id,
                "max_consecutive_absences": _max_streak(group["status"].eq("Absent")),
            }
        )
    sequence = pd.DataFrame(gaps).merge(pd.DataFrame(streaks), on="student_id", how="outer")

    result = base.reset_index().merge(sequence, on="student_id", how="left")
    numeric = [
        "events_7d", "events_14d", "attended_7d", "attendance_rate_7d",
        "max_gap_days", "avg_gap_days", "max_consecutive_absences",
        "weekend_class_share", "mean_entry_minute", "max_entry_minute", "unique_courses",
    ]
    for column in numeric:
        result[column] = pd.to_numeric(result[column], errors="coerce").fillna(0.0)
    return result[["student_id", *numeric]]
