"""Calendar and tenure features (Unit 3, Session 29)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_calendar_features(
    frame: pd.DataFrame,
    column: str,
    cutoff: pd.Timestamp | str,
) -> pd.DataFrame:
    """Add cyclic month features, weekday flags and tenure at the cutoff."""
    out = frame.copy()
    values = pd.to_datetime(out[column], errors="coerce")
    cutoff_ts = pd.Timestamp(cutoff)

    out[f"{column}_month"] = values.dt.month.astype("Float64")
    out[f"{column}_quarter"] = values.dt.quarter.astype("Float64")
    out[f"{column}_weekday"] = values.dt.dayofweek.astype("Float64")
    out[f"{column}_is_weekend"] = (values.dt.dayofweek >= 5).astype("Int64")
    out[f"{column}_month_sin"] = np.sin(2 * np.pi * values.dt.month / 12).astype("Float64")
    out[f"{column}_month_cos"] = np.cos(2 * np.pi * values.dt.month / 12).astype("Float64")
    out["tenure_days"] = (cutoff_ts - values).dt.days.astype("Float64")
    return out
