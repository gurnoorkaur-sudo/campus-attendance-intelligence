"""Dataset inspection helpers (Unit 1, Session 5).

Everything here is read-only: the functions summarise a frame so that cleaning
decisions can be justified rather than guessed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class FrameProfile:
    """A compact, JSON-serialisable description of a DataFrame."""

    name: str
    rows: int
    columns: int
    memory_mb: float
    duplicate_rows: int
    dtypes: dict[str, str] = field(default_factory=dict)
    missing: dict[str, int] = field(default_factory=dict)
    cardinality: dict[str, int] = field(default_factory=dict)
    numeric_summary: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def missing_cells(self) -> int:
        return int(sum(self.missing.values()))

    @property
    def missing_pct(self) -> float:
        total = self.rows * self.columns
        return 0.0 if total == 0 else 100 * self.missing_cells / total

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "rows": self.rows,
            "columns": self.columns,
            "memory_mb": round(self.memory_mb, 3),
            "duplicate_rows": self.duplicate_rows,
            "missing_cells": self.missing_cells,
            "missing_pct": round(self.missing_pct, 2),
            "dtypes": self.dtypes,
            "missing": self.missing,
            "cardinality": self.cardinality,
            "numeric_summary": self.numeric_summary,
        }

    def missing_frame(self) -> pd.DataFrame:
        frame = pd.DataFrame(
            {
                "column": list(self.missing),
                "missing": list(self.missing.values()),
            }
        )
        frame["missing_pct"] = (100 * frame["missing"] / max(self.rows, 1)).round(2)
        frame["dtype"] = frame["column"].map(self.dtypes)
        frame["unique"] = frame["column"].map(self.cardinality)
        return frame.sort_values("missing", ascending=False).reset_index(drop=True)


def profile_frame(frame: pd.DataFrame, name: str = "frame") -> FrameProfile:
    """Build a :class:`FrameProfile` for ``frame``."""
    numeric = frame.select_dtypes(include=[np.number])
    numeric_summary: dict[str, dict[str, float]] = {}
    if not numeric.empty:
        described = numeric.describe().T
        for column, row in described.iterrows():
            numeric_summary[str(column)] = {
                "mean": float(row["mean"]) if pd.notna(row["mean"]) else float("nan"),
                "std": float(row["std"]) if pd.notna(row["std"]) else float("nan"),
                "min": float(row["min"]) if pd.notna(row["min"]) else float("nan"),
                "median": float(row["50%"]) if pd.notna(row["50%"]) else float("nan"),
                "max": float(row["max"]) if pd.notna(row["max"]) else float("nan"),
            }

    return FrameProfile(
        name=name,
        rows=int(frame.shape[0]),
        columns=int(frame.shape[1]),
        memory_mb=float(frame.memory_usage(deep=True).sum() / 1024**2),
        duplicate_rows=int(frame.duplicated().sum()),
        dtypes={str(c): str(t) for c, t in frame.dtypes.items()},
        missing={str(c): int(v) for c, v in frame.isna().sum().items()},
        cardinality={str(c): int(frame[c].nunique(dropna=True)) for c in frame.columns},
        numeric_summary=numeric_summary,
    )


def profile_many(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Profile several frames and return one comparison table."""
    rows = []
    for name, frame in tables.items():
        profile = profile_frame(frame, name)
        rows.append(
            {
                "table": name,
                "rows": profile.rows,
                "columns": profile.columns,
                "duplicate_rows": profile.duplicate_rows,
                "missing_cells": profile.missing_cells,
                "missing_pct": round(profile.missing_pct, 2),
                "memory_mb": round(profile.memory_mb, 2),
            }
        )
    return pd.DataFrame(rows)


def value_counts_table(frame: pd.DataFrame, column: str, top: int = 15) -> pd.DataFrame:
    """Value counts with share, for categorical inspection."""
    counts = frame[column].value_counts(dropna=False).head(top)
    out = counts.rename_axis(column).reset_index(name="count")
    out["share_pct"] = (100 * out["count"] / len(frame)).round(2)
    return out


def outlier_summary(frame: pd.DataFrame, column: str, method: str = "iqr") -> dict[str, Any]:
    """Count outliers with the IQR or Z-score rule (Unit 1, Session 8)."""
    series = pd.to_numeric(frame[column], errors="coerce").dropna()
    if series.empty:
        return {"column": column, "method": method, "count": 0, "pct": 0.0}

    if method == "iqr":
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    elif method == "zscore":
        mean, std = series.mean(), series.std(ddof=0)
        low, high = mean - 3 * std, mean + 3 * std
    else:  # pragma: no cover - defensive
        raise ValueError(f"Unknown outlier method: {method}")

    mask = (series < low) | (series > high)
    return {
        "column": column,
        "method": method,
        "lower_bound": float(low),
        "upper_bound": float(high),
        "count": int(mask.sum()),
        "pct": round(100 * float(mask.mean()), 3),
    }


def compare_versions(before: pd.DataFrame, after: pd.DataFrame, name: str = "dataset") -> pd.DataFrame:
    """Compare shape and missingness before/after a cleaning step."""
    rows = [
        {
            "dataset": name,
            "metric": "rows",
            "before": len(before),
            "after": len(after),
            "delta": len(after) - len(before),
        },
        {
            "dataset": name,
            "metric": "columns",
            "before": before.shape[1],
            "after": after.shape[1],
            "delta": after.shape[1] - before.shape[1],
        },
        {
            "dataset": name,
            "metric": "missing_cells",
            "before": int(before.isna().sum().sum()),
            "after": int(after.isna().sum().sum()),
            "delta": int(after.isna().sum().sum() - before.isna().sum().sum()),
        },
        {
            "dataset": name,
            "metric": "duplicate_rows",
            "before": int(before.duplicated().sum()),
            "after": int(after.duplicated().sum()),
            "delta": int(after.duplicated().sum() - before.duplicated().sum()),
        },
    ]
    return pd.DataFrame(rows)
