"""Model serialization and batch scoring (Unit 4, Sessions 43-44)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .config import Config, load_config
from .evaluate import risk_bands
from .features.build import ALL_FEATURES
from .logging_utils import get_logger

LOGGER = get_logger(__name__)


def save_pipeline(
    pipeline: object,
    metadata: dict[str, Any],
    cfg: Config | None = None,
    *,
    filename: str = "attendance_pipeline.joblib",
) -> tuple[Path, Path]:
    """Persist a fitted pipeline and a JSON metadata sidecar."""
    cfg = cfg or load_config()
    directory = cfg.path("models", create=True)
    model_path = directory / filename
    meta_path = directory / "attendance_pipeline_metadata.json"
    joblib.dump(pipeline, model_path)
    meta_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    LOGGER.info("saved champion pipeline: %s", model_path.name)
    return model_path, meta_path


def load_pipeline(path: str | Path | None = None, cfg: Config | None = None) -> object:
    """Load a previously serialized pipeline."""
    cfg = cfg or load_config()
    target = Path(path) if path else cfg.path("models") / "attendance_pipeline.joblib"
    return joblib.load(target)


def score_customers(frame: pd.DataFrame, pipeline: object, cfg: Config | None = None) -> pd.DataFrame:
    """Score the modelling frame and return an actionable risk table."""
    cfg = cfg or load_config()
    missing = [column for column in ALL_FEATURES if column not in frame.columns]
    if missing:
        raise ValueError(f"Cannot score: missing features {missing}")
    probability = pipeline.predict_proba(frame[ALL_FEATURES])[:, 1]
    scored = risk_bands(frame, probability)
    columns = [
        "student_id", "program", "classes_30d", "absence_rate_30d",
        "risk_probability", "risk_band", "suggested_action", str(cfg.target),
    ]
    return scored[[column for column in columns if column in scored.columns]].sort_values(
        "risk_probability", ascending=False
    ).reset_index(drop=True)


def score_summary(scored: pd.DataFrame) -> pd.DataFrame:
    """Aggregate a scored table into band counts and mean risk."""
    return (
        scored.groupby("risk_band")
        .agg(students=("student_id", "size"), mean_risk=("risk_probability", "mean"))
        .reset_index()
    )
