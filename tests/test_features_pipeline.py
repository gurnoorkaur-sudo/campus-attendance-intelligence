"""Leakage-safe labels, feature contract, pipeline structure and risk reporting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer

import campus_attendance.pipelines as pipelines
from campus_attendance.config import Config
from campus_attendance.evaluate import risk_bands
from campus_attendance.features.build import ALL_FEATURES, compute_labels
from campus_attendance.pipelines import build_model_pipeline
from campus_attendance.registry import score_summary


def test_compute_labels_uses_only_post_cutoff_30_day_window(cfg: Config) -> None:
    events = pd.DataFrame(
        {
            "student_id": ["A", "A", "A", "B", "B", "B", "B", "C", "C", "C", "C", "C", "D", "D", "D", "D"],
            "class_date": [
                "2025-04-02", "2025-04-09", "2025-04-16",
                "2025-04-02", "2025-04-09", "2025-04-16", "2025-04-23",
                "2025-03-24", "2025-03-31", "2025-05-08", "2025-04-02", "2025-04-09",
                "2025-04-02", "2025-04-09", "2025-04-16", "2025-04-23",
            ],
            "status": [
                "Present", "Late", "Absent",
                "Present", "Present", "Present", "Absent",
                "Absent", "Absent", "Absent", "Present", "Present",
                "Present", "Absent", "Absent", "Absent",
            ],
        }
    )

    labels = compute_labels(events, cfg).set_index("student_id")

    assert list(labels.columns) == ["future_attendance_rate", cfg.target]
    # A: 2/3 < 0.75. B: exactly 0.75 -> not at risk. D: 1/4 -> at risk.
    assert labels.loc["A", "future_attendance_rate"] == pytest.approx(2 / 3)
    assert labels.loc["A", cfg.target] == 1
    assert labels.loc["B", "future_attendance_rate"] == pytest.approx(0.75)
    assert labels.loc["B", cfg.target] == 0
    assert labels.loc["D", "future_attendance_rate"] == pytest.approx(0.25)
    assert labels.loc["D", cfg.target] == 1
    # C: the pre-cutoff class, the class on the cutoff, and the class after the
    # horizon are all ignored; only 2 in-window classes are counted.
    assert labels.loc["C", "future_attendance_rate"] == pytest.approx(1.0)
    assert labels.loc["C", cfg.target] == 0
    assert set(labels.index) == {"A", "B", "C", "D"}


def test_all_features_have_no_overlap_with_configured_leakage_columns(cfg: Config) -> None:
    overlap = set(ALL_FEATURES).intersection(cfg.leakage_columns)
    assert overlap == set()
    assert cfg.target not in ALL_FEATURES


def test_build_model_pipeline_contains_prep_smote_and_model_in_one_object(cfg: Config) -> None:
    pipe = build_model_pipeline("logistic_regression", cfg)

    assert isinstance(pipe, ImbPipeline)
    assert [name for name, _ in pipe.steps] == ["prep", "smote", "model"]
    assert isinstance(pipe.named_steps["prep"], ColumnTransformer)
    assert isinstance(pipe.named_steps["smote"], SMOTE)
    assert pipe.named_steps["smote"] is pipe.steps[1][1]
    assert hasattr(pipe.named_steps["model"], "predict_proba")

    # No resampler is installed at import time; SMOTE only exists as this
    # pipeline's step, so it is fitted inside each training fold.
    assert not any(isinstance(value, SMOTE) for value in vars(pipelines).values())

    without_smote = build_model_pipeline("logistic_regression", cfg, use_smote=False)
    assert [name for name, _ in without_smote.steps] == ["prep", "model"]


def test_risk_bands_and_score_summary_report_low_medium_high_actions() -> None:
    frame = pd.DataFrame(
        {
            "student_id": ["STU1", "STU2", "STU3"],
            "program": ["Business", "Arts", "Commerce"],
            "classes_30d": [10, 8, 4],
            "absence_rate_30d": [0.0, 0.2, 0.6],
        }
    )
    scores = np.array([0.05, 0.30, 0.90])

    scored = risk_bands(frame, scores)

    assert scored["risk_band"].tolist() == ["Low", "Medium", "High"]
    assert scored["suggested_action"].tolist() == [
        "Monitor",
        "Send study-plan reminder",
        "Advisor outreach this week",
    ]
    assert scored["risk_probability"].tolist() == pytest.approx([0.05, 0.30, 0.90])

    summary = score_summary(scored).set_index("risk_band")

    assert set(summary.index) == {"Low", "Medium", "High"}
    assert summary["students"].to_dict() == {"Low": 1, "Medium": 1, "High": 1}
    assert summary.loc["Low", "mean_risk"] == pytest.approx(0.05)
    assert summary.loc["Medium", "mean_risk"] == pytest.approx(0.30)
    assert summary.loc["High", "mean_risk"] == pytest.approx(0.90)
