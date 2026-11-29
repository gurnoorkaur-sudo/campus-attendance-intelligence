"""Cross-validated training, selection, tracking and model export (Unit 4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split

from .config import Config, load_config
from .evaluate import best_f1_threshold, classification_metrics, lift_table, plot_evaluation
from .explain import permutation_report, shap_report
from .features.build import ALL_FEATURES
from .logging_utils import get_logger, banner
from .pipelines import MODEL_NAMES, build_model_pipeline
from .registry import save_pipeline
from .selection import run_selection

LOGGER = get_logger(__name__)


def _mlflow_uri(cfg: Config) -> str:
    directory = cfg.root / "mlruns"
    directory.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{(directory / 'mlflow.db').as_posix()}"


def _model_card(champion: str, metrics: dict[str, float], lift: pd.DataFrame, cfg: Config) -> str:
    top = lift.iloc[0]
    return f"""# Model card - Campus Attendance Early Warning

**Model:** `{champion}` pipeline (imputation, log/robust scaling, one-hot encoding,
TF-IDF over advising notes, SMOTE, estimator).  
**Registered name:** `CampusAttendanceRisk`.  
**Intended use:** rank students for advisor outreach before the 30-day attendance
window; not a disciplinary or admissions decision.

## Data and label
Synthetic data from `generate_data.py` (seed {cfg.seed}); cutoff {cfg.cutoff_date}.
`{cfg.target}=1` when pre-cutoff behaviour is followed by attendance below
{float(cfg.get('project.attendance_threshold', 0.75)):.0%} over the next
{int(cfg.get('project.label_window_days', 30))} days. Post-outcome fields listed in
`conf/config.yaml` are excluded, and the cutoff filter is inside the warehouse SQL.

## Metrics (single-touch hold-out)
| Metric | Value |
|---|---:|
| ROC-AUC | {metrics['roc_auc']:.3f} |
| PR-AUC | {metrics['pr_auc']:.3f} |
| Precision | {metrics['precision']:.3f} |
| Recall | {metrics['recall']:.3f} |
| F1 | {metrics['f1']:.3f} |
| Brier | {metrics['brier']:.3f} |

Top risk decile at-risk rate: **{top['at_risk_rate']:.1%}** ({top['lift']:.1f}x base rate),
capturing {top['cumulative_capture']:.1%} of at-risk students.

## Limitations
Synthetic relationships are deliberately learnable; a real deployment needs drift
monitoring, consent management and a fairness audit beyond the programme slice
reported in notebook 04. Scores are batch estimates, not causal explanations.
"""


def train_and_evaluate(frame: pd.DataFrame, cfg: Config | None = None) -> dict[str, Any]:
    """Train three candidates, select a champion, evaluate once and export everything."""
    cfg = cfg or load_config()
    banner(LOGGER, "TRAIN | cross-validated model comparison")
    target = str(cfg.target)
    X = frame[ALL_FEATURES]
    y = frame[target].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(cfg.get("modeling.test_size", 0.2)),
        random_state=cfg.get("modeling.random_state", 42), stratify=y,
    )
    cv = StratifiedKFold(
        n_splits=int(cfg.get("cv_folds", 5)),
        shuffle=True,
        random_state=cfg.get("modeling.random_state", 42),
    )
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1"}

    mlflow.set_tracking_uri(_mlflow_uri(cfg))
    mlflow.set_experiment("campus-attendance-risk")
    # cloudpickle preserves the imblearn pipeline and our custom log transform;
    # MLflow 3's default skops format rejects those types.
    serialization_format = mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE

    comparison: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    fitted: dict[str, Any] = {}

    for name in MODEL_NAMES:
        pipeline = build_model_pipeline(name, cfg)
        scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        for fold in range(int(cfg.get("cv_folds", 5))):
            fold_rows.append(
                {
                    "model": name, "fold": fold + 1,
                    "roc_auc": scores["test_roc_auc"][fold],
                    "pr_auc": scores["test_pr_auc"][fold],
                    "f1": scores["test_f1"][fold],
                }
            )
        row = {
            "model": name,
            "cv_roc_auc": float(np.mean(scores["test_roc_auc"])),
            "cv_pr_auc": float(np.mean(scores["test_pr_auc"])),
            "cv_f1": float(np.mean(scores["test_f1"])),
            "fit_seconds": float(np.mean(scores["fit_time"])),
        }
        comparison.append(row)
        LOGGER.info("%-22s CV PR-AUC %.4f  ROC-AUC %.4f", name, row["cv_pr_auc"], row["cv_roc_auc"])

        pipeline.fit(X_train, y_train)
        fitted[name] = pipeline
        joblib.dump(pipeline, cfg.path("models", create=True) / f"{name}.joblib")

        with mlflow.start_run(run_name=name):
            mlflow.log_params(
                {
                    "model": name,
                    "seed": cfg.seed,
                    "cutoff": cfg.cutoff_date,
                    "label_window_days": cfg.get("project.label_window_days"),
                    "attendance_threshold": cfg.get("project.attendance_threshold"),
                    "smote": bool(cfg.get("modeling.smote", True)),
                    "cv_folds": cfg.get("modeling.cv_folds", 5),
                }
            )
            mlflow.log_metrics({key: float(value) for key, value in row.items() if key != "model"})
            mlflow.sklearn.log_model(
                pipeline, name="model", serialization_format=serialization_format
            )

        LOGGER.info("MLflow run logged for %s", name)

    comparison_frame = pd.DataFrame(comparison).sort_values("cv_pr_auc", ascending=False).reset_index(drop=True)
    comparison_frame.to_csv(cfg.path("reports", create=True) / "model_comparison.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(cfg.path("models", create=True) / "fold_metrics.csv", index=False)

    champion = str(comparison_frame.loc[0, "model"])
    best_pipeline = fitted[champion]

    # Threshold is chosen from out-of-fold training predictions; the hold-out is
    # touched only after champion and threshold are frozen.
    oof = cross_val_predict(
        build_model_pipeline(champion, cfg), X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]
    threshold = best_f1_threshold(y_train, oof)

    probability = best_pipeline.predict_proba(X_test)[:, 1]
    metrics = classification_metrics(y_test, probability, threshold)
    lift = lift_table(y_test, probability)
    lift.to_csv(cfg.path("reports", create=True) / "campus_attendance_lift.csv", index=False)
    figures = plot_evaluation(y_test, probability, champion, cfg)
    importance = permutation_report(best_pipeline, X_test, y_test, cfg)
    shap_path = shap_report(best_pipeline, X_test, cfg)

    selection = run_selection(frame, cfg)
    selection.to_csv(cfg.path("reports", create=True) / "feature_selection.csv", index=False)

    with mlflow.start_run(run_name=f"{champion}_champion"):
        mlflow.log_params({"model": champion, "threshold": threshold, "champion": True})
        mlflow.log_metrics({key: float(value) for key, value in metrics.items()})
        for figure in figures.values():
            mlflow.log_artifact(str(figure))
        if shap_path and shap_path.exists():
            mlflow.log_artifact(str(shap_path))
        try:
            mlflow.sklearn.log_model(
                best_pipeline,
                name="CampusAttendanceRisk",
                registered_model_name="CampusAttendanceRisk",
                serialization_format=serialization_format,
            )
        except Exception as error:  # pragma: no cover - version-dependent API
            LOGGER.warning("model registry step skipped: %s", error)

    metadata = {
        "model": champion,
        "target": target,
        "features": len(ALL_FEATURES),
        "threshold": threshold,
        "metrics": metrics,
        "comparison": comparison_frame.to_dict(orient="records"),
        "top_decile": lift.iloc[0].to_dict(),
        "cutoff": cfg.cutoff_date,
        "label_window_days": cfg.get("project.label_window_days"),
        "seed": cfg.seed,
    }
    model_path, metadata_path = save_pipeline(best_pipeline, metadata, cfg)
    (cfg.path("reports", create=True) / "model_card.md").write_text(
        _model_card(champion, metrics, lift, cfg), encoding="utf-8"
    )

    LOGGER.info("champion: %s | hold-out PR-AUC %.4f | threshold %.3f", champion, metrics["pr_auc"], threshold)
    return {
        "champion": champion,
        "comparison": comparison_frame,
        "metrics": metrics,
        "lift": lift,
        "importance": importance,
        "selection": selection,
        "threshold": threshold,
        "model_path": model_path,
        "metadata_path": metadata_path,
    }
