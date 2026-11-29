"""Honest hold-out evaluation and business lift reporting (Unit 4)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .config import Config, load_config


def classification_metrics(y_true: pd.Series, probability: np.ndarray, threshold: float) -> dict[str, float]:
    prediction = (probability >= threshold).astype(int)
    matrix = confusion_matrix(y_true, prediction, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "brier": float(brier_score_loss(y_true, probability)),
        "threshold": float(threshold),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def best_f1_threshold(y_true: pd.Series, probability: np.ndarray) -> float:
    """Choose an operating point from out-of-fold predictions only."""
    thresholds = np.linspace(0.05, 0.90, 86)
    scores = [f1_score(y_true, (probability >= t).astype(int), zero_division=0) for t in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def lift_table(y_true: pd.Series, probability: np.ndarray, deciles: int = 10) -> pd.DataFrame:
    """Rank students by risk and report at-risk capture by decile."""
    frame = pd.DataFrame({"y": np.asarray(y_true), "score": probability})
    # Rank descending so decile 1 is the highest-risk band.
    frame["decile"] = pd.qcut(
        frame["score"].rank(method="first", ascending=False), deciles, labels=False
    ) + 1
    grouped = frame.groupby("decile").agg(
        students=("y", "size"),
        at_risk_students=("y", "sum"),
        at_risk_rate=("y", "mean"),
    )
    base_rate = float(frame["y"].mean())
    grouped["lift"] = grouped["at_risk_rate"] / base_rate
    grouped["cumulative_capture"] = (
        grouped["at_risk_students"].cumsum() / grouped["at_risk_students"].sum()
    )
    return grouped.reset_index()


def risk_bands(frame: pd.DataFrame, probability: np.ndarray) -> pd.DataFrame:
    """Attach operational risk bands and a suggested action."""
    out = frame.copy()
    out["risk_probability"] = np.round(probability, 4)
    out["risk_band"] = pd.cut(
        out["risk_probability"], bins=[-0.01, 0.20, 0.55, 1.01], labels=["Low", "Medium", "High"]
    ).astype(str)
    out["suggested_action"] = out["risk_band"].map(
        {
            "Low": "Monitor",
            "Medium": "Send study-plan reminder",
            "High": "Advisor outreach this week",
        }
    )
    return out


def plot_evaluation(
    y_true: pd.Series,
    probability: np.ndarray,
    model_name: str,
    cfg: Config | None = None,
) -> dict[str, Path]:
    """Save four standard evaluation figures."""
    cfg = cfg or load_config()
    directory = cfg.path("figures", create=True)
    paths: dict[str, Path] = {}
    y = np.asarray(y_true)

    fpr, tpr, _ = roc_curve(y, probability)
    figure, axis = plt.subplots(figsize=(5, 4))
    axis.plot(fpr, tpr, color="#0070C0", lw=2, label=f"AUC = {roc_auc_score(y, probability):.3f}")
    axis.plot([0, 1], [0, 1], "--", color="#8891a0", lw=1)
    axis.set(xlabel="False-positive rate", ylabel="True-positive rate", title=f"ROC - {model_name}")
    axis.legend(loc="lower right")
    figure.tight_layout()
    paths["roc"] = directory / f"{model_name}_roc_curve.png"
    figure.savefig(paths["roc"], dpi=130)
    plt.close(figure)

    precision, recall, _ = precision_recall_curve(y, probability)
    figure, axis = plt.subplots(figsize=(5, 4))
    axis.plot(recall, precision, color="#1F8A70", lw=2)
    axis.axhline(y.mean(), ls="--", color="#8891a0", lw=1, label="base rate")
    axis.set(xlabel="Recall", ylabel="Precision", title=f"PR curve - {model_name}")
    axis.legend(loc="upper right")
    figure.tight_layout()
    paths["pr"] = directory / f"{model_name}_pr_curve.png"
    figure.savefig(paths["pr"], dpi=130)
    plt.close(figure)

    prob_true, prob_pred = calibration_curve(y, probability, n_bins=8, strategy="quantile")
    figure, axis = plt.subplots(figsize=(5, 4))
    axis.plot(prob_pred, prob_true, marker="o", color="#7B4AB5", lw=2)
    axis.plot([0, 1], [0, 1], "--", color="#8891a0", lw=1)
    axis.set(xlabel="Mean predicted probability", ylabel="Observed rate", title=f"Calibration - {model_name}")
    figure.tight_layout()
    paths["calibration"] = directory / f"{model_name}_calibration.png"
    figure.savefig(paths["calibration"], dpi=130)
    plt.close(figure)

    threshold = best_f1_threshold(y, probability)
    matrix = confusion_matrix(y, (probability >= threshold).astype(int), labels=[0, 1])
    figure, axis = plt.subplots(figsize=(4.4, 4))
    image = axis.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center", fontsize=14)
    axis.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Low", "High"], yticklabels=["Low", "High"])
    axis.set(xlabel="Predicted", ylabel="Actual", title=f"Confusion - {model_name}")
    figure.colorbar(image, ax=axis, fraction=0.046)
    figure.tight_layout()
    paths["confusion"] = directory / f"{model_name}_confusion_matrix.png"
    figure.savefig(paths["confusion"], dpi=130)
    plt.close(figure)
    return paths
