"""Global explainability: permutation importance and SHAP cross-check (Unit 4)."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance

from .config import Config, load_config
from .logging_utils import get_logger

LOGGER = get_logger(__name__)


def permutation_report(
    pipeline: object,
    features: pd.DataFrame,
    target: pd.Series,
    cfg: Config | None = None,
) -> pd.DataFrame:
    """Rank raw model inputs by drop in PR-AUC when shuffled."""
    cfg = cfg or load_config()
    seed = int(cfg.get("modeling.random_state", 42))
    result = permutation_importance(
        pipeline,
        features,
        target,
        scoring="average_precision",
        n_repeats=3,
        random_state=seed,
        n_jobs=1,
    )
    table = pd.DataFrame(
        {
            "feature": features.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    table["rank"] = range(1, len(table) + 1)
    table.to_csv(cfg.path("reports", create=True) / "feature_importance.csv", index=False)

    top = table.head(12).iloc[::-1]
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color="#0070C0")
    axis.set(xlabel="Mean PR-AUC drop when shuffled", title="What drives early-warning risk?")
    figure.tight_layout()
    figure.savefig(cfg.path("figures", create=True) / "permutation_importance.png", dpi=130)
    plt.close(figure)
    LOGGER.info("permutation importance saved for %d features", len(table))
    return table


def shap_report(pipeline: object, features: pd.DataFrame, cfg: Config | None = None) -> Path | None:
    """Create a SHAP summary on transformed features; record failures honestly."""
    cfg = cfg or load_config()
    figures: Path = cfg.path("figures", create=True)
    try:
        import shap

        seed = int(cfg.get("modeling.random_state", 42))
        sample = features.sample(min(180, len(features)), random_state=seed)
        # Prefixed names avoid collisions such as two features both called
        # 'scholarship' after one-hot encoding. Work on a copy so the fitted
        # pipeline used for scoring is never modified.
        preprocessor = deepcopy(pipeline.named_steps["prep"])
        preprocessor.verbose_feature_names_out = True
        model = pipeline.named_steps["model"]
        transformed = preprocessor.transform(sample)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        names = preprocessor.get_feature_names_out()
        matrix = pd.DataFrame(transformed, columns=names, index=sample.index)
        explainer = shap.Explainer(model, matrix)
        values = explainer(matrix)
        plt.figure(figsize=(8, 6))
        shap.summary_plot(values, matrix, max_display=12, show=False)
        target = figures / "shap_summary.png"
        plt.gcf().savefig(target, dpi=130, bbox_inches="tight")
        plt.close("all")
        LOGGER.info("SHAP summary saved: %s", target.name)
        return target
    except Exception as error:  # pragma: no cover - depends on model/explainer support
        (figures / "shap_note.txt").write_text(
            "SHAP summary unavailable for this estimator/preprocessor combination: " + str(error),
            encoding="utf-8",
        )
        LOGGER.warning("SHAP summary unavailable: %s", error)
        return None
