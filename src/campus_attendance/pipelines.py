"""Reusable preprocessing and model pipelines - Units 3 and 4.

A single ``imblearn.Pipeline`` bundles preprocessing, resampling and the model.
Imputation statistics, the TF-IDF vocabulary, scaling and SMOTE are fitted on
training folds only, which prevents the most common form of leakage.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler

from .config import Config, load_config
from .features.build import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    SKEWED_FEATURES,
    TEXT_FEATURE,
)
from .features.text_features import make_vectorizer


def _safe_log1p(values: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(values, 0, None))


def build_preprocessor(cfg: Config | None = None) -> ColumnTransformer:
    """Column-wise preprocessing: impute, transform, encode and vectorise."""
    cfg = cfg or load_config()
    plain_numeric = [column for column in NUMERIC_FEATURES if column not in SKEWED_FEATURES]

    numeric = Pipeline(
        steps=[("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    skewed = Pipeline(
        steps=[
            ("log", FunctionTransformer(_safe_log1p, feature_names_out="one-to-one")),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", RobustScaler()),
        ]
    )
    binary = Pipeline(steps=[("impute", SimpleImputer(strategy="most_frequent"))])
    categorical = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            (
                "onehot",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    text = Pipeline(steps=[("tfidf", make_vectorizer(max_features=200, min_df=5))])

    return ColumnTransformer(
        transformers=[
            ("num", numeric, plain_numeric),
            ("skew", skewed, SKEWED_FEATURES),
            ("bin", binary, BINARY_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
            ("text", text, TEXT_FEATURE),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
        # HistGradientBoosting requires dense input and the matrix is small
        # enough (~4k x ~230) that densifying TF-IDF is simpler and faster.
        sparse_threshold=0.0,
    )


def make_model(name: str, cfg: Config | None = None) -> Any:
    """Instantiate one of the three candidate estimators."""
    cfg = cfg or load_config()
    seed = cfg.get("modeling.random_state", 42)
    if name == "logistic_regression":
        return LogisticRegression(max_iter=2000, C=0.5, solver="lbfgs", random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=14,
            min_samples_leaf=4,
            max_features="sqrt",
            n_jobs=-1,
            random_state=seed,
        )
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.06,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=seed,
        )
    raise ValueError(f"Unknown model: {name}")


MODEL_NAMES = ["logistic_regression", "random_forest", "hist_gradient_boosting"]


def build_model_pipeline(
    model_name: str,
    cfg: Config | None = None,
    use_smote: bool | None = None,
    preprocessor: ColumnTransformer | None = None,
) -> ImbPipeline:
    """Assemble preprocessing + optional SMOTE + estimator into one object."""
    cfg = cfg or load_config()
    if use_smote is None:
        use_smote = bool(cfg.get("modeling.smote", True))
    steps: list[tuple[str, Any]] = [
        ("prep", preprocessor if preprocessor is not None else build_preprocessor(cfg))
    ]
    if use_smote:
        steps.append(
            ("smote", SMOTE(random_state=cfg.get("modeling.random_state", 42), k_neighbors=5))
        )
    steps.append(("model", make_model(model_name, cfg)))
    return ImbPipeline(steps=steps)


def describe_pipeline(pipe: ImbPipeline) -> list[dict[str, str]]:
    """Flatten a pipeline into a documentation table."""
    rows: list[dict[str, str]] = []
    for name, step in pipe.steps:
        if isinstance(step, ColumnTransformer):
            for transformer_name, transformer, columns in step.transformers:
                rows.append(
                    {
                        "stage": name,
                        "component": transformer_name,
                        "class": type(transformer).__name__ if transformer != "drop" else "drop",
                        "columns": ", ".join(columns) if isinstance(columns, list) else str(columns),
                    }
                )
        else:
            rows.append(
                {"stage": name, "component": name, "class": type(step).__name__, "columns": "all transformed features"}
            )
    return rows
