"""Feature-selection evidence: filter, wrapper and embedded methods (Unit 4)."""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from .config import Config, load_config
from .features.build import ALL_FEATURES, NUMERIC_FEATURES, SKEWED_FEATURES
from .logging_utils import get_logger

LOGGER = get_logger(__name__)


def _numeric_matrix(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = [column for column in NUMERIC_FEATURES + SKEWED_FEATURES if column in frame.columns]
    values = frame[columns].apply(pd.to_numeric, errors="coerce")
    values = pd.DataFrame(
        SimpleImputer(strategy="median").fit_transform(values), columns=columns, index=values.index
    )
    return values, frame[[column for column in ALL_FEATURES if column not in columns]]


def filter_scores(frame: pd.DataFrame, target: pd.Series, seed: int = 42) -> pd.DataFrame:
    """Mutual-information scores for numeric features."""
    values, _ = _numeric_matrix(frame)
    scores = mutual_info_classif(values, target, random_state=seed, n_neighbors=5)
    ranked = pd.DataFrame({"feature": values.columns, "score": scores})
    ranked["rank"] = ranked["score"].rank(ascending=False, method="min").astype(int)
    ranked["method"] = "filter_mutual_information"
    return ranked.sort_values("rank")


def embedded_scores(frame: pd.DataFrame, target: pd.Series, seed: int = 42) -> pd.DataFrame:
    """Random-forest impurity importance for numeric features."""
    values, _ = _numeric_matrix(frame)
    model = RandomForestClassifier(
        n_estimators=200, max_depth=10, min_samples_leaf=4, random_state=seed, n_jobs=-1
    )
    model.fit(values, target)
    ranked = pd.DataFrame({"feature": values.columns, "score": model.feature_importances_})
    ranked["rank"] = ranked["score"].rank(ascending=False, method="min").astype(int)
    ranked["method"] = "embedded_random_forest"
    return ranked.sort_values("rank")


def wrapper_rfe(frame: pd.DataFrame, target: pd.Series, n_features: int = 15, seed: int = 42) -> pd.DataFrame:
    """Recursive feature elimination with logistic regression."""
    values, _ = _numeric_matrix(frame)
    estimator = LogisticRegression(max_iter=1000, random_state=seed)
    selector = RFE(estimator, n_features_to_select=min(n_features, values.shape[1]), step=5)
    selector.fit(values, target)
    ranked = pd.DataFrame(
        {"feature": values.columns, "score": 1.0 / selector.ranking_, "rank": selector.ranking_}
    )
    ranked["method"] = "wrapper_rfe"
    return ranked.sort_values("rank")


def run_selection(
    frame: pd.DataFrame,
    cfg: Config | None = None,
) -> pd.DataFrame:
    """Run all three methods and return a combined ranked table."""
    cfg = cfg or load_config()
    target = frame[str(cfg.target)]
    seed = int(cfg.get("modeling.random_state", 42))
    tables = [
        filter_scores(frame, target, seed),
        embedded_scores(frame, target, seed),
        wrapper_rfe(frame, target, seed=seed),
    ]
    combined = pd.concat(tables, ignore_index=True)
    LOGGER.info("feature selection complete: %d ranked rows", len(combined))
    return combined
