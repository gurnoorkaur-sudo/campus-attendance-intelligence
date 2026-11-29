"""Text vectorisation configuration (Unit 3, Session 31)."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer


def make_vectorizer(max_features: int = 200, min_df: int = 5) -> TfidfVectorizer:
    """Return a deterministic TF-IDF vectoriser for advising notes."""
    return TfidfVectorizer(
        max_features=max_features,
        min_df=min_df,
        ngram_range=(1, 2),
        strip_accents="unicode",
        lowercase=True,
        sublinear_tf=True,
    )
