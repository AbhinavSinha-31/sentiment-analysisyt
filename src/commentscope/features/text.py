"""Text features. Every fitted step lives inside a scikit-learn Pipeline fitted on train only.

``TextCleaner`` is the first step of every CommentScope model, so training, validation and
inference (YouTube comments in the app) all go through the exact same ``clean_text``. It is
stateless: fitting records only the cleaning version, never anything about the data.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.validation import check_is_fitted

from commentscope.preprocessing.clean import CLEANING_VERSION, clean_text


class TextCleaner(TransformerMixin, BaseEstimator):
    """Apply ``commentscope.preprocessing.clean.clean_text`` to each document."""

    def fit(self, X: Iterable[str], y: Any = None) -> TextCleaner:
        self.cleaning_version_ = CLEANING_VERSION
        return self

    def transform(self, X: Iterable[str]) -> list[str]:
        check_is_fitted(self, "cleaning_version_")
        if self.cleaning_version_ != CLEANING_VERSION:
            raise RuntimeError(
                f"Model was fitted with cleaning v{self.cleaning_version_}, "
                f"but this code is v{CLEANING_VERSION}; retrain the model."
            )
        return [clean_text(text) for text in X]


def make_tfidf(tfidf_config: dict[str, Any], ngram_range: tuple[int, int]) -> TfidfVectorizer:
    """TF-IDF vectoriser from the ``baselines.tfidf`` config section."""
    return TfidfVectorizer(
        lowercase=bool(tfidf_config["lowercase"]),
        token_pattern=tfidf_config["token_pattern"],
        ngram_range=tuple(ngram_range),
        min_df=tfidf_config["min_df"],
        max_df=tfidf_config["max_df"],
        sublinear_tf=bool(tfidf_config["sublinear_tf"]),
        dtype=np.float64,
    )
