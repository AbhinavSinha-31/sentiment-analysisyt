"""VADER lexicon baseline as a scikit-learn classifier.

VADER (Hutto & Gilbert, 2014) is a rule- and lexicon-based scorer; it learns nothing from
the training data. Its compound score in [-1, 1] is mapped to three classes with a symmetric
neutral band: ``compound >= t`` -> positive, ``compound <= -t`` -> negative, else neutral.
The band width ``t`` is the only hyperparameter and is chosen on validation data.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

NEGATIVE, NEUTRAL, POSITIVE = 0, 1, 2


def labels_from_compound(compound: np.ndarray, neutral_threshold: float) -> np.ndarray:
    """Map compound scores to class ids with a symmetric neutral band."""
    if not 0 <= neutral_threshold <= 1:
        raise ValueError("neutral_threshold must be in [0, 1]")
    compound = np.asarray(compound, dtype=float)
    out = np.full(len(compound), NEUTRAL, dtype=np.int64)
    positive = compound >= neutral_threshold
    out[positive] = POSITIVE
    out[(compound <= -neutral_threshold) & ~positive] = NEGATIVE  # t = 0: a score of 0 is positive
    return out


class VaderClassifier(ClassifierMixin, BaseEstimator):
    """Three-class VADER classifier. ``fit`` only validates labels; nothing is learned."""

    def __init__(self, neutral_threshold: float = 0.05):
        self.neutral_threshold = neutral_threshold

    def fit(self, X: Iterable[str], y: Iterable[int]) -> VaderClassifier:
        found = set(np.asarray(list(y)).tolist())
        if not found <= {NEGATIVE, NEUTRAL, POSITIVE}:
            raise ValueError(f"Unexpected labels {sorted(found)}; expected 0/1/2")
        self.classes_ = np.array([NEGATIVE, NEUTRAL, POSITIVE])
        return self

    def _analyzer(self) -> SentimentIntensityAnalyzer:
        if getattr(self, "_sia", None) is None:
            self._sia = SentimentIntensityAnalyzer()
        return self._sia

    def compound(self, X: Iterable[str]) -> np.ndarray:
        sia = self._analyzer()
        return np.array([sia.polarity_scores(text)["compound"] for text in X], dtype=float)

    def predict(self, X: Iterable[str]) -> np.ndarray:
        check_is_fitted(self, "classes_")
        return labels_from_compound(self.compound(X), self.neutral_threshold)

    def __getstate__(self) -> dict[str, Any]:
        # The analyser reloads its lexicon from the installed package; do not pickle it.
        state = self.__dict__.copy()
        state.pop("_sia", None)
        return state
