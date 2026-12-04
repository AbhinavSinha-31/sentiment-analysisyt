"""The four Phase 4 baselines, each built as one end-to-end scikit-learn Pipeline.

Every pipeline starts with ``TextCleaner`` and takes **raw** text, so a saved model applies
the same cleaning at inference as in training. Fitted steps (TF-IDF vocabulary/IDF and the
classifier) are fitted only by ``Pipeline.fit`` on the training split.

=================  ==========================================================  =================
Name               Pipeline                                                    Hyperparameters
=================  ==========================================================  =================
majority           TextCleaner -> DummyClassifier(most_frequent)               none
vader              TextCleaner -> VaderClassifier                              neutral_threshold
tfidf_logreg       TextCleaner -> TfidfVectorizer -> LogisticRegression        ngram_range, C, class_weight
tfidf_linear_svm   TextCleaner -> TfidfVectorizer -> LinearSVC                 ngram_range, C, class_weight
=================  ==========================================================  =================
"""

from __future__ import annotations

from itertools import product
from typing import Any

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from commentscope.features.text import TextCleaner, make_tfidf
from commentscope.models.vader import VaderClassifier

MODEL_NAMES = ("majority", "vader", "tfidf_logreg", "tfidf_linear_svm")
TFIDF_MODELS = ("tfidf_logreg", "tfidf_linear_svm")
DISPLAY_NAMES = {
    "majority": "Majority class",
    "vader": "VADER",
    "tfidf_logreg": "TF-IDF + LogReg",
    "tfidf_linear_svm": "TF-IDF + Linear SVM",
}


def param_grid(name: str, baselines_config: dict[str, Any]) -> list[dict[str, Any]]:
    """Hyperparameter grid in a fixed order: simpler / more regularised settings first.

    That order is the final tie-breaker in model selection.
    """
    if name == "majority":
        return [{}]
    if name == "vader":
        return [{"neutral_threshold": float(t)}
                for t in baselines_config["vader"]["neutral_threshold_grid"]]
    if name in TFIDF_MODELS:
        section = baselines_config["logreg" if name == "tfidf_logreg" else "linear_svm"]
        return [
            {"ngram_range": tuple(ngram), "C": float(c), "class_weight": cw}
            for ngram, c, cw in product(baselines_config["tfidf"]["ngram_range_grid"],
                                        section["C_grid"], section["class_weight_grid"])
        ]
    raise ValueError(f"Unknown model {name!r}; expected one of {MODEL_NAMES}")


def make_classifier(name: str, params: dict[str, Any], baselines_config: dict[str, Any], seed: int):
    """The final estimator of a pipeline (used directly when TF-IDF features are cached)."""
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "vader":
        return VaderClassifier(neutral_threshold=params["neutral_threshold"])
    if name == "tfidf_logreg":
        return LogisticRegression(
            C=params["C"], class_weight=params["class_weight"],
            max_iter=baselines_config["logreg"]["max_iter"], random_state=seed,
        )
    if name == "tfidf_linear_svm":
        return LinearSVC(
            C=params["C"], class_weight=params["class_weight"],
            max_iter=baselines_config["linear_svm"]["max_iter"], random_state=seed,
        )
    raise ValueError(f"Unknown model {name!r}; expected one of {MODEL_NAMES}")


def make_pipeline(name: str, params: dict[str, Any], baselines_config: dict[str, Any], seed: int) -> Pipeline:
    """Build an unfitted end-to-end pipeline that accepts raw text."""
    steps: list[tuple[str, Any]] = [("clean", TextCleaner())]
    if name in TFIDF_MODELS:
        steps.append(("tfidf", make_tfidf(baselines_config["tfidf"], params["ngram_range"])))
    steps.append(("clf", make_classifier(name, params, baselines_config, seed)))
    return Pipeline(steps)
