"""Unit tests for Phase 4 building blocks on small synthetic inputs."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from commentscope.features.text import TextCleaner, make_tfidf
from commentscope.models import baselines as B
from commentscope.models import evaluation as E
from commentscope.models.train import best_trial, selection_key
from commentscope.models.vader import VaderClassifier, labels_from_compound
from commentscope.preprocessing.clean import clean_text

BS = "\\"
NAMES = ["negative", "neutral", "positive"]
BCFG = {
    "tfidf": {"lowercase": True, "token_pattern": r"(?u)[#@]?\w+(?:'\w+)*", "ngram_range_grid": [[1, 1], [1, 2]],
              "min_df": 1, "max_df": 1.0, "sublinear_tf": True},
    "vader": {"neutral_threshold_grid": [0.05, 0.3]},
    "logreg": {"C_grid": [0.5, 2.0], "class_weight_grid": [None, "balanced"], "max_iter": 500},
    "linear_svm": {"C_grid": [0.1], "class_weight_grid": [None], "max_iter": 2000},
}


# --- TextCleaner --------------------------------------------------------------------
def test_text_cleaner_applies_clean_text_and_is_stateless():
    raw = [f"  don{BS}u2019t &amp; stop\N{HORIZONTAL ELLIPSIS} ", "plain"]
    cleaner = TextCleaner().fit(["completely different training text"])
    assert cleaner.transform(raw) == [clean_text(t) for t in raw]
    assert TextCleaner().fit(raw).transform(raw) == cleaner.transform(raw)


def test_text_cleaner_refuses_other_cleaning_version():
    cleaner = TextCleaner().fit(["x"])
    cleaner.cleaning_version_ = "0.0.0"
    with pytest.raises(RuntimeError):
        cleaner.transform(["x"])


def test_token_pattern_keeps_contractions_hashtags_and_short_tokens():
    vec = make_tfidf(BCFG["tfidf"], (1, 1)).fit(["Don't stop #Mondays @user i a"])
    assert set(vec.vocabulary_) == {"don't", "stop", "#mondays", "@user", "i", "a"}


# --- VADER --------------------------------------------------------------------------
def test_labels_from_compound_band_edges():
    c = np.array([0.05, 0.0499, -0.05, -0.0499, 1.0, -1.0, 0.0])
    assert labels_from_compound(c, 0.05).tolist() == [2, 1, 0, 1, 2, 0, 1]
    assert labels_from_compound(c, 0.0).tolist() == [2, 2, 0, 0, 2, 0, 2]  # 0 counts as positive
    with pytest.raises(ValueError):
        labels_from_compound(c, 1.5)


def test_vader_classifier_on_clear_examples_and_pickles_without_analyser():
    clf = VaderClassifier(neutral_threshold=0.05).fit(["a", "b", "c"], [0, 1, 2])
    pred = clf.predict(["I love this, it is wonderful", "I hate this, it is terrible",
                        "The meeting is on Tuesday"])
    assert pred.tolist() == [2, 0, 1]
    restored = pickle.loads(pickle.dumps(clf))
    assert "_sia" not in restored.__dict__
    assert restored.predict(["I love this"]).tolist() == [2]


def test_vader_rejects_unknown_labels():
    with pytest.raises(ValueError):
        VaderClassifier().fit(["a"], [5])


# --- registry -----------------------------------------------------------------------
def test_param_grids_have_fixed_order_and_size():
    assert B.param_grid("majority", BCFG) == [{}]
    assert [p["neutral_threshold"] for p in B.param_grid("vader", BCFG)] == [0.05, 0.3]
    lr = B.param_grid("tfidf_logreg", BCFG)
    assert len(lr) == 2 * 2 * 2
    assert lr[0] == {"ngram_range": (1, 1), "C": 0.5, "class_weight": None}
    assert lr[-1] == {"ngram_range": (1, 2), "C": 2.0, "class_weight": "balanced"}
    with pytest.raises(ValueError):
        B.param_grid("bert", BCFG)


@pytest.mark.parametrize("name, steps", [
    ("majority", ["clean", "clf"]), ("vader", ["clean", "clf"]),
    ("tfidf_logreg", ["clean", "tfidf", "clf"]), ("tfidf_linear_svm", ["clean", "tfidf", "clf"]),
])
def test_every_pipeline_starts_with_the_cleaner(name, steps):
    params = B.param_grid(name, BCFG)[0]
    pipe = B.make_pipeline(name, params, BCFG, seed=42)
    assert [s for s, _ in pipe.steps] == steps
    assert isinstance(pipe.named_steps["clean"], TextCleaner)


def test_seed_reaches_seeded_estimators():
    lr = B.make_classifier("tfidf_logreg", B.param_grid("tfidf_logreg", BCFG)[0], BCFG, seed=7)
    svm = B.make_classifier("tfidf_linear_svm", B.param_grid("tfidf_linear_svm", BCFG)[0], BCFG, seed=7)
    assert lr.random_state == 7 and svm.random_state == 7


# --- metrics ------------------------------------------------------------------------
def test_metrics_on_hand_computed_example():
    y = np.array([0, 0, 1, 1, 1, 2])
    p = np.array([0, 1, 1, 1, 2, 2])
    m = E.evaluate(y, p, NAMES)
    assert m["confusion_matrix"] == [[1, 1, 0], [0, 2, 1], [0, 0, 1]]
    assert m["per_class"]["negative"] == {"precision": 1.0, "recall": 0.5, "f1": pytest.approx(2 / 3),
                                          "support": 2, "predicted": 1}
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["macro_recall"] == pytest.approx((0.5 + 2 / 3 + 1) / 3)


def test_metrics_match_sklearn_on_random_labels():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 500)
    p = rng.integers(0, 3, 500)
    m = E.evaluate(y, p, NAMES)
    assert m["accuracy"] == pytest.approx(accuracy_score(y, p))
    assert m["macro_f1"] == pytest.approx(f1_score(y, p, average="macro"))
    assert m["macro_recall"] == pytest.approx(recall_score(y, p, average="macro"))
    assert m["macro_precision"] == pytest.approx(precision_score(y, p, average="macro"))
    assert m["weighted_f1"] == pytest.approx(f1_score(y, p, average="weighted"))


def test_metrics_for_constant_prediction_have_zero_division_as_zero():
    y = np.array([0, 1, 1, 2])
    m = E.evaluate(y, np.ones(4, dtype=int), NAMES)
    assert m["per_class"]["negative"]["precision"] == 0.0
    assert m["macro_recall"] == pytest.approx(1 / 3)
    assert m["macro_f1"] == pytest.approx(f1_score(y, np.ones(4, dtype=int), average="macro", zero_division=0))


def test_confusion_rejects_bad_labels():
    with pytest.raises(ValueError):
        E.confusion(np.array([0, 3]), np.array([0, 1]), 3)


def test_bootstrap_is_seeded_and_brackets_the_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 400)
    p = np.where(rng.random(400) < 0.7, y, rng.integers(0, 3, 400))
    idx = E.bootstrap_indices(400, 500, seed=3)
    a = E.bootstrap_ci(y, p, 3, idx, 0.95)
    b = E.bootstrap_ci(y, p, 3, E.bootstrap_indices(400, 500, seed=3), 0.95)
    assert a == b
    point = E.evaluate(y, p, NAMES)["macro_f1"]
    assert a["macro_f1"]["low"] < point < a["macro_f1"]["high"]


def test_bootstrap_scores_match_direct_computation():
    rng = np.random.default_rng(2)
    y, p = rng.integers(0, 3, 50), rng.integers(0, 3, 50)
    idx = E.bootstrap_indices(50, 3, seed=0)
    f1, rec = E._macro_scores(E._cm_stack(y, p, idx, 3))
    for i in range(3):
        assert f1[i] == pytest.approx(f1_score(y[idx[i]], p[idx[i]], average="macro", labels=[0, 1, 2],
                                               zero_division=0))
        assert rec[i] == pytest.approx(recall_score(y[idx[i]], p[idx[i]], average="macro", labels=[0, 1, 2],
                                                    zero_division=0))


def test_paired_bootstrap_of_identical_predictions_is_zero():
    y = np.array([0, 1, 2, 1, 0, 2])
    idx = E.bootstrap_indices(6, 100, seed=0)
    d = E.paired_bootstrap(y, y, y, 3, idx, 0.95)
    assert d["macro_f1"]["mean_difference"] == 0
    assert d["macro_f1"]["share_a_better"] == 0


# --- selection ----------------------------------------------------------------------
def test_selection_uses_metric_then_tie_breakers_then_grid_order():
    sel = {"metric": "macro_f1", "tie_breakers": ["macro_recall", "accuracy"]}
    trials = [
        {"grid_index": 0, "val": {"macro_f1": 0.6, "macro_recall": 0.5, "accuracy": 0.7}},
        {"grid_index": 1, "val": {"macro_f1": 0.6, "macro_recall": 0.6, "accuracy": 0.1}},
        {"grid_index": 2, "val": {"macro_f1": 0.6, "macro_recall": 0.6, "accuracy": 0.1}},
        {"grid_index": 3, "val": {"macro_f1": 0.5, "macro_recall": 0.9, "accuracy": 0.9}},
    ]
    assert selection_key(trials[0]["val"], sel) == (0.6, 0.5, 0.7)
    assert best_trial(trials, sel)["grid_index"] == 1  # tie on all metrics -> earlier grid entry
