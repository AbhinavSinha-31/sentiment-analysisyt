"""Tests for the final-evaluation and reporting utilities.

Unit tests use small hand-made arrays. Integration tests run the whole single-use evaluation
in a throwaway synthetic project; they never read the real TweetEval test split.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from commentscope.data.download import download_dataset
from commentscope.features.text import TextCleaner, make_tfidf
from commentscope.models import evaluation as E
from commentscope.models import final_eval as F
from commentscope.models import train as T
from commentscope.models.predict import model_paths
from commentscope.preprocessing import build

from conftest import synthetic_files

NAMES = ["negative", "neutral", "positive"]


# --- bootstrap utilities ---------------------------------------------------------------
def _labels(n=60, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    pred = np.where(rng.random(n) < 0.7, y, rng.integers(0, 3, n))
    return y, pred


def test_confusion_stack_equals_index_based_stack_within_one_chunk():
    y, p = _labels()
    stack = E.bootstrap_confusion_stack(y, p, 3, resamples=40, seed=7, chunk_size=250)
    expected = E._cm_stack(y, p, E.bootstrap_indices(len(y), 40, 7), 3)
    np.testing.assert_array_equal(stack, expected)


def test_confusion_stack_is_chunked_deterministic_and_counts_every_draw():
    y, p = _labels()
    a = E.bootstrap_confusion_stack(y, p, 3, resamples=23, seed=3, chunk_size=5)
    b = E.bootstrap_confusion_stack(y, p, 3, resamples=23, seed=3, chunk_size=5)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (23, 3, 3)
    assert (a.sum(axis=(1, 2)) == len(y)).all()
    assert not np.array_equal(a, E.bootstrap_confusion_stack(y, p, 3, resamples=23, seed=4, chunk_size=5))


def test_stacked_metrics_equal_single_matrix_metrics_including_zero_division():
    cms = np.array([
        [[5, 1, 0], [2, 7, 1], [0, 3, 9]],
        [[4, 0, 0], [3, 0, 0], [1, 0, 2]],   # neutral never predicted -> precision 0/0
        [[0, 0, 0], [0, 6, 1], [0, 2, 5]],   # negative absent -> recall 0/0
    ])
    stacked = E.metrics_from_confusion_stack(cms)
    for b, cm in enumerate(cms):
        single = E.metrics_from_confusion(cm, NAMES)
        for key in ("accuracy", "macro_f1", "macro_recall", "macro_precision", "weighted_f1"):
            assert stacked[key][b] == pytest.approx(single[key])
        for k, name in enumerate(NAMES):
            for key in ("precision", "recall", "f1"):
                assert stacked[key][b, k] == pytest.approx(single["per_class"][name][key])


def test_bootstrap_all_cis_structure_and_perfect_predictions():
    y, p = _labels()
    ci = E.bootstrap_all_cis(y, p, NAMES, resamples=200, seed=1, confidence=0.95)
    point = E.evaluate(y, p, NAMES)
    for key in ("accuracy", "macro_f1", "macro_recall", "macro_precision", "weighted_f1"):
        assert ci[key]["low"] <= point[key] <= ci[key]["high"]
    assert set(ci["per_class"]) == set(NAMES)
    assert ci["_samples"]["macro_f1"].shape == (200,)
    perfect = E.bootstrap_all_cis(y, y, NAMES, resamples=50, seed=1, confidence=0.95)
    assert perfect["macro_f1"]["low"] == perfect["macro_f1"]["high"] == 1.0
    assert perfect["accuracy"]["std"] == 0.0


def test_difference_ci_and_strip_samples():
    d = F._difference_ci(np.array([0.5, 0.6, 0.7]), np.array([0.5, 0.5, 0.5]), 0.95)
    assert d["mean"] == pytest.approx(0.1)
    assert d["low"] >= 0.0 and d["high"] <= 0.2 + 1e-12
    assert "_samples" not in F._strip_samples({"a": 1, "_samples": {}})


# --- prior-shift decomposition ----------------------------------------------------------
def _eval_with(supports, recalls):
    return {"per_class": {c: {"support": s, "recall": r} for c, s, r in zip(NAMES, supports, recalls)}}


def test_decomposition_components_sum_to_total_change():
    v = _eval_with([300, 900, 800], [0.6, 0.67, 0.69])
    t = _eval_with([4000, 6000, 2300], [0.7, 0.6, 0.65])
    d = F.prior_shift_decomposition(v, t, NAMES)
    assert d["class_mix_effect"] + d["per_class_recall_effect"] == pytest.approx(d["total_change"])
    assert d["val_accuracy"] == pytest.approx((300 * 0.6 + 900 * 0.67 + 800 * 0.69) / 2000)
    assert d["test_accuracy_at_val_class_mix"] == pytest.approx((300 * 0.7 + 900 * 0.6 + 800 * 0.65) / 2000)


def test_decomposition_without_shift_has_no_mix_effect():
    v = _eval_with([10, 20, 30], [0.5, 0.6, 0.7])
    t = _eval_with([20, 40, 60], [0.4, 0.6, 0.9])
    d = F.prior_shift_decomposition(v, t, NAMES)
    assert d["class_mix_effect"] == pytest.approx(0.0)
    assert d["per_class_recall_effect"] == pytest.approx(d["total_change"])


# --- slices ----------------------------------------------------------------------------
@pytest.fixture
def tiny_pipe():
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC

    tfidf_cfg = {"lowercase": True, "token_pattern": r"(?u)[#@]?\w+(?:'\w+)*", "min_df": 1,
                 "max_df": 1.0, "sublinear_tf": True}
    pipe = Pipeline([("clean", TextCleaner()), ("tfidf", make_tfidf(tfidf_cfg, (1, 1))),
                     ("clf", LinearSVC(random_state=0))])
    pipe.fit(["alpha beta", "gamma delta", "beta gamma"], [0, 1, 2])
    return pipe


def test_oov_shares_known_values(tiny_pipe):
    shares = F.oov_shares(tiny_pipe, ["alpha beta", "alpha unknownword", "zzz yyy xxx www", "!!!"])
    assert shares[0] == 0.0
    assert shares[1] == 0.5
    assert shares[2] == 1.0
    assert np.isnan(shares[3])


def test_slice_masks_partition_rows(tiny_pipe):
    texts = ["alpha beta", "alpha \N{GRINNING FACE} odd", "caf\N{LATIN SMALL LETTER E WITH ACUTE} beta...",
             "!!!", " ".join(["alpha"] * 15), " ".join(["word"] * 25)]
    cfg = {"word_count_bins": [0, 10, 20, 1000], "oov_share_bins": [0.0, 0.1, 0.25, 0.5, 1.0]}
    masks = F.slice_masks(tiny_pipe, texts, cfg)
    assert masks[("all", "all rows")].all()
    assert masks[("contains emoji", "yes")].tolist() == [False, True, False, False, False, False]
    assert masks[("contains non-ASCII", "yes")].tolist() == [False, True, True, False, False, False]
    assert masks[("ends with '...'", "yes")].tolist() == [False, False, True, False, False, False]
    for group in ("contains emoji", "contains non-ASCII", "ends with '...'"):
        assert (masks[(group, "yes")] ^ masks[(group, "no")]).all()
    words = [m for (g, _), m in masks.items() if g == "word count"]
    assert (np.sum(words, axis=0) == 1).all()
    oov = [m for (g, _), m in masks.items() if g == "out-of-vocabulary share"]
    assert (np.sum(oov, axis=0) == 1).all()          # every row in exactly one OOV slice
    assert masks[("out-of-vocabulary share", "no tokens")].tolist() == [False, False, False, True, False, False]
    assert masks[("out-of-vocabulary share", "0%-10%")][0]
    assert masks[("out-of-vocabulary share", ">50%-100%")][5]


def test_slice_metrics_handles_empty_slices():
    y = np.array([0, 1, 2, 1])
    p = np.array([0, 1, 1, 1])
    masks = {("all", "all rows"): np.ones(4, bool), ("x", "empty"): np.zeros(4, bool)}
    rows = F.slice_metrics(y, p, masks, NAMES)
    assert rows[0]["macro_f1"] == pytest.approx(E.evaluate(y, p, NAMES)["macro_f1"])
    assert rows[0]["label_share"]["neutral"] == 0.5
    assert rows[1]["n"] == 0 and "macro_f1" not in rows[1]


# --- integration: synthetic project only ------------------------------------------------
WORDS = {
    0: ["awful", "terrible", "hate", "worst", "angry"],
    1: ["meeting", "tuesday", "schedule", "report", "agenda"],
    2: ["great", "love", "wonderful", "best", "happy"],
}
TEST_ONLY = "zzztestonlytoken"


def _rows(n, offset, extra=""):
    out = []
    for i in range(n):
        for label, words in WORDS.items():
            tail = extra
            if extra and i % 3 == 0:
                tail += " \N{GRINNING FACE}"
            if extra and i % 3 == 1:
                tail += " ..."
            out.append((f"fixture {words[i % 5]} {words[(i + 2) % 5]} item{offset + i} {tail}".strip(), label))
    return out


SPLITS = {"train": _rows(24, 0), "val": _rows(6, 1000), "test": _rows(7, 2000, TEST_ONLY)}
GRID = {
    "bootstrap": {"resamples": 30, "confidence": 0.95},
    "vader": {"neutral_threshold_grid": [0.05]},
    "tfidf": {"lowercase": True, "token_pattern": r"(?u)[#@]?\w+(?:'\w+)*",
              "ngram_range_grid": [[1, 1]], "min_df": 1, "max_df": 1.0, "sublinear_tf": True},
    "logreg": {"C_grid": [1.0], "class_weight_grid": [None], "max_iter": 1000},
    "linear_svm": {"C_grid": [0.3], "class_weight_grid": ["balanced"], "max_iter": 5000},
}
FINAL = {"bootstrap": {"resamples": 40, "confidence": 0.95}}


@pytest.fixture
def ready(synthetic_project):
    """Synthetic project after Phase 3 and Phase 4, with the approved SVM setting available."""
    synthetic_project.remote.files = synthetic_files(SPLITS)
    cfg = synthetic_project.rebuild({"baselines": GRID, "final_evaluation": FINAL})
    download_dataset(cfg, force=True, fetch=synthetic_project.remote, sleep=lambda s: None)
    build.build(cfg)
    T.run(cfg, figures=False)
    return cfg, synthetic_project


@pytest.fixture
def spy_loads(monkeypatch):
    seen = []
    real = build.load_processed

    def spy(config, split, verify=True):
        seen.append(split)
        return real(config, split, verify)

    monkeypatch.setattr(build, "load_processed", spy)
    return seen


def test_final_run_writes_labelled_consistent_results(ready, spy_loads):
    cfg, _ = ready
    raw_before = {p.name: p.read_bytes() for p in cfg.dataset_dir.iterdir()}
    r = F.run_final_evaluation(cfg, figures=True)
    assert spy_loads == ["val", "test"]
    assert r["label"].startswith("FINAL HOLDOUT RESULTS")
    assert r["validation_reproduced"]["matches_phase4"] is True
    assert r["model"]["params"] == {"ngram_range": [1, 1], "C": 0.3, "class_weight": "balanced"}

    saved = json.loads(F.results_path(cfg).read_text(encoding="utf-8"))
    assert saved["test"]["macro_f1"] == r["test"]["macro_f1"]
    preds = pd.read_parquet(cfg.root / cfg.raw["final_evaluation"]["predictions_dir"] / F.PREDICTIONS_FILENAME)
    assert len(preds) == len(SPLITS["test"])
    again = E.evaluate(preds["label"].to_numpy(), preds["pred"].to_numpy(), NAMES)
    assert again["confusion_matrix"] == saved["test"]["confusion_matrix"]
    assert saved["model"]["model_sha256"] == F.sha256_file(model_paths(cfg, "tfidf_linear_svm")[0])
    d = saved["prior_shift_decomposition"]
    assert d["test_accuracy"] == pytest.approx(saved["test"]["accuracy"])
    assert d["class_mix_effect"] + d["per_class_recall_effect"] == pytest.approx(d["total_change"])
    assert sum(saved["class_distribution"]["test"].values()) == len(SPLITS["test"])
    emoji_yes = next(s for s in saved["slices"]["test"] if s["group"] == "contains emoji" and s["value"] == "yes")
    assert emoji_yes["n"] == 3 * 3  # i = 0, 3, 6 for each of three classes

    text = F.results_path(cfg).read_text(encoding="utf-8")
    assert "_samples" not in text
    assert TEST_ONLY not in text and "fixture" not in text   # no tweet text in committed metrics
    report = (F.results_path(cfg).parent / F.TEST_REPORT_FILENAME).read_text(encoding="utf-8")
    assert report.startswith("FINAL HOLDOUT RESULTS")
    for name in saved["figures"]:
        assert (cfg.path("figures") / name).stat().st_size > 0
    assert {p.name: p.read_bytes() for p in cfg.dataset_dir.iterdir()} == raw_before


def test_final_run_is_single_use(ready):
    cfg, _ = ready
    F.run_final_evaluation(cfg, figures=False)
    with pytest.raises(F.FinalEvaluationError, match="already exists"):
        F.run_final_evaluation(cfg, figures=False)


def test_wrong_approved_params_stop_before_test_is_read(ready, spy_loads):
    _, sp = ready
    cfg = sp.rebuild({"baselines": GRID, "final_evaluation": {**FINAL, "expected_params": {
        "ngram_range": [1, 1], "C": 1.0, "class_weight": "balanced"}}})
    with pytest.raises(F.FinalEvaluationError, match="C 0.3 != 1.0"):
        F.run_final_evaluation(cfg, figures=False)
    assert "test" not in spy_loads
    assert not F.results_path(cfg).exists()


def test_tampered_model_binary_is_refused(ready, spy_loads):
    cfg, _ = ready
    path = model_paths(cfg, "tfidf_linear_svm")[0]
    path.write_bytes(path.read_bytes() + b"\0")
    with pytest.raises(Exception, match="does not match its model card"):
        F.run_final_evaluation(cfg, figures=False)
    assert "test" not in spy_loads


def test_changed_processed_data_is_refused(ready, spy_loads):
    cfg, _ = ready
    manifest = build.processed_dir(cfg) / build.MANIFEST_FILENAME
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["outputs"]["train.parquet"]["sha256"] = "0" * 64
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(F.FinalEvaluationError, match="different train.parquet"):
        F.run_final_evaluation(cfg, figures=False)
    assert "test" not in spy_loads


def test_validation_mismatch_stops_before_test_is_read(ready, spy_loads):
    cfg, _ = ready
    path = cfg.root / cfg.raw["baselines"]["results_dir"] / T.RESULTS_FILENAME
    data = json.loads(path.read_text(encoding="utf-8"))
    cm = data["models"]["tfidf_linear_svm"]["val"]["confusion_matrix"]
    cm[0][0] += 1
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(F.FinalEvaluationError, match="does not reproduce"):
        F.run_final_evaluation(cfg, figures=False)
    assert spy_loads == ["val"]
