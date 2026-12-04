"""Integration tests: synthetic raw files -> Phase 3 build -> Phase 4 training/evaluation.

Everything runs offline in a throwaway project. Texts are generated fixture strings, never
TweetEval data.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from commentscope.data.download import IntegrityError, download_dataset
from commentscope.models import predict as P
from commentscope.models import train as T
from commentscope.models.baselines import MODEL_NAMES
from commentscope.preprocessing import build
from commentscope.preprocessing.clean import clean_text

from conftest import synthetic_files

BS = "\\"
VAL_ONLY = "qqqvalonlytoken"
TEST_ONLY = "zzztestonlytoken"
WORDS = {
    0: ["awful", "terrible", "hate", "worst", "angry"],
    1: ["meeting", "tuesday", "schedule", "report", "agenda"],
    2: ["great", "love", "wonderful", "best", "happy"],
}


def rows(n_per_class: int, offset: int, extra: str = "") -> list[tuple[str, int]]:
    out = []
    for i in range(n_per_class):
        for label, words in WORDS.items():
            w = words[i % len(words)]
            w2 = words[(i + 2) % len(words)]
            out.append((f"fixture {w} {w2} item{offset + i} {extra}".strip() + " ", label))
    return out


SPLITS = {
    "train": rows(24, 0),
    "val": rows(6, 1000, VAL_ONLY),
    "test": rows(6, 2000, TEST_ONLY),
}

SMALL_GRID = {
    "bootstrap": {"resamples": 50, "confidence": 0.95},
    "vader": {"neutral_threshold_grid": [0.05, 0.5]},
    "tfidf": {"lowercase": True, "token_pattern": r"(?u)[#@]?\w+(?:'\w+)*",
              "ngram_range_grid": [[1, 1], [1, 2]], "min_df": 1, "max_df": 1.0, "sublinear_tf": True},
    "logreg": {"C_grid": [0.5, 4.0], "class_weight_grid": [None, "balanced"], "max_iter": 1000},
    "linear_svm": {"C_grid": [0.1, 1.0], "class_weight_grid": [None], "max_iter": 5000},
}


@pytest.fixture
def project(synthetic_project):
    synthetic_project.remote.files = synthetic_files(SPLITS)
    cfg = synthetic_project.rebuild({"baselines": SMALL_GRID})
    download_dataset(cfg, force=True, fetch=synthetic_project.remote, sleep=lambda s: None)
    build.build(cfg)
    return cfg


@pytest.fixture
def trained(project):
    return project, T.run(project, figures=False)


def test_run_trains_all_models_and_writes_results(trained):
    cfg, results = trained
    assert set(results["models"]) == set(MODEL_NAMES)
    assert results["selected_model"] == results["ranking"][0]
    assert results["protocol"]["test_split_read"] is False
    res_dir = cfg.root / cfg.raw["baselines"]["results_dir"]
    for name in (T.RESULTS_FILENAME, T.GRID_FILENAME, T.COMPARISON_FILENAME):
        assert (res_dir / name).is_file()
    grid = pd.read_csv(res_dir / T.GRID_FILENAME)
    assert len(grid) == 1 + 2 + 8 + 4
    assert grid.groupby("model")["selected"].sum().to_dict() == {m: 1 for m in MODEL_NAMES}
    for name in MODEL_NAMES:
        m = results["models"][name]
        assert m["val"]["n"] == len(SPLITS["val"])
        assert m["train"]["n"] == len(SPLITS["train"])
        assert (res_dir / f"classification_report_{name}_val.txt").is_file()


def test_ranking_follows_the_declared_selection_rule(trained):
    _, results = trained
    sel = results["protocol"]["selection"]
    keys = [T.selection_key(results["models"][m]["val"], sel) for m in results["ranking"]]
    assert keys == sorted(keys, reverse=True)


def test_majority_baseline_predicts_the_training_majority(trained):
    cfg, results = trained
    pipe, _ = P.load_model(cfg, "majority")
    train = build.load_processed(cfg, "train")
    majority = train["label"].value_counts().idxmax()
    assert set(pipe.predict(["anything at all", "fixture great"])) == {majority}


def test_test_split_is_never_read(project, monkeypatch):
    requested = []
    original = build.load_processed

    def spy(config, split, verify=True):
        requested.append(split)
        return original(config, split, verify)

    monkeypatch.setattr(build, "load_processed", spy)
    (build.processed_dir(project) / "test.parquet").unlink()  # training must not need it
    T.run(project, figures=False)
    assert set(requested) == {"train", "val"}
    with pytest.raises(T.TestSplitAccessError):
        T.load_split_for_phase4(project, "test")


def test_tfidf_is_fitted_on_train_only(trained):
    cfg, _ = trained
    train_text = build.load_processed(cfg, "train")["raw_text"].map(clean_text).tolist()
    for name in ("tfidf_logreg", "tfidf_linear_svm"):
        pipe, card = P.load_model(cfg, name)
        vec = pipe.named_steps["tfidf"]
        assert VAL_ONLY not in vec.vocabulary_ and TEST_ONLY not in vec.vocabulary_
        reference = TfidfVectorizer(**vec.get_params()).fit(train_text)
        assert vec.vocabulary_ == reference.vocabulary_
        np.testing.assert_allclose(vec.idf_, reference.idf_)
        assert card["tfidf_vocabulary_size"] == len(reference.vocabulary_)


def test_saved_models_verify_and_predict_raw_text_with_training_cleaning(trained):
    cfg, _ = trained
    mapping = cfg.label_mapping
    for name in MODEL_NAMES:
        pipe, card = P.load_model(cfg, name)
        assert card["data_fingerprints"]["processed_files_used"].keys() == {"train.parquet", "val.parquet"}
        escaped = f"  fixture I don{BS}u2019t love this &amp; it{BS}u002c great\N{HORIZONTAL ELLIPSIS} "
        canonical = "fixture I don't love this & it, great..."
        out = P.predict(pipe, [escaped, canonical], mapping)
        assert out["label"].iloc[0] == out["label"].iloc[1]  # identical after cleaning
        assert set(out["label_name"]) <= set(mapping.values())


def test_modified_model_file_is_refused(trained):
    cfg, _ = trained
    model_path, _ = P.model_paths(cfg, "tfidf_logreg")
    model_path.write_bytes(model_path.read_bytes() + b"\0")
    with pytest.raises(IntegrityError):
        P.load_model(cfg, "tfidf_logreg")


def test_training_is_deterministic(project):
    def stable(results):
        return {
            m: {"params": r["selected_params"], "val": r["val"], "train": r["train"], "ci": r["val_bootstrap_ci"]}
            for m, r in results["models"].items()
        }, results["ranking"]

    a = T.run(project, figures=False)
    grid_a = pd.read_csv(project.root / project.raw["baselines"]["results_dir"] / T.GRID_FILENAME)
    b = T.run(project, figures=False)
    grid_b = pd.read_csv(project.root / project.raw["baselines"]["results_dir"] / T.GRID_FILENAME)
    assert stable(a) == stable(b)
    cols = [c for c in grid_a.columns if c != "fit_seconds"]
    pd.testing.assert_frame_equal(grid_a[cols], grid_b[cols])


def test_committed_outputs_contain_no_text(trained):
    cfg, _ = trained
    res_dir = cfg.root / cfg.raw["baselines"]["results_dir"]
    body = "\n".join(p.read_text(encoding="utf-8") for p in res_dir.iterdir() if p.is_file())
    for split_rows in SPLITS.values():
        for text, _ in split_rows:
            assert clean_text(text) not in body
    assert VAL_ONLY not in body and TEST_ONLY not in body


def test_results_record_fingerprints_seed_and_versions(trained):
    cfg, results = trained
    fp = results["data_fingerprints"]
    manifest = json.loads((build.processed_dir(cfg) / build.MANIFEST_FILENAME).read_text(encoding="utf-8"))
    assert fp["processed_files_used"]["train.parquet"] == manifest["outputs"]["train.parquet"]
    assert "test.parquet" not in fp["processed_files_used"]
    assert results["seed"] == cfg.seed
    assert results["environment"]["packages"]["scikit-learn"]


def test_figures_are_written(trained):
    from commentscope.analysis.baseline_figures import make_figures

    cfg, results = trained
    grid = pd.read_csv(cfg.root / cfg.raw["baselines"]["results_dir"] / T.GRID_FILENAME)
    made = make_figures(results, grid, cfg.path("figures"))
    assert len(made) == 4
    for name in made:
        assert (cfg.path("figures") / name).read_bytes()[:4] == b"\x89PNG"
