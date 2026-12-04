"""End-to-end tests of the Phase 3 build on a throwaway synthetic project (offline)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from commentscope.data.download import IntegrityError, download_dataset
from commentscope.data.load import load_all
from commentscope.preprocessing import build, clean
from commentscope.utils.io import read_json
from commentscope.utils.provenance import sha256_file

from conftest import synthetic_files

BS = "\\"

# Synthetic unit-test inputs only (never training data).
ROWS = {
    "train": [
        (f"fixture don{BS}u2019t stop ", 0),        # 0 kept
        ("fixture don't stop", 0),                  # 1 duplicate of 0 after cleaning
        ("fixture Tom &amp; Jerry &amp;lt;3 ", 2),  # 2 kept
        ("fixture Hate  THIS ", 0),                 # 3 conflicting
        ("fixture hate this", 1),                   # 4 conflicting
        ("fixture wait for it…", 1),           # 5 kept
        ("fixture wait for it... ", 1),             # 6 duplicate of 5 after cleaning
        ("fixture great \U0001F600 day ", 2),       # 7 kept
        (f'"fixture said {BS}""wow{BS}"" twice, then left" ', 2),  # 8 kept: escaped quotes decoded
        ("fixture so tired.......... ", 0),         # 9 kept: long dot run preserved
    ],
    "val": [("fixture copy ", 1), ("fixture copy", 1), ("fixture val row… ", 2)],
    "test": [("fixture same ", 0), ("fixture same", 2), ("fixture ‘quote’ ", 1)],
}


def install(project, rows=ROWS):
    project.remote.files = synthetic_files(rows)
    download_dataset(project.config, force=True, fetch=project.remote, sleep=lambda s: None)
    return project.config


@pytest.fixture
def cfg(synthetic_project):
    return install(synthetic_project)


def test_build_outputs_have_expected_rows_and_columns(cfg):
    summary = build.build(cfg)
    train = build.load_processed(cfg, "train")
    val = build.load_processed(cfg, "val")
    test = build.load_processed(cfg, "test")
    assert list(train.columns) == build.COLUMNS
    assert train["id"].tolist() == ["train-00000", "train-00002", "train-00005", "train-00007",
                                    "train-00008", "train-00009"]
    assert (len(val), len(test)) == (3, 3)  # val/test never deduplicated
    assert summary["train_dedup"] == {
        "original_rows": 10, "final_rows": 6, "removed_total": 4,
        "removed_duplicate_rows": 2, "removed_conflicting_rows": 2,
        "duplicate_groups_consistent": 2, "duplicate_groups_conflicting": 1,
    }
    assert summary["duplicates_before_policy"]["test"]["conflicting_label_groups"] == 1
    assert summary["final_rows"] == {"train": 6, "val": 3, "test": 3}


def test_conflicting_test_groups_are_documented_and_kept(cfg):
    summary = build.build(cfg)
    groups = summary["test_conflicting_label_groups"]
    assert [(g["ids"], g["labels"]) for g in groups] == [
        (["test-00000", "test-00001"], ["negative", "positive"])
    ]
    test = build.load_processed(cfg, "test")
    assert {"test-00000", "test-00001"} <= set(test["id"])  # never removed


def test_quote_evidence_is_recorded_for_every_split(cfg):
    summary = build.build(cfg)
    ev = summary["quote_evidence_raw"]
    assert set(ev) == {"train", "val", "test"}
    assert ev["train"]["escaped_quotes"]["run_length_counts"] == {"2": 2}
    assert ev["train"]["outer_quotes"]["wrapped"] == 1


def test_raw_text_is_preserved_and_cleaned_text_is_derived(cfg):
    build.build(cfg)
    raw = load_all(cfg)
    for split in ("train", "val", "test"):
        out = build.load_processed(cfg, split)
        src = raw[split].set_index("id").loc[out["id"]]
        assert out["raw_text"].tolist() == src["text"].tolist()
        assert out["cleaned_text"].tolist() == [clean.clean_text(t) for t in src["text"]]
        assert out["label"].tolist() == src["label"].tolist()
    train = build.load_processed(cfg, "train")
    assert train.loc[0, "cleaned_text"] == "fixture don't stop"
    assert train.loc[1, "cleaned_text"] == "fixture Tom & Jerry <3"
    assert train.loc[2, "cleaned_text"] == "fixture wait for it..."
    assert train.loc[3, "cleaned_text"] == "fixture great \U0001F600 day"
    assert train.loc[4, "cleaned_text"] == '"fixture said "wow" twice, then left"'  # outer quotes kept
    assert train.loc[5, "cleaned_text"] == "fixture so tired.........."


def test_raw_files_and_manifest_are_unchanged(cfg):
    manifest_path = cfg.path("manifest")
    manifest_before = manifest_path.read_bytes()
    hashes = {f: sha256_file(cfg.dataset_dir / f) for f in cfg.dataset["files"]}
    summary = build.build(cfg)
    assert manifest_path.read_bytes() == manifest_before
    assert {f: sha256_file(cfg.dataset_dir / f) for f in cfg.dataset["files"]} == hashes
    assert summary["raw_inputs_sha256"] == hashes


def test_build_is_deterministic(cfg):
    first = build.build(cfg)["outputs"]
    second = build.build(cfg)["outputs"]
    assert first == second


def test_summary_contains_no_tweet_text(cfg):
    build.build(cfg)
    body = build.summary_path(cfg).read_text(encoding="utf-8")
    for rows in ROWS.values():
        for text, _ in rows:
            assert text.strip() not in body
            assert clean.clean_text(text) not in body


def test_removal_log_records_reason_and_kept_row(cfg):
    summary = build.build(cfg)
    log = pd.read_parquet(build.processed_dir(cfg) / build.REMOVED_FILENAME)
    by_id = log.set_index("id")
    assert by_id.loc["train-00001", "reason"] == "duplicate"
    assert by_id.loc["train-00001", "kept_id"] == "train-00000"
    assert by_id.loc["train-00006", "kept_id"] == "train-00005"
    assert set(by_id.loc[["train-00003", "train-00004"], "reason"]) == {"conflicting_labels"}
    assert {r["id"] for r in summary["train_removed_rows"]} == set(log["id"])


def test_val_test_labels_and_text_do_not_affect_train(synthetic_project):
    cfg = install(synthetic_project)
    build.build(cfg)
    train_hash = sha256_file(build.processed_dir(cfg) / "train.parquet")
    removed_hash = sha256_file(build.processed_dir(cfg) / build.REMOVED_FILENAME)

    altered = {
        "train": ROWS["train"],
        "val": [("fixture something else", 0)],
        "test": [(t + " changed", (lab + 1) % 3) for t, lab in ROWS["test"]],  # flipped labels
    }
    # Start from a fresh download: the downloader rightly refuses changed bytes at a pinned commit.
    cfg.path("manifest").unlink()
    for f in cfg.dataset["files"]:
        (cfg.dataset_dir / f).unlink()
    cfg = install(synthetic_project, altered)
    build.build(cfg)
    assert sha256_file(build.processed_dir(cfg) / "train.parquet") == train_hash
    assert sha256_file(build.processed_dir(cfg) / build.REMOVED_FILENAME) == removed_hash


def test_tampered_raw_file_stops_the_build(cfg):
    path = cfg.dataset_dir / "train_text.txt"
    path.write_bytes(path.read_bytes() + b"tampered\n")
    with pytest.raises(IntegrityError):
        build.build(cfg)
    assert not (build.processed_dir(cfg) / "train.parquet").exists()


def test_load_processed_detects_modified_output(cfg):
    build.build(cfg)
    path = build.processed_dir(cfg) / "val.parquet"
    df = pd.read_parquet(path)
    df.loc[0, "label"] = 0
    df.to_parquet(path, index=False)
    with pytest.raises(IntegrityError):
        build.load_processed(cfg, "val")


def test_processed_manifest_matches_files(cfg):
    build.build(cfg)
    manifest = read_json(build.processed_dir(cfg) / build.MANIFEST_FILENAME)
    assert manifest["cleaning_pipeline"]["version"] == clean.CLEANING_VERSION
    for name, entry in manifest["outputs"].items():
        assert sha256_file(build.processed_dir(cfg) / name) == entry["sha256"]
    json.dumps(manifest)  # serialisable


def test_truncation_markers_are_preserved(cfg):
    summary = build.build(cfg)
    for split, stats in summary["cleaning"].items():
        marker = stats["ends_with_ellipsis_marker"]
        assert marker["raw"] == marker["cleaned"], split


def test_summary_keeps_pipeline_description_and_split_stats(cfg):
    summary = build.build(cfg)
    assert summary["cleaning_pipeline"]["version"] == clean.CLEANING_VERSION
    assert set(summary["cleaning"]) == {"train", "val", "test"}
    assert summary["safeguards"] == build.SAFEGUARDS
