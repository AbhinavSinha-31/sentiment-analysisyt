"""Checks against the real downloaded TweetEval files.

Skipped automatically when the data has not been downloaded, so the unit suite
stays offline. Run ``python -m commentscope.data.download`` first.
"""

from __future__ import annotations

import pytest

from commentscope.data.load import load_all
from commentscope.data.validate import validate

pytestmark = pytest.mark.data


@pytest.fixture
def real_config(repo_config):
    if not (repo_config.dataset_dir / "train_text.txt").is_file():
        pytest.skip("TweetEval not downloaded")
    return repo_config


def test_real_dataset_has_no_failing_checks(real_config):
    report = validate(real_config)
    failing = [c for c in report["checks"] if c["status"] == "fail"]
    assert not failing, failing


def test_real_splits_are_aligned_and_labelled(real_config):
    splits = load_all(real_config)
    for split, df in splits.items():
        assert set(df["label"].unique()) <= {0, 1, 2}, split
        assert df["text"].notna().all()
        assert df["id"].is_unique


@pytest.fixture(scope="module")
def real_prepared():
    from commentscope.config import load_config
    from commentscope.preprocessing import build

    config = load_config()
    if not (config.dataset_dir / "train_text.txt").is_file():
        pytest.skip("TweetEval not downloaded")
    return config, build.prepare(config)  # in memory: writes nothing


def test_real_preprocessing_keeps_val_and_test_rows(real_prepared):
    config, (final, result, stats) = real_prepared
    expected = config.dataset["expected_split_sizes"]
    assert len(final["val"]) == expected["val"]
    assert len(final["test"]) == expected["test"]
    d = stats["train_dedup"]
    assert d["original_rows"] == expected["train"]
    assert d["final_rows"] == len(final["train"]) == d["original_rows"] - d["removed_total"]
    assert d["removed_total"] == d["removed_duplicate_rows"] + d["removed_conflicting_rows"]


def test_real_cleaning_removes_targeted_artefacts_only(real_prepared):
    _, (final, _, stats) = real_prepared
    for split, s in stats["cleaning"].items():
        after = s["rows_matching_after_cleaning"]
        for name in ("confirmed_literal_escape", "serialised_escaped_quote", "unicode_ellipsis",
                     "apostrophe_variant", "outer_whitespace"):
            assert after[name] == 0, (split, name)
        assert s["empty_after_cleaning"] == 0, split
        assert s["ends_with_ellipsis_marker"]["raw"] == s["ends_with_ellipsis_marker"]["cleaned"], split


def test_real_cleaning_is_idempotent(real_prepared):
    from commentscope.preprocessing.clean import clean_text

    _, (final, _, _) = real_prepared
    for split, df in final.items():
        assert (df["cleaned_text"].map(clean_text) == df["cleaned_text"]).all(), split


def test_real_processed_train_has_no_duplicates_or_cross_split_overlap(real_prepared):
    from commentscope.preprocessing.dedup import dedup_key

    _, (final, _, stats) = real_prepared
    assert final["train"]["cleaned_text"].map(dedup_key).is_unique
    assert all(v == 0 for v in stats["cross_split_overlap_after_cleaning"].values())


def test_real_test_conflicts_are_documented_not_removed(real_prepared):
    config, (final, _, stats) = real_prepared
    groups = stats["test_conflicting_label_groups"]
    assert len(groups) == 3
    ids = [i for g in groups for i in g["ids"]]
    assert len(ids) == 7
    assert set(ids) <= set(final["test"]["id"])
    assert len(final["test"]) == config.dataset["expected_split_sizes"]["test"]


def test_real_long_dot_runs_are_preserved(real_prepared):
    _, (final, _, _) = real_prepared
    for split, df in final.items():
        # Rows without U+2026: every run of >= 4 dots must be identical before and after.
        plain = df[~df["raw_text"].str.contains("\N{HORIZONTAL ELLIPSIS}", regex=False)]
        before = plain["raw_text"].str.findall(r"\.{4,}")
        after = plain["cleaned_text"].str.findall(r"\.{4,}")
        assert before.tolist() == after.tolist(), split
        assert before.map(len).sum() > 0, split  # the check is not vacuous
