"""Unit tests for the training duplicate policy (commentscope.preprocessing.dedup)."""

from __future__ import annotations

import pandas as pd
import pytest

from commentscope.preprocessing import dedup

NAMES = {0: "negative", 1: "neutral", 2: "positive"}


def frame(rows: list[tuple[str, int]], split: str = "train") -> pd.DataFrame:
    return pd.DataFrame({
        "id": [f"{split}-{i:05d}" for i in range(len(rows))],
        "split": split,
        "raw_text": [t for t, _ in rows],
        "cleaned_text": [t for t, _ in rows],
        "label": pd.Series([lab for _, lab in rows], dtype="int8"),
        "label_name": [NAMES[lab] for _, lab in rows],
    })


@pytest.fixture
def train():
    return frame([
        ("I love it", 2),        # 0 kept (first of consistent group)
        ("unique one", 1),       # 1 kept
        ("i  LOVE it", 2),       # 2 removed: duplicate of 0 after normalisation
        ("hate this", 0),        # 3 removed: conflicting group
        ("Hate this", 1),        # 4 removed: conflicting group
        ("I love it", 2),        # 5 removed: exact duplicate of 0
        ("HATE THIS ", 0),       # 6 removed: same conflicting group (3 members)
        ("another", 0),          # 7 kept
    ])


def test_dedup_key_normalises_case_whitespace_and_nfkc():
    assert dedup.dedup_key("  I   LOVE\tit ") == dedup.dedup_key("i love it")
    assert dedup.dedup_key("Ａ") == dedup.dedup_key("a")  # NFKC + casefold


def test_consistent_duplicates_keep_first_occurrence(train):
    r = dedup.deduplicate_training(train)
    assert r.kept["id"].tolist() == ["train-00000", "train-00001", "train-00007"]
    dups = r.removed[r.removed.reason == dedup.REASON_DUPLICATE]
    assert sorted(dups["id"]) == ["train-00002", "train-00005"]
    assert set(dups["kept_id"]) == {"train-00000"}


def test_every_member_of_a_conflicting_group_is_removed(train):
    r = dedup.deduplicate_training(train)
    conflicts = r.removed[r.removed.reason == dedup.REASON_CONFLICT]
    assert sorted(conflicts["id"]) == ["train-00003", "train-00004", "train-00006"]
    assert conflicts["kept_id"].isna().all()
    assert conflicts["group_id"].nunique() == 1
    assert not r.kept["cleaned_text"].str.lower().str.contains("hate").any()


def test_row_accounting_balances(train):
    s = dedup.deduplicate_training(train).stats
    assert s == {
        "original_rows": 8, "final_rows": 3, "removed_total": 5,
        "removed_duplicate_rows": 2, "removed_conflicting_rows": 3,
        "duplicate_groups_consistent": 1, "duplicate_groups_conflicting": 1,
    }


def test_no_duplicates_means_no_change():
    df = frame([("a", 0), ("b", 1), ("c", 2)])
    r = dedup.deduplicate_training(df)
    pd.testing.assert_frame_equal(r.kept, df)
    assert r.removed.empty


def test_input_is_not_mutated(train):
    before = train.copy()
    dedup.deduplicate_training(train)
    pd.testing.assert_frame_equal(train, before)


def test_result_does_not_depend_on_labels_outside_the_frame(train):
    # Policy uses only the rows it is given: identical input gives identical output.
    a = dedup.deduplicate_training(train)
    b = dedup.deduplicate_training(train.copy())
    pd.testing.assert_frame_equal(a.kept, b.kept)
    pd.testing.assert_frame_equal(a.removed, b.removed)


def test_duplicate_ids_are_rejected():
    df = frame([("a", 0), ("b", 1)])
    df.loc[1, "id"] = df.loc[0, "id"]
    with pytest.raises(ValueError):
        dedup.deduplicate_training(df)


def test_group_id_is_stable_and_hides_text():
    gid = dedup.group_id("hate this")
    assert gid == dedup.group_id("hate this") and len(gid) == 12
    assert "hate" not in gid


def test_duplicate_stats_report_without_removing(train):
    s = dedup.duplicate_stats(train)
    assert s == {
        "rows": 8, "unique_keys": 4, "rows_in_duplicate_groups": 6, "duplicate_groups": 2,
        "conflicting_label_groups": 1, "rows_in_conflicting_groups": 3,
    }


def test_duplicates_by_level_separates_raw_cleaned_and_normalised():
    df = frame([("a b", 0), ("a b", 0), ("A  b", 0), ("x", 1)])
    df.loc[3, "raw_text"] = "x "  # cleaning made row 3's text differ from its raw form
    df.loc[1, "raw_text"] = "a b "  # raw differs, cleaned identical
    levels = dedup.duplicates_by_level(df)
    assert levels == {"raw_exact": 0, "cleaned_exact": 1, "cleaned_normalised": 2}


def test_cross_split_overlap_counts_shared_keys():
    frames = {
        "train": frame([("Same text", 0), ("only train", 1)]),
        "val": frame([("same  TEXT", 2)], "val"),
        "test": frame([("only test", 1)], "test"),
    }
    assert dedup.cross_split_overlap(frames) == {"train__val": 1, "train__test": 0, "val__test": 0}


def test_conflicting_groups_lists_ids_and_labels_without_text(train):
    groups = dedup.conflicting_groups(train)
    assert len(groups) == 1
    g = groups[0]
    assert g["ids"] == ["train-00003", "train-00004", "train-00006"]
    assert g["labels"] == ["negative", "neutral", "negative"]
    assert g["group_id"] == dedup.group_id("hate this")
    assert "hate" not in str(g)
