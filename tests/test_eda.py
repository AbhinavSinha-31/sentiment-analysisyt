"""Unit tests for commentscope.analysis.eda on small hand-built frames with known answers."""

from __future__ import annotations

from collections import Counter

import pandas as pd
import pytest

from commentscope.analysis import eda

MAPPING = {0: "negative", 1: "neutral", 2: "positive"}


def frame(split: str, rows: list[tuple[str, int]]) -> pd.DataFrame:
    return pd.DataFrame({
        "id": [f"{split}-{i:05d}" for i in range(len(rows))],
        "split": split,
        "text": [t for t, _ in rows],
        "label": pd.Series([lab for _, lab in rows], dtype="int8"),
        "label_name": [MAPPING[lab] for _, lab in rows],
    })


@pytest.fixture
def splits():
    return {
        "train": frame("train", [
            ("I love it ", 2), ("i LOVE it", 2), ("hate this ", 0), ("Hate  this", 1),
            ("meh ok ", 1), ("#Great day @user ", 2),
        ]),
        "test": frame("test", [("love love ", 2), ("brand new words ", 1), ("hate ", 0)]),
    }


def test_eda_tokens_and_word_count():
    assert eda.eda_tokens("Don't LOVE #Mondays @user!") == ["don't", "love", "#mondays", "@user"]
    assert eda.word_count("  two   words ") == 2
    assert eda.eda_tokens("") == []


def test_structure_summary_counts(splits):
    df = splits["train"].copy()
    df.loc[0, "text"] = ""
    df.loc[1, "text"] = "   "
    s = eda.structure_summary({"train": df})
    assert s.loc["train", "rows"] == 6
    assert s.loc["train", "empty_text"] == 1
    assert s.loc["train", "whitespace_only_text"] == 1
    assert s.loc["train", "missing_text"] == 0


def test_inputs_are_not_mutated(splits):
    before = {k: v.copy() for k, v in splits.items()}
    eda.structure_summary(splits)
    eda.length_frame(splits)
    eda.duplicate_summary(splits["train"])
    eda.surface_features(splits)
    for k in splits:
        pd.testing.assert_frame_equal(splits[k], before[k])


def test_label_distribution_sums_to_one(splits):
    dist = eda.label_distribution(splits, MAPPING)
    assert len(dist) == 6
    sums = dist.groupby("split")["proportion"].sum()
    assert sums.round(12).eq(1.0).all()
    train = dist[dist.split == "train"].set_index("label_name")["count"].to_dict()
    assert train == {"negative": 1, "neutral": 2, "positive": 3}


def test_length_frame_strips_outer_whitespace(splits):
    lengths = eda.length_frame(splits)
    first = lengths.iloc[0]
    assert (first.n_chars, first.n_words) == (len("I love it"), 3)
    summary = eda.length_summary(lengths, "n_words")
    assert summary.loc["test", "count"] == 3
    assert summary.loc["test", "max"] == 3
    assert list(summary.columns)[:3] == ["count", "mean", "std"]


def test_collapsed_length():
    bs = "\\"
    assert eda.collapsed_length(f"don{bs}u2019t &amp; go") == len("don't & go")
    assert eda.collapsed_length("plain text") == 10
    lengths = eda.length_frame({"x": frame("x", [(f"a{bs}u002cb ", 1)])})
    assert (lengths.n_chars[0], lengths.n_chars_collapsed[0]) == (8, 3)


def test_surface_features_rates(splits):
    feats = eda.surface_features(splits)
    assert feats.loc["hashtag", "train"] == pytest.approx(1 / 6)
    assert feats.loc["user_placeholder (@user)", "train"] == pytest.approx(1 / 6)
    assert feats.loc["emoji", "train"] == 0
    dots = eda.surface_features({"d": frame("d", [("cut off... ", 1), ("cut off… ", 1), ("whole", 1), ("a.. ", 1)])})
    assert dots.loc["ends_with_three_dots (...)", "d"] == 0.25
    assert dots.loc["ends_with_ellipsis_char (…)", "d"] == 0.25
    with_emoji = {"x": frame("x", [("nice 😀", 2), ("plain", 1)])}
    f2 = eda.surface_features(with_emoji)
    assert f2.loc["emoji", "x"] == 0.5
    assert f2.loc["non_ascii_char", "x"] == 0.5


def test_literal_escapes_are_detected_but_real_characters_are_not():
    bs = "\\"
    escaped = frame("a", [(f"don{bs}u2019t stop{bs}u002C go", 1), ("plain", 1)])
    real = frame("b", [("don’t stop, go", 1)])
    feats = eda.surface_features({"a": escaped, "b": real})
    assert feats.loc["literal \\uXXXX escape", "a"] == 0.5
    assert feats.loc["literal \\uXXXX escape", "b"] == 0
    assert feats.loc["non_ascii_char", "a"] == 0  # escapes are plain ASCII text
    assert feats.loc["non_ascii_char", "b"] == 1
    counts = eda.literal_escape_counts({"a": escaped, "b": real})
    assert counts.loc[bs + "u2019", "a"] == 1
    assert counts.loc[bs + "u002c", "a"] == 1  # case-folded code
    assert counts.loc[bs + "u2019", "b"] == 0
    assert counts.loc[bs + "u2019", "decodes_to"] == "’"
    assert counts.loc[bs + "u002c", "decodes_to"] == ","


def test_vocabulary_oov(splits):
    toks = {k: eda.tokens_by_row(v) for k, v in splits.items()}
    vs = eda.vocabulary_stats(toks, reference="train")
    # test tokens: love, love, brand, new, words, hate -> brand/new/words unseen in train
    assert vs.loc["test", "tokens"] == 6
    assert vs.loc["test", "oov_types_vs_train"] == 3
    assert vs.loc["test", "oov_token_rate_vs_train"] == pytest.approx(3 / 6)
    assert vs.loc["train", "oov_token_rate_vs_train"] == 0


def test_term_counts_filters_and_top_terms():
    counts = eda.term_counts([["the", "love", "@user", "amp", "a", "42", "love", "hate"]])
    assert counts == Counter({"love": 2, "hate": 1})
    top = eda.top_terms(counts, n=5)
    assert top["term"].tolist() == ["love", "hate"]
    assert top["per_10k"].sum() == pytest.approx(1e4)


def test_distinctive_terms_direction():
    class_counts = {
        "positive": Counter({"love": 50, "day": 20}),
        "negative": Counter({"hate": 50, "day": 20}),
    }
    d = eda.distinctive_terms(class_counts, n=2, min_count=5)
    top_pos = d[d["class"] == "positive"].iloc[0]
    top_neg = d[d["class"] == "negative"].iloc[0]
    assert (top_pos.term, top_neg.term) == ("love", "hate")
    assert top_pos.z > 0
    day = d[(d["class"] == "positive") & (d.term == "day")]
    assert day.empty or abs(day.iloc[0].z) < top_pos.z


def test_duplicate_summary_and_projection(splits):
    s = eda.duplicate_summary(splits["train"])
    # groups: "i love it" x2 (both positive, consistent); "hate this" x2 (negative/neutral, conflicting)
    assert s["rows"] == 6
    assert s["exact_duplicate_rows"] == 0  # differ in case/whitespace only
    assert s["normalised_unique_texts"] == 4
    assert s["normalised_duplicate_rows"] == 2
    assert s["duplicate_groups"] == 2
    assert s["conflicting_label_groups"] == 1
    assert s["rows_in_conflicting_groups"] == 2
    # keep one "i love it", drop both "hate this", keep "meh ok" and "#great day @user"
    assert s["projected_rows_after_phase3_policy"] == 3
    groups = eda.duplicate_groups(splits["train"])
    conflict = groups[groups.n_labels > 1].iloc[0]
    assert conflict.normalised_text == "hate this"
    assert conflict.labels == "negative, neutral"


def test_label_shift_identical_and_different():
    same = eda.label_shift({"a": 10, "b": 30}, {"a": 20, "b": 60})
    assert same["chi2"] == pytest.approx(0)
    assert same["p_value"] == pytest.approx(1)
    assert same["jensen_shannon_distance"] == pytest.approx(0, abs=1e-12)
    assert same["total_variation"] == pytest.approx(0)
    diff = eda.label_shift({"a": 50, "b": 50}, {"a": 90, "b": 10})
    assert diff["total_variation"] == pytest.approx(0.4)
    assert 0 < diff["cramers_v"] <= 1
    assert diff["p_value"] < 0.001


def test_numeric_shift():
    r = eda.numeric_shift(pd.Series([1, 2, 3, 4]), pd.Series([1, 2, 3, 4]))
    assert r["ks_statistic"] == 0
    r2 = eda.numeric_shift(pd.Series([1, 1, 1]), pd.Series([9, 9, 9]))
    assert r2["ks_statistic"] == 1


def test_constant_prediction_metrics():
    y = pd.Series([0, 1, 1, 1, 2])
    m = eda.constant_prediction_metrics(y, predicted_label=1, labels=[0, 1, 2])
    assert m["accuracy"] == pytest.approx(3 / 5)
    assert m["macro_recall"] == pytest.approx(1 / 3)
    # F1 for class 1: precision 3/5, recall 1 -> 0.75; others 0
    assert m["macro_f1"] == pytest.approx(0.75 / 3)
