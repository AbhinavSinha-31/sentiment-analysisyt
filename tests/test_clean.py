"""Unit tests for commentscope.preprocessing.clean: one block per transformation."""

from __future__ import annotations

import pandas as pd
import pytest

from commentscope.preprocessing import clean

BS = "\\"  # a literal backslash, so escapes below are six plain characters


# --- 1. literal escapes -------------------------------------------------------------
def test_confirmed_literal_escapes_are_decoded():
    assert clean.decode_literal_escapes(f"don{BS}u2019t") == "don’t"
    assert clean.decode_literal_escapes(f"a{BS}u002cb") == "a,b"
    assert clean.decode_literal_escapes(f"a{BS}u002Cb") == "a,b"  # case-insensitive hex


def test_unconfirmed_escapes_and_other_backslashes_are_left_alone():
    for text in (f"caf{BS}u00e9", f"say {BS}\"hi{BS}\"", f"{BS}u20", "C:" + BS + "path"):
        assert clean.decode_literal_escapes(text) == text


# --- 2. escaped quotation marks -----------------------------------------------------
Q = '"'


@pytest.mark.parametrize("raw, expected", [
    (f"fixture {BS}{Q*2}word{BS}{Q*2} here", 'fixture "word" here'),      # JSON + 1x CSV doubling
    (f"fixture {BS}{Q*4}two.{BS}{Q*4} end", 'fixture "two." end'),           # JSON + 2x CSV doubling
    (f"{Q}text {BS}{Q*2}quoted{BS}{Q*3}", f'{Q}text "quoted"{Q}'),        # run of 3 = escape + closing quote
    (f"{Q}x {BS}{Q*4}y{BS}{Q*5}", f'{Q}x "y"{Q}'),                         # run of 5 = escape + closing quote
])
def test_serialised_escaped_quotes_are_decoded(raw, expected):
    assert clean.decode_escaped_quotes(raw) == expected


@pytest.mark.parametrize("text", [
    f"fixture face /o{BS}{Q}",           # backslash emoticon followed by a quote: not an escape
    f"C:{BS}temp{BS}file",                 # backslashes without quotes
    f"{BS}m/ rock on",
    f'plain "quote" and ""doubled""',      # no backslash: untouched
])
def test_backslashes_that_are_not_serialised_quotes_are_kept(text):
    assert clean.decode_escaped_quotes(text) == text


def test_escaped_quote_decoding_is_idempotent_and_runs_in_pipeline():
    raw = f"  {Q}He said {BS}{Q*2}don{BS}u2019t{BS}{Q*2} &amp; left{Q} "
    once = clean.clean_text(raw)
    assert once == "\"He said \"don't\" & left\""
    assert clean.clean_text(once) == once


# --- 3. HTML entities ---------------------------------------------------------------
@pytest.mark.parametrize("raw, expected", [
    ("Tom &amp; Jerry", "Tom & Jerry"),
    ("&lt;3 &gt;", "<3 >"),
    ("it&#039;s &#39;ok&#39;", "it's 'ok'"),
    ("&quot;hi&quot;", '"hi"'),
    ("&#x1F600;", "\U0001F600"),
    ("&uuml;ber", "über"),
    ("&amp;lt;3", "<3"),  # double-encoded: decoded until stable
])
def test_html_entities_are_decoded(raw, expected):
    assert clean.decode_html_entities(raw) == expected


@pytest.mark.parametrize("text", ["AT&T", "&notice", "R&D team", "&Blue; sky", "a & b", "&now",
                                  "&copyright;", "&ampersand;"])
def test_html_decoding_requires_well_formed_known_entities(text):
    # html.unescape("&notice") would give "¬ice"; semicolon-terminated matching prevents that.
    assert clean.decode_html_entities(text) == text


def test_html_decoding_is_bounded():
    deep = "&" + "amp;" * 10 + "lt;"
    assert clean.decode_html_entities(deep, max_passes=3).count("amp;") == 7


# --- 4. NFC -------------------------------------------------------------------------
def test_nfc_composes_but_does_not_apply_compatibility_mappings():
    assert clean.normalise_unicode_nfc("café") == "café"
    assert clean.normalise_unicode_nfc("Ａ") == "Ａ"  # fullwidth A stays (NFKC would change it)


# --- 5. apostrophes -----------------------------------------------------------------
@pytest.mark.parametrize("variant", list(clean.APOSTROPHE_VARIANTS))
def test_apostrophe_variants_become_ascii_and_contractions_survive(variant):
    assert clean.standardise_apostrophes(f"don{variant}t") == "don't"


def test_grave_and_acute_accents_are_not_apostrophes():
    for text in ("`code`", "café", "don´t"):
        assert clean.standardise_apostrophes(text) == text


# --- 6. ellipses --------------------------------------------------------------------
ELL = "\N{HORIZONTAL ELLIPSIS}"


@pytest.mark.parametrize("raw, expected", [
    (f"wait{ELL}", "wait..."),
    (f"a{ELL}b", "a...b"),
    (f"wait.{ELL}", "wait...."),          # each U+2026 becomes exactly three dots
    (f"wait{ELL}{ELL}", "wait......"),
])
def test_unicode_ellipsis_becomes_three_dots(raw, expected):
    assert clean.standardise_ellipses(raw) == expected


@pytest.mark.parametrize("text", [
    "wait...", "wait....", "wait.....", "so........ tired", "....", "end.", "hm.. ok",
    "3.14 and v1.2.3",
])
def test_ascii_dot_runs_are_preserved_exactly(text):
    assert clean.standardise_ellipses(text) == text
    assert clean.clean_text(text) == text  # the full pipeline does not touch them either


def test_long_dot_runs_keep_their_length_through_full_pipeline():
    raw = f"really.......... ok{ELL} fine.... "
    assert clean.clean_text(raw) == "really.......... ok... fine...."


# --- 7. whitespace ------------------------------------------------------------------
def test_only_outer_whitespace_is_stripped():
    assert clean.strip_outer_whitespace("  two  spaces inside \t ") == "two  spaces inside"
    assert clean.strip_outer_whitespace(" nbsp ") == "nbsp"


# --- full pipeline ------------------------------------------------------------------
def test_clean_text_applies_all_steps_in_order():
    raw = f"  I don{BS}u2019t know{BS}u002c Tom &amp; Jerry… "
    assert clean.clean_text(raw) == "I don't know, Tom & Jerry..."


def test_emoji_case_hashtags_mentions_urls_are_preserved():
    raw = "LOVE it \U0001F600\U0001F44D #Great @user http://t.co/AbC ❤️ "
    assert clean.clean_text(raw) == raw.strip()


def test_clean_text_is_idempotent_on_mixed_input():
    samples = [
        f"don{BS}u2019t &amp;amp; stop… ",
        "already clean",
        "‘quoted’ .... &lt;3 \U0001F600",
        "",
        "   ",
    ]
    for s in samples:
        once = clean.clean_text(s)
        assert clean.clean_text(once) == once


def test_clean_text_rejects_non_strings():
    with pytest.raises(TypeError):
        clean.clean_text(None)  # type: ignore[arg-type]


def test_clean_series_keeps_index_and_does_not_mutate():
    s = pd.Series(["a… ", " b"], index=[10, 20])
    before = s.copy()
    out = clean.clean_series(s)
    assert out.tolist() == ["a...", "b"]
    assert out.index.tolist() == [10, 20]
    pd.testing.assert_series_equal(s, before)


def test_step_change_counts_are_sequential():
    s = pd.Series([f"x{BS}u2019s ", "plain", "y…"])
    counts = clean.step_change_counts(s)
    assert list(counts) == [step.name for step in clean.STEPS]
    assert counts["decode_literal_escapes"] == 1
    assert counts["standardise_apostrophes"] == 1  # the decoded U+2019 is then standardised
    assert counts["standardise_ellipses"] == 1
    assert counts["strip_outer_whitespace"] == 1


def test_describe_pipeline_lists_every_step():
    d = clean.describe_pipeline()
    assert d["version"] == clean.CLEANING_VERSION
    assert [s["name"] for s in d["steps"]] == [s.name for s in clean.STEPS]
    assert set(d["confirmed_literal_escapes"]) == {BS + "u2019", BS + "u002c"}


def test_whole_text_quotation_marks_are_preserved():
    # Decision (preprocessing_report.md section 2.3): outer quotes are not removed, because a
    # CSV wrapper cannot be told apart from a genuine quotation row by row.
    for text in ('"Fixture headline, quoted in full"', '"a ""doubled"" inner quote"'):
        assert clean.clean_text(text) == text
