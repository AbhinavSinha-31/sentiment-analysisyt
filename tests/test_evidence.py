"""Tests for the measurement helpers behind the quotation-mark decisions."""

from __future__ import annotations

import pandas as pd

from commentscope.preprocessing import evidence

BS, Q = "\\", '"'


def test_escaped_quote_runs_counts_run_lengths_and_text_end():
    raw = pd.Series([
        f"a {BS}{Q*2}x{BS}{Q*2} b ",     # two runs of 2
        f"{Q}c {BS}{Q*4}y{BS}{Q*5} ",     # run of 4, run of 5 at the end
        f"/o{BS}{Q}",                     # run of 1 at the end
        "no backslash",
    ])
    r = evidence.escaped_quote_runs(raw)
    assert r["rows_with_backslash_quote"] == 3
    assert r["run_length_counts"] == {"1": 1, "2": 2, "4": 1, "5": 1}
    assert r["run_length_counts_at_text_end"] == {"1": 1, "5": 1}


def test_is_csv_quoted_field():
    assert evidence.is_csv_quoted_field('"a, b"')
    assert evidence.is_csv_quoted_field('"say ""hi"" now"')
    assert not evidence.is_csv_quoted_field('"Mercy" said "change."')  # lone inner quotes
    assert not evidence.is_csv_quoted_field('no quotes')
    assert not evidence.is_csv_quoted_field('"')


def test_outer_quote_profile():
    raw = pd.Series([
        '"one, two" ',              # wrapped, CSV-shaped, comma
        '"say ""hi"""',             # wrapped, CSV-shaped, doubled inner quote
        '"just a headline"',        # wrapped, CSV-shaped, no trigger
        'plain, with comma',        # not wrapped, comma
        'plain',                    # not wrapped
    ])
    p = evidence.outer_quote_profile(raw)
    assert p["wrapped"] == 3
    assert p["wrapped_csv_shaped"] == 3
    assert p["wrapped_csv_shaped_with_comma_or_inner_quote"] == 2
    assert p["wrapped_with_doubled_inner_quote"] == 1
    assert p["p_wrapped_given_comma"] == 0.5     # 1 of 2 comma rows
    assert p["p_wrapped_given_no_comma"] == round(2 / 3, 4)
