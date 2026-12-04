"""Reproducible evidence behind the quotation-mark decisions in Phase 3.

These functions only measure raw text; they never change it. Their output is written to
``reports/metrics/preprocessing_summary.json`` so the numbers quoted in
``reports/preprocessing_report.md`` can be regenerated.

* Escaped quotes: if a backslash before quotes is a serialisation artefact (a JSON ``\\"``
  whose quote was then doubled by CSV export), the run of quotes after the backslash has
  even length (2 or 4). An odd run of 1 means the backslash is something else.
* Whole-text quotes: a CSV writer wraps a field in quotes exactly when it contains the
  delimiter (comma) or a quote, and doubles inner quotes. If wrapping is a CSV artefact,
  wrapped texts should almost always contain a comma or a doubled inner quote, and wrapping
  should be far more likely when a comma is present.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import pandas as pd

_BACKSLASH_QUOTES = re.compile(r'\\("+)')


def escaped_quote_runs(raw: pd.Series) -> dict[str, Any]:
    """Distribution of quote-run lengths that directly follow a backslash."""
    runs: Counter[int] = Counter()
    at_end: Counter[int] = Counter()
    for text in raw:
        stripped = text.strip()
        for m in _BACKSLASH_QUOTES.finditer(stripped):
            n = len(m.group(1))
            runs[n] += 1
            if m.end() == len(stripped):
                at_end[n] += 1
    return {
        "rows_with_backslash_quote": int(raw.str.contains(r'\\"').sum()),
        "run_length_counts": {str(k): runs[k] for k in sorted(runs)},
        "run_length_counts_at_text_end": {str(k): at_end[k] for k in sorted(at_end)},
    }


def is_csv_quoted_field(text: str) -> bool:
    """Starts and ends with ``"`` and every inner quote is part of a doubled ``""`` pair."""
    if len(text) < 2 or text[0] != '"' or text[-1] != '"':
        return False
    return '"' not in text[1:-1].replace('""', "")


def outer_quote_profile(raw: pd.Series) -> dict[str, Any]:
    """How often whole texts are wrapped in quotes, and whether wrapping follows CSV rules."""
    t = raw.str.strip()
    wrapped = t.str.startswith('"') & t.str.endswith('"') & (t.str.len() >= 2)
    csv_shaped = t.map(is_csv_quoted_field)
    has_comma = t.str.contains(",", regex=False)
    inner_quote = t.str[1:-1].str.contains('"', regex=False) & wrapped
    csv_wrapped = wrapped & csv_shaped
    with_trigger = csv_wrapped & (has_comma | inner_quote)

    def rate(mask: pd.Series) -> float | None:
        return round(float(wrapped[mask].mean()), 4) if mask.any() else None

    return {
        "rows": len(t),
        "wrapped": int(wrapped.sum()),
        "wrapped_share": round(float(wrapped.mean()), 4),
        "wrapped_csv_shaped": int(csv_wrapped.sum()),
        "wrapped_csv_shaped_with_comma_or_inner_quote": int(with_trigger.sum()),
        "wrapped_with_doubled_inner_quote": int((wrapped & t.str[1:-1].str.contains('""', regex=False)).sum()),
        "p_wrapped_given_comma": rate(has_comma),
        "p_wrapped_given_no_comma": rate(~has_comma),
    }
