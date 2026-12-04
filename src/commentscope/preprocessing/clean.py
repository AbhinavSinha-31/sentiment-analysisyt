"""Deterministic, stateless text cleaning shared by training, evaluation and inference.

``clean_text`` applies the same ordered steps to every input: TweetEval train, val and
test, and later YouTube comments in the app. Nothing here is fitted to data, so cleaning
cannot leak information between splits. Every step is a pure ``str -> str`` function and
is documented, with the evidence that motivated it, in ``reports/preprocessing_report.md``.

Order matters and is fixed:

1. ``decode_literal_escapes`` - ``\\u2019`` / ``\\u002c`` stored as six literal characters
   (train/val only) become the characters they encode.
2. ``decode_escaped_quotes`` - a serialised quotation mark (a backslash followed by two
   double-quote characters: a JSON escape plus one CSV quote-doubling; or by four: doubled
   twice) becomes one double quote. A backslash followed by a single double quote is left
   alone: in this data it is a backslash emoticon (``/o\\``) next to a quote.
3. ``decode_html_entities`` - well-formed ``&name;`` / ``&#123;`` / ``&#x1F600;`` entities,
   repeated until stable so double-encoded ``&amp;lt;`` also decodes.
4. ``normalise_unicode_nfc`` - canonical composition only (never NFKC, which would rewrite
   compatibility characters such as fullwidth letters).
5. ``standardise_apostrophes`` - curly and look-alike apostrophes become ``'`` so
   ``don’t`` and ``don't`` are the same token; the apostrophe itself is kept.
6. ``standardise_ellipses`` - each ``…`` (U+2026) becomes ``...``. ASCII dot runs of any
   length are kept exactly, so truncation markers and emphasis both survive.
7. ``strip_outer_whitespace`` - leading/trailing whitespace only.

Emoji, case, punctuation, hashtags, mentions, URLs, inner whitespace and whole-tweet
quotation marks are not changed.
"""

from __future__ import annotations

import html
import html.entities
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

CLEANING_VERSION = "1.0.0"

# Literal escapes confirmed in the Phase 2 EDA (reports/eda_report.md, section 5). Only
# these are decoded: a general \uXXXX decoder would also rewrite text that a user typed
# on purpose. Keys are lowercase hex; matching is case-insensitive.
CONFIRMED_LITERAL_ESCAPES: dict[str, str] = {
    "2019": "’",  # RIGHT SINGLE QUOTATION MARK (then standardised to ')
    "002c": ",",       # COMMA
}

# Characters used as apostrophes. U+0060 (grave accent) and U+00B4 (acute accent) are
# deliberately excluded: they also occur as markup and diacritics.
APOSTROPHE_VARIANTS: dict[str, str] = {
    "’": "RIGHT SINGLE QUOTATION MARK",
    "‘": "LEFT SINGLE QUOTATION MARK",
    "‛": "SINGLE HIGH-REVERSED-9 QUOTATION MARK",
    "ʼ": "MODIFIER LETTER APOSTROPHE",
    "＇": "FULLWIDTH APOSTROPHE",
}

ELLIPSIS = "..."
HTML_MAX_PASSES = 3

_LITERAL_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")
# Semicolon-terminated entities only. html.unescape() on raw text would also decode
# legacy forms without a semicolon, turning "&notice" into "¬ice".
_HTML_ENTITY = re.compile(r"&(?:#[0-9]{1,7}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});")
_APOSTROPHES = str.maketrans({ch: "'" for ch in APOSTROPHE_VARIANTS})
UNICODE_ELLIPSIS = "\N{HORIZONTAL ELLIPSIS}"
# Backslash + 4 quotes is tried before backslash + 2 so a doubly CSV-escaped quote is one unit.
_ESCAPED_QUOTE = re.compile(r'\\(?:""""|"")')


def decode_literal_escapes(text: str) -> str:
    """Replace confirmed literal ``\\uXXXX`` sequences with the character they encode."""

    def repl(m: re.Match[str]) -> str:
        return CONFIRMED_LITERAL_ESCAPES.get(m.group(1).lower(), m.group(0))

    return _LITERAL_ESCAPE.sub(repl, text)


def decode_escaped_quotes(text: str) -> str:
    """Replace a backslash followed by 2 or 4 double quotes with a single double quote."""
    return _ESCAPED_QUOTE.sub('"', text)


def decode_html_entities(text: str, max_passes: int = HTML_MAX_PASSES) -> str:
    """Decode well-formed HTML entities, repeating until the text stops changing.

    Named entities are decoded only if the whole name is a known HTML5 entity, so unknown
    names (``&Blue;``) and words that merely start with a legacy name (``&copyright;``,
    which ``html.unescape`` would turn into ``©right;``) are left unchanged.
    """

    def repl(m: re.Match[str]) -> str:
        entity = m.group(0)
        if entity[1] != "#" and entity[1:] not in html.entities.html5:
            return entity
        return html.unescape(entity)

    for _ in range(max_passes):
        decoded = _HTML_ENTITY.sub(repl, text)
        if decoded == text:
            break
        text = decoded
    return text


def normalise_unicode_nfc(text: str) -> str:
    """Unicode canonical composition (NFC). Visually identical strings compare equal."""
    return unicodedata.normalize("NFC", text)


def standardise_apostrophes(text: str) -> str:
    """Map apostrophe look-alikes to ASCII ``'``; contractions keep their apostrophe."""
    return text.translate(_APOSTROPHES)


def standardise_ellipses(text: str) -> str:
    """Replace each Unicode ellipsis ``…`` with ``...``; ASCII dots are never changed.

    Runs of dots keep their exact length (``....`` stays ``....``), so a truncation marker
    is never removed and emphasis is not flattened.
    """
    return text.replace(UNICODE_ELLIPSIS, ELLIPSIS)


def strip_outer_whitespace(text: str) -> str:
    """Remove leading and trailing whitespace (any Unicode whitespace)."""
    return text.strip()


@dataclass(frozen=True)
class CleaningStep:
    name: str
    func: Callable[[str], str]
    description: str


STEPS: tuple[CleaningStep, ...] = (
    CleaningStep("decode_literal_escapes", decode_literal_escapes,
                 "Decode confirmed literal \\uXXXX escapes (\\u2019, \\u002c)."),
    CleaningStep("decode_escaped_quotes", decode_escaped_quotes,
                 "Decode serialised quotation marks \\\"\" and \\\"\"\"\" to \"; a lone \\\" is kept."),
    CleaningStep("decode_html_entities", decode_html_entities,
                 "Decode semicolon-terminated HTML entities, repeated until stable (max 3 passes)."),
    CleaningStep("normalise_unicode_nfc", normalise_unicode_nfc,
                 "Unicode NFC (canonical composition)."),
    CleaningStep("standardise_apostrophes", standardise_apostrophes,
                 "Map U+2019, U+2018, U+201B, U+02BC, U+FF07 to ASCII apostrophe."),
    CleaningStep("standardise_ellipses", standardise_ellipses,
                 "Replace each U+2026 with '...'; ASCII dot runs are kept exactly."),
    CleaningStep("strip_outer_whitespace", strip_outer_whitespace,
                 "Strip leading and trailing whitespace."),
)


def clean_text(text: str) -> str:
    """Apply every cleaning step, in order, to one string."""
    if not isinstance(text, str):
        raise TypeError(f"clean_text expects str, got {type(text).__name__}")
    for step in STEPS:
        text = step.func(text)
    return text


def clean_series(texts: pd.Series) -> pd.Series:
    """Clean a Series of strings, returning a new Series with the same index."""
    return texts.map(clean_text)


def step_change_counts(texts: pd.Series) -> dict[str, int]:
    """Number of rows each step changes when the steps run in order (for reporting)."""
    counts: dict[str, int] = {}
    current = texts
    for step in STEPS:
        nxt = current.map(step.func)
        counts[step.name] = int((nxt != current).sum())
        current = nxt
    return counts


def describe_pipeline() -> dict[str, object]:
    """Machine-readable description of the cleaning pipeline, for provenance records."""
    return {
        "version": CLEANING_VERSION,
        "steps": [{"name": s.name, "description": s.description} for s in STEPS],
        "confirmed_literal_escapes": {f"\\u{k}": v for k, v in CONFIRMED_LITERAL_ESCAPES.items()},
        "apostrophe_variants": {f"U+{ord(k):04X}": v for k, v in APOSTROPHE_VARIANTS.items()},
        "escaped_quote_forms": ['\\""', '\\""""'],
        "unicode_ellipsis_replacement": ELLIPSIS,
        "ascii_dot_runs": "unchanged",
        "whole_text_quotes": "unchanged",
        "html_max_passes": HTML_MAX_PASSES,
    }
