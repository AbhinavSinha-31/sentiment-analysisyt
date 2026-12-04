"""Reusable, side-effect-free functions for exploratory data analysis.

Every function takes DataFrames as produced by :func:`commentscope.data.load.load_split`
(columns ``id, split, text, label, label_name``) and returns new objects; inputs are
never mutated and nothing is written to disk.

The tokeniser here is **descriptive only**. It exists to count words and terms
for the EDA report and is deliberately not the model preprocessing pipeline,
which is designed separately in Phase 3.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping

import emoji
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics import accuracy_score, f1_score, recall_score

from commentscope.data.validate import normalise_for_dedup

# --------------------------------------------------------------------------- tokens

_TOKEN = re.compile(r"[#@]?\w+(?:'\w+)*")

#: Tokens excluded from *term rankings only*: the TweetEval user placeholder and
#: the residue of HTML entities (``&amp;`` -> ``amp``). They are still counted in
#: vocabulary statistics.
ARTIFACT_TOKENS = frozenset({"@user", "amp", "quot", "lt", "gt"})


def eda_tokens(text: str) -> list[str]:
    """Lower-cased word tokens; hashtags/mentions keep their prefix.

    ``"Don't LOVE #Mondays @user!"`` -> ``["don't", "love", "#mondays", "@user"]``
    """
    return _TOKEN.findall(text.lower())


def word_count(text: str) -> int:
    """Whitespace-delimited word count (the conventional "words per comment")."""
    return len(text.split())


def tokens_by_row(df: pd.DataFrame) -> pd.Series:
    return df["text"].map(eda_tokens)


# --------------------------------------------------------------------------- structure


def structure_summary(splits: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Rows, columns, missing and empty values per split."""
    rows = []
    for name, df in splits.items():
        text = df["text"]
        rows.append(
            {
                "split": name,
                "rows": len(df),
                "columns": ", ".join(df.columns),
                "missing_text": int(text.isna().sum()),
                "missing_label": int(df["label"].isna().sum()),
                "empty_text": int((text == "").sum()),
                "whitespace_only_text": int(((text != "") & (text.str.strip() == "")).sum()),
                "unique_raw_texts": int(text.nunique()),
                "ends_with_whitespace": int(text.str.contains(r"\s$", regex=True).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("split")


def label_distribution(splits: Mapping[str, pd.DataFrame], mapping: Mapping[int, str]) -> pd.DataFrame:
    """Long table: split, label, label_name, count, proportion (proportions sum to 1 per split)."""
    rows = []
    for name, df in splits.items():
        counts = df["label"].value_counts()
        for label in sorted(mapping):
            n = int(counts.get(label, 0))
            rows.append({"split": name, "label": label, "label_name": mapping[label],
                         "count": n, "proportion": n / len(df) if len(df) else float("nan")})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- lengths


_HTML_ENTITY = re.compile(r"&(?:amp|lt|gt|quot|#\d+);")


def collapsed_length(text: str) -> int:
    """Length counting each literal ``\\uXXXX`` escape and HTML entity as one character.

    Descriptive only: estimates the displayed length of a tweet whose characters
    were stored as escape text. The text itself is not changed.
    """
    return len(_HTML_ENTITY.sub("_", LITERAL_ESCAPE.sub("_", text)))


def length_frame(splits: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Per-row lengths. All measures ignore leading/trailing whitespace.

    ``n_chars``: characters as stored; ``n_chars_collapsed``: see :func:`collapsed_length`;
    ``n_words``: whitespace-separated words.
    """
    parts = []
    for df in splits.values():
        stripped = df["text"].str.strip()
        parts.append(pd.DataFrame({
            "id": df["id"], "split": df["split"], "label_name": df["label_name"],
            "n_chars": stripped.str.len().astype(int),
            "n_chars_collapsed": stripped.map(collapsed_length).astype(int),
            "n_words": stripped.map(word_count).astype(int),
        }))
    return pd.concat(parts, ignore_index=True)


def length_summary(lengths: pd.DataFrame, column: str, by: str | list[str] = "split") -> pd.DataFrame:
    """Count, mean, sd and quantiles of a length column, grouped."""
    q = [0.05, 0.25, 0.5, 0.75, 0.95]
    grouped = lengths.groupby(by, sort=False)[column]
    out = grouped.agg(["count", "mean", "std", "min", "max"])
    quant = grouped.quantile(q).unstack()
    quant.columns = [f"p{int(c * 100):02d}" for c in quant.columns]
    return out.join(quant)[["count", "mean", "std", "min", "p05", "p25", "p50", "p75", "p95", "max"]]


# --------------------------------------------------------------------------- surface features

#: A literal backslash-u escape *written as text* (6 characters, e.g. ``’``),
#: not an actual non-ASCII character.
LITERAL_ESCAPE = re.compile(r"\\u[0-9a-fA-F]{4}")

SURFACE_PATTERNS: dict[str, str] = {
    "literal \\uXXXX escape": LITERAL_ESCAPE.pattern,
    "user_placeholder (@user)": r"@user\b",
    "other @mention": r"@(?!user\b)\w+",
    "url": r"https?://\S+|\bhttp\b",
    "hashtag": r"#\w+",
    "html_entity": r"&(?:amp|lt|gt|quot|#\d+);",
    "exclamation_mark": r"!",
    "question_mark": r"\?",
    "all_caps_word (3+ letters)": r"\b[A-Z]{3,}\b",
}


def surface_features(splits: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Proportion of texts in each split that contain each surface feature."""
    rows = {}
    for name, df in splits.items():
        text = df["text"]
        feats = {k: float(text.str.contains(p, regex=True).mean()) for k, p in SURFACE_PATTERNS.items()}
        feats["emoji"] = float(text.map(lambda t: emoji.emoji_count(t) > 0).mean())
        feats["non_ascii_char"] = float(text.map(lambda t: any(ord(c) > 127 for c in t)).mean())
        stripped = text.str.strip()
        feats["ends_with_three_dots (...)"] = float(stripped.str.endswith("...").mean())
        feats["ends_with_ellipsis_char (…)"] = float(stripped.str.endswith("…").mean())
        feats["wrapped_in_double_quotes"] = float(
            (stripped.str.startswith('"') & stripped.str.endswith('"') & (stripped.str.len() > 1)).mean())
        rows[name] = feats
    return pd.DataFrame(rows)


def literal_escape_counts(splits: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Occurrences of each literal ``\\uXXXX`` code per split (lower-cased code as index)."""
    out = {}
    for name, df in splits.items():
        c: Counter = Counter()
        for text in df["text"]:
            c.update(m.lower() for m in LITERAL_ESCAPE.findall(text))
        out[name] = c
    table = pd.DataFrame(out).fillna(0).astype(int)
    if table.empty:
        return table
    table["decodes_to"] = [chr(int(code[2:], 16)) for code in table.index]
    return table.sort_values(list(splits)[0], ascending=False)


# --------------------------------------------------------------------------- vocabulary


def vocabulary_stats(token_lists: Mapping[str, pd.Series], reference: str = "train") -> pd.DataFrame:
    """Tokens, types, hapax legomena and out-of-vocabulary rates relative to ``reference``.

    ``oov_token_rate``: share of a split's tokens whose type never occurs in the reference split.
    """
    counters = {name: Counter(t for toks in series for t in toks) for name, series in token_lists.items()}
    ref_vocab = set(counters[reference])
    rows = []
    for name, c in counters.items():
        n_tokens = sum(c.values())
        types = set(c)
        oov_types = types - ref_vocab
        rows.append({
            "split": name,
            "tokens": n_tokens,
            "types": len(types),
            "type_token_ratio": len(types) / n_tokens if n_tokens else float("nan"),
            "hapax_types": sum(1 for v in c.values() if v == 1),
            "oov_types_vs_" + reference: len(oov_types),
            "oov_token_rate_vs_" + reference: (sum(c[t] for t in oov_types) / n_tokens) if n_tokens else float("nan"),
        })
    return pd.DataFrame(rows).set_index("split")


def term_counts(token_lists: Iterable[list[str]], *, drop_stopwords: bool = True,
                drop_artifacts: bool = True, min_len: int = 2) -> Counter:
    """Count terms for ranking, optionally dropping stopwords, artifacts and very short tokens."""
    counter: Counter = Counter()
    for toks in token_lists:
        for t in toks:
            if len(t) < min_len or t.isdigit():
                continue
            if drop_artifacts and t in ARTIFACT_TOKENS:
                continue
            if drop_stopwords and t in ENGLISH_STOP_WORDS:
                continue
            counter[t] += 1
    return counter


def top_terms(counter: Counter, n: int = 20) -> pd.DataFrame:
    """Top ``n`` terms with count and rate per 10,000 counted terms (ties broken alphabetically)."""
    total = sum(counter.values())
    items = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
    return pd.DataFrame(
        [{"term": t, "count": c, "per_10k": 1e4 * c / total if total else float("nan")} for t, c in items]
    )


def distinctive_terms(class_counts: Mapping[str, Counter], *, n: int = 15, min_count: int = 10) -> pd.DataFrame:
    """Terms most associated with each class vs. all other classes.

    Weighted log-odds ratio with an informative Dirichlet prior (Monroe, Colaresi &
    Quinn 2008, "Fightin' Words"), using the pooled counts of all classes as the
    prior. Returns ``class, term, count, z`` (z = log-odds / its standard error),
    top ``n`` per class among terms with at least ``min_count`` occurrences in the class.
    """
    background: Counter = Counter()
    for c in class_counts.values():
        background.update(c)
    alpha0 = sum(background.values())
    rows = []
    for cls, counts in class_counts.items():
        rest: Counter = Counter()
        for other, oc in class_counts.items():
            if other != cls:
                rest.update(oc)
        n_i, n_j = sum(counts.values()), sum(rest.values())
        scored = []
        for term, y_i in counts.items():
            if y_i < min_count:
                continue
            a = background[term]
            y_j = rest.get(term, 0)
            delta = (np.log((y_i + a) / (n_i + alpha0 - y_i - a))
                     - np.log((y_j + a) / (n_j + alpha0 - y_j - a)))
            var = 1.0 / (y_i + a) + 1.0 / (y_j + a)
            scored.append((term, y_i, float(delta / np.sqrt(var))))
        scored.sort(key=lambda x: (-x[2], x[0]))
        rows.extend({"class": cls, "term": t, "count": y, "z": z} for t, y, z in scored[:n])
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- duplicates


def duplicate_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Groups of rows whose texts are identical after :func:`normalise_for_dedup`.

    Returns one row per group with ``size > 1``: key, size, n_labels, labels, ids.
    """
    keyed = df.assign(_key=df["text"].map(normalise_for_dedup))
    grouped = keyed.groupby("_key", sort=True)
    out = pd.DataFrame({
        "size": grouped.size(),
        "n_labels": grouped["label"].nunique(),
        "labels": grouped["label_name"].agg(lambda s: ", ".join(sorted(set(s)))),
        "ids": grouped["id"].agg(lambda s: ", ".join(s)),
    })
    out = out[out["size"] > 1].reset_index().rename(columns={"_key": "normalised_text"})
    return out.sort_values(["size", "normalised_text"], ascending=[False, True], ignore_index=True)


def duplicate_summary(df: pd.DataFrame) -> dict[str, int]:
    """Duplicate statistics plus the *projected* effect of the approved Phase 3 policy.

    Policy (applied in Phase 3, train only, NOT here): keep one row per normalised
    text; drop every row of a group whose rows carry more than one label.
    """
    groups = duplicate_groups(df)
    conflicting = groups[groups["n_labels"] > 1]
    consistent = groups[groups["n_labels"] == 1]
    n_unique = int(df["text"].map(normalise_for_dedup).nunique())
    return {
        "rows": len(df),
        "exact_duplicate_rows": int(df["text"].duplicated().sum()),
        "normalised_unique_texts": n_unique,
        "normalised_duplicate_rows": len(df) - n_unique,
        "duplicate_groups": len(groups),
        "consistent_label_groups": len(consistent),
        "conflicting_label_groups": len(conflicting),
        "rows_in_conflicting_groups": int(conflicting["size"].sum()),
        "projected_rows_after_phase3_policy": n_unique - len(conflicting),
    }


# --------------------------------------------------------------------------- distribution shift


def label_shift(counts_a: Mapping[str, int], counts_b: Mapping[str, int]) -> dict[str, float]:
    """Compare two label distributions.

    chi-square test of homogeneity, Cramér's V, total variation distance and
    Jensen-Shannon distance (base 2, in [0, 1]).
    """
    keys = list(counts_a)
    table = np.array([[counts_a[k] for k in keys], [counts_b[k] for k in keys]], dtype=float)
    chi2, p, dof, _ = stats.chi2_contingency(table, correction=False)
    n = table.sum()
    cramers_v = float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))
    pa, pb = table[0] / table[0].sum(), table[1] / table[1].sum()
    return {
        "chi2": float(chi2), "dof": int(dof), "p_value": float(p), "cramers_v": cramers_v,
        "total_variation": float(0.5 * np.abs(pa - pb).sum()),
        "jensen_shannon_distance": float(jensenshannon(pa, pb, base=2)),
    }


def numeric_shift(a: pd.Series, b: pd.Series) -> dict[str, float]:
    """Two-sample Kolmogorov-Smirnov statistic and difference in medians/means."""
    ks = stats.ks_2samp(a, b)
    return {"ks_statistic": float(ks.statistic), "ks_p_value": float(ks.pvalue),
            "median_a": float(a.median()), "median_b": float(b.median()),
            "mean_a": float(a.mean()), "mean_b": float(b.mean())}


def constant_prediction_metrics(y_true: pd.Series, predicted_label: int, labels: list[int]) -> dict[str, float]:
    """Metrics of a predictor that always outputs ``predicted_label``.

    A label-only reference point (no model, no features), used to show how
    accuracy depends on class priors while macro-recall does not.
    """
    y_pred = np.full(len(y_true), predicted_label)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
    }
