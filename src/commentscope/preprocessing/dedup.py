"""Training-set duplicate policy (approved for Phase 3).

Rows are grouped by ``dedup_key(cleaned_text)``: the cleaned text, NFKC-normalised,
with whitespace runs collapsed, stripped and case-folded (``normalise_for_dedup``,
the same normalisation the Phase 1 validator and Phase 2 EDA used).

* A group whose rows carry **more than one label** is removed entirely: there is
  no principled way to pick the correct label.
* A group with **one label and several rows** keeps its first row in file order
  (lowest row index) and removes the rest.
* Singletons are kept.

Only the training split is filtered. Validation and test keep every row; their
duplicate statistics are reported for information only.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from commentscope.data.validate import normalise_for_dedup

REASON_DUPLICATE = "duplicate"
REASON_CONFLICT = "conflicting_labels"


def dedup_key(text: str) -> str:
    return normalise_for_dedup(text)


def group_id(key: str) -> str:
    """Short, stable identifier for a duplicate group that does not reveal its text."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


@dataclass
class DedupResult:
    kept: pd.DataFrame
    removed: pd.DataFrame  # id, label, label_name, reason, group_id, kept_id
    stats: dict[str, int] = field(default_factory=dict)


def _annotate(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    out = df[["id", "label"]].copy()
    out["_order"] = range(len(df))
    out["_key"] = df[text_col].map(dedup_key)
    grouped = out.groupby("_key", sort=False)
    out["_size"] = grouped["id"].transform("size")
    out["_n_labels"] = grouped["label"].transform("nunique")
    out["_first_id"] = grouped["id"].transform("first")  # groupby keeps file order
    return out


def duplicate_stats(df: pd.DataFrame, text_col: str = "cleaned_text") -> dict[str, int]:
    """Duplicate and conflict counts for one split, without removing anything."""
    a = _annotate(df, text_col)
    in_groups = a[a["_size"] > 1]
    conflicting = in_groups[in_groups["_n_labels"] > 1]
    return {
        "rows": len(df),
        "unique_keys": int(a["_key"].nunique()),
        "rows_in_duplicate_groups": len(in_groups),
        "duplicate_groups": int(in_groups["_key"].nunique()),
        "conflicting_label_groups": int(conflicting["_key"].nunique()),
        "rows_in_conflicting_groups": len(conflicting),
    }


def deduplicate_training(df: pd.DataFrame, text_col: str = "cleaned_text") -> DedupResult:
    """Apply the approved policy to the training split. The input is not modified."""
    if df["id"].duplicated().any():
        raise ValueError("Row ids must be unique before deduplication.")
    a = _annotate(df, text_col)

    conflict = a["_n_labels"] > 1
    extra_copy = (~conflict) & (a["_size"] > 1) & (a["id"] != a["_first_id"])
    drop = conflict | extra_copy

    removed = df.loc[drop, ["id", "label", "label_name"]].copy()
    removed["reason"] = [REASON_CONFLICT if c else REASON_DUPLICATE for c in conflict[drop]]
    removed["group_id"] = a.loc[drop, "_key"].map(group_id).to_numpy()
    removed["kept_id"] = a.loc[drop, "_first_id"].where(extra_copy[drop], None).to_numpy()
    removed = removed.reset_index(drop=True)

    kept = df.loc[~drop].reset_index(drop=True)

    groups = a[a["_size"] > 1].groupby("_key", sort=False)["_n_labels"].first()
    stats = {
        "original_rows": len(df),
        "final_rows": len(kept),
        "removed_total": int(drop.sum()),
        "removed_duplicate_rows": int(extra_copy.sum()),
        "removed_conflicting_rows": int(conflict.sum()),
        "duplicate_groups_consistent": int((groups == 1).sum()),
        "duplicate_groups_conflicting": int((groups > 1).sum()),
    }
    if stats["original_rows"] != stats["final_rows"] + stats["removed_total"]:
        raise AssertionError("Row accounting does not balance.")  # defensive invariant
    return DedupResult(kept=kept, removed=removed, stats=stats)


def conflicting_groups(df: pd.DataFrame, text_col: str = "cleaned_text") -> list[dict[str, Any]]:
    """Ids and labels of every duplicate group whose rows disagree on the label.

    For documentation only (e.g. the official test split, which is never filtered).
    Group texts are identified by ``group_id`` so no tweet text is written out.
    """
    a = _annotate(df, text_col)
    a["label_name"] = df["label_name"].to_numpy()
    out = []
    for key, g in a[a["_n_labels"] > 1].groupby("_key", sort=False):
        out.append({
            "group_id": group_id(key),
            "ids": g["id"].tolist(),
            "labels": g["label_name"].tolist(),
        })
    return out


def duplicates_by_level(df: pd.DataFrame) -> dict[str, int]:
    """Surplus rows (rows minus unique values) at each normalisation level.

    Shows how many duplicates exist only because of cleaning or dedup normalisation.
    """

    def surplus(s: pd.Series) -> int:
        return int(len(s) - s.nunique())

    return {
        "raw_exact": surplus(df["raw_text"]),
        "cleaned_exact": surplus(df["cleaned_text"]),
        "cleaned_normalised": surplus(df["cleaned_text"].map(dedup_key)),
    }


def cross_split_overlap(frames: dict[str, pd.DataFrame], text_col: str = "cleaned_text") -> dict[str, int]:
    """Number of distinct dedup keys shared by each pair of splits."""
    keys = {name: set(df[text_col].map(dedup_key)) for name, df in frames.items()}
    names = list(frames)
    return {
        f"{a}__{b}": len(keys[a] & keys[b])
        for i, a in enumerate(names) for b in names[i + 1:]
    }
