"""Build the processed TweetEval dataset with full provenance.

Steps:

1. Verify every raw file against the SHA-256 recorded in ``data/MANIFEST.json``.
2. Load all three official splits and apply the same ``clean_text`` pipeline to each,
   keeping the original text as ``raw_text`` next to ``cleaned_text``.
3. Apply the approved duplicate policy to **train only** (``dedup.deduplicate_training``).
   Validation and test keep every row.
4. Write ``data/processed/<dataset>/{train,val,test}.parquet``, the train removal log and a
   processed manifest with output hashes (git-ignored: these files contain tweet text).
5. Re-hash the raw files to prove they were not modified, then write
   ``reports/metrics/preprocessing_summary.json`` (counts, ids and hashes only; no text).

No labels or statistics from val/test influence any step: cleaning is stateless and the
duplicate policy reads only training rows.

Usage::

    python -m commentscope.preprocessing.build [--config PATH]
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from commentscope.config import Config, load_config
from commentscope.data.download import IntegrityError
from commentscope.data.load import load_all
from commentscope.data.validate import check_integrity
from commentscope.preprocessing import clean, dedup, evidence
from commentscope.utils.io import read_json, write_json
from commentscope.utils.provenance import environment_info, sha256_file, utc_now_iso

PROCESSED_SCHEMA_VERSION = 1
COLUMNS = ["id", "split", "raw_text", "cleaned_text", "label", "label_name"]
REMOVED_FILENAME = "train_removed.parquet"
MANIFEST_FILENAME = "manifest.json"

SAFEGUARDS = [
    "Identical deterministic cleaning (clean_text) applied to train, val and test.",
    "Cleaning is stateless: nothing is fitted, so no statistic flows between splits.",
    "Duplicate removal reads training rows only; val/test rows are never removed.",
    "Test labels and test performance are not used for any preprocessing decision.",
    "Raw files are verified against data/MANIFEST.json before and after the build.",
    "Original text is preserved in raw_text next to cleaned_text.",
]

_REMAINING_PATTERNS = {
    "confirmed_literal_escape": re.compile(
        "|".join(rf"\\u{code}" for code in clean.CONFIRMED_LITERAL_ESCAPES), re.IGNORECASE),
    "any_literal_u_escape": re.compile(r"\\u[0-9a-fA-F]{4}"),
    "serialised_escaped_quote": re.compile(r'\\""'),
    "backslash_quote_any": re.compile(r'\\"'),
    "entity_like": re.compile(r"&(?:#[0-9]+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);"),
    "unicode_ellipsis": re.compile("…"),
    "apostrophe_variant": re.compile("[" + "".join(clean.APOSTROPHE_VARIANTS) + "]"),
    "outer_whitespace": re.compile(r"^\s|\s$"),
}
_TRAILING_DOTS = re.compile("[.…]+$")


def processed_dir(config: Config) -> Path:
    return config.path("processed_data") / config.dataset["name"]


def summary_path(config: Config) -> Path:
    return config.path("metrics") / "preprocessing_summary.json"


def _ends_with_ellipsis_marker(text: str) -> bool:
    """True if the stripped text ends with a dot run that cleaning maps to '...'."""
    m = _TRAILING_DOTS.search(text.strip())
    return bool(m) and ("…" in m.group(0) or len(m.group(0)) >= 3)


def _raw_fingerprints(config: Config) -> dict[str, str]:
    return {name: sha256_file(config.dataset_dir / name) for name in config.dataset["files"]}


def _require_integrity(config: Config, when: str) -> None:
    check = check_integrity(config)
    if check.status != "pass":
        raise IntegrityError(f"Raw data integrity check failed {when}: {check.detail} {check.data}")


def clean_split(df: pd.DataFrame) -> pd.DataFrame:
    """Return a new frame with ``raw_text`` and ``cleaned_text`` (input is not modified)."""
    out = df.rename(columns={"text": "raw_text"})
    out.insert(out.columns.get_loc("raw_text") + 1, "cleaned_text", clean.clean_series(out["raw_text"]))
    return out[COLUMNS]


def split_cleaning_stats(df: pd.DataFrame) -> dict[str, Any]:
    raw, cleaned = df["raw_text"], df["cleaned_text"]
    return {
        "rows": len(df),
        "rows_changed": int((raw != cleaned).sum()),
        "rows_changed_by_step": clean.step_change_counts(raw),
        "empty_after_cleaning": int((cleaned == "").sum()),
        "ends_with_ellipsis_marker": {
            "raw": int(raw.map(_ends_with_ellipsis_marker).sum()),
            "cleaned": int(cleaned.str.endswith(clean.ELLIPSIS).sum()),
        },
        "rows_matching_after_cleaning": {
            name: int(cleaned.str.contains(p).sum()) for name, p in _REMAINING_PATTERNS.items()
        },
        "rows_matching_before_cleaning": {
            name: int(raw.str.contains(p).sum()) for name, p in _REMAINING_PATTERNS.items()
        },
    }


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """JSON-ready rows with missing values as None."""
    return [{k: (None if pd.isna(v) else v) for k, v in row.items()} for row in df.to_dict(orient="records")]


def _label_counts(df: pd.DataFrame, mapping: dict[int, str]) -> dict[str, int]:
    counts = df["label"].value_counts()
    return {name: int(counts.get(key, 0)) for key, name in sorted(mapping.items())}


def prepare(config: Config) -> tuple[dict[str, pd.DataFrame], dedup.DedupResult, dict[str, Any]]:
    """Run the full pipeline in memory. Returns final frames, the dedup result and statistics."""
    _require_integrity(config, "before preprocessing")
    raw_splits = load_all(config)
    cleaned = {name: clean_split(df) for name, df in raw_splits.items()}

    result = dedup.deduplicate_training(cleaned["train"])
    final = {name: (result.kept if name == "train" else df) for name, df in cleaned.items()}

    mapping = config.label_mapping
    stats: dict[str, Any] = {
        "cleaning": {name: split_cleaning_stats(df) for name, df in cleaned.items()},
        "duplicates_before_policy": {name: dedup.duplicate_stats(df) for name, df in cleaned.items()},
        "duplicate_surplus_by_level": {name: dedup.duplicates_by_level(df) for name, df in cleaned.items()},
        "train_dedup": result.stats,
        "train_removed_rows": _records(result.removed[["id", "reason", "group_id", "kept_id"]]),
        "label_counts": {
            "train_before_policy": _label_counts(cleaned["train"], mapping),
            "train_after_policy": _label_counts(final["train"], mapping),
            "val": _label_counts(final["val"], mapping),
            "test": _label_counts(final["test"], mapping),
        },
        "final_rows": {name: len(df) for name, df in final.items()},
        "cross_split_overlap_after_cleaning": dedup.cross_split_overlap(final),
        # Documentation only: test rows are never removed and this is not used for tuning.
        "test_conflicting_label_groups": dedup.conflicting_groups(final["test"]),
        "quote_evidence_raw": {
            name: {
                "escaped_quotes": evidence.escaped_quote_runs(df["text"]),
                "outer_quotes": evidence.outer_quote_profile(df["text"]),
            }
            for name, df in raw_splits.items()
        },
    }
    return final, result, stats


def _atomic_parquet(df: pd.DataFrame, dest: Path) -> None:
    tmp = dest.with_name(dest.name + ".part")
    df.to_parquet(tmp, index=False, engine="pyarrow")
    os.replace(tmp, dest)


def build(config: Config) -> dict[str, Any]:
    """Build and write the processed dataset; returns the summary that was written."""
    before = _raw_fingerprints(config)
    final, result, stats = prepare(config)

    out_dir = processed_dir(config)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, dict[str, Any]] = {}
    for name, df in final.items():
        path = out_dir / f"{name}.parquet"
        _atomic_parquet(df, path)
        outputs[path.name] = {"rows": len(df), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    removed_path = out_dir / REMOVED_FILENAME
    _atomic_parquet(result.removed, removed_path)
    outputs[REMOVED_FILENAME] = {"rows": len(result.removed), "sha256": sha256_file(removed_path),
                                 "bytes": removed_path.stat().st_size}

    _require_integrity(config, "after preprocessing")
    if _raw_fingerprints(config) != before:
        raise IntegrityError("Raw files changed during preprocessing.")

    env = environment_info(config.root)
    common = {
        "schema_version": PROCESSED_SCHEMA_VERSION,
        "generated_at": utc_now_iso(),
        "dataset": config.dataset["name"],
        "source_commit": config.dataset["commit"],
        "raw_inputs_sha256": before,
        "cleaning_pipeline": clean.describe_pipeline(),
        "dedup_policy": dedup.__doc__.strip(),
        "outputs_dir": out_dir.relative_to(config.root).as_posix(),
        "outputs": outputs,
    }
    write_json({**common, "environment": env}, out_dir / MANIFEST_FILENAME)

    summary = {**common, "safeguards": SAFEGUARDS, **stats, "environment": env}
    write_json(summary, summary_path(config))
    return summary


def load_processed(config: Config, split: str, verify: bool = True) -> pd.DataFrame:
    """Load one processed split, checking its SHA-256 against the processed manifest."""
    out_dir = processed_dir(config)
    path = out_dir / f"{split}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run `python -m commentscope.preprocessing.build` first.")
    if verify:
        manifest = read_json(out_dir / MANIFEST_FILENAME)
        expected = manifest["outputs"][path.name]["sha256"]
        if sha256_file(path) != expected:
            raise IntegrityError(f"{path.name} does not match the processed manifest; rebuild it.")
    return pd.read_parquet(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean TweetEval and apply the training duplicate policy.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    config = load_config(args.config)

    summary = build(config)
    d = summary["train_dedup"]
    print(f"Cleaning v{summary['cleaning_pipeline']['version']} applied to all splits.")
    for name, c in summary["cleaning"].items():
        print(f"  {name:5s} rows={c['rows']:6d} changed={c['rows_changed']:6d}")
    print(f"Train: {d['original_rows']} -> {d['final_rows']} rows "
          f"(removed {d['removed_duplicate_rows']} duplicate copies, "
          f"{d['removed_conflicting_rows']} rows in {d['duplicate_groups_conflicting']} conflicting groups)")
    print(f"Val/test unchanged: {summary['final_rows']['val']} / {summary['final_rows']['test']} rows")
    print(f"Outputs: {summary['outputs_dir']}   Summary: "
          f"{summary_path(config).relative_to(config.root).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
