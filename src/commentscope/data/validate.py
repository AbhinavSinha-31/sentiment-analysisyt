"""Validate the downloaded TweetEval files and write a JSON validation report.

Checks are graded:
  * ``fail`` – the data cannot be trusted as-is (integrity, alignment, labels, sizes).
  * ``warn`` – usable, but a property later phases must handle (duplicates, overlap).
  * ``pass`` / ``info`` – recorded for the report.

Nothing is modified or removed here; decisions about duplicates and cross-split
overlap are made explicitly in the preprocessing phase and documented there.

Usage::

    python -m commentscope.data.validate [--config PATH]
"""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from dataclasses import asdict, dataclass, field
from itertools import combinations
from typing import Any

import pandas as pd

from commentscope.config import Config, load_config
from commentscope.data.download import load_manifest
from commentscope.data.load import DataFormatError, load_split, read_mapping
from commentscope.utils.io import write_json
from commentscope.utils.provenance import environment_info, sha256_file, utc_now_iso

_WS = re.compile(r"\s+")
# Characters that str.splitlines() would treat as line breaks inside a record.
_HIDDEN_BREAKS = re.compile("[  \u0085\x0b\x0c\x1c\x1d\x1e]")


@dataclass
class Check:
    name: str
    status: str  # pass | warn | fail | info
    detail: str
    data: dict[str, Any] = field(default_factory=dict)


def normalise_for_dedup(text: str) -> str:
    """Case-fold, NFKC-normalise and collapse whitespace (for duplicate detection only)."""
    return _WS.sub(" ", unicodedata.normalize("NFKC", text)).strip().casefold()


def check_integrity(config: Config) -> Check:
    manifest = load_manifest(config.path("manifest"))
    entry = manifest["datasets"].get(config.dataset["name"])
    if not entry:
        return Check("file_integrity", "fail", "No manifest entry; run the downloader first.")
    if entry.get("commit") != config.dataset["commit"]:
        return Check("file_integrity", "fail",
                     f"Manifest commit {entry.get('commit')} != config commit {config.dataset['commit']}")
    problems: dict[str, str] = {}
    for filename in config.dataset["files"]:
        path = config.dataset_dir / filename
        recorded = entry["files"].get(filename)
        if recorded is None:
            problems[filename] = "not in manifest"
        elif not path.is_file():
            problems[filename] = "missing on disk"
        elif sha256_file(path) != recorded["sha256"]:
            problems[filename] = "sha256 mismatch"
    if problems:
        return Check("file_integrity", "fail", "Files do not match the manifest.", {"problems": problems})
    return Check("file_integrity", "pass",
                 f"All {len(config.dataset['files'])} files match their recorded SHA-256.")


def check_mapping(config: Config) -> Check:
    try:
        found = read_mapping(config.dataset_dir / "mapping.txt")
    except (DataFormatError, FileNotFoundError) as exc:
        return Check("label_mapping", "fail", str(exc))
    expected = config.label_mapping
    if found != expected:
        return Check("label_mapping", "fail", "mapping.txt differs from config.",
                     {"found": {str(k): v for k, v in found.items()},
                      "expected": {str(k): v for k, v in expected.items()}})
    return Check("label_mapping", "pass", f"mapping.txt matches config: {expected}")


def split_checks(config: Config, splits: dict[str, pd.DataFrame]) -> list[Check]:
    checks: list[Check] = []
    expected_sizes = config.dataset.get("expected_split_sizes", {})
    mapping = config.label_mapping

    sizes = {s: len(df) for s, df in splits.items()}
    mismatched = {s: {"found": sizes[s], "expected": expected_sizes[s]}
                  for s in sizes if s in expected_sizes and sizes[s] != expected_sizes[s]}
    if mismatched:
        checks.append(Check("split_sizes", "fail", "Split sizes differ from the published sizes.",
                            {"sizes": sizes, "mismatched": mismatched}))
    else:
        checks.append(Check("split_sizes", "pass",
                            f"Split sizes match the published sizes: {sizes}", {"sizes": sizes}))

    distribution: dict[str, Any] = {}
    for split, df in splits.items():
        counts = df["label"].value_counts().reindex(sorted(mapping), fill_value=0)
        distribution[split] = {
            mapping[k]: {"count": int(v), "proportion": round(float(v) / len(df), 4)}
            for k, v in counts.items()
        }
    checks.append(Check("class_distribution", "info", "Label counts per split.", distribution))

    empty = {s: int(df["text"].str.strip().eq("").sum()) for s, df in splits.items()}
    checks.append(Check(
        "empty_texts", "warn" if any(empty.values()) else "pass",
        f"Empty or whitespace-only texts per split: {empty}", {"counts": empty}))

    hidden = {s: int(df["text"].str.contains(_HIDDEN_BREAKS).sum()) for s, df in splits.items()}
    checks.append(Check(
        "hidden_line_breaks", "info",
        "Texts containing Unicode line/paragraph separators (handled by '\\n'-only line reading).",
        {"counts": hidden}))

    lengths: dict[str, Any] = {}
    for split, df in splits.items():
        chars = df["text"].str.len()
        lengths[split] = {
            "min": int(chars.min()), "median": float(chars.median()),
            "mean": round(float(chars.mean()), 2), "p95": float(chars.quantile(0.95)),
            "max": int(chars.max()),
        }
    checks.append(Check("text_length_chars", "info", "Character length per split.", lengths))

    within: dict[str, Any] = {}
    for split, df in splits.items():
        norm = df["text"].map(normalise_for_dedup)
        dup_mask = norm.duplicated(keep=False)
        groups = df.assign(_norm=norm)[dup_mask].groupby("_norm")["label"].nunique()
        within[split] = {
            "exact_duplicate_rows": int(df["text"].duplicated().sum()),
            "normalised_duplicate_rows": int(norm.duplicated().sum()),
            "duplicate_groups_with_conflicting_labels": int((groups > 1).sum()),
        }
    any_within = any(v["normalised_duplicate_rows"] for v in within.values())
    checks.append(Check(
        "duplicates_within_split", "warn" if any_within else "pass",
        "Duplicate texts inside each split (extra copies beyond the first).", within))

    norm_sets = {s: set(df["text"].map(normalise_for_dedup)) for s, df in splits.items()}
    raw_sets = {s: set(df["text"]) for s, df in splits.items()}
    overlap: dict[str, Any] = {}
    for a, b in combinations(splits, 2):
        overlap[f"{a}&{b}"] = {
            "exact_shared_texts": len(raw_sets[a] & raw_sets[b]),
            "normalised_shared_texts": len(norm_sets[a] & norm_sets[b]),
        }
    any_overlap = any(v["normalised_shared_texts"] for v in overlap.values())
    checks.append(Check(
        "cross_split_overlap", "warn" if any_overlap else "pass",
        "Distinct texts shared between splits (potential train/test leakage).", overlap))
    return checks


def validate(config: Config) -> dict[str, Any]:
    checks = [check_integrity(config), check_mapping(config)]
    splits: dict[str, pd.DataFrame] = {}
    load_errors: dict[str, str] = {}
    for split in config.dataset["splits"]:
        try:
            splits[split] = load_split(config, split)
        except (DataFormatError, FileNotFoundError, UnicodeDecodeError) as exc:
            load_errors[split] = str(exc)
    if load_errors:
        checks.append(Check("split_parsing", "fail", "Splits could not be parsed.", load_errors))
    else:
        checks.append(Check("split_parsing", "pass",
                            "Every split parsed: text/label line counts match and all labels are valid."))
        checks.extend(split_checks(config, splits))

    statuses = [c.status for c in checks]
    overall = "fail" if "fail" in statuses else ("warn" if "warn" in statuses else "pass")
    return {
        "dataset": config.dataset["name"],
        "commit": config.dataset["commit"],
        "overall": overall,
        "generated_at": utc_now_iso(),
        "environment": environment_info(config.root),
        "checks": [asdict(c) for c in checks],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the downloaded TweetEval files.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    config = load_config(args.config)

    report = validate(config)
    out = config.path("reports") / "data_validation.json"
    write_json(report, out)

    for c in report["checks"]:
        print(f"[{c['status'].upper():4}] {c['name']}: {c['detail']}")
    print(f"\nOverall: {report['overall'].upper()}   Report: {out.relative_to(config.root).as_posix()}")
    return 1 if report["overall"] == "fail" else 0


if __name__ == "__main__":
    sys.exit(main())
