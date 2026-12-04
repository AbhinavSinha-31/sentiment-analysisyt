"""Load the raw TweetEval sentiment files into tidy DataFrames."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from commentscope.config import Config
from commentscope.utils.io import read_lines


class DataFormatError(ValueError):
    """Raw files are malformed (misaligned lines, bad labels, bad mapping)."""


def read_mapping(path: Path) -> dict[int, str]:
    """Parse ``mapping.txt``: one ``<int>\\t<name>`` pair per line."""
    mapping: dict[int, str] = {}
    for lineno, line in enumerate(read_lines(path), start=1):
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) != 2:
            raise DataFormatError(f"{path.name}:{lineno}: expected '<id>\\t<name>', got {line!r}")
        try:
            key = int(parts[0].strip())
        except ValueError as exc:
            raise DataFormatError(f"{path.name}:{lineno}: label id is not an integer") from exc
        if key in mapping:
            raise DataFormatError(f"{path.name}:{lineno}: duplicate label id {key}")
        mapping[key] = parts[1].strip()
    return mapping


def parse_labels(lines: list[str], valid: set[int], source: str = "labels") -> list[int]:
    """Convert label lines to ints, failing loudly on anything unexpected."""
    labels: list[int] = []
    for lineno, raw in enumerate(lines, start=1):
        value = raw.strip()
        try:
            label = int(value)
        except ValueError as exc:
            raise DataFormatError(f"{source}:{lineno}: non-integer label {raw!r}") from exc
        if label not in valid:
            raise DataFormatError(f"{source}:{lineno}: label {label} not in {sorted(valid)}")
        labels.append(label)
    return labels


def load_split(config: Config, split: str) -> pd.DataFrame:
    """Return one split with columns ``id, split, text, label, label_name``.

    Text is returned exactly as stored (no cleaning); preprocessing is a later,
    separate step so this loader stays a faithful view of the source data.
    """
    if split not in config.dataset["splits"]:
        raise ValueError(f"Unknown split {split!r}; expected one of {config.dataset['splits']}")
    directory = config.dataset_dir
    text_path = directory / f"{split}_text.txt"
    label_path = directory / f"{split}_labels.txt"
    for p in (text_path, label_path):
        if not p.is_file():
            raise FileNotFoundError(f"{p} not found. Run `python -m commentscope.data.download` first.")

    texts = read_lines(text_path)
    label_lines = read_lines(label_path)
    if len(texts) != len(label_lines):
        raise DataFormatError(
            f"{split}: {len(texts)} text lines but {len(label_lines)} label lines"
        )
    mapping = config.label_mapping
    labels = parse_labels(label_lines, set(mapping), source=label_path.name)
    return pd.DataFrame(
        {
            "id": [f"{split}-{i:05d}" for i in range(len(texts))],
            "split": split,
            "text": texts,
            "label": pd.Series(labels, dtype="int8"),
            "label_name": [mapping[label] for label in labels],
        }
    )


def load_all(config: Config) -> dict[str, pd.DataFrame]:
    return {split: load_split(config, split) for split in config.dataset["splits"]}
