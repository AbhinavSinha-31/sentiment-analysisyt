"""Load a saved baseline and predict sentiment for raw text (e.g. YouTube comments).

Saved models are end-to-end Pipelines whose first step is ``TextCleaner``, so prediction
applies exactly the cleaning used in training. Loading verifies the model file against the
SHA-256 in its model card and refuses a model built with a different cleaning version.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from commentscope.config import Config
from commentscope.data.download import IntegrityError
from commentscope.models.baselines import MODEL_NAMES
from commentscope.preprocessing.clean import CLEANING_VERSION
from commentscope.utils.io import read_json
from commentscope.utils.provenance import sha256_file


def model_paths(config: Config, name: str) -> tuple[Path, Path]:
    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model {name!r}; expected one of {MODEL_NAMES}")
    out_dir = (config.root / config.raw["baselines"]["output_dir"]).resolve()
    return out_dir / f"{name}.joblib", out_dir / f"{name}.json"


def load_model(config: Config, name: str) -> tuple[Any, dict[str, Any]]:
    """Return ``(pipeline, model_card)`` after integrity and version checks."""
    model_path, card_path = model_paths(config, name)
    if not model_path.is_file():
        raise FileNotFoundError(f"{model_path} not found. Run `python -m commentscope.models.train` first.")
    card = read_json(card_path)
    if sha256_file(model_path) != card["model_sha256"]:
        raise IntegrityError(f"{model_path.name} does not match its model card; retrain or restore it.")
    if card["cleaning_version"] != CLEANING_VERSION:
        raise RuntimeError(f"{name} was trained with cleaning v{card['cleaning_version']}, "
                           f"current code is v{CLEANING_VERSION}; retrain it.")
    return joblib.load(model_path), card  # file verified above: only our own artifacts are loaded


def predict(pipeline: Any, texts: Iterable[str], label_mapping: dict[int, str]) -> pd.DataFrame:
    """Predict labels for raw texts; cleaning happens inside the pipeline."""
    texts = list(texts)
    if not all(isinstance(t, str) for t in texts):
        raise TypeError("predict expects an iterable of str")
    labels = pipeline.predict(texts) if texts else []
    return pd.DataFrame({
        "text": texts,
        "label": [int(x) for x in labels],
        "label_name": [label_mapping[int(x)] for x in labels],
    })
