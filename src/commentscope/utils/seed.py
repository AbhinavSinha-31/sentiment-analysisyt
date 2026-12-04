"""Deterministic seeding for reproducible experiments."""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int) -> np.random.Generator:
    """Seed Python's and NumPy's global RNGs and return a fresh NumPy Generator.

    ``PYTHONHASHSEED`` only takes effect for interpreters started after it is set;
    it is exported here so subprocesses inherit it.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)
