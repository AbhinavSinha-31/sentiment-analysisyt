"""Checks against the real downloaded TweetEval files.

Skipped automatically when the data has not been downloaded, so the unit suite
stays offline. Run ``python -m commentscope.data.download`` first.
"""

from __future__ import annotations

import pytest

from commentscope.data.load import load_all
from commentscope.data.validate import validate

pytestmark = pytest.mark.data


@pytest.fixture
def real_config(repo_config):
    if not (repo_config.dataset_dir / "train_text.txt").is_file():
        pytest.skip("TweetEval not downloaded")
    return repo_config


def test_real_dataset_has_no_failing_checks(real_config):
    report = validate(real_config)
    failing = [c for c in report["checks"] if c["status"] == "fail"]
    assert not failing, failing


def test_real_splits_are_aligned_and_labelled(real_config):
    splits = load_all(real_config)
    for split, df in splits.items():
        assert set(df["label"].unique()) <= {0, 1, 2}, split
        assert df["text"].notna().all()
        assert df["id"].is_unique
