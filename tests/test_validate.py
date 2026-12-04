from __future__ import annotations

import pytest

from commentscope.data.download import download_dataset
from commentscope.data.load import DataFormatError, load_split, parse_labels, read_mapping
from commentscope.data.validate import normalise_for_dedup, validate


def _checks(report):
    return {c["name"]: c for c in report["checks"]}


@pytest.fixture
def downloaded(synthetic_project):
    download_dataset(synthetic_project.config, fetch=synthetic_project.remote, sleep=lambda s: None)
    return synthetic_project.config


def test_load_split_returns_faithful_frame(downloaded):
    df = load_split(downloaded, "train")
    assert list(df.columns) == ["id", "split", "text", "label", "label_name"]
    assert len(df) == 4
    assert df.loc[3, "text"] == "fixture: line separator inside"
    assert df["label_name"].tolist() == ["positive", "negative", "neutral", "neutral"]
    assert df["id"].is_unique


def test_clean_synthetic_dataset_has_no_failures(downloaded):
    report = validate(downloaded)
    checks = _checks(report)
    assert report["overall"] in {"pass", "warn"}
    for name in ("file_integrity", "label_mapping", "split_parsing", "split_sizes"):
        assert checks[name]["status"] == "pass", checks[name]
    assert checks["hidden_line_breaks"]["data"]["counts"]["train"] == 1
    dist = checks["class_distribution"]["data"]["test"]
    assert {k: v["count"] for k, v in dist.items()} == {"negative": 1, "neutral": 1, "positive": 1}


def test_misaligned_labels_fail(downloaded):
    (downloaded.dataset_dir / "val_labels.txt").write_bytes(b"2\n")
    with pytest.raises(DataFormatError, match="1 label lines"):
        load_split(downloaded, "val")
    checks = _checks(validate(downloaded))
    assert checks["split_parsing"]["status"] == "fail"
    assert checks["file_integrity"]["status"] == "fail"  # hash changed too


def test_out_of_range_label_fails():
    with pytest.raises(DataFormatError, match="not in"):
        parse_labels(["0", "3"], {0, 1, 2})
    with pytest.raises(DataFormatError, match="non-integer"):
        parse_labels(["positive"], {0, 1, 2})


def test_mapping_parser_rejects_duplicates(tmp_path):
    p = tmp_path / "mapping.txt"
    p.write_text("0\tnegative\n0\tneutral\n", encoding="utf-8")
    with pytest.raises(DataFormatError, match="duplicate"):
        read_mapping(p)


def test_wrong_expected_size_fails(synthetic_project):
    cfg = synthetic_project.rebuild({"dataset": {"expected_split_sizes": {"train": 99, "val": 2, "test": 3}}})
    download_dataset(cfg, fetch=synthetic_project.remote, sleep=lambda s: None)
    checks = _checks(validate(cfg))
    assert checks["split_sizes"]["status"] == "fail"
    assert checks["split_sizes"]["data"]["mismatched"] == {"train": {"found": 4, "expected": 99}}


def test_cross_split_overlap_and_duplicates_are_reported(synthetic_project):
    remote = synthetic_project.remote
    remote.files["test_text.txt"] = b"FIXTURE:  Great day\nfixture: fine\nfixture: fine\n"
    remote.files["test_labels.txt"] = b"2\n1\n0\n"
    cfg = synthetic_project.config
    download_dataset(cfg, fetch=remote, sleep=lambda s: None)
    checks = _checks(validate(cfg))

    overlap = checks["cross_split_overlap"]
    assert overlap["status"] == "warn"
    assert overlap["data"]["train&test"] == {"exact_shared_texts": 0, "normalised_shared_texts": 1}
    within = checks["duplicates_within_split"]["data"]["test"]
    assert within["exact_duplicate_rows"] == 1
    assert within["duplicate_groups_with_conflicting_labels"] == 1


def test_missing_manifest_fails(synthetic_project):
    checks = _checks(validate(synthetic_project.config))
    assert checks["file_integrity"]["status"] == "fail"
    assert checks["split_parsing"]["status"] == "fail"


def test_normalisation():
    assert normalise_for_dedup("  Hello\tWORLD ") == normalise_for_dedup("hello world")
    assert normalise_for_dedup("ﬁne") == "fine"  # NFKC ligature
