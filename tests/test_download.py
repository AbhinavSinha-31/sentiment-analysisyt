from __future__ import annotations

import hashlib

import pytest
import requests

from commentscope.data.download import (
    DownloadError,
    IntegrityError,
    download_dataset,
    fetch_with_retries,
)
from commentscope.utils.io import read_json


def _http_error(status: int) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status}", response=response)


def test_downloads_all_files_and_records_hashes(synthetic_project):
    cfg, remote = synthetic_project.config, synthetic_project.remote
    entry = download_dataset(cfg, fetch=remote, sleep=lambda s: None)

    assert set(entry["files"]) == set(cfg.dataset["files"])
    for name, info in entry["files"].items():
        on_disk = (cfg.dataset_dir / name).read_bytes()
        assert on_disk == remote.files[name]
        assert info["sha256"] == hashlib.sha256(on_disk).hexdigest()
        assert info["bytes"] == len(on_disk)
        assert cfg.dataset["commit"] in info["url"]

    manifest = read_json(cfg.path("manifest"))
    assert manifest["datasets"][cfg.dataset["name"]]["files"] == entry["files"]
    assert entry["files"]["train_text.txt"]["lines"] == 4  # U+2028 did not split a record
    assert not list(cfg.dataset_dir.glob("*.part"))


def test_second_run_verifies_without_refetching(synthetic_project):
    cfg, remote = synthetic_project.config, synthetic_project.remote
    first = download_dataset(cfg, fetch=remote, sleep=lambda s: None)
    calls_after_first = len(remote.calls)
    second = download_dataset(cfg, fetch=remote, sleep=lambda s: None)
    assert len(remote.calls) == calls_after_first
    assert second["files"] == first["files"]
    assert second["recorded_at"] == first["recorded_at"]


def test_tampered_local_file_is_detected(synthetic_project):
    cfg, remote = synthetic_project.config, synthetic_project.remote
    download_dataset(cfg, fetch=remote, sleep=lambda s: None)
    (cfg.dataset_dir / "train_labels.txt").write_bytes(b"2\n2\n2\n2\n")
    with pytest.raises(IntegrityError, match="modified or corrupted"):
        download_dataset(cfg, fetch=remote, sleep=lambda s: None)


def test_upstream_change_under_same_commit_is_refused(synthetic_project):
    cfg, remote = synthetic_project.config, synthetic_project.remote
    download_dataset(cfg, fetch=remote, sleep=lambda s: None)
    remote.files["test_labels.txt"] = b"0\n0\n0\n"
    with pytest.raises(IntegrityError, match="Refusing to overwrite"):
        download_dataset(cfg, force=True, fetch=remote, sleep=lambda s: None)
    # Original file is untouched.
    assert (cfg.dataset_dir / "test_labels.txt").read_bytes() == b"0\n1\n2\n"


def test_transient_errors_are_retried_with_backoff():
    waits: list[float] = []
    failures = [requests.ConnectionError("reset"), _http_error(503)]

    def flaky(url, timeout):
        if failures:
            raise failures.pop(0)
        return b"ok"

    assert fetch_with_retries("u", flaky, 1, max_retries=3, backoff=2.0, sleep=waits.append) == b"ok"
    assert waits == [2.0, 4.0]


def test_client_errors_are_not_retried():
    calls: list[str] = []

    def not_found(url, timeout):
        calls.append(url)
        raise _http_error(404)

    with pytest.raises(DownloadError):
        fetch_with_retries("u", not_found, 1, max_retries=5, backoff=0, sleep=lambda s: None)
    assert len(calls) == 1


def test_retries_exhausted_raises(synthetic_project):
    cfg, remote = synthetic_project.config, synthetic_project.remote
    remote.failures["val_text.txt"] = [requests.Timeout("t")] * 5
    with pytest.raises(DownloadError):
        download_dataset(cfg, fetch=remote, sleep=lambda s: None)
