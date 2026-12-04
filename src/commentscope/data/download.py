"""Download the TweetEval sentiment files from a pinned commit and record provenance.

Every file is fetched from ``raw.githubusercontent.com`` at the commit pinned in
the config, written atomically, fingerprinted with SHA-256 and recorded in
``data/MANIFEST.json``. On later runs, files already on disk are re-hashed and
compared with the manifest; any mismatch raises :class:`IntegrityError` instead
of being silently overwritten.

Usage::

    python -m commentscope.data.download [--config PATH] [--force]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import requests

from commentscope.config import Config, load_config
from commentscope.utils.io import read_json, read_lines, write_json
from commentscope.utils.provenance import (
    environment_info,
    sha256_bytes,
    sha256_file,
    utc_now_iso,
)

log = logging.getLogger(__name__)

MANIFEST_SCHEMA_VERSION = 1

Fetcher = Callable[[str, float], bytes]


class DownloadError(RuntimeError):
    """A file could not be fetched after all retries."""


class IntegrityError(RuntimeError):
    """A file's SHA-256 does not match the fingerprint recorded in the manifest."""


def build_url(template: str, commit: str, filename: str) -> str:
    return template.format(commit=commit, filename=filename)


def requests_fetch(url: str, timeout: float) -> bytes:
    """Fetch ``url`` with requests. Raises ``requests.HTTPError`` on non-2xx."""
    response = requests.get(url, timeout=timeout, headers={"User-Agent": "commentscope-downloader"})
    response.raise_for_status()
    return response.content


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return exc.response.status_code >= 500 or exc.response.status_code == 429
    return isinstance(exc, (requests.ConnectionError, requests.Timeout))


def fetch_with_retries(
    url: str,
    fetch: Fetcher,
    timeout: float,
    max_retries: int,
    backoff: float,
    sleep: Callable[[float], None] = time.sleep,
) -> bytes:
    """Call ``fetch`` with exponential backoff on transient failures only."""
    attempts = max(1, max_retries)
    for attempt in range(1, attempts + 1):
        try:
            return fetch(url, timeout)
        except Exception as exc:  # noqa: BLE001 - classified below
            if attempt >= attempts or not _is_retryable(exc):
                raise DownloadError(f"Failed to download {url}: {exc}") from exc
            wait = backoff * (2 ** (attempt - 1))
            log.warning("Attempt %d/%d for %s failed (%s); retrying in %.1fs",
                        attempt, attempts, url, exc, wait)
            sleep(wait)
    raise AssertionError("unreachable")  # pragma: no cover


def _atomic_write(data: bytes, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    part.write_bytes(data)
    os.replace(part, dest)


def load_manifest(path: Path) -> dict[str, Any]:
    if path.is_file():
        manifest = read_json(path)
        if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
            raise ValueError(f"Unsupported manifest schema in {path}")
        return manifest
    return {"schema_version": MANIFEST_SCHEMA_VERSION, "datasets": {}}


def download_dataset(
    config: Config,
    *,
    force: bool = False,
    fetch: Fetcher = requests_fetch,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Download (or verify) every configured file and update the manifest.

    Returns the manifest entry for the dataset.
    """
    ds = config.dataset
    dl = config.download
    out_dir = config.dataset_dir
    manifest_path = config.path("manifest")
    manifest = load_manifest(manifest_path)

    previous = manifest["datasets"].get(ds["name"], {})
    same_commit = previous.get("commit") == ds["commit"]
    recorded_files: dict[str, Any] = previous.get("files", {}) if same_commit else {}

    files: dict[str, Any] = {}
    for filename in ds["files"]:
        url = build_url(ds["url_template"], ds["commit"], filename)
        dest = out_dir / filename
        recorded = recorded_files.get(filename)

        if dest.is_file() and recorded and not force:
            actual = sha256_file(dest)
            if actual != recorded["sha256"]:
                raise IntegrityError(
                    f"{dest} has SHA-256 {actual}, manifest records {recorded['sha256']}. "
                    "The local file was modified or corrupted; re-run with --force to replace it."
                )
            log.info("Verified %s (sha256 %s…)", filename, actual[:12])
            files[filename] = recorded
            continue

        data = fetch_with_retries(
            url,
            fetch,
            timeout=float(dl["timeout_seconds"]),
            max_retries=int(dl["max_retries"]),
            backoff=float(dl["backoff_seconds"]),
            sleep=sleep,
        )
        digest = sha256_bytes(data)
        if recorded and digest != recorded["sha256"]:
            raise IntegrityError(
                f"Downloaded {url} has SHA-256 {digest}, but the manifest records "
                f"{recorded['sha256']} for the same pinned commit. Refusing to overwrite."
            )
        _atomic_write(data, dest)
        files[filename] = {
            "url": url,
            "sha256": digest,
            "bytes": len(data),
            "lines": len(read_lines(dest)),
            "downloaded_at": utc_now_iso(),
        }
        log.info("Downloaded %s (%d bytes, sha256 %s…)", filename, len(data), digest[:12])

    entry = {
        "name": ds["name"],
        "description": ds["description"],
        "source_repo": ds["source_repo"],
        "commit": ds["commit"],
        "last_data_commit": ds.get("last_data_commit"),
        "local_dir": out_dir.relative_to(config.root).as_posix(),
        "license": ds["license"],
        "citations": ds["citations"],
        "label_mapping": {str(k): v for k, v in config.label_mapping.items()},
        "files": files,
        "recorded_by": environment_info(config.root),
        "recorded_at": utc_now_iso(),
    }
    # Keep the original provenance timestamp when nothing was re-downloaded.
    if same_commit and files == recorded_files and previous:
        entry["recorded_by"] = previous.get("recorded_by", entry["recorded_by"])
        entry["recorded_at"] = previous.get("recorded_at", entry["recorded_at"])

    manifest["datasets"][ds["name"]] = entry
    write_json(manifest, manifest_path)
    return entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", default=None, help="Path to a YAML config.")
    parser.add_argument("--force", action="store_true",
                        help="Re-download even if verified local copies exist.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    config = load_config(args.config)
    try:
        entry = download_dataset(config, force=args.force)
    except (DownloadError, IntegrityError) as exc:
        log.error("%s", exc)
        return 1

    print(f"\nDataset: {entry['name']}  (commit {entry['commit'][:12]})")
    print(f"Location: {entry['local_dir']}")
    print(f"{'file':<20}{'bytes':>12}{'lines':>9}  sha256")
    for name, info in entry["files"].items():
        print(f"{name:<20}{info['bytes']:>12,}{info['lines']:>9,}  {info['sha256']}")
    print(f"\nManifest: {config.path('manifest').relative_to(config.root).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
