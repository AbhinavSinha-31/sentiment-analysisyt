"""Small, dependable file helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def write_json(data: Any, path: Path) -> None:
    """Write JSON atomically (temp file + replace), UTF-8, stable key order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False, sort_keys=False)
        fh.write("\n")
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def read_lines(path: Path) -> list[str]:
    """Read a UTF-8 text file as one record per ``\\n``-terminated line.

    ``str.splitlines`` is deliberately avoided: it also splits on characters such
    as U+2028, U+0085 and form feeds that can legitimately occur inside a tweet,
    which would silently misalign text and label files. A single trailing
    newline is not treated as an extra empty record, and a trailing ``\\r`` is
    stripped from each line to tolerate CRLF files.
    """
    content = path.read_bytes().decode("utf-8")  # strict: raise on invalid UTF-8
    if content.endswith("\n"):
        content = content[:-1]
    if content == "":
        return []
    return [line[:-1] if line.endswith("\r") else line for line in content.split("\n")]
