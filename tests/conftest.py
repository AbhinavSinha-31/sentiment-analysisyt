"""Shared fixtures.

The ``synthetic_project`` fixture builds a throwaway project directory with a
tiny, hand-written TweetEval-shaped dataset served by a fake fetcher. These
strings are unit-test inputs only; they are never used as training data or to
report results.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import yaml

from commentscope.config import Config, find_project_root, load_config

REPO_ROOT = find_project_root(Path(__file__))
MAPPING = b"0\tnegative\n1\tneutral\n2\tpositive\n"

# Synthetic fixture rows: (text, label). Note the U+2028 inside one tweet to
# exercise '\n'-only line reading.
SYNTHETIC = {
    "train": [
        ("fixture: great day", 2),
        ("fixture: awful service", 0),
        ("fixture: it is tuesday", 1),
        ("fixture: line separator inside", 1),
    ],
    "val": [("fixture: lovely", 2), ("fixture: meh", 1)],
    "test": [("fixture: terrible", 0), ("fixture: fine", 1), ("fixture: superb", 2)],
}


def encode_split(rows: list[tuple[str, int]]) -> tuple[bytes, bytes]:
    text = "".join(f"{t}\n" for t, _ in rows).encode("utf-8")
    labels = "".join(f"{lab}\n" for _, lab in rows).encode("utf-8")
    return text, labels


def synthetic_files(splits: dict[str, list[tuple[str, int]]] = SYNTHETIC) -> dict[str, bytes]:
    files = {"mapping.txt": MAPPING}
    for split, rows in splits.items():
        files[f"{split}_text.txt"], files[f"{split}_labels.txt"] = encode_split(rows)
    return files


@dataclass
class FakeRemote:
    """Serves bytes by filename; counts calls; can inject failures."""

    files: dict[str, bytes]
    calls: list[str] = field(default_factory=list)
    failures: dict[str, list[Exception]] = field(default_factory=dict)

    def __call__(self, url: str, timeout: float) -> bytes:
        self.calls.append(url)
        name = url.rsplit("/", 1)[-1]
        queued = self.failures.get(name)
        if queued:
            raise queued.pop(0)
        return self.files[name]


@dataclass
class SyntheticProject:
    config: Config
    remote: FakeRemote
    rebuild: Callable[[dict], Config]


@pytest.fixture
def synthetic_project(tmp_path: Path) -> SyntheticProject:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='fixture'\n", encoding="utf-8")
    base = yaml.safe_load((REPO_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))

    def build(overrides: dict | None = None) -> Config:
        raw = yaml.safe_load(yaml.safe_dump(base))
        raw["dataset"]["expected_split_sizes"] = {s: len(r) for s, r in SYNTHETIC.items()}
        raw["download"]["backoff_seconds"] = 0
        for section, values in (overrides or {}).items():
            raw[section].update(values)
        cfg_path = tmp_path / "configs" / "test.yaml"
        cfg_path.parent.mkdir(exist_ok=True)
        cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        return load_config(cfg_path, root=tmp_path)

    return SyntheticProject(config=build(), remote=FakeRemote(synthetic_files()), rebuild=build)


@pytest.fixture
def repo_config() -> Config:
    return load_config(root=REPO_ROOT)
