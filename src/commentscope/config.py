"""Configuration loading and repository path resolution."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_RELATIVE = Path("configs") / "default.yaml"


def find_project_root(start: Path | None = None) -> Path:
    """Return the nearest ancestor directory that contains ``pyproject.toml``.

    ``COMMENTSCOPE_ROOT`` overrides the search, which is useful in tests and
    deployed environments.
    """
    env_root = os.environ.get("COMMENTSCOPE_ROOT")
    if env_root:
        return Path(env_root).resolve()
    current = (start or Path(__file__)).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError("Could not locate project root (no pyproject.toml found).")


@dataclass(frozen=True)
class Config:
    """Parsed configuration with paths resolved against the project root."""

    root: Path
    raw: dict[str, Any] = field(repr=False)

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def dataset(self) -> dict[str, Any]:
        return self.raw["dataset"]

    @property
    def download(self) -> dict[str, Any]:
        return self.raw["download"]

    @property
    def youtube(self) -> dict[str, Any]:
        return self.raw["youtube"]

    @property
    def label_mapping(self) -> dict[int, str]:
        return {int(k): str(v) for k, v in self.dataset["label_mapping"].items()}

    def path(self, key: str) -> Path:
        """Absolute path for an entry in the ``paths`` section."""
        return (self.root / self.raw["paths"][key]).resolve()

    @property
    def dataset_dir(self) -> Path:
        """Directory where the raw files of the configured dataset are stored."""
        return self.path("raw_data") / self.dataset["name"]


def load_config(path: str | Path | None = None, root: Path | None = None) -> Config:
    """Load a YAML config. Defaults to ``configs/default.yaml`` in the project root."""
    project_root = (root or find_project_root()).resolve()
    config_path = Path(path) if path else project_root / DEFAULT_CONFIG_RELATIVE
    if not config_path.is_absolute():
        config_path = project_root / config_path
    with config_path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    _check_required(raw)
    return Config(root=project_root, raw=raw)


def _check_required(raw: dict[str, Any]) -> None:
    for key in ("seed", "paths", "dataset", "download", "youtube"):
        if key not in raw:
            raise KeyError(f"Config is missing required section: '{key}'")
    labels = raw["dataset"].get("label_mapping", {})
    if not labels:
        raise KeyError("Config 'dataset.label_mapping' must not be empty")
