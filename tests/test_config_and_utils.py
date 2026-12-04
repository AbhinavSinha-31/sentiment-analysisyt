from __future__ import annotations

import hashlib
import random
from pathlib import Path

import numpy as np
import pytest

from commentscope.config import load_config
from commentscope.utils.io import read_json, read_lines, write_json
from commentscope.utils.provenance import environment_info, sha256_bytes, sha256_file
from commentscope.utils.seed import set_seed


def test_default_config_loads(repo_config):
    assert repo_config.seed == 42
    assert repo_config.label_mapping == {0: "negative", 1: "neutral", 2: "positive"}
    assert repo_config.dataset["splits"] == ["train", "val", "test"]
    assert len(repo_config.dataset["commit"]) == 40


def test_paths_resolve_inside_repo(repo_config):
    for key in ("raw_data", "manifest", "models", "reports"):
        assert repo_config.path(key).is_relative_to(repo_config.root)


def test_url_template_pins_commit(repo_config):
    ds = repo_config.dataset
    url = ds["url_template"].format(commit=ds["commit"], filename="train_text.txt")
    assert ds["commit"] in url and "/main/" not in url


def test_missing_section_raises(tmp_path: Path):
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("seed: 1\n", encoding="utf-8")
    with pytest.raises(KeyError):
        load_config(cfg, root=tmp_path)


def test_read_lines_keeps_unicode_separators_inside_records(tmp_path: Path):
    p = tmp_path / "t.txt"
    p.write_bytes("a b\nc\x0cd\ne\u0085f\n".encode("utf-8"))
    assert read_lines(p) == ["a b", "c\x0cd", "e\u0085f"]


@pytest.mark.parametrize(
    ("content", "expected"),
    [(b"", []), (b"x", ["x"]), (b"x\n", ["x"]), (b"x\r\ny\r\n", ["x", "y"]), (b"x\n\n", ["x", ""])],
)
def test_read_lines_edge_cases(tmp_path: Path, content: bytes, expected: list[str]):
    p = tmp_path / "t.txt"
    p.write_bytes(content)
    assert read_lines(p) == expected


def test_read_lines_rejects_invalid_utf8(tmp_path: Path):
    p = tmp_path / "t.txt"
    p.write_bytes(b"\xff\xfe bad\n")
    with pytest.raises(UnicodeDecodeError):
        read_lines(p)


def test_sha256_matches_hashlib_and_known_vector(tmp_path: Path):
    # NIST FIPS 180-2 test vector for "abc".
    assert sha256_bytes(b"abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    p = tmp_path / "blob.bin"
    data = bytes(range(256)) * 5000  # > 1 chunk
    p.write_bytes(data)
    assert sha256_file(p) == hashlib.sha256(data).hexdigest()


def test_json_roundtrip_is_atomic(tmp_path: Path):
    out = tmp_path / "nested" / "x.json"
    write_json({"a": 1, "text": "émoji 😀"}, out)
    assert read_json(out) == {"a": 1, "text": "émoji 😀"}
    assert not list(out.parent.glob("*.part"))


def test_set_seed_is_reproducible():
    rng1 = set_seed(7)
    a = (random.random(), np.random.rand(), rng1.random())
    rng2 = set_seed(7)
    b = (random.random(), np.random.rand(), rng2.random())
    assert a == b


def test_environment_info_has_versions(repo_config):
    info = environment_info(repo_config.root)
    assert info["python"].count(".") == 2
    assert info["packages"]["scikit-learn"]
    assert set(info["git"]) == {"commit", "branch", "dirty"}
