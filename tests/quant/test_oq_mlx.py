"""myron-oq.json receipts from a stand-in engine: commit provenance and imatrix coverage."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from myron.quant import oq_mlx

_FAKE_ENGINE = r'''
import json, struct, sys
from pathlib import Path
args = json.loads(sys.argv[1])
out = Path(args["output_path"])
out.mkdir(parents=True)
(out / "config.json").write_text(json.dumps({"quantization": {"bits": 4, "group_size": 64}}))
header = json.dumps({"model.norm.weight": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}})
(out / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header.encode() + bytes(8))
applied = json.loads(Path(sys.argv[2]).read_text())
(out / "oq_imatrix_report.json").write_text(json.dumps(
    {"applied": applied, "missing": ["lm_head"] if applied else ["lm_head", "model.layers.0.mlp.up_proj"]}))
'''


def _git(cwd: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True,
                          env=env).stdout.strip()


def _engine(tmp_path: Path, applied: list[str]) -> Path:
    """An engine checkout whose venv python is a symlink to an interpreter outside it."""
    base = tmp_path / "base-python" / "bin"
    base.mkdir(parents=True)
    (tmp_path / "fake_engine.py").write_text(_FAKE_ENGINE)
    (tmp_path / "applied.json").write_text(json.dumps(applied))
    interpreter = base / "python3.12"
    interpreter.write_text(f'#!/bin/sh\nexec {sys.executable} {tmp_path / "fake_engine.py"} "$3" '
                           f'{tmp_path / "applied.json"}\n')
    interpreter.chmod(0o755)
    engine = tmp_path / "engine"
    (engine / ".venv" / "bin").mkdir(parents=True)
    (engine / ".venv" / "bin" / "python").symlink_to(interpreter)
    _git(engine, "init", "-q")
    _git(engine, "commit", "-q", "--allow-empty", "-m", "engine")
    return engine


def _source(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    source.mkdir()
    (source / "model.safetensors.index.json").write_text("{}")
    (tmp_path / "imatrix.npz").write_bytes(b"x")
    return source


def _run(tmp_path: Path, engine: Path):
    return oq_mlx.run(_source(tmp_path), tmp_path / "out", level=4, engine_python=engine / ".venv" / "bin" / "python",
                      enhanced=True, imatrix=tmp_path / "imatrix.npz", group_size=64, text_only=True,
                      target_bpw=None, hard_cap_bpw=4.35)


def test_receipt_names_the_engine_checkout_commit(tmp_path):
    engine = _engine(tmp_path, ["model.layers.0.mlp.up_proj"])
    receipt = _run(tmp_path, engine)
    assert receipt["engine"] == str(engine)
    assert receipt["engine_commit"] == _git(engine, "rev-parse", "HEAD")
    assert (receipt["imatrix_applied"], receipt["imatrix_missing"]) == (1, 1)


def test_run_fails_when_the_imatrix_matched_nothing(tmp_path):
    engine = _engine(tmp_path, [])
    with pytest.raises(SystemExit, match="matched none"):
        _run(tmp_path, engine)
    receipt = json.loads((tmp_path / "out" / "myron-oq.json").read_text())
    assert receipt["imatrix_applied"] == 0
