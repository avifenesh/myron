"""Audit 2026-12-29, group `importers`: the Inkling-2 teacher exporter and the Glimmer importer."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from myron.quant import glimmer

# ---------------------------------------------------------------------------
# Glimmer: a source file that does not hold its tensors
# ---------------------------------------------------------------------------

NORM = "model.language_model.norm.weight"


def _glimmer_release(src: Path) -> Path:
    """One packed module and one copied norm, which is last in the file."""
    src.mkdir()
    rng = np.random.default_rng(0)
    stem = "model.language_model.layers.0.self_attn.q_proj"
    glimmer.write_safetensors(src / "model-00001-of-00001.safetensors", [
        (stem + ".weight_packed", "U8", (8, 256), rng.integers(0, 256, (8, 256), np.uint8)),
        (stem + ".weight_scale", "F16", (8, 2), np.full((8, 2), 0.01, np.float16)),
        (stem + ".weight_offset", "F16", (8, 2), np.full((8, 2), -7.5, np.float16)),
        (NORM, "BF16", (512,), glimmer.bf16_bits(rng.standard_normal(512).astype(np.float32))),
    ])
    (src / "config.json").write_text(json.dumps(
        {"model_type": "muse_glimmer", "quantization_config": {"quant_method": "fractional_q4"}}))
    return src / "model-00001-of-00001.safetensors"


def _mlx_build(root: Path, rows: list) -> Path:
    root.mkdir()
    vision = ("vision_tower.a.weight", "BF16", (64,), np.arange(64, dtype=np.uint16))
    glimmer.write_safetensors(root / "model.safetensors", [vision, *rows])
    (root / "config.json").write_text(json.dumps(
        {"model_type": "muse_glimmer", "quantization": {"group_size": 64, "bits": 4, "mode": "affine"}}))
    return root / "model.safetensors"


def _cut(path: Path, size: int) -> None:
    os.truncate(path, path.stat().st_size - size)


def test_an_incomplete_release_is_refused_before_anything_is_written(tmp_path):
    shard = _glimmer_release(tmp_path / "src")
    _cut(shard, 700)
    with pytest.raises(ValueError, match=f"{shard.name}: {NORM}"):
        glimmer.import_checkpoint(tmp_path / "src", tmp_path / "out", workers=1)
    assert [path.name for path in tmp_path.iterdir()] == ["src"]


def test_an_incomplete_build_is_not_grafted(tmp_path):
    module = "language_model.model.layers.0.mlp.up_proj"
    grid = np.ones((8, 2), np.uint16)
    shard = _mlx_build(tmp_path / "language", [
        (module + ".scales", "BF16", (8, 2), grid), (module + ".biases", "BF16", (8, 2), grid),
        (module + ".weight", "U32", (8, 16), np.arange(128, dtype=np.uint32)),
    ])
    _mlx_build(tmp_path / "vision", [])
    _cut(shard, 200)
    with pytest.raises(ValueError, match=f"{shard.name}: {module}.weight"):
        glimmer.graft_vision(tmp_path / "language", tmp_path / "vision", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def _container(path: Path, header: dict, data: bytes, padding: int = 0) -> None:
    blob = json.dumps(header).encode() + b" " * padding
    path.write_bytes(len(blob).to_bytes(8, "little") + blob + data)


@pytest.mark.parametrize("dtype, offsets, held", [
    ("BF16", [0, 6], 6),  # too few bytes for four values
    ("U8", [4, 0], 4),
    ("F8_E4M3", [0, 4], 3),  # one byte more than the file has
])
def test_a_tensor_that_does_not_fit_its_file_is_named(tmp_path, dtype, offsets, held):
    row = {"dtype": dtype, "shape": [4], "data_offsets": offsets}
    _container(tmp_path / "model.safetensors", {"a.weight": row}, bytes(held))
    with pytest.raises(ValueError, match="model.safetensors: a.weight"):
        glimmer.Checkpoint(tmp_path)


@pytest.mark.parametrize("content", [
    b"", b"\x10\0\0", b"\xff\0\0\0\0\0\0\0{}", b"version https://git-lfs.github.com/spec/v1\n",
])
def test_a_file_without_a_complete_header_is_named(tmp_path, content):
    (tmp_path / "model.safetensors").write_bytes(content)
    with pytest.raises(ValueError, match="model.safetensors"):
        glimmer.Checkpoint(tmp_path)


def test_valid_containers_still_open(tmp_path):
    ones = np.ones((3, 5), np.float32)
    arrays = {"f32": ones, "bool": ones > 0, "i64": ones.astype(np.int64), "scalar": np.float64(2.0), "empty": ones[:0]}
    arrays = {name: np.asarray(array) for name, array in arrays.items()}
    save_file(arrays, str(tmp_path / "a.safetensors"), metadata={"format": "pt"})
    row = {"dtype": "F8_E4M3", "shape": [2, 2], "data_offsets": [0, 4]}  # a type that the importer does not read
    _container(tmp_path / "b.safetensors", {"__metadata__": {"note": "padded"}, "f8": row}, b"abcd", padding=4099)
    ck = glimmer.Checkpoint(tmp_path)
    for name, array in arrays.items():
        assert ck.shape(name) == array.shape and ck.raw(name).tobytes() == array.tobytes()
    assert ck.raw("f8").tobytes() == b"abcd"
