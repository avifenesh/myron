"""The optional streaming reader must validate the same bytes it decodes."""

import hashlib

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
pytest.importorskip("safetensors")

from safetensors.torch import save_file

from drinkme.affine.checkpoint import _prefetch_layers


def test_ordered_prefetch_rejects_late_same_size_substitution(tmp_path):
    files = {}
    for i in range(5):
        p = tmp_path / f"layer-{i:02d}.safetensors"
        save_file({"codes": torch.full((16,), i, dtype=torch.uint8),
                   "grid": torch.tensor([0.001, -1.0], dtype=torch.float16)}, p)
        files[p.name] = {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    loaded = list(_prefetch_layers(tmp_path, files, 5, 3))
    assert [row["codes"][0].item() for row in loaded] == list(range(5))
    assert all(row["codes"].dtype == torch.uint8 and row["grid"].dtype == torch.float16 for row in loaded)
    p.write_bytes((tmp_path / "layer-00.safetensors").read_bytes())
    assert p.stat().st_size == files[p.name]["bytes"]
    with pytest.raises(ValueError, match="Corrupt checkpoint file: layer-04"):
        list(_prefetch_layers(tmp_path, files, 5, 3))
