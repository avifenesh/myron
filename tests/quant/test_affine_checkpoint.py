"""The optional streaming reader must validate the same bytes it decodes."""

import hashlib
import os
import sys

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


@pytest.mark.parametrize("mapped", [False, True], ids=["read", "mapped"])
def test_verified_read_matches_safetensors_and_rejects_corruption(tmp_path, monkeypatch, mapped):
    import hashlib
    import torch
    from safetensors.torch import load_file, save_file
    from myron.quant.affine import checkpoint as ck

    monkeypatch.setattr(ck, "_in_memory_fs", lambda path: mapped)
    tensors = {
        "odd": torch.arange(7, dtype=torch.int8),
        "b": torch.randn(3, 5).to(torch.bfloat16),
        "f": torch.randn(4, 3),
        "e": torch.randn(9).to(torch.float8_e4m3fn),
        "i": torch.arange(5, dtype=torch.int32),
    }
    path = tmp_path / "x.safetensors"
    save_file(tensors, path)
    data = path.read_bytes()
    row = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    got, ref = ck._read_verified(path, row), load_file(path)
    assert got.keys() == ref.keys()
    for key, tensor in ref.items():
        assert got[key].dtype == tensor.dtype and got[key].shape == tensor.shape
        assert torch.equal(got[key].view(torch.uint8), tensor.view(torch.uint8))
    # writing a returned tensor never reaches the file
    got["b"].add_(1)
    got["f"].add_(1)
    assert path.read_bytes() == data
    del got
    path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="Corrupt"):
        ck._read_verified(path, row)
    path.write_bytes(data + b"x")
    with pytest.raises(ValueError, match="Corrupt"):
        ck._read_verified(path, row)


@pytest.mark.skipif(not os.path.isdir("/dev/shm") or not sys.platform.startswith("linux"), reason="Linux tmpfs")
def test_in_memory_fs_sees_dev_shm(tmp_path):
    from myron.quant.affine import checkpoint as ck

    assert ck._in_memory_fs("/dev/shm")
    assert not ck._in_memory_fs("/proc")
