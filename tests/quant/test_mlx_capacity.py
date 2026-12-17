"""The capacity planner must work without MLX, safetensors, NumPy or PyTorch."""

from dataclasses import replace
import json
import os
from pathlib import Path
import struct

import pytest

from drinkme.adapters.mlx import _affine_groups, _cache_layout, _headers, _unique, checkpoint_capacity
from drinkme.cli import main
from drinkme.doors import DOORS, MODELS


DOOR = DOORS["m5pro-64g-256k"]
TEXT = dict(layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 10,
            hidden_size=2048, head_dim=256, indexer_kv_heads=1, indexer_head_dim=128,
            num_key_value_heads=2, linear_num_key_heads=16, linear_num_value_heads=32,
            linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
            hc_count=4, ple_layer_ids=[2], ple_conv_kernel_size=4, ngram_size=3,
            mtp_num_hidden_layers=1, mtp={"num_hidden_layers": 1, "layer_types": ["full_attention"]})


def test_cache_matches_observed_qwen4_page_boundaries_and_scales_by_sequence():
    # MLX 0.32.5 on M5 Pro: sum of cache.nbytes over all 40 text layers.
    for end, observed in [(256, 71_090_184), (257, 77_643_784), (512, 77_643_784), (513, 84_197_384)]:
        door = replace(DOOR, max_concurrent_seqs=1, context_tokens=end, verify_tokens=1)
        assert _cache_layout(door, TEXT)["total_bytes"] == observed
        assert _cache_layout(replace(door, max_concurrent_seqs=3), TEXT)["total_bytes"] == 3 * observed
    assert _cache_layout(DOOR, TEXT)["total_bytes"] == 22_339_534_872
    with pytest.raises(ValueError, match="MTP"):
        _cache_layout(DOOR, {**TEXT, "mtp": {"num_hidden_layers": 1, "layer_types": ["linear_attention"]}})


def test_small_packed_bank_and_invalid_overrides(tmp_path):
    # Two 64-element rows, one FP16 scale and bias per row.
    entries = {
        "p.weight": dict(dtype="U32", shape=[2, 16], data_offsets=[0, 128]),
        "p.scales": dict(dtype="F16", shape=[2, 1], data_offsets=[128, 132]),
        "p.biases": dict(dtype="F16", shape=[2, 1], data_offsets=[132, 136]),
    }
    name = "bank.safetensors"
    index = {"weight_map": {k: name for k in entries}, "metadata": {"total_size": 136}}
    header = json.dumps(entries).encode()
    shard = tmp_path / name
    shard.write_bytes(struct.pack("<Q", len(header)) + header + bytes(136))
    tensors, size, hashes = _headers(tmp_path, index)
    assert size == shard.stat().st_size and set(hashes) == {name}
    cfg = dict(bits=4, group_size=64, p=dict(bits=8, group_size=64))
    assert _affine_groups(tensors, cfg) == {"p": (8, 64, (2, 64))}
    for bad in (True, {}, None, dict(bits=8, group_size=64, mode="mxfp8"), dict(bits=8, group_size=128),
                dict(bits=8.0, group_size=64), dict(bits=8, group_size=64, bias=False)):
        with pytest.raises(ValueError):
            _affine_groups(tensors, {**cfg, "p": bad})
    with pytest.raises(ValueError, match="Orphan"):
        _affine_groups(tensors, {**cfg, "q": cfg["p"]})
    with pytest.raises(ValueError, match="Missing affine"):
        _affine_groups({k: v for k, v in tensors.items() if k != "p.biases"}, cfg)
    with pytest.raises(ValueError, match="Index size"):
        _headers(tmp_path, {**index, "metadata": {"total_size": 128}})
    shard.write_bytes(shard.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Shard size"):
        _headers(tmp_path, index)


def test_reject_untrusted_indices_and_malformed_headers(tmp_path):
    with pytest.raises(ValueError, match="Duplicate"):
        json.loads('{"w": 1, "w": 2}', object_pairs_hook=_unique)
    for name in ("../other.safetensors", r"..\other.safetensors", "/other.safetensors", "README"):
        with pytest.raises(ValueError, match="shard name"):
            _headers(tmp_path, {"weight_map": {"w": name}})
    bank = tmp_path / "a.safetensors"
    for data in (b"", struct.pack("<Q", 100_000_001), struct.pack("<Q", 8) + b"{}"):
        bank.write_bytes(data)
        with pytest.raises(ValueError):
            _headers(tmp_path, {"weight_map": {"w": bank.name}})
    for offsets in ([1, 3], [0, 3], [0, 1], [0.0, 2], [False, 2], [0], None):
        header = json.dumps({"w": dict(dtype="BF16", data_offsets=offsets, shape=[1])}).encode()
        bank.write_bytes(struct.pack("<Q", len(header)) + header + bytes(2))
        with pytest.raises(ValueError):
            _headers(tmp_path, {"weight_map": {"w": bank.name}})


def test_mlx_cli_rejects_missing_checkpoint_and_mixed_search_options(tmp_path, capsys):
    out = tmp_path / "plan.json"
    out.write_text("existing plan")
    args = ["solve", "--model", "qwen4-35b-a3b", "--door", DOOR.id,
            "--mlx-checkpoint", str(tmp_path), "-o", str(out)]
    assert main(args) == 2
    assert "Cannot inspect" in capsys.readouterr().err
    for options in (["--tether"], ["--eps", "2:0.02"], ["--verify-tokens", "0"]):
        with pytest.raises(SystemExit) as error:
            main(args + options)
        assert error.value.code == 2
    assert out.read_text() == "existing plan"


@pytest.mark.skipif(not os.environ.get("DRINKME_MLX_FIXTURE"), reason="requires Qwen4 oQ4e-mtp checkpoint")
def test_real_layout_and_corruption_without_copying_weights(tmp_path, monkeypatch, capsys):
    """Exercise complete headers. Mutate only a scratch index and sparse scratch shards."""
    root = Path(os.environ["DRINKME_MLX_FIXTURE"]).resolve()
    model = MODELS["qwen4-35b-a3b"]
    layout = checkpoint_capacity(root, DOOR, model)
    assert layout["tensor_count"] == 3260
    assert layout["tensor_bytes"] == sum(layout["component_bytes"].values()) == 35_215_020_666
    assert layout["file_bytes"] == 35_215_477_491
    assert layout["ledger"]["fits_memory"]
    assert layout["component_bytes"]["routed"] == 18_119_393_280

    out = tmp_path / "capacity.json"
    args = ["solve", "--door", DOOR.id, "--model", model.id, "--mlx-checkpoint", str(root), "-o", str(out)]
    assert main(args) == 0 and json.loads(out.read_text()) == layout
    with monkeypatch.context() as patch:
        patch.setitem(DOORS, DOOR.id, replace(DOOR, max_concurrent_seqs=4))
        assert main(args) == 1
        assert "exceeds memory budget" in capsys.readouterr().err
        assert json.loads(out.read_text()) == layout

    index_path = tmp_path / "model.safetensors.index.json"
    index_path.write_bytes((root / index_path.name).read_bytes())
    index = json.loads(index_path.read_bytes())
    config_path = tmp_path / "config.json"
    config = json.loads((root / config_path.name).read_bytes())
    config_path.write_text(json.dumps({**config, "quantization_config": {}}))
    with pytest.raises(ValueError, match="Conflicting"):
        checkpoint_capacity(tmp_path, DOOR, model)
    config_path.write_bytes((root / config_path.name).read_bytes())

    # Replace names with equal-length typos in the index and matching header.
    # The physical sizes and the index remain internally consistent.
    weight_map = index["weight_map"]
    constants = {}
    for name in set(weight_map.values()):
        with (root / name).open("rb") as src, (tmp_path / name).open("xb") as dst:
            length = int.from_bytes(src.read(8), "little")
            header = src.read(length)
            dst.write(length.to_bytes(8, "little") + header)
            dst.truncate((root / name).stat().st_size)
            for key, entry in json.loads(header).items():
                if ".ple_embedding." in key and ".shards." not in key:
                    lo, hi = entry["data_offsets"]
                    assert 0 < hi - lo <= 128
                    pos = 8 + length + lo
                    src.seek(pos)
                    dst.seek(pos)
                    dst.write(src.read(hi - lo))
                    constants[key] = pos
    assert checkpoint_capacity(tmp_path, DOOR, model) == layout
    for key in ("layers.0.mlp.gate.weight", "layers.0.mlp.shared_expert.down_proj",
                "layers.23.self_attn.indexer.index_qk_proj", "layers.39.self_attn.k_proj",
                "layers.10.linear_attn.in_proj_qkv", "layers.1.mlp_hyper_connection.hc_norm.weight",
                "layers.0.mlp.switch_mlp.up_proj"):
        key = "language_model.model." + key
        other = key.replace(".model.", ".typos.")
        name = weight_map.get(key) or weight_map[key + ".weight"]
        with (tmp_path / name).open("r+b") as file:
            n = int.from_bytes(file.read(8), "little")
            old = file.read(n)
            assert key.encode() in old
            file.seek(8)
            file.write(old.replace(key.encode(), other.encode()))
            for path in (config_path, index_path):
                path.write_bytes((root / path.name).read_bytes().replace(key.encode(), other.encode()))
            with pytest.raises(ValueError, match="Missing or incompatible"):
                checkpoint_capacity(tmp_path, DOOR, model)
            file.seek(8)
            file.write(old)
    for path in (index_path, config_path):
        path.write_bytes((root / path.name).read_bytes())
    assert len(constants) == 4
    for key, pos in constants.items():
        with (tmp_path / weight_map[key]).open("r+b") as file:
            file.seek(pos)
            byte = file.read(1)[0]
            file.seek(pos)
            file.write(bytes([byte ^ 1]))
            file.flush()
            with pytest.raises(ValueError, match="Unexpected PLE constant"):
                checkpoint_capacity(tmp_path, DOOR, model)
            file.seek(pos)
            file.write(bytes([byte]))
