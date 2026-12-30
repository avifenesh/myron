import json
import sys
from unittest import mock

import pytest
import torch

from myron.coserve.bench import summarize_bench
from myron.coserve.layout import library_unpack, reference, scheme, to_affine, unpack_int32
from myron.coserve.train import Governor, parse_metrics, token_windows


def _decode(codes, grid, bits, group):
    """Myron's decode in plain torch: code * step + bias in FP32, rounded once to BF16."""
    if bits == 4:
        codes = torch.stack((codes & 15, codes >> 4), dim=-1).flatten(-2)
    step = grid[..., 0].float().repeat_interleave(group, -1)
    bias = grid[..., 1].float().repeat_interleave(group, -1)
    return (codes.float() * step + bias).to(torch.bfloat16)


def _pack(q, bits):
    """compressed-tensors pack-quantized layout: offset binary, consecutive values from the low bits."""
    per = 32 // bits
    u = (q.to(torch.int64) + (1 << (bits - 1))).reshape(*q.shape[:-1], -1, per)
    shifts = torch.arange(per, dtype=torch.int64) * bits
    word = (u << shifts).sum(-1)
    return torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)


def _cfg(**w):
    weights = dict(num_bits=4, type="int", symmetric=True, strategy="group", group_size=128, actorder="static")
    weights.update(w)
    return {"quantization_config": {"quant_method": "compressed-tensors", "format": "pack-quantized",
                                    "config_groups": {"group_0": {"targets": ["Linear"], "weights": weights}}}}


def test_unpack_known_word():
    word = torch.tensor([[0x76543210]], dtype=torch.int32)
    assert unpack_int32(word, 4, 8).tolist() == [[-8, -7, -6, -5, -4, -3, -2, -1]]


@pytest.mark.parametrize("bits", [4, 8])
def test_unpack_inverts_pack(bits):
    g = torch.Generator().manual_seed(0)
    lo = -(1 << (bits - 1))
    q = torch.randint(lo, -lo, (16, 256), generator=g)
    assert torch.equal(unpack_int32(_pack(q, bits), bits, 256), q.to(torch.int16))


@pytest.mark.parametrize("bits", [4, 8])
def test_unpack_agrees_with_compressed_tensors(bits):
    pytest.importorskip("compressed_tensors")
    unpack = library_unpack()
    half = 1 << (bits - 1)
    q = torch.randint(-half, half, (8, 256), generator=torch.Generator().manual_seed(1)).to(torch.int8)
    packed = sys.modules[unpack.__module__].pack_to_int32(q, bits)
    assert torch.equal(unpack_int32(packed, bits, 256), q.to(torch.int16))
    assert torch.equal(unpack(packed, bits, q.shape), q)


def test_a_moved_library_unpacker_is_an_error(tmp_path, monkeypatch):
    (tmp_path / "compressed_tensors" / "compressors").mkdir(parents=True)
    for package in ("compressed_tensors", "compressed_tensors/compressors"):
        (tmp_path / package / "__init__.py").touch()
    monkeypatch.syspath_prepend(tmp_path)
    with mock.patch.dict(sys.modules):
        for name in [n for n in sys.modules if n.split(".")[0] == "compressed_tensors"]:
            del sys.modules[name]
        with pytest.raises(ModuleNotFoundError, match="quantized_compressors"):
            library_unpack()


@pytest.mark.parametrize("bits,group", [(4, 128), (4, 32), (8, 128)])
def test_affine_map_is_exact(bits, group):
    g = torch.Generator().manual_seed(2)
    lo = -(1 << (bits - 1))
    q = torch.randint(lo, -lo, (32, 512), generator=g).to(torch.int16)
    scale = (torch.rand(32, 512 // group, generator=g) * 0.02 + 1e-4).to(torch.bfloat16)
    codes, grid = to_affine(q, scale, bits, group)
    assert codes.dtype == torch.uint8 and grid.dtype == torch.float16
    assert codes.shape[-1] == 512 * bits // 8 and grid.shape == (32, 512 // group, 2)
    assert torch.equal(_decode(codes, grid, bits, group), reference(q, scale, group))


def test_affine_map_refuses_scales_fp16_cannot_hold():
    q = torch.zeros(1, 128, dtype=torch.int16)
    with pytest.raises(ValueError, match="FP16"):
        to_affine(q, torch.tensor([[1e-9]], dtype=torch.bfloat16), 4, 128)
    with pytest.raises(ValueError, match="FP16"):
        to_affine(q, torch.tensor([[1e6]], dtype=torch.bfloat16), 4, 128)


def test_scheme_accepts_symmetric_int_groups_only():
    assert scheme(_cfg()) == (4, 128)
    assert scheme(_cfg(num_bits=8, group_size=64)) == (8, 64)
    for bad in (dict(symmetric=False), dict(type="float"), dict(strategy="channel"), dict(actorder="group"),
                dict(num_bits=3)):
        with pytest.raises(ValueError):
            scheme(_cfg(**bad))
    act = _cfg()
    act["quantization_config"]["config_groups"]["group_0"]["input_activations"] = {"num_bits": 8}
    with pytest.raises(ValueError, match="activations"):
        scheme(act)
    with pytest.raises(ValueError, match="compressed-tensors"):
        scheme({"quantization_config": {"quant_method": "gptq"}})


def test_metrics_and_governor():
    text = "\n".join([
        "# HELP vllm:num_requests_running x",
        'vllm:num_requests_running{engine="0",model_name="base"} 3.0',
        'vllm:num_requests_waiting{engine="0",model_name="base"} 1.0',
        'vllm:num_requests_waiting{engine="1",model_name="base"} 1.0',
        "vllm:num_requests_running_total 99",
    ])
    assert parse_metrics(text) == (3.0, 2.0)
    assert Governor("greedy").clear(5, 5)
    polite = Governor("polite", "http://x/metrics")
    assert polite.clear(4, 0) and not polite.clear(0, 1)
    idle = Governor("idle", "http://x/metrics")
    assert idle.clear(0, 0) and not idle.clear(1, 0)
    with pytest.raises(ValueError):
        Governor("polite")
    with pytest.raises(ValueError):
        Governor("eager", "http://x")


class _Tok:
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_token_windows_are_consecutive_and_bounded():
    w = token_windows(_Tok(), ["abcdefg", "hij"], 3)
    flat = [ord(c) for c in "abcdefg"] + [0] + [ord(c) for c in "hij"] + [0]
    assert w == [flat[0:4], flat[4:8], flat[8:12]]
    assert token_windows(_Tok(), ["abcdefg", "hij"], 3, limit=1) == [flat[0:4]]


def test_summarize_bench_reads_session_rate():
    raw = dict(completed=4, duration=10.0, output_throughput=100.0, median_tpot_ms=20.0, p95_tpot_ms=40.0,
               p99_ttft_ms=300.0, date="x", itls=[[1.0]])
    s = summarize_bench(raw)
    assert s["session_tok_s_median"] == 50.0 and s["session_tok_s_p95_slowest"] == 25.0
    assert "itls" not in s and "date" not in s and s["p99_ttft_ms"] == 300.0
    json.dumps(s)


def test_cli_routes_coserve():
    from myron.cli import main
    with pytest.raises(SystemExit) as e:
        main(["coserve", "--help"])
    assert e.value.code == 0
