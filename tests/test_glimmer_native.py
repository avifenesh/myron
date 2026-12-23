"""Glimmer-native Tether: pure-logic pieces (positions a record must carry, MLX affine dequant)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from myron.tether.glimmer_native import dequant_affine, native_positions  # noqa: E402


def test_native_positions_cover_queries_window_and_global_prefix():
    q, g, sw = native_positions([10, 30], seq_len=40, block_size=4, window=8)
    assert q.tolist() == list(range(10, 15)) + list(range(30, 35))
    assert g == 35  # layer 51 reads every position up to the last query
    # each query p reads p-7 .. p on the sliding layers
    assert sw.tolist() == list(range(3, 15)) + list(range(23, 35))


def test_native_positions_clamp_at_row_end():
    q, g, sw = native_positions([37], seq_len=40, block_size=8, window=4)
    assert q.tolist() == [37, 38, 39]
    assert g == 40
    assert sw.tolist() == list(range(34, 40))


def test_dequant_affine_matches_mlx_formula():
    rng = np.random.default_rng(0)
    n, k = 3, 128
    codes = rng.integers(0, 16, size=(n, k), dtype=np.uint32)
    packed = np.zeros((n, k // 8), dtype=np.uint32)
    for j in range(8):
        packed |= codes[:, j::8] << np.uint32(4 * j)
    s = torch.tensor(rng.normal(size=(n, k // 64)), dtype=torch.bfloat16)
    b = torch.tensor(rng.normal(size=(n, k // 64)), dtype=torch.bfloat16)
    got = dequant_affine(torch.from_numpy(packed.view(np.int32)), s, b)
    sq = (s.float().repeat_interleave(64, 1) * torch.from_numpy(codes.astype(np.float32))).to(torch.bfloat16)
    want = (sq.float() + b.float().repeat_interleave(64, 1)).to(torch.bfloat16)
    assert torch.equal(got, want)


def test_served_logits_scale_and_cap():
    from myron.tether.glimmer_native import GlimmerNativeConfig, scaled_logits

    cfg = GlimmerNativeConfig()
    z = torch.tensor([[-500.0, -10.0, 0.0, 10.0, 500.0]])
    got = scaled_logits(cfg, z)
    want = torch.tanh(z * cfg.output_multiplier / 20.0) * 20.0
    assert torch.allclose(got, want)
    assert float(got.abs().max()) <= 20.0
    assert torch.equal(got.argmax(-1), z.argmax(-1))  # greedy choice unchanged
    cfg.served_logits = False
    assert torch.equal(scaled_logits(cfg, z), z)
