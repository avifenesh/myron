import pytest
import torch

from myron.quant.flash import compact, decode, project, select
from myron.quant.flash_v2 import (
    PRESETS,
    DensePolicy,
    active_down_mask,
    classify_dense_tensor,
    curve_v2,
    decode_dense_tensor,
    decode_scales_v2,
    dequantize_mxfp8,
    encode_dense_tensor,
    encode_scales_v2,
    energy_v2,
    partition_v2,
    quantize_mxfp8,
)


def test_classify_dense_tensor_covers_all_mistral5_flash_groups():
    assert classify_dense_tensor("layers.0.attention.wq.weight") == "gdp"
    assert classify_dense_tensor("layers.0.attention.wo_gate.weight") == "gdp"
    assert classify_dense_tensor("layers.0.attention.w_beta.weight") == "control"
    assert classify_dense_tensor("layers.0.attention.q_conv1d.weight") == "control"
    assert classify_dense_tensor("layers.5.attention.wq.weight") == "attention"
    assert classify_dense_tensor("layers.5.attention.indexer.wq.weight") == "control"
    assert classify_dense_tensor("layers.5.shared_experts.w1.weight") == "shared_experts"
    assert classify_dense_tensor("layers.5.routed_expert_down_proj.weight") == "moe_latent"
    assert classify_dense_tensor("layers.5.routed_expert_up_proj.weight") == "moe_latent"
    assert classify_dense_tensor("layers.5.gate.weight") == "control"
    assert classify_dense_tensor("layers.1.ffn.ffn.w1.weight") == "dense_ffn"
    assert classify_dense_tensor("tok_embeddings.weight") == "embeddings"
    assert classify_dense_tensor("output.weight") == "lm_head"
    assert classify_dense_tensor("vision_encoder.transformer.layers.0.attention.wq.weight") == "vision"
    assert classify_dense_tensor("vision_language_adapter.w_in.weight") == "vision"
    assert classify_dense_tensor("mtp_layers.0.attention.wq.weight") == "mtp_dense"
    assert classify_dense_tensor("mtp_layers.0.experts.0.w1.weight") == "mtp_routed"


def test_mxfp8_quantize_dequantize_accuracy_and_zero_blocks():
    torch.manual_seed(42)
    w = torch.randn(64, 128, dtype=torch.bfloat16) * 0.1
    w[0, :32] = 0.0  # exact zero block
    w[1, 32:64] = torch.linspace(-10.0, 10.0, 32, dtype=torch.bfloat16)
    q, sc = quantize_mxfp8(w)
    assert q.dtype == torch.float8_e4m3fn
    assert sc.dtype == torch.uint8
    assert sc.shape == (64, 4)
    assert int(sc[0, 0]) == 1
    assert (sc >= 1).all() and (sc <= 254).all()
    restored = dequantize_mxfp8(q, sc)
    assert restored.dtype == torch.bfloat16
    assert torch.equal(restored[0, :32], torch.zeros(32, dtype=torch.bfloat16))
    rel_err = (w.float() - restored.float()).norm() / w.float().norm()
    assert rel_err < 0.04


def test_encode_scales_v2_zero_fallback_with_overflow_rows():
    # Group=48 with one outlier row (delta > 15) — must still compress without full-bank fallback!
    x = torch.arange(48).remainder(16).byte().repeat(8, 1) + 100
    x[3, 7] = 140  # delta = 40 > 15
    enc = encode_scales_v2(x, 48)
    assert enc["packed"].shape == (8, 25)
    assert "overflow_rows" in enc and enc["overflow_rows"].tolist() == [3]
    assert torch.equal(decode_scales_v2(enc, x.shape, 48), x)
    # Total bytes strictly smaller than raw (8 * 48 = 384 B)
    total_bytes = sum(t.nbytes for t in enc.values())
    assert total_bytes < x.nbytes

    # Group=128 (down_scale layout: [E, G, 1536]) with outlier in one row
    y = torch.randint(115, 130, (4, 3, 1536), dtype=torch.uint8)
    y[2, 1, 500] = 180  # delta > 15
    enc128 = encode_scales_v2(y, 128)
    assert enc128["packed"].shape == (4, 3, 1536 // 2 + 1536 // 128)
    assert torch.equal(decode_scales_v2(enc128, y.shape, 128), y)
    assert sum(t.nbytes for t in enc128.values()) < y.nbytes


def test_encode_decode_dense_tensor_all_modes():
    class _MemShard:
        def __init__(self, d):
            self._d = d
        def keys(self):
            return list(self._d.keys())
        def get_tensor(self, k):
            return self._d[k]

    torch.manual_seed(7)
    policy = PRESETS["balanced-mxfp8"]
    # GDP -> MXFP8
    w_gdp = (torch.randn(128, 256, dtype=torch.bfloat16) * 0.05)
    d_gdp = encode_dense_tensor("layers.0.attention.wq.weight", w_gdp, policy)
    assert "layers.0.attention.wq.weight::mxfp8_q" in d_gdp
    r_gdp = decode_dense_tensor(_MemShard(d_gdp), "layers.0.attention.wq.weight")
    assert (w_gdp.float() - r_gdp.float()).norm() / w_gdp.float().norm() < 0.04

    # Attention -> lossless BF12 (large enough to trigger BF12 packing: >= 2^20 elems)
    w_attn = (torch.randn(1024, 1024, dtype=torch.bfloat16) * 0.05)
    d_attn = encode_dense_tensor("layers.5.attention.wq.weight", w_attn, policy)
    assert "layers.5.attention.wq.weight::significand" in d_attn
    r_attn = decode_dense_tensor(_MemShard(d_attn), "layers.5.attention.wq.weight")
    assert torch.equal(r_attn.view(torch.int16), w_attn.view(torch.int16))

    # Vision -> lossless raw BF16
    w_vis = torch.randn(64, 64, dtype=torch.bfloat16)
    d_vis = encode_dense_tensor("vision_encoder.transformer.layers.0.attention.wq.weight", w_vis, policy)
    assert "vision_encoder.transformer.layers.0.attention.wq.weight" in d_vis
    assert torch.equal(decode_dense_tensor(_MemShard(d_vis), "vision_encoder.transformer.layers.0.attention.wq.weight"), w_vis)


def test_partition_v2_matches_unsharded_experts_with_scale_overflow():
    rng = torch.Generator().manual_seed(2026)

    def rand(rows, cols, scale=False):
        return torch.randint(115 if scale else 0, 125 if scale else 256,
                             (rows, cols), dtype=torch.uint8, generator=rng)

    banks = []
    for width in (768, 1024):
        bank = (rand(width, 768), rand(width, 48, True),
                rand(1536, width // 2), rand(1536, width // 32, True))
        # Inject an overflow scale delta (>15, e.g. 136 - 115 = 21) and exact-zero w2 columns
        bank[3][17, 2] = 136
        bank[2][:, :100] = 0x88  # signed zero nibbles
        banks.append(bank)

    # Verify energy_v2 assigns 0.0 to zero-w2 columns
    e = energy_v2(banks[0])
    assert (e[:200] == 0).all()
    assert active_down_mask(banks[0][2])[:200].sum() == 0

    # Partition at balanced 50% and verify exact reconstruction & forward parity
    result = partition_v2(banks, percent=50)
    assert "down_scale_overflow_rows" in result[0] or "down_scale_overflow_rows" in result[1]
    x = torch.randn((5, 1536), generator=rng)
    for i, bank in enumerate(banks):
        halves = []
        for rank, piece in enumerate(result):
            a, b = piece["offsets"][i : i + 2].tolist()
            su_full = decode_scales_v2(
                {k.removeprefix("up_scale_"): v for k, v in piece.items() if k.startswith("up_scale_")}
                | {"packed": piece["up_scale"]},
                (int(piece["offsets"][-1]), 48),
                48,
            )
            sd_full = decode_scales_v2(
                {k.removeprefix("down_scale_"): v for k, v in piece.items() if k.startswith("down_scale_")}
                | {"packed": piece["down_scale"]},
                (len(banks), piece["down_scale"].shape[1], 1536),
                128,
            )
            su = su_full[a:b]
            sd = sd_full[i].T
            down = piece["down"][a // 128 : b // 128].transpose(0, 1).flatten(1)
            halves.append((piece["up"][a:b], su, down, sd, piece["groups"][a:b]))
        # Exact decoded-weight equality on every active channel + forward parity
        from myron.quant.flash_resident import trim
        target = trim(bank)
        assert torch.equal(torch.cat([decode(*h[:2]) for h in halves], 0), decode(*target[:2]))
        assert torch.equal(torch.cat([decode(*h[2:]) for h in halves], 1), decode(*target[2:]))
        torch.testing.assert_close(sum(project(x, h) for h in halves), project(x, bank), atol=5e-5, rtol=5e-4)
