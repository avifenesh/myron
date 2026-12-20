import pytest
import torch

from myron.quant.flash import (
    allocate, clamped_relu2, compact, curve, decode, decode_bf16, encode_bf16, encode_expert, energy,
    load_expert, pack_scales,
    project, select, split, unpack_scales, widths,
)


def fixture(device="cpu"):
    rng = torch.Generator().manual_seed(371)

    def rand(shape, low=0, high=256):
        return torch.randint(low, high, shape, generator=rng, dtype=torch.uint8).to(device)

    return rand((512, 32)), rand((512, 2), 117, 121), rand((64, 256)), rand((64, 16), 110, 124)


def test_e2m1_low_first_and_scale_boundary():
    x = torch.tensor([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE] * 4], dtype=torch.uint8)
    y = decode(x, torch.tensor([[127, 128]], dtype=torch.uint8))
    values = [0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.]
    assert y[0].tolist() == values * 2 + [2 * v for v in values] * 2
    assert y[0, 8].signbit()
    with pytest.raises(ValueError):
        decode(x, torch.tensor([[127, 255]], dtype=torch.uint8))


def test_scale_outliers():
    scales = torch.tensor([[0, 254, 128, 32], [74, 75, 74, 89], [210, 0, 30, 41]], dtype=torch.uint8)
    p = pack_scales(scales)
    assert p["rows"].tolist() == [0, 2]
    assert torch.equal(unpack_scales(p), scales)


def test_relu2_gradient_and_bf16_rounding():
    x = torch.linspace(-30, 50, 1024, requires_grad=True)
    t = torch.tanh(x.detach() / 16)
    clamped_relu2(x).sum().backward()
    torch.testing.assert_close(x.grad, 32 * t.relu() * (1 - t.square()), atol=3e-6, rtol=2e-5)
    b = x.detach().bfloat16()
    torch.testing.assert_close(clamped_relu2(b), (16 * (b.float() / 16).tanh()).bfloat16().relu().square(),
                               atol=0, rtol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_remap_tp_and_energy(device):
    bank = fixture(device)
    bank[1][::2] = 72
    score = energy(bank)
    assert int(widths(score, 1e-14)) == 256
    ids = select(score, 256)
    assert torch.equal(ids, torch.arange(1, 512, 2, device=device))
    packed = compact(bank, ids)
    restored = load_expert(encode_expert(packed))
    assert all(torch.equal(a, b) for a, b in zip(restored, packed))
    assert torch.equal(decode(*restored[:2]), decode(*bank[:2])[ids])
    assert torch.equal(decode(*restored[2:]), decode(*bank[2:])[:, ids])
    x = torch.eye(64, device=device)
    for pair in (bank, restored):
        summed = sum(project(x, split(pair, r)) for r in (0, 1))
        torch.testing.assert_close(summed, project(x, bank), atol=2e-7, rtol=1e-5)


def test_bad_ids_and_budget():
    with pytest.raises(ValueError):
        compact(fixture(), torch.zeros(256, dtype=torch.long))
    with pytest.raises(ValueError):
        widths(torch.ones(256), float("nan"))
    with pytest.raises(ValueError):
        widths(torch.zeros(256), 0.1)
    s = torch.cat([torch.ones(256), torch.zeros(256)])
    assert int(widths(s, 0)) == 256
    assert int(widths(torch.ones(512), 0.49)) == 512


def test_dense_bits():
    bits = torch.arange(-32768, 32768, dtype=torch.int32).short()
    finite = bits[(bits & 0x7f80) != 0x7f80]
    for x in (finite, torch.cat([finite, torch.zeros(900000, dtype=torch.int16)])):
        w = x.reshape(-1, 32).view(torch.bfloat16)
        packed = encode_bf16(w)
        assert torch.equal(decode_bf16(packed).view(torch.int16), w.view(torch.int16))
    assert len(packed["offsets"]) > 0
    with pytest.raises(ValueError):
        encode_bf16(bits.reshape(-1, 32).view(torch.bfloat16))


def test_tiled_exponents_match_original_payload(monkeypatch):
    import myron.quant.flash as flash

    monkeypatch.setattr(flash, "_BF16_TILE", 128)
    bits = torch.arange(2048, dtype=torch.int16).remainder(128) | (120 << 7)
    bits[1::2] |= -32768
    bits[127:159] = torch.arange(32, dtype=torch.int16) << 7
    bits[-1] = -129
    bits = bits.view(-1, 32)
    exp = ((bits >> 7) & 255).byte()
    order = torch.bincount(exp.flatten(), minlength=256).argsort(descending=True, stable=True)
    codes = order.argsort().byte()[exp.long()]
    pos = (codes.flatten() >= 16).nonzero().flatten()
    reference = dict(significand=((bits & 127) | ((bits >> 8) & 128)).byte(),
                     exponents=flash._pack(codes & 15), table=order[:16].byte(),
                     offsets=pos.int(), exceptions=exp.flatten()[pos])
    packed = encode_bf16(bits.view(torch.bfloat16))
    assert packed.keys() == reference.keys()
    for name, field in reference.items():
        torch.testing.assert_close(packed[name], field, atol=0, rtol=0)
    assert torch.equal(decode_bf16(packed).view(torch.int16), bits)


def test_flash_memory_reserve(tmp_path):
    from myron.quant.flash_pack import check_memory, GIB

    info = tmp_path / "meminfo"
    info.write_text(f"MemTotal: 127000000 kB\nMemAvailable: {20 * 1024**2} kB\n")
    assert check_memory("test", meminfo=info) == 20 * GIB
    with pytest.raises(MemoryError, match="scan 5:0"):
        check_memory("scan 5:0", reserve=20 * GIB + 1, meminfo=info)


def test_rank_scales_keep_split_boundary_and_pad_to_equal_size():
    from myron.quant.flash_flare import paired_banks

    bank = fixture()
    ids = torch.cat((torch.arange(0, 256, 2), torch.arange(255, 383)))
    narrowed = compact(bank, ids)
    for banks in ([narrowed], [bank, narrowed]):
        ranks = paired_banks(banks)
        assert ranks[0]["down_scale"].shape == ranks[1]["down_scale"].shape == (len(banks), 8, 64)
        for rank, tensors in enumerate(ranks):
            offsets = tensors["offsets"].tolist()
            for i, b in enumerate(banks):
                first, end = offsets[i:i + 2]
                local = tensors["groups"][first:end].long()
                scales = tensors["down_scale"][i, local].T
                group = ids // 32 if len(b) == 5 else torch.arange(512) // 32
                assert torch.equal(scales, bank[3][:, group.chunk(2)[rank]])
                assert torch.equal(tensors["down"][first // 128:end // 128].transpose(0, 1).flatten(1),
                                   split(b, rank)[2])


def test_allocation_minimax_and_no_silent_overflow():
    loss = torch.tensor([[0.01, 0.0], [0.5, 0.0]], dtype=torch.double)
    sizes = torch.tensor([[2, 5], [2, 5]])
    choice, threshold = allocate(loss, sizes, 7, max_loss=1.)
    assert choice.tolist() == [256, 512] and threshold == 0.01
    with pytest.raises(ValueError):
        allocate(loss, sizes, 7)


def test_ledger_and_readback(tmp_path):
    from safetensors import safe_open
    from myron.quant.flash_pack import _commit, _resume, read_dense, read_expert
    bank = fixture()
    bank[1][::2] = 71
    loss, sizes = curve(bank)
    assert loss[-1] == 0
    path = tmp_path / "layer.safetensors"
    for i, pair in enumerate([compact(bank, select(energy(bank), 256)), bank]):
        stored = encode_expert(pair)
        extra = 0 if i else sum(v.nbytes for k, v in stored.items() if k.startswith("w2.") and k != "w2.weight")
        assert int(sizes[i]) == extra + sum(v.nbytes for v in stored.values())
        data = {"5." + k: v for k, v in stored.items()}
        matrix = torch.ones(128, 128, dtype=torch.bfloat16)
        data.update({"proj::" + k: v for k, v in encode_bf16(matrix).items()})
        rec = _commit(path, data, {"version": 1})
        assert _resume(path, {"version": 1}) == rec
        with safe_open(path, framework="pt") as handle:
            assert torch.equal(read_dense(handle, "proj"), matrix)
            assert all(torch.equal(a, b) for a, b in zip(pair, read_expert(handle, 5), strict=True))
    with pytest.raises(ValueError):
        _resume(path, {"version": 2})
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError):
        _resume(path, {"version": 1})


def test_gdp_decay_only_once_and_read_last():
    from myron.quant.flash_eval import recurrence
    q = torch.ones(1, 2, 1, 1)
    k = torch.ones(1, 2, 1, 3, 1)
    v = torch.arange(1., 7.).reshape_as(k)
    beta = torch.full_like(k[..., 0], .5)
    actual = recurrence(q, k, v, beta, torch.full_like(q[..., 0], .25))
    first = ((.5 + 2) / 2 + 3) / 2
    second = (((first * .25 + 4) / 2 + 5) / 2 + 6) / 2
    torch.testing.assert_close(actual.flatten(), torch.tensor([first, second]), rtol=1e-5, atol=1e-5)


def test_router_bias_changes_selection_only():
    from myron.quant.flash_eval import compare, route
    logits = torch.arange(12.).view(1, 12)
    bias = torch.zeros(12)
    bias[0] = 30
    ids, weights = route(logits, bias)
    assert ids[0, 0] == 0
    assert weights[0, 0] < weights[0, 1]
    torch.testing.assert_close(weights.sum(), torch.tensor(3.16))
    assert compare(logits, logits, torch.tensor([0]))["mean_kl"] == 0.
