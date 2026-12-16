import pytest

mx = pytest.importorskip("mlx.core")

from drinkme.mlx_affine import quantize_affine8


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("g", [32, 64, 128])
def test_affine_pack_matches_native_decoder_and_qmm(tmp_path, dtype, g):
    mx.random.seed(57)
    x = mx.random.normal((2, 128, 64)).astype(dtype).transpose(0, 2, 1)
    x[:, 0] = 0
    x[:, 1] = -0.375
    stock = mx.quantize(x, g, 8)
    assigned = quantize_affine8(x, g, search=False, chunk_elements=39 * g + 1)
    grid = quantize_affine8(x, g, search=True, chunk_elements=37 * g)
    for src, got in zip(stock[1:], assigned[1:]):
        assert mx.array_equal(src.view(mx.uint16), got.view(mx.uint16)).item()
    for a, b in zip(grid, quantize_affine8(x, g, search=True)):
        assert mx.array_equal(a, b).item()

    def error(pack):
        restored = mx.dequantize(*pack, group_size=g, bits=8)
        assert restored.dtype == dtype and restored.shape == x.shape
        assert mx.array_equal(restored[:, :2], x[:, :2]).item()
        return mx.square(restored.astype(mx.float32) - x.astype(mx.float32)).reshape(-1, g).sum(axis=-1)

    e0, e1, e2 = map(error, (stock, assigned, grid))
    assert mx.all(e1 <= e0).item() and mx.all(e2 <= e1).item()
    assert e2.sum().item() < e0.sum().item()
    path = tmp_path / "bank.safetensors"
    names = ("weight", "scales", "biases")
    mx.save_safetensors(str(path), dict(zip(names, grid)))
    tensors = mx.load(str(path))
    assert sum(a.nbytes for a in tensors.values()) == x.size * (g + 4) // g
    for n in (1, 17):
        u = mx.random.normal((n, 128)).astype(dtype)
        before = mx.quantized_matmul(u, *(a[1] for a in grid), group_size=g, bits=8)
        after = mx.quantized_matmul(u, *(tensors[name][1] for name in names), group_size=g, bits=8)
        assert mx.all(mx.isfinite(after)).item() and mx.array_equal(before, after).item()
        r = mx.dequantize(*grid, group_size=g, bits=8)[1]
        reference = u.astype(mx.float32) @ r.astype(mx.float32).T
        assert mx.linalg.norm(after - reference).item() < 0.02 * mx.linalg.norm(reference).item()


def test_reject_nonfinite_or_incompatible_weights():
    w = mx.zeros((2, 64), dtype=mx.bfloat16)
    for bad in (w.flatten(), w.astype(mx.float32), w[:, :33], w[:0], w + float("nan"), w + float("inf")):
        with pytest.raises(ValueError):
            quantize_affine8(bad)
    with pytest.raises(ValueError):
        quantize_affine8(w, 16)
    with pytest.raises(ValueError):
        quantize_affine8(w, chunk_elements=8)
    for bad in (mx.ones(32), mx.ones((2, 64)), -mx.ones(64), mx.full((64,), float("nan"))):
        with pytest.raises(ValueError):
            quantize_affine8(w, search=True, importance=bad)
    with pytest.raises(ValueError, match="search"):
        quantize_affine8(w, importance=mx.ones(64))
    with pytest.raises(ValueError, match="search"):
        quantize_affine8(w, refit=True)
    for bad in (w + float("nan"), w + float("inf")):
        with pytest.raises(ValueError, match="finite"):
            quantize_affine8(bad, search=True, refit=True)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_weighted_search_respects_expert_channel_order_and_unseen_fallback(dtype):
    mx.random.seed(87)
    w = mx.random.normal((3, 37, 256)).astype(dtype)
    imp = mx.square(mx.random.normal((3, 256)))
    imp[1] = 0
    a = quantize_affine8(w)
    b = quantize_affine8(w, search=True, importance=imp, chunk_elements=17 * 64)
    for e in range(3):
        single = quantize_affine8(w[e], search=True, importance=imp[e])
        for i, actual in enumerate(b):
            assert mx.array_equal(actual[e], single[i]).item()
            if e == 1:
                assert mx.array_equal(actual[e], a[i][e]).item()

    def weighted(pack):
        y = mx.dequantize(*pack, group_size=64, bits=8)
        err = mx.square(y.astype(mx.float32) - w.astype(mx.float32))
        return (err * imp[:, None]).reshape(-1, 64).sum(axis=1)

    before, after = weighted(a), weighted(b)
    assert mx.all(after <= before).item()
    assert after.sum().item() < before.sum().item()


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("g", [32, 64, 128])
def test_refit_preserves_ties_and_improves_reloaded_group_loss(tmp_path, dtype, g):
    mx.random.seed(629)
    x = mx.random.normal((3, 256, 31)).astype(dtype).transpose(0, 2, 1)
    x[:, 0] = -0.25
    x[:, 1] = 0
    imp = mx.square(mx.random.normal((3, 256)))
    imp[0, :g] = 0
    imp[1] = 0
    imp[2, 1:g] = 0
    grid = quantize_affine8(x, g, search=True, importance=imp)
    fitted = quantize_affine8(x, g, search=True, refit=True, importance=imp, chunk_elements=23 * g + 3)
    names = ("weight", "scales", "biases")
    path = str(tmp_path / "refit.safetensors")
    mx.save_safetensors(path, dict(zip(names, fitted)))
    saved = mx.load(path)
    pack = tuple(saved[name] for name in names)
    full = quantize_affine8(x, g, search=True, refit=True, importance=imp)
    assert sum(a.nbytes for a in pack) == x.size * (g + 4) // g
    for a, b in zip(pack, full):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()

    def loss(p):
        r = mx.dequantize(*p, group_size=g, bits=8).astype(mx.float32)
        return (mx.square(r - x.astype(mx.float32)) * imp[:, None]).reshape(-1, g).sum(axis=-1)

    before, after = loss(grid), loss(pack)
    assert mx.all(after <= before).item() and after.sum().item() < before.sum().item()
    for a, b in zip(grid, pack):
        same = (a.view(mx.uint8) == b.view(mx.uint8)).reshape(before.size, -1).all(axis=-1)
        assert mx.all(same | (after < before)).item()
    u = mx.random.normal((7, 256)).astype(dtype)
    y = mx.quantized_matmul(u, *(a[0] for a in pack), group_size=g, bits=8)
    assert y.shape == (7, 31) and mx.all(mx.isfinite(y)).item()


def test_unweighted_refit_agrees_with_unit_importance():
    mx.random.seed(923)
    x = mx.random.normal((128, 256)).astype(mx.float16)
    a = quantize_affine8(x, search=True, refit=True)
    b = quantize_affine8(x, search=True, refit=True, importance=mx.ones(256))
    for left, right in zip(a, b):
        assert mx.array_equal(left, right).item()
