import math

import pytest

mx = pytest.importorskip("mlx.core")

from drinkme.mlx_affine import quantize_affine8
from drinkme.mlx_swiglu import refine_up8, up_importance


def test_diagonal_tracks_open_gate_not_global_frequency():
    # A rarely activated output only sees the first input, while the other
    # output's mass is concentrated on the frequent second input.
    x = mx.array([[10, 0], [0, 100], [0, 100]], mx.float16)
    g = mx.array([[1, -2], [0, 3], [0, 3]], mx.float16)
    imp = up_importance(x, g)
    assert imp[0].tolist() == [2, 0]
    left = (10 * -2 / (1 + math.exp(2))) ** 2
    right = 2 * (100 * 3 / (1 + math.exp(-3))) ** 2
    assert imp[1].tolist() == pytest.approx([2 * left / (left + right), 2 * right / (left + right)])


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("g", [32, 64, 128])
def test_reloaded_swiglu_grid_with_inactive_rows_and_dominant_axis(tmp_path, dtype, g):
    mx.random.seed(290)
    w = mx.random.normal((17, 256)).astype(dtype)
    x = mx.random.normal((64, 256)).astype(dtype)
    gate = mx.random.normal((64, 17)).astype(dtype)
    x[0, 3] = 512
    gate[:, 0] = 0
    gate[0, 1:6] = 150
    x[:, -g:] = 0
    grid = quantize_affine8(w, g, search=True, refit=True, importance=mx.square(x.astype(mx.float32)).mean(0))
    regular = refine_up8(w, grid, x, gate, g, anchor=False)
    anchored = refine_up8(w, grid, x, gate, g, chunk_elements=g * 7 + 5)
    for a, b in zip(anchored, refine_up8(w, grid, x, gate, g), strict=True):
        assert mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()
    path = str(tmp_path / "up.safetensors")
    keys = ("weight", "scales", "biases")
    mx.save_safetensors(path, dict(zip(keys, anchored, strict=True)))
    stored = mx.load(path)
    packed = tuple(stored[k] for k in keys)
    for a, b in zip(grid, packed, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        u, v = (p.view(mx.uint8).reshape(17, 256 // g, -1) for p in (a, b))
        assert mx.array_equal(u[0], v[0]).item() and mx.array_equal(u[:, -1], v[:, -1]).item()
    imp = up_importance(x, gate)

    def score(p):
        restored = mx.dequantize(*p, group_size=g, bits=8).astype(mx.float32)
        return (imp * mx.square(restored - w.astype(mx.float32))).reshape(-1, g).sum(axis=1)

    a, b, c = map(score, (grid, regular, packed))
    assert mx.all((a >= b) & (b >= c)).item() and c.sum().item() < a.sum().item()
    assert mx.all(mx.isfinite(mx.quantized_matmul(x, *packed, group_size=g, bits=8))).item()


def test_reject_ambiguous_or_invalid_swiglu_calibration():
    w = mx.ones((3, 64), mx.float16)
    x, g = mx.ones((8, 64)), mx.ones((8, 3))
    pack = mx.quantize(w, 64, 8)
    for a, b in ((x[:0], g[:0]), (x[:7], g), (x, g[:, :2]), (x + float("inf"), g), (x, g * float("nan"))):
        with pytest.raises(ValueError):
            refine_up8(w, pack, a, b)
    with pytest.raises(ValueError):
        refine_up8(w, pack, x, g, 32)
    with pytest.raises(ValueError):
        refine_up8(w, (pack[0], pack[1], pack[2] + float("inf")), x, g)
