import importlib

import mlx.core as mx
from mlx_vlm.turboquant import _state_length

from omlx.affine4 import Affine8KVCache, BatchAffine8KVCache
from omlx.patches.vlm_batch_kv_capacity import (
    _early_growth,
    allow_early_kv_growth,
    take_early_kv_growth,
)


def _affine8_cache(length, seed):
    cache = Affine8KVCache()
    keys = mx.random.normal((1, 2, length, 64), key=mx.random.key(seed))
    cache.update_and_fetch(keys.astype(mx.float16), keys.astype(mx.float16))
    return cache


def _row_fields(cache, row, start, end):
    return [
        part[row : row + 1, :, start:end] for state in cache.state for part in state
    ]


def _fields_equal(left, right):
    return all(mx.array_equal(a, b).item() for a, b in zip(left, right))


def test_large_packed_banks_grow_early_one_layer_per_step(monkeypatch):
    turboquant_kv = importlib.import_module("omlx.turboquant_kv")
    monkeypatch.setattr(turboquant_kv, "_EARLY_GROWTH_MIN_BYTES", 0, raising=False)
    monkeypatch.setitem(_early_growth, "allowed", False)
    token = mx.zeros((2, 2, 1, 64), mx.float16)

    def banks():
        layers = [
            BatchAffine8KVCache.merge(
                [_affine8_cache(4032, 30 + i), _affine8_cache(4032, 40 + i)]
            )
            for i in range(4)
        ]
        mx.eval([(layer.keys, layer.values) for layer in layers])
        return layers

    def step(layers):
        mx.synchronize()
        active = mx.get_active_memory()
        mx.reset_peak_memory()
        for layer in layers:
            layer.update_and_fetch(token, token)
        mx.eval([(layer.keys, layer.values) for layer in layers])
        return mx.get_peak_memory() - active

    # 64 spare columns: the 65th token grows every bank that has not grown.
    expected = banks()
    for _ in range(65):
        step(expected)
    layers = banks()
    bank = sum(layer.nbytes for layer in layers)
    capacity = _state_length(layers[0].keys)
    peaks = []
    for grown in range(1, 66):
        allow_early_kv_growth(True)
        peaks.append(step(layers))
        assert take_early_kv_growth() == (grown <= 4)
        if grown <= 4:
            assert [_state_length(layer.keys) for layer in layers] == [
                capacity + 256
            ] * grown + [capacity] * (4 - grown)

    assert max(peaks) < bank // 2
    for layer, want in zip(layers, expected):
        assert layer.offset.tolist() == want.offset.tolist() == [4097, 4097]
        for row in range(2):
            assert _fields_equal(
                _row_fields(layer, row, 0, 4097), _row_fields(want, row, 0, 4097)
            )




def test_peak_only(monkeypatch):
    turboquant_kv = importlib.import_module("omlx.turboquant_kv")
    monkeypatch.setattr(turboquant_kv, "_EARLY_GROWTH_MIN_BYTES", 0, raising=False)
    monkeypatch.setitem(_early_growth, "allowed", False)
    token = mx.zeros((2, 2, 1, 64), mx.float16)

    def banks():
        layers = [
            BatchAffine8KVCache.merge(
                [_affine8_cache(4032, 30 + i), _affine8_cache(4032, 40 + i)]
            )
            for i in range(4)
        ]
        mx.eval([(layer.keys, layer.values) for layer in layers])
        return layers

    def step(layers):
        mx.synchronize()
        active = mx.get_active_memory()
        mx.reset_peak_memory()
        for layer in layers:
            layer.update_and_fetch(token, token)
        mx.eval([(layer.keys, layer.values) for layer in layers])
        return mx.get_peak_memory() - active

    # 64 spare columns: the 65th token grows every bank that has not grown.
    expected = banks()
    for _ in range(65):
        step(expected)
    layers = banks()
    bank = sum(layer.nbytes for layer in layers)
    capacity = _state_length(layers[0].keys)
    peaks = []
    for grown in range(1, 66):
        allow_early_kv_growth(True)
        peaks.append(step(layers))
        take_early_kv_growth()

    print("PEAK", max(peaks), "BANK", bank)
    assert max(peaks) < bank // 2
    for layer, want in zip(layers, expected):
        assert layer.offset.tolist() == want.offset.tolist() == [4097, 4097]
        for row in range(2):
            assert _fields_equal(
                _row_fields(layer, row, 0, 4097), _row_fields(want, row, 0, 4097)
            )


