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


def test_join_of_large_banks_clears_the_pool_after_each_layer(monkeypatch):
    generate = importlib.import_module("mlx_lm.generate")
    scheduler_module = importlib.import_module("omlx.scheduler")
    monkeypatch.setattr(scheduler_module, "_EARLY_GROWTH_MIN_BYTES", 0, raising=False)
    running = [_affine8_cache(600, 10 + i) for i in range(4)]
    joining = [_affine8_cache(600, 20 + i) for i in range(4)]
    expected = [
        [[mx.contiguous(part) for part in _row_fields(c, 0, 0, 600)] for c in rows]
        for rows in (running, joining)
    ]
    mx.eval(expected)
    cleared = []
    clear_cache = mx.clear_cache
    monkeypatch.setattr(mx, "clear_cache", lambda: cleared.append(clear_cache()))

    batch = generate._extend_cache(running, joining)

    assert len(cleared) == 4
    for i, layer in enumerate(batch):
        assert _fields_equal(_row_fields(layer, 0, 0, 600), expected[0][i])
        assert _fields_equal(_row_fields(layer, 1, 0, 600), expected[1][i])


