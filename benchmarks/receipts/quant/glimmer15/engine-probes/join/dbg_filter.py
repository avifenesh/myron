import importlib

import mlx.core as mx

import omlx.scheduler as sched  # noqa: F401
from omlx import turboquant_kv as tq
from omlx.affine4 import Affine8KVCache

generate = importlib.import_module("mlx_lm.generate")


def cache(length, seed):
    c = Affine8KVCache()
    keys = mx.random.normal((1, 2, length, 64), key=mx.random.key(seed))
    c.update_and_fetch(keys.astype(mx.float16), keys.astype(mx.float16))
    return c


host = generate._merge_caches([[cache(500, 1)]])
host = generate._extend_cache(host, [cache(480, 2)])
host = generate._extend_cache(host, [cache(490, 3)])
layer = host[0]
print(type(layer).__name__, "row_ends", layer._row_ends, "left", layer.left_padding.tolist())
original = tq._row_run


def logged(indices):
    out = original(indices)
    print("row_run arg", type(indices).__name__, indices, "->", out)
    return out


tq._row_run = logged
batch = generate.GenerationBatch.__new__(generate.GenerationBatch)
batch.uids = [0, 1, 2]
batch.prompt_cache = host
for name in ("tokens", "samplers", "logits_processors", "max_tokens", "stop_sequences", "_next_logprobs", "_token_context", "_num_tokens", "_matchers"):
    setattr(batch, name, [None] * 3)
batch._next_tokens = mx.zeros((3,), mx.int32)
generate.GenerationBatch.filter(batch, [1, 2])
print("rows_view", layer._rows_view, "is same object", batch.prompt_cache[0] is layer)
