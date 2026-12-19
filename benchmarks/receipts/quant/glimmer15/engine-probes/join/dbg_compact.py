import sys

import mlx.core as mx

if sys.argv[1] == "cpu":
    mx.set_default_device(mx.cpu)

import omlx.scheduler  # noqa: F401
from omlx.affine4 import Affine8KVCache, BatchAffine8KVCache


def cache(length, seed):
    c = Affine8KVCache()
    keys = mx.random.normal((1, 2, length, 64), key=mx.random.key(seed))
    c.update_and_fetch(keys.astype(mx.float16), keys.astype(mx.float16))
    return c


lengths = [int(x) for x in sys.argv[2].split(",")]
batch = BatchAffine8KVCache.merge([cache(n, i) for i, n in enumerate(lengths)])
mx.eval(batch.keys, batch.values)
mx.synchronize()
mx.clear_cache()
base = mx.get_active_memory()
print("bank", batch.nbytes)
batch.filter([1, 2])
print("rows_view", batch._rows_view, "left_padding", batch.left_padding.tolist())
print("after filter", mx.get_active_memory() - base, mx.get_cache_memory())
batch._compact_rows()
mx.synchronize()
print("after compact", mx.get_active_memory() - base, mx.get_cache_memory())
tok = mx.zeros((2, 2, 1, 64), mx.float16)
batch.update_and_fetch(tok, tok)
mx.eval(batch.keys, batch.values)
mx.synchronize()
print("after token", mx.get_active_memory() - base, mx.get_cache_memory())
