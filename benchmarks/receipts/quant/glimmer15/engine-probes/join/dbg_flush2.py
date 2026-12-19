import importlib
import sys

import mlx.core as mx

import omlx.scheduler as sched
from omlx.affine4 import Affine8KVCache
from omlx.cache.prefix_cache import BlockAwarePrefixCache

tokens = int(sys.argv[1])
generate = importlib.import_module("mlx_lm.generate")
sched._EARLY_GROWTH_MIN_BYTES = 0


def cache(length, seed):
    c = Affine8KVCache()
    keys = mx.random.normal((1, 2, length, 64), key=mx.random.key(seed))
    c.update_and_fetch(keys.astype(mx.float16), keys.astype(mx.float16))
    return c


original = BlockAwarePrefixCache._flush_restore_pool_if_over


def logged(flush_bytes):
    early = mx.get_cache_memory()
    mx.synchronize()
    pool = mx.get_cache_memory()
    print("early", early, end=" ")
    out = original(flush_bytes)
    print("flush_bytes", flush_bytes, "pool", pool, "cleared", out)
    return out


BlockAwarePrefixCache._flush_restore_pool_if_over = staticmethod(logged)
running = [cache(tokens, 10 + i) for i in range(4)]
joining = [cache(tokens, 20 + i) for i in range(4)]
mx.eval([c.state for c in running + joining])
mx.synchronize()
mx.clear_cache()
generate._extend_cache(running, joining)
