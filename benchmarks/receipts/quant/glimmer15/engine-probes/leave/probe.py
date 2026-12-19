"""Peak memory when one of three packed rows leaves a batch. usage: probe.py LEAVER TOKENS [--tail]"""
import gc, inspect, json, sys, threading, time
import mlx.core as mx
import omlx
from omlx import scheduler as S
from mlx_lm.generate import GenerationBatch
from omlx.affine4 import Affine8KVCache, BatchAffine8KVCache

who, T = sys.argv[1], int(sys.argv[2])
whole = "--whole" in sys.argv
if hasattr(S, "_clear_replaced_bank"):
    S._EARLY_GROWTH_MIN_BYTES = int(S._EARLY_GROWTH_MIN_BYTES * T / 1_000_000)
leavers = [0, 1, 2] if who == "all" else [int(x) for x in who.split(",")]
LAYERS, H, D = 13, 2, 128
on_pr5729 = hasattr(BatchAffine8KVCache, "_compact_rows")
late_detach = "_detach_finished_row(raw_cache)" in inspect.getsource(S.Scheduler)
# The (first) leaving row is the longest, so the rows that stay share left padding.
lens = [T if r == leavers[0] else T - 16 - 8 * r for r in range(3)]

def row(length, seed):
    c = Affine8KVCache()
    mx.random.seed(seed)
    for s in range(0, length, 16384):
        n = min(16384, length - s)
        k = mx.random.normal((1, H, n, D)).astype(mx.float16)
        c.update_and_fetch(k, k)
        mx.eval(c.keys, c.values)
    return c

class Model:
    def __call__(self, inputs, cache=None):
        b = inputs.shape[0]
        t = mx.zeros((b, H, 1, D), mx.float16)
        for c in cache:
            c.update_and_fetch(t, t)
        deps = [x for c in cache for s in (c.keys, c.values) for x in s]
        return mx.depends(mx.zeros((b, 1, 8)), deps)

layers = []
for i in range(LAYERS):
    layers.append(BatchAffine8KVCache.merge([row(n, 10 * i + r) for r, n in enumerate(lens)]))
    gc.collect(); mx.synchronize(); mx.clear_cache()

class SS:
    def matcher(self): return self
    def advance(self, t): return False
g = GenerationBatch(Model(), [0, 1, 2], mx.zeros((3,), mx.uint32), layers,
    [[0], [0], [0]], [None] * 3, lambda x: mx.argmax(x, -1), [[], [], []], [SS(), SS(), SS()],
    [2 if r in leavers else 1000 for r in range(3)])
del layers
g.next(); mx.synchronize(); mx.clear_cache()
base = mx.get_active_memory()
samples = {"total": 0, "pool": 0}
stop = False
def sample():
    while not stop:
        p = mx.get_cache_memory(); a = mx.get_active_memory()
        samples["pool"] = max(samples["pool"], p); samples["total"] = max(samples["total"], a + p)
        time.sleep(0.0003)
th = threading.Thread(target=sample); th.start()
bank = g.prompt_cache[0].keys, g.prompt_cache[0].values
layer_bank = sum(x.nbytes for s in bank for x in s); del bank
scale = 1_000_000 / T
out = {"omlx": omlx.__file__.split("/")[-3], "leave": who, "tokens": T, "S_row_1M": round(layer_bank / 3 * LAYERS * scale / 1e9, 2), "layer_bank_1M": round(layer_bank * scale / 1e9, 2)}
def stage(name, fn):
    mx.synchronize(); mx.reset_peak_memory(); samples.update(total=0, pool=0)
    t = time.perf_counter(); r = fn(); mx.synchronize(); dt = time.perf_counter() - t
    time.sleep(0.02)
    f = lambda b: round(b * scale / 1e9, 2)
    out[name] = dict(peak_live=f(mx.get_peak_memory() - base), peak_live_plus_pool=f(samples["total"] - base), peak_pool=f(samples["pool"]), live_after=f(mx.get_active_memory() - base), pool_after=f(mx.get_cache_memory()), ms=round(dt * 1e3))
    return r
responses = stage("1_next_with_leave", g.next)
rows = [r.prompt_cache for r in responses if r.prompt_cache is not None]
responses = None
def detach():
    for i in range(len(rows)):
        if on_pr5729 and whole:
            continue
        if on_pr5729:
            # trim_store_payload with everything but the last 2048 tokens stored
            from omlx.turboquant_kv import _copy_state, _slice_state_range
            row = rows[i]
            rows[i] = None
            cut = [[_copy_state(_slice_state_range(s, c.offset - 2048, c.offset)) for s in (c.keys, c.values)] for c in row]
            mx.eval(cut); row.clear(); rows[i] = cut
        elif late_detach and len(g.uids) + len(rows) > 1:
            rows[i] = S._detach_finished_row(rows[i])
stage("2_scheduler_detach", detach)
if g.uids:
    stage("3_first_append", g.next)
    stage("4_second_append", g.next)
rows = None
gc.collect(); mx.synchronize()
out["after_store_live"] = round((mx.get_active_memory() - base) * scale / 1e9, 2)
stop = True; th.join()
print(json.dumps(out))
