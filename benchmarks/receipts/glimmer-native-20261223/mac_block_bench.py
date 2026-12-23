import sys, time, json
sys.path.insert(0, sys.argv[1])
import mlx.core as mx, mlx.nn as nn
from omlx.patches.mlx_vlm_muse_glimmer_compat import apply_mlx_vlm_muse_glimmer_compat_patch
apply_mlx_vlm_muse_glimmer_compat_patch()
from mlx_vlm import load
model, _ = load(sys.argv[2]); lm = model.language_model; tm = lm.model
CTX = 4096
cache = lm.make_cache()
p = mx.random.randint(0, 150000, (1, CTX))
for s in range(0, CTX, 2048): mx.eval(lm(p[:, s:s+2048], cache=cache).logits)
def t(fn, n=20):
    for _ in range(3): mx.eval(fn())
    t0 = time.perf_counter()
    for _ in range(n): mx.eval(fn())
    return (time.perf_counter() - t0) / n * 1e3
res = {}
for K in (1, 4, 8):
    h0 = (mx.random.normal((1, K, 6656)) * 4).astype(mx.bfloat16)
    def trunk():
        h = h0
        for i in range(48, 52):
            h = tm.layers[i](h, mask="causal" if K > 1 else None, cache=cache[i])
        out = lm.lm_head(tm.norm(h))
        for i in range(48, 52):
            cache[i].trim(K)
        return out
    res[f"trunk_plus_head_K{K}_ms"] = t(trunk)
# light AR head step: 2 pre-norm transformer layers at width 1536 on one row over a K-row causal context, plus out proj
d = 1536
class L(nn.Module):
    def __init__(s):
        super().__init__(); s.a = nn.MultiHeadAttention(d, 12); s.n1 = nn.RMSNorm(d); s.n2 = nn.RMSNorm(d)
        s.f1 = nn.Linear(d, 4 * d); s.f2 = nn.Linear(4 * d, d)
    def __call__(s, x, ctx):
        y = s.n1(x); c = s.n1(ctx); x = x + s.a(y, c, c); return x + s.f2(nn.gelu(s.f1(s.n2(x))))
layers = [L(), L()]
uin = nn.Linear(6656, d, bias=False); ein = nn.Linear(6656, d, bias=False); out = nn.Linear(d, 6656, bias=False)
for m in layers + [uin, ein, out]: m.set_dtype(mx.bfloat16)
mx.eval([m.parameters() for m in layers + [uin, ein, out]])
u = mx.random.normal((1, 1, 6656)).astype(mx.bfloat16); ctx = mx.random.normal((1, 8, d)).astype(mx.bfloat16)
w = lm.lm_head
ids = mx.arange(64).astype(mx.uint32)
def arstep():
    x = uin(u) + ein(u)
    for l in layers: x = l(x, ctx)
    delta = out(x)
    rows = w.weight[ids]; s = w.scales[ids]; b = w.biases[ids]
    sc = mx.quantized_matmul(delta.reshape(1, -1), rows, s, b, transpose=True, group_size=w.group_size, bits=w.bits)
    return mx.argmax(sc)
res["ar_head_step_ms"] = t(arstep, 50)
print(json.dumps(res, indent=1))
