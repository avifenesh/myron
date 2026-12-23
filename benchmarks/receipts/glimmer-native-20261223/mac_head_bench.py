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
def t(fn, n=30):
    for _ in range(3): mx.eval(fn())
    t0 = time.perf_counter()
    for _ in range(n): mx.eval(fn())
    return (time.perf_counter() - t0) / n * 1e3
res = {}
def trunk(K):
    h0 = (mx.random.normal((1, K, 6656)) * 4).astype(mx.bfloat16)
    def f():
        h = h0
        for i in range(48, 52):
            h = tm.layers[i](h, mask="causal" if K > 1 else None, cache=cache[i])
        out = lm.lm_head(tm.norm(h))
        for i in range(48, 52): cache[i].trim(K)
        return out
    return f
res["trunk_K1_ms"] = t(trunk(1)); res["trunk_K7_ms"] = t(trunk(7)); res["trunk_K8_ms"] = t(trunk(8))
class L(nn.Module):
    def __init__(s, d, h, cross):
        super().__init__(); s.a = nn.MultiHeadAttention(d, h); s.n1 = nn.RMSNorm(d); s.n2 = nn.RMSNorm(d)
        s.f1 = nn.Linear(d, 4 * d); s.f2 = nn.Linear(4 * d, d); s.cross = cross
        if cross:
            s.t = nn.MultiHeadAttention(d, h); s.n3 = nn.RMSNorm(d); s.n4 = nn.RMSNorm(d)
            s.cq = nn.Linear(d, 4 * 128, bias=False); s.co = nn.Linear(4 * 128, d, bias=False)
    def __call__(s, x, ctx, tr, ck, cv):
        y = s.n1(x); c = s.n1(ctx); x = x + s.a(y, c, c)
        if s.cross:
            y = s.n3(x); x = x + s.t(y, tr, tr)
            q = s.cq(s.n4(x)).reshape(1, 1, 4, 128).transpose(0, 2, 1, 3)
            o = mx.fast.scaled_dot_product_attention(q, ck, cv, scale=128 ** -0.5)
            x = x + s.co(o.transpose(0, 2, 1, 3).reshape(1, 1, -1))
        return x + s.f2(nn.gelu(s.f1(s.n2(x))))
w = lm.lm_head; ids = mx.arange(64).astype(mx.uint32)
u = mx.random.normal((1, 1, 6656)).astype(mx.bfloat16)
ck = mx.random.normal((1, 2, 2047, 128)).astype(mx.bfloat16); cv = mx.random.normal((1, 2, 2047, 128)).astype(mx.bfloat16)
for name, d, h, nl, cross in (("2x1536", 1536, 12, 2, False), ("3x2048", 2048, 16, 3, False), ("4x2048", 2048, 16, 4, False), ("cross_2x1536", 1536, 12, 2, True)):
    layers = [L(d, h, cross) for _ in range(nl)]
    uin = nn.Linear(6656, d, bias=False); ein = nn.Linear(6656, d, bias=False); out = nn.Linear(d, 6656, bias=False)
    mods = layers + [uin, ein, out]
    for m in mods: m.set_dtype(mx.bfloat16)
    mx.eval([m.parameters() for m in mods])
    ctx = mx.random.normal((1, 8, d)).astype(mx.bfloat16); tr = mx.random.normal((1, 8, d)).astype(mx.bfloat16)
    def step():
        x = uin(u) + ein(u)
        for l in layers: x = l(x, ctx, tr, ck, cv)
        delta = out(x)
        sc = mx.quantized_matmul(delta.reshape(1, -1), w.weight[ids], w.scales[ids], w.biases[ids], transpose=True, group_size=w.group_size, bits=w.bits)
        return mx.argmax(sc)
    res[f"head_step_{name}_ms"] = t(step, 50)
print(json.dumps(res, indent=1))
