"""Separate projection width from recurrent state handoff on the first dense Qwen4 layer."""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import switch_layers
import numpy as np

import ablate_qwen4_phase as phase
import bench_qwen4_stream as stream
from bench_qwen4_stream import TEXT, Tokenizer, check, identity, loaded, q4, save_json, sha, windows
from check_w8_states import unique


PHASE = "13e08404265247eda171fab84fc93a61dab3e6142fe901c10526e572de52cbef"
AT = ("mix", "input", "conv", "scan", "norm", "output")
FF = ("mix", "router", "routed", "shared")


def apply(fn, *args, narrow):
    """Use one 256-row call or a 192-row call followed by 64 single rows."""
    if not narrow:
        return fn(*args)
    vals = [fn(*(x[:, a:b] for x in args)) for a, b in phase.CACHED]
    if isinstance(vals[0], tuple):
        return tuple(mx.concatenate(v, axis=1) for v in zip(*vals, strict=True))
    return mx.concatenate(vals, axis=1)


def first_half(layer, h, narrow):
    # Every switch operates on the *result* of the previous stage. For example,
    # the scan-only comparison has exactly the wide projected and normalized QKV.
    m = layer.linear_attn
    x, inject = apply(layer.attn_hyper_connection, h, narrow="mix" in narrow)
    qkv, z, a, b = apply(lambda u: (m.in_proj_qkv(u), m.in_proj_z(u), m.in_proj_a(u), m.in_proj_b(u)),
                         x, narrow="input" in narrow)
    z = z.reshape(1, 256, m.n_v, m.dv)
    history = mx.zeros((1, m.conv_kernel_size - 1, m.conv_dim), dtype=x.dtype)

    def conv(t):
        nonlocal history
        joint = mx.concatenate([history, t], axis=1)
        history = q4._keep_last(joint, n=m.conv_kernel_size - 1, lengths=None)
        out = nn.silu(m.conv1d(joint))
        q, k, v = mx.split(out, [m.key_dim, 2 * m.key_dim], axis=-1)
        q, k = q4.normalize_qk(q.reshape(1, -1, m.n_k, m.dk), k.reshape(1, -1, m.n_k, m.dk),
                                inv_scale=m.dk**-0.5, eps=1e-6)
        return q, k, v.reshape(1, -1, m.n_v, m.dv)

    q, k, v = apply(conv, qkv, narrow="conv" in narrow)
    state = None

    def scan(q, k, v, a, b):
        nonlocal state
        out, state = q4.gated_delta_update(q, k, v, a, b, m.A_log, m.dt_bias, state=state, use_kernel=True)
        return out

    recurrent = apply(scan, q, k, v, a, b, narrow="scan" in narrow)
    norm = apply(m.norm, recurrent, z, narrow="norm" in narrow).reshape(1, 256, -1)
    output = apply(m.out_proj, norm, narrow="output" in narrow)
    residual = q4._inject(h, output, inject)
    check(state.dtype == mx.float32 and state.shape == (1, 32, 128, 128), "state precision or shape")
    values = dict(mix=x, inject=inject, qkv=qkv, z=z, a=a, b=b, q=q, k=k, v=v, scan=recurrent,
                  norm=norm, output=output, residual=residual)
    mx.eval(values, state, history)
    return values, state, history


def dispatch(bank, x, ids, sort):
    """Force or disable the SwitchGLU sort without changing expert-to-token association."""
    if sort is None:
        return bank(x, ids)
    u = mx.expand_dims(x, (-2, -3))
    idx = ids
    if sort:
        u, idx, inv = switch_layers._gather_sort(u, ids)
    up = bank.up_proj(u, idx, sorted_indices=sort)
    gate = bank.gate_proj(u, idx, sorted_indices=sort)
    y = bank.down_proj(bank.activation(up, gate), idx, sorted_indices=sort)
    if sort:
        y = switch_layers._scatter_unsort(y, inv, ids.shape)
    return y.squeeze(-2)


def second_half(layer, h, narrow, sort=None):
    m = layer.mlp
    x, inject = apply(layer.mlp_hyper_connection, h, narrow="mix" in narrow)

    def router(u):
        logits = m.gate(u.astype(mx.float32))
        idx = mx.stop_gradient(mx.argpartition(-logits, m.top_k - 1, axis=-1)[..., :m.top_k])
        return logits, idx, mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)

    logits, ids, weights = apply(router, x, narrow="router" in narrow)
    routed = apply(lambda t, i: dispatch(m.switch_mlp, t, i, sort), x, ids, narrow="routed" in narrow)
    mix = (routed * weights[..., None]).sum(axis=-2).astype(x.dtype)
    shared = apply(lambda t: mx.sigmoid(m.shared_expert_gate(t)) * m.shared_expert(t),
                   x, narrow="shared" in narrow)
    residual = q4._inject(h, mix + shared, inject)
    values = dict(mix=x, inject=inject, logits=logits, ids=ids, weights=weights, routed=routed,
                  combined=mix, shared=shared, residual=residual)
    mx.eval(values)
    return values


def bits(x):
    dtype = mx.uint16 if x.dtype == mx.bfloat16 else mx.uint32
    check(x.dtype in (mx.bfloat16, mx.float32, mx.uint32, mx.int32), "unexpected dtype")
    return x.view(dtype)


def changes(a, b):
    check(a.shape == b.shape and a.shape[:2] == (1, 256) and a.dtype == b.dtype, "row geometry")
    mask = (bits(a) != bits(b)).reshape(256, -1)
    pivot = 192
    return mx.stack([mx.any(mask[:pivot], axis=1).sum(), mx.any(mask[pivot:], axis=1).sum(),
                     mask[pivot:].sum()])


def record(rows, group, arm, wide, other):
    items = {k: changes(x, other[k]) for k, x in wide.items()}
    mx.eval(items)
    rows[group][arm] = {k: v.tolist() for k, v in items.items()}


def tally(ref, other):
    return int((bits(ref) != bits(other)).sum().item())


def switches(labels):
    yield "all", set(labels)
    for label in labels:
        yield label, {label}
        yield "except_" + label, set(labels) - {label}


def margin(logits):
    return [float(x) for x in np.sort(np.asarray(logits, dtype=float))[-9:][::-1][7:]]


def analyze(layer, h, index, digests):
    rows = dict(attention={}, carries={}, mlp={}, routes={}, flips=[])
    wide, state, history = first_half(layer, h, set())
    pre = second_half(layer, wide["residual"], set())
    for name, axes in switches(AT):
        test, new_state, new_history = first_half(layer, h, axes)
        record(rows, "attention", name, wide, test)
        rows["carries"][name] = dict(state=tally(state, new_state), conv=tally(history, new_history))
        x, _ = layer.mlp_hyper_connection(test["residual"])
        prob = layer.mlp.gate(x.astype(mx.float32))
        ids = mx.argpartition(-prob, 7, axis=-1)[..., :8]
        flipped = mx.any(mx.sort(ids) != mx.sort(pre["ids"]), axis=-1)
        rows["routes"][name] = np.flatnonzero(np.asarray(flipped)).tolist()
        if name == "all":
            post = second_half(layer, test["residual"], set(FF))
            hybrids = second_half(layer, test["residual"], set())
            for t in rows["routes"][name]:
                rows["flips"].append(dict(window=index, position=t, wide=pre["ids"][0, t].tolist(),
                                          cached_attention=ids[0, t].tolist(),
                                          boundary=[margin(pre["logits"][0, t]), margin(prob[0, t])]))
    for name, axes in switches(FF):
        test = second_half(layer, wide["residual"], axes)
        record(rows, "mlp", name, pre, test)
        if name == "all":
            token_mlp = test
    for name, narrow, sort in (("wide_unsorted", False, False), ("narrow_sorted", True, True)):
        alt = second_half(layer, wide["residual"], {"routed"} if narrow else set(), sort)
        record(rows, "mlp", name, pre, alt)
    for k, data in (("ww", pre), ("cc", post), ("cw", hybrids), ("wc", token_mlp)):
        digests[k]["residual_sha256"].update(np.asarray(bits(data["residual"])).astype("<u2").tobytes())
        digests[k]["ordered_sha256"].update(np.asarray(data["ids"]).astype("<u4").tobytes())
    return rows


def inputs(root, tokenizer, data, results):
    path = results / "qwen4-bf16-phase.json"
    check(sha(path) == PHASE, "different phase study")
    run = json.loads(path.read_bytes(), object_pairs_hook=unique)
    pins = run["identity"]
    original = json.loads((results / "qwen4-w8-refit.json").read_bytes(), object_pairs_hook=unique)
    check(sha(results / "qwen4-w8-refit.json") == "6e8d96a13eb66a5dfa6de6890968f41bf915705e457b9516b67077c23b396482"
          and pins["device"] == mx.device_info()["device_name"] and pins["mlx"] == mx.__version__
          and sha(tokenizer) == stream.TOKENIZER_SHA and sha(Path(phase.__file__)) == pins["code_sha256"],
          "parent inputs")
    source = original["identity"]["source"]
    files = [Path(stream.__file__), Path(__file__).with_name("capture_qwen4_mlx.py"),
             Path(__file__).with_name("bench_qwen4_experts.py"),
             *(Path(q4.__file__).with_name(f + ".py") for f in (
                 "qwen4_exp", "base", "cache", "switch_layers", "activations", "gated_delta"))]
    check(all(sha(p) == source[p.name] for p in files), "unexpected MLX implementation")
    seqs, meta = windows(data, "test", Tokenizer.from_file(str(tokenizer)), 16, 257)
    check(meta == pins["inputs"], "token mismatch")
    for k, v in stream.LOCK.items():
        check(sha(root / k) == v, "source lock")
    mapping = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    keys = {k: v for k, v in mapping.items() if k.startswith((TEXT + "layers.0.", TEXT + "embed_tokens."))}
    expected = {line[66:]: line[:64] for line in (root / "source.sha256").read_text().splitlines()}
    sig, raw = {}, {}
    for name in sorted(set(keys.values())):
        p = root / name
        sig[p] = identity(p)
        check(sha(p) == expected[name], "shard mismatch")
        shard = mx.load(str(p))
        raw.update({k: shard[k] for k, v in keys.items() if v == name})
    check(len(sig) == 5 and len(raw) == 25, "incomplete first layer")
    model = q4.Model(q4.ModelArgs.from_dict(json.loads((root / "config.json").read_bytes())))
    model.eval()
    params = model.sanitize(raw)
    embed = loaded(model.model.embed_tokens, params, "model.embed_tokens.")
    h = mx.tile(embed(mx.array(seqs[:, :-1])), (1, 1, model.model.hc))
    layer = loaded(model.layers[0], params, "model.layers.0.")
    mx.eval(h)
    return layer, h, sig, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "tokenizer", "data", "results", "out"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    check(not args.out.exists(), "use a fresh destination")
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(2**30)
    layer, h, sig, run = inputs(args.root, args.tokenizer, args.data, args.results)
    digests = {k: {name: hashlib.sha256() for name in ("residual_sha256", "ordered_sha256")}
               for k in ("ww", "cc", "cw", "wc")}
    rows = [analyze(layer, h[i:i + 1], i, digests) for i in range(16)]
    hashes = {arm: {k: v.hexdigest() for k, v in entries.items()} for arm, entries in digests.items()}
    for arm, entries in hashes.items():
        for name, digest in entries.items():
            check(digest == run["layers"][0]["paths"][arm][name], f"changed {arm} {name}")
    check(all(identity(p) == v for p, v in sig.items()), "shard changed")
    save_json(args.out, dict(phase_sha256=PHASE, code_sha256=sha(Path(__file__)),
                             controls=hashes, shards=[p.name for p in sig], windows=rows,
                             columns=["prefix_rows", "tail_rows", "tail_values"]))


if __name__ == "__main__":
    main()
