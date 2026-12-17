"""Change execution shape on either side of Qwen4's first residual injection.

Dense BF16 weights only. The two endpoint paths must match the saved dense
controls, including the full layer-by-layer router fingerprints.
"""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import time

import mlx.core as mx
import numpy as np

import bench_qwen4_stream as stream
from bench_qwen4_stream import (Source, TEXT, Tokenizer, check, create_attention_mask, create_ssm_mask,
                                gather_ple, history_digest, loaded, q4, save_json, save_state, score, sha, windows)
from check_w8_states import unique
from inspect_w8_readout import project


ARMS = ("ww", "cc", "cw", "wc", "gdn", "qsa", "cc_wide_ids", "ww_cached_ids")
WIDE = ((0, 256),)
CACHED = ((0, 192), *((j, j + 1) for j in range(192, 256)))
SITES = ((1, 216), (7, 237))


def tensor_sha(x, dtype):
    return hashlib.sha256(np.asarray(x).astype(dtype, copy=False).tobytes()).hexdigest()


def residual_sha(h):
    return tensor_sha(h.view(mx.uint16), "<u2")


def attention(layer, h, tokens, cached):
    """Include PLE, first mixer, GDN or attention and the first injection."""
    full = layer.layer_type == "full_attention"
    cache = None
    if cached:
        cache = (q4.CacheList(q4.KVCache(), q4.KVCache()) if full else
                 q4.ArraysCache(4 if layer.ple is not None else 2))
    out = []
    for i, j in CACHED if cached else WIDE:
        x = h[:, i:j]
        mask = create_attention_mask(x, cache[0] if full and cached else None)
        conv = create_ssm_mask(x, None if full else cache)
        if layer.ple is not None:
            x = x + layer.ple(x, tokens[:, i:j], cache, mask=conv)
        v, inject = layer.attn_hyper_connection(x)
        y = layer.self_attn(v, mask, cache) if full else layer.linear_attn(v, conv, cache)
        y = q4._inject(x, y, inject)
        mx.eval(y)
        out.append(y)
    return mx.concatenate(out, axis=1) if cached else out[0]


def experts(layer, h, cached, forced=None):
    """Keep candidate logits and softmax. Only an explicit intervention supplies IDs."""
    m = layer.mlp
    out, routes = [], []
    for i, j in CACHED if cached else WIDE:
        residual = h[:, i:j]
        x, inject = layer.mlp_hyper_connection(residual)
        logits = m.gate(x.astype(mx.float32))
        if forced is None:
            ids = mx.argpartition(-logits, m.top_k - 1, axis=-1)[..., :m.top_k]
            ids = mx.stop_gradient(ids)
        else:
            ids = forced[:, i:j]
        w = mx.softmax(mx.take_along_axis(logits, ids, axis=-1), axis=-1)
        y = (m.switch_mlp(x, ids) * w[..., None]).sum(axis=-2).astype(x.dtype)
        y = y + mx.sigmoid(m.shared_expert_gate(x)) * m.shared_expert(x)
        y = q4._inject(residual, y, inject)
        mx.eval(y)
        out.append(y)
        routes.append(ids)
    if cached:
        return mx.concatenate(out, axis=1), mx.concatenate(routes, axis=1)
    return out[0], routes[0]


def difference(x, y):
    """Per-row bit changes and normalized squared errors against the wide control."""
    a, b = x.astype(mx.float32), y.astype(mx.float32)
    energy = mx.square(a).sum(axis=-1)
    error = mx.square(a - b).sum(axis=-1)
    bits = (x.view(mx.uint16) != y.view(mx.uint16)).sum(axis=-1)
    mx.eval(energy, error, bits)
    energy, error, bits = map(np.asarray, (energy, error, bits))
    check((energy > 0).all() and np.isfinite(error).all(), "invalid residual")

    def summarize(sl):
        changed = bits[:, sl]
        return dict(changed_rows=int((changed != 0).sum()), changed_values=int(changed.sum()),
                    nmse=float(error[:, sl].sum(dtype=float) / energy[:, sl].sum(dtype=float)))

    return dict(prefix=summarize(slice(None, 192)), tail=summarize(slice(192, None)),
                sites=[dict(changed_values=int(bits[i, j]), nmse=float(error[i, j] / energy[i, j]))
                       for i, j in SITES])


def layer_step(src, model, states, seqs, index, prior):
    layer = model.layers[index]
    raw = src.take(TEXT + f"layers.{index}.")
    full = layer.layer_type == "full_attention"
    check(full == (index % 4 == 3) and (layer.ple is not None) == (index == 1), "layer sequence")
    step = dict(index=index, full=full, paths={})
    if layer.ple is not None:
        step["ple"] = gather_ple(src, layer.ple.ple_embedding, seqs[:, :-1], raw)
        check(step["ple"]["addressed_shards"] == 128, "PLE coverage")
    loaded(layer, model.sanitize(raw), f"model.layers.{index}.")
    ids = mx.array(seqs[:, :-1])
    values = {k: [] for k in ARMS}
    routes = {k: [] for k in ARMS}
    local = {k: [] for k in ("attn_w", "attn_c", "mlp_c", "mlp_routes")}
    for i in range(len(seqs)):
        tokens = ids[i:i + 1]
        wide = states["ww"][i:i + 1]
        hw = attention(layer, wide, tokens, False)
        # At each layer use the exact same input for these two local tests.
        # These diagnostic deltas never feed back into the eight trajectories.
        hc = attention(layer, wide, tokens, True)
        local["attn_w"].append(hw)
        local["attn_c"].append(hc)
        mc, rc = experts(layer, hw, True)
        local["mlp_c"].append(mc)
        local["mlp_routes"].append(rc)
        for arm in ARMS:
            cached_a = arm in ("cc", "cw", "cc_wide_ids") or arm == ("qsa" if full else "gdn")
            cached_m = arm in ("cc", "wc", "cc_wide_ids")
            if arm == "ww":
                mid = hw
            else:
                mid = attention(layer, states[arm][i:i + 1], tokens, cached_a)
            lock = {"cc_wide_ids": "ww", "ww_cached_ids": "cc"}.get(arm)
            y, idx = experts(layer, mid, cached_m, routes[lock][-1] if lock else None)
            values[arm].append(y)
            routes[arm].append(idx)
            if arm == "ww":
                replay, _ = experts(layer, mid, False, idx)
                check(mx.array_equal(replay, y).item(), "wide self-lock")
            if arm == "cc" and i == 0:
                replay, _ = experts(layer, mid, True, idx)
                check(mx.array_equal(replay, y).item(), "cached self-lock")
    states.update({arm: mx.concatenate(v) for arm, v in values.items()})
    ordered = {arm: mx.concatenate(v) for arm, v in routes.items()}
    choices = {arm: mx.sort(v, axis=-1) for arm, v in ordered.items()}
    mx.eval(states, ordered, choices)
    for arm, mode in (("ww", "prefill"), ("cc", "decode")):
        trace = choices[arm] if arm == "ww" else choices[arm][:, 192:]
        check(tensor_sha(trace, "<u4") == prior[mode]["route_sha256"], f"layer {index} {arm}: parent routes")
    for k, ref in (("cc_wide_ids", "ww"), ("ww_cached_ids", "cc")):
        check(mx.array_equal(ordered[k], ordered[ref]).item(), "forced ID order")
    ref = choices["ww"]
    for k in ARMS:
        h, r = states[k], choices[k]
        check(h.shape == (16, 256, 8192) and h.dtype == mx.bfloat16 and r.shape == (16, 256, 8)
              and mx.all(r[..., 1:] > r[..., :-1]).item() and r.max().item() < 256, "bad layer outputs")
        changed = np.asarray(mx.any(ref != r, axis=-1))
        step["paths"][k] = dict(
            route_sha256=tensor_sha(r, "<u4"), tail_sha256=tensor_sha(r[:, 192:], "<u4"),
            ordered_sha256=tensor_sha(ordered[k], "<u4"), residual_sha256=residual_sha(h),
            changed_prefix=int(changed[:, :192].sum()), changed_tail=int(changed[:, 192:].sum()),
            sites=[bool(changed[i, j]) for i, j in SITES], residual=difference(states["ww"], h))
    local = {k: mx.concatenate(v) for k, v in local.items()}
    changed = np.asarray(mx.any(mx.sort(local["mlp_routes"], axis=-1) != ref, axis=-1))
    step["local"] = dict(attention=difference(local["attn_w"], local["attn_c"]),
                         mlp=difference(states["ww"], local["mlp_c"]),
                         mlp_changed_prefix=int(changed[:, :192].sum()), mlp_changed_tail=int(changed[:, 192:].sum()))
    step["self_lock_windows"] = {"ww": 16, "cc": 1}
    model.layers[index] = None
    return step


def finish(src, model, states, seqs, parent):
    params = model.sanitize(src.take(TEXT + "hyper_connection_mixer.", "lm_head."))
    mixer = loaded(model.model.hyper_connection_mixer, params, "model.hyper_connection_mixer.")
    head = loaded(model.lm_head, params, "lm_head.")
    src.verify_final()
    rows = []
    for i in range(len(seqs)):
        labels = mx.array(seqs[i, -64:])
        outputs = {k: project(mixer, head, h[i:i + 1], "single") for k, h in states.items()}
        row = {}
        for ref, direction in (("ww", "prefill.decode"), ("cc", "decode.prefill")):
            row[ref] = {k: score(outputs[ref], outputs[k], labels).tolist() for k in ARMS}
            alt = "cc" if ref == "ww" else "ww"
            check(row[ref][alt] == parent["windows"][i]["cross"]["bf16"][direction], "changed reference scores")
        rows.append(row)
        del outputs
    src.verify_final()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "tokenizer", "data", "results", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--yield-to-waiters", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    check(not (args.out / "results.json").exists() and args.out.exists() == args.resume, "use fresh path or resume")
    receipt = args.results / "qwen4-w8-refit.json"
    reference = args.results / "qwen4-w8-reference.json"
    run = json.loads(receipt.read_bytes(), object_pairs_hook=unique)
    parent = json.loads(reference.read_bytes(), object_pairs_hook=unique)
    pins = run["identity"]
    check(sha(receipt) == parent["audit"]["receipt_sha256"] and sha(args.tokenizer) == pins["tokenizer"]
          and pins["revision"] == stream.REV and pins["device"] == mx.device_info()["device_name"]
          and pins["mlx"] == mx.__version__ and pins["cached_windows"] == 16, "parent provenance")
    files = [Path(stream.__file__), *(Path(__file__).with_name(f + ".py") for f in (
        "bench_qwen4_experts", "capture_qwen4_mlx")), *(Path(q4.__file__).with_name(f + ".py") for f in (
            "qwen4_exp", "base", "cache", "switch_layers", "activations", "gated_delta"))]
    check(all(sha(p) == pins["source"][p.name] for p in files), "different dense implementation")
    seqs, meta = windows(args.data, "test", Tokenizer.from_file(str(args.tokenizer)), 16, 257)
    check(meta == pins["inputs"] == parent["inputs"], "wrong evaluation rows")
    bound = dict(parent_sha256=sha(reference), code_sha256=sha(Path(__file__)), inputs=meta, arms=list(ARMS),
                 sites=[list(site) for site in SITES], readout="single", columns=pins["columns"],
                 projection_sha256=sha(Path(__file__).with_name("inspect_w8_readout.py")),
                 mlx=pins["mlx"], device=pins["device"], revision=pins["revision"])
    mx.set_memory_limit(16 * 2**30)
    mx.set_cache_limit(2**30)
    src = Source(args.root)
    model = q4.Model(q4.ModelArgs.from_dict(src.cfg))
    model.eval()
    embed = src.take(TEXT + "embed_tokens.")
    if args.resume:
        report = json.loads((args.out / "progress.json").read_bytes(), object_pairs_hook=unique)
        n = len(report["layers"])
        check(report["identity"] == bound and n <= 40 and
              [v["index"] for v in report["layers"]] == list(range(n)), "resume provenance")
        path = args.out / f"state-{n:02d}.safetensors"
        check(sha(path) == report["state_sha256"], "partial state changed")
        states, info = mx.load(str(path), return_metadata=True)
        check(info["history_sha256"] == history_digest(report) and set(states) == set(ARMS)
              and all(v.shape == (16, 256, 8192) and v.dtype == mx.bfloat16 for v in states.values()), "resume state")
        mx.eval(states)
        for i in range(n):
            src.take(TEXT + f"layers.{i}.", skip_load=True)
            model.layers[i] = None
    else:
        args.out.mkdir(parents=True)
        report = dict(identity=bound, layers=[])
        emb = loaded(model.model.embed_tokens, model.sanitize(embed), "model.embed_tokens.")
        h = mx.tile(emb(mx.array(seqs[:, :-1])), (1, 1, model.model.hc))
        mx.eval(h)
        states = {k: h for k in ARMS}
        save_state(args.out, states, report)
        del emb, h
    del embed
    model.model.embed_tokens = None
    for i in range(len(report["layers"]), 40):
        row = layer_step(src, model, states, seqs, i, run["layers"][i]["bf16"])
        report["layers"].append(row)
        save_state(args.out, states, report)
        print("layer", i, "different cached top-8 sets", row["paths"]["cc"]["changed_tail"], flush=True)
        gc.collect()
        mx.clear_cache()
        if args.yield_to_waiters and (time.monotonic() - start > 900 or
                                      subprocess.run(["gpulock", "waiting"]).returncode == 0):
            raise SystemExit(75)
    for k, phase in (("ww", "prefill"), ("cc", "decode")):
        check(residual_sha(states[k]) == parent["audit"]["residual_sha256"][f"bf16.{phase}"],
              f"changed {phase} residuals")
    report["windows"] = finish(src, model, states, seqs, parent)
    report["text_tensors"] = len(src.used)
    report["peak_bytes"] = mx.get_peak_memory()
    save_json(args.out / "results.json", report)


if __name__ == "__main__":
    main()
