"""Can a known 64-token suffix reproduce Qwen4 serial decode in a single layer call?"""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import time

import mlx.core as mx
import numpy as np

from drinkme import mlx_decode
import bench_qwen4_stream as stream
from bench_qwen4_stream import (Routed, Source, TEXT, Tokenizer, check, gather_ple, history_digest,
                                loaded, q4, save_json, save_state, sha, windows)
from check_w8_states import unique


PHASE = "13e08404265247eda171fab84fc93a61dab3e6142fe901c10526e572de52cbef"
REFIT = "6e8d96a13eb66a5dfa6de6890968f41bf915705e457b9516b67077c23b396482"


def digest(x):
    return hashlib.sha256(np.asarray(x.view(mx.uint8)).tobytes()).hexdigest()


def cache_state(cache):
    if isinstance(cache, q4.CacheList):
        check(cache[0].offset == cache[1].offset == 256, "key count")
        return [x for c in cache.caches for x in c.keys_and_values()]
    return cache.cache


def prime(layer, h, tokens):
    full = layer.layer_type == "full_attention"
    cache = (q4.CacheList(q4.KVCache(), q4.KVCache()) if full else
             q4.ArraysCache(4 if layer.ple is not None else 2))
    tap = Routed(layer.mlp.switch_mlp)
    layer.mlp.switch_mlp = tap
    try:
        y = layer(h[:, :192], ids=tokens[:, :192], mask="causal", conv_mask=None, cache=cache)
    finally:
        layer.mlp.switch_mlp = tap.bank
    (ids,) = tap.calls
    if full:
        mx.eval(y, ids, cache[0].keys, cache[0].values, cache[1].keys, cache[1].values)
    else:
        mx.eval(y, ids, cache.cache)
    return cache, y, ids


def suffix(layer, view, h, tokens, cache, serial):
    if serial:
        tap = Routed(layer.mlp.switch_mlp)
        layer.mlp.switch_mlp = tap
        chunks = []
        try:
            for j in range(64):
                x = layer(h[:, j:j + 1], ids=tokens[:, j:j + 1], mask=None, conv_mask=None, cache=cache)
                mx.eval(x)
                chunks.append(x)
        finally:
            layer.mlp.switch_mlp = tap.bank
        y, ids = mx.concatenate(chunks, axis=1), mx.concatenate(tap.calls, axis=1)
    else:
        y, ids = view(h, tokens, cache)
    state = cache_state(cache)
    mx.eval(y, ids, state)
    return [y, ids, *state]


def measure(layer, view, h, tokens, index):
    """Five alternating timing pairs after a warmup. Reverse the first arm by layer."""
    times = []
    hashes = None
    for rep in range(-1, 5):
        order = ["serial", "batched"]
        if (rep + index) % 2:
            order.reverse()
        for name in order:
            cache = prime(layer, h, tokens)[0]
            x, t = h[:, 192:], tokens[:, 192:]
            mx.eval(x, t)
            before = time.perf_counter_ns()
            outputs = suffix(layer, view, x, t, cache, name == "serial")
            elapsed = time.perf_counter_ns() - before
            current = [digest(x) for x in outputs]
            if hashes is None:
                hashes = current
            check(current == hashes, f"layer {index}: residuals, ordered expert IDs or cache changed at {name}: "
                  f"{[i for i, (x, y) in enumerate(zip(current, hashes, strict=True)) if x != y]}")
            times.append([rep, name, elapsed])
            del cache, outputs
    return dict(window=0, times_ns=times, matched_sha256=hashes)


def step(src, model, h, seqs, index, parent):
    layer = model.layers[index]
    raw = src.take(TEXT + f"layers.{index}.")
    row = dict(index=index, full=layer.layer_type == "full_attention")
    if layer.ple is not None:
        row["ple"] = gather_ple(src, layer.ple.ple_embedding, seqs[:, :-1], raw)
        check(row["ple"] == parent["ple"], "changed PLE")
    loaded(layer, model.sanitize(raw), f"model.layers.{index}.")
    tokens = mx.array(seqs[:, :-1])
    view = mlx_decode.DecodeLayer(layer)
    pieces, routes = [], []
    for i in range(len(seqs)):
        x, t = h[i:i + 1], tokens[i:i + 1]
        cache, pre, ids = prime(layer, x, t)
        y, chosen = suffix(layer, view, x[:, 192:], t[:, 192:], cache, False)[:2]
        pieces.append(mx.concatenate([pre, y], axis=1))
        routes.append(mx.concatenate([ids, chosen], axis=1))
    h_new, ids = mx.concatenate(pieces), mx.concatenate(routes)
    mx.eval(h_new, ids)
    check(h_new.shape == (16, 256, 8192) and h_new.dtype == mx.bfloat16 and mx.all(mx.isfinite(h_new)).item()
          and ids.shape == (16, 256, 8) and ids.dtype in (mx.uint32, mx.int32), "invalid decoded layer")
    result = dict(residual_sha256=digest(h_new), ordered_sha256=digest(ids),
                  tail_sha256=digest(mx.sort(ids[:, 192:], axis=-1)))
    expected = parent["paths"]["cc"]
    row.update(result)
    failed = [k for k, v in result.items() if v != expected[k]]
    if failed:
        print(json.dumps(dict(layer=index, measured=result, mismatch=failed)), flush=True)
        raise ValueError(f"layer {index}: mismatched serial fingerprints: {failed}")
    row["timing"] = measure(layer, view, h[:1], tokens[:1], index)
    model.layers[index] = None
    return h_new, row


def head(src, model, h, seqs, parent):
    params = model.sanitize(src.take(TEXT + "hyper_connection_mixer.", "lm_head."))
    mixer = loaded(model.model.hyper_connection_mixer, params, "model.hyper_connection_mixer.")
    lm = loaded(model.lm_head, params, "lm_head.")
    src.verify_final()
    rows = []
    for i in range(len(seqs)):
        tail = h[i:i + 1, 192:]
        labels = mx.array(seqs[i, -64:])
        logits = mlx_decode.decode_head(mixer, lm, tail)[0]
        mx.eval(logits)
        # Bound the new batched weights-to-logits path to the original
        # serial projection for every class, not just the label and argmax.
        serial = mx.concatenate([lm(mixer(tail[:, j:j + 1]))[0] for j in range(64)])
        mx.eval(serial)
        check(logits.shape == (64, 248320) and logits.dtype == serial.dtype == mx.bfloat16
              and mx.all(mx.isfinite(logits)).item(), "wrong logits")
        observed, expected = digest(logits), digest(serial)
        check(observed == expected, f"window {i}: changed vocabulary")
        scores = stream.score(serial, logits, labels).tolist()
        check(scores == parent["windows"][i]["cc"]["cc"], "changed dense label likelihood")
        rows.append(dict(index=i, serial_sha256=expected, batched_sha256=observed,
                         nll=[v[2] for v in scores]))
        del logits, serial
    src.verify_final()
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "tokenizer", "data", "results", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--yield-to-waiters", action="store_true")
    args = p.parse_args()
    check(args.out.exists() == args.resume and not (args.out / "results.json").exists(), "fresh run or resume")
    start = time.monotonic()
    stage = args.results / "qwen4-bf16-phase.json"
    receipt = args.results / "qwen4-w8-refit.json"
    check(sha(stage) == PHASE and sha(receipt) == REFIT, "wrong parent")
    control = json.loads(stage.read_bytes(), object_pairs_hook=unique)
    pins = json.loads(receipt.read_bytes(), object_pairs_hook=unique)["identity"]
    check(pins["device"] == mx.device_info()["device_name"] and pins["mlx"] == mx.__version__
          and pins["revision"] == stream.REV and sha(args.tokenizer) == pins["tokenizer"], "wrong source")
    files = [Path(stream.__file__), *(Path(__file__).with_name(f + ".py") for f in (
        "bench_qwen4_experts", "capture_qwen4_mlx")), *(Path(q4.__file__).with_name(f + ".py") for f in (
            "qwen4_exp", "base", "cache", "switch_layers", "activations", "gated_delta"))]
    check(all(sha(p) == pins["source"][p.name] for p in files), "different dense implementation")
    seqs, meta = windows(args.data, "test", Tokenizer.from_file(str(args.tokenizer)), 16, 257)
    check(meta == pins["inputs"] == control["identity"]["inputs"], "different input tokens")
    bound = dict(parent_sha256=PHASE, inputs=meta, script_sha256=sha(Path(__file__)),
                 module_sha256=sha(Path(mlx_decode.__file__)), mlx=pins["mlx"], device=pins["device"],
                 revision=stream.REV, prefix=192, suffix=64, vocab=pins["vocab"])
    mx.set_memory_limit(14 * 2**30)
    mx.set_cache_limit(2**30)
    src = Source(args.root)
    model = q4.Model(q4.ModelArgs.from_dict(src.cfg))
    model.eval()
    embed = src.take(TEXT + "embed_tokens.", skip_load=args.resume)
    if args.resume:
        report = json.loads((args.out / "progress.json").read_bytes(), object_pairs_hook=unique)
        n = len(report["layers"])
        check(report["identity"] == bound and n <= 40 and [r["index"] for r in report["layers"]] == list(range(n)),
              "wrong restart history")
        path = args.out / f"state-{n:02d}.safetensors"
        check(sha(path) == report["state_sha256"], "changed restart file")
        states, info = mx.load(str(path), return_metadata=True)
        check(info["history_sha256"] == history_digest(report) and set(states) == {"decode"}, "restart binding")
        h = states.pop("decode")
        check(h.shape == (16, 256, 8192) and h.dtype == mx.bfloat16 and
              (not n or digest(h) == control["layers"][n - 1]["paths"]["cc"]["residual_sha256"]), "restart values")
        for i in range(n):
            src.take(TEXT + f"layers.{i}.", skip_load=True)
            model.layers[i] = None
    else:
        args.out.mkdir(parents=True)
        report = dict(identity=bound, layers=[])
        emb = loaded(model.model.embed_tokens, model.sanitize(embed), "model.embed_tokens.")
        h = mx.tile(emb(mx.array(seqs[:, :-1])), (1, 1, model.model.hc))
        mx.eval(h)
        save_state(args.out, {"decode": h}, report)
        del emb
    model.model.embed_tokens = None
    del embed
    for i in range(len(report["layers"]), 40):
        h, row = step(src, model, h, seqs, i, control["layers"][i])
        report["layers"].append(row)
        save_state(args.out, {"decode": h}, report)
        print("matched serial layer", i, flush=True)
        gc.collect()
        mx.clear_cache()
        if args.yield_to_waiters and (time.monotonic() - start > 900 or
                                      subprocess.run(["gpulock", "waiting"]).returncode == 0):
            raise SystemExit(75)
    report["windows"] = head(src, model, h, seqs, control)
    report["text_tensors"] = len(src.used)
    report["peak_bytes"] = mx.get_peak_memory()
    save_json(args.out / "results.json", report)


if __name__ == "__main__":
    main()
