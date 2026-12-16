"""Qualify the known-token scorer against the original MLX oQ4e text checkpoint."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

import mlx.core as mx
from mlx_lm import utils

import bench_qwen4_stream as stream
from bench_qwen4_stream import Tokenizer, check, identity, q4, save_json, score, sha, windows
from capture_qwen4_mlx import load
import check_qwen4_decode as dense
from check_w8_states import unique
from drinkme import mlx_decode
from inspect_w8_readout import projections
from report_qwen4_decode import RECORDED, state


PACK = "7e149bc7621821554ab3e81fa5f916fe21c39fe6cd25349a7c3573e9e2ac62e9"
ARMS = ("serial", "batched", "ordinary")


def census(model):
    return dict(sorted(Counter(f"{type(m).__name__}:{m.bits}:{m.group_size}"
                               for name, m in model.named_modules() if hasattr(m, "bits")).items()))


def state_hashes(cache):
    parts = [[dense.digest(x) for x in dense.cache_state(c)] for c in cache]
    check(len(parts) == 40 and sum(map(len, parts)) == 102, "cache census")
    return parts


def evaluate_cache(y, cache):
    arrays = [v for c in cache for v in (
        [a for kv in c.caches for a in (kv.keys, kv.values)] if isinstance(c, q4.CacheList) else c.cache)]
    mx.eval(y, arrays)


def fingerprint(data):
    return sha256(json.dumps(data, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def prime(model, ids):
    cache = model.make_cache()
    y = model.model(ids[:, :192], cache=cache)
    evaluate_cache(y, cache)
    return cache


def evaluate(model, scorer, cache, tail, arm):
    # Serial control uses the unmodified model for all 64 individual calls.
    mx.eval(tail)
    start = time.perf_counter_ns()
    if arm == "serial":
        parts = []
        for j in range(64):
            row = model(tail[:, j:j + 1], cache=cache)
            mx.eval(row)
            parts.append(row)
        y = mx.concatenate(parts, axis=1)
    elif arm == "ordinary":
        y = model(tail, cache=cache)
    else:
        y = scorer(tail, cache)
    evaluate_cache(y, cache)
    elapsed = time.perf_counter_ns() - start
    check(y.shape == (1, 64, 248320) and y.dtype == mx.bfloat16 and mx.all(mx.isfinite(y)).item(), "bad logits")
    return y[0], elapsed


def screen(model, scorer, ids, output):
    row = {"timings": [], "controls": {}}
    for rep in range(-1, 5):
        for arm in reversed(ARMS) if rep % 2 else ARMS:
            cache = prime(model, ids)
            logits, ns = evaluate(model, scorer, cache, ids[:, 192:], arm)
            receipt = dict(logits=dense.digest(logits), cache=fingerprint(state_hashes(cache)))
            row["timings"].append([rep, arm, ns, receipt])
            save_json(output, row)
            check(receipt == row["controls"].setdefault(arm, receipt), f"unstable {arm}")
            if "serial" in row["controls"] and "batched" in row["controls"]:
                check(row["controls"]["serial"] == row["controls"]["batched"], "packed suffix changed")
            del cache, logits
    return row


def panel(model, scorer, ids, labels, ref, i):
    row, logits = {}, {}
    for arm in ARMS if i % 2 == 0 else reversed(ARMS):
        cache = prime(model, ids)
        y, _ = evaluate(model, scorer, cache, ids[:, 192:], arm)
        slots = state_hashes(cache)
        # The following ordinary token also exercises the cache growth at
        # row 257. Supply the true label so all three arms see the same token.
        follow = model(labels[-1:].reshape(1, 1), cache=cache)
        mx.eval(follow)
        check(follow.shape == (1, 1, 248320) and mx.all(mx.isfinite(follow)).item(), "continuation")
        row[arm] = dict(logits=dense.digest(y), cache=slots, continuation=dense.digest(follow))
        logits[arm] = y
        del cache, follow
    check(row["serial"] == row["batched"], f"packed control mismatch at window {i}")
    row["index"] = i
    row["dense"] = dense.digest(ref)
    row["against_dense"] = {k: score(ref, logits[k], labels).tolist() for k in ARMS}
    row["ordinary_from_serial"] = score(logits["serial"], logits["ordinary"], labels).tolist()
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("packed", "bf16", "tokenizer", "data", "results", "states", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--yield-to-waiters", action="store_true")
    args = p.parse_args()
    check(args.out.exists() == args.resume and not (args.out / "results.json").exists(), "fresh run or resume")
    start = time.monotonic()
    source = args.results / "qwen4-oq4e-source.json"
    bf16 = args.results / "qwen4-w8-refit.json"
    baseline = args.results / "qwen4-bf16-decode.json"
    check(sha(source) == PACK and sha(baseline) == RECORDED and sha(bf16) == dense.REFIT, "input identity")
    lock = json.loads(source.read_bytes(), object_pairs_hook=unique)
    refit = json.loads(bf16.read_bytes(), object_pairs_hook=unique)
    control = json.loads(baseline.read_bytes(), object_pairs_hook=unique)
    state(args.states, control)
    pins = refit["identity"]
    check(sha(args.tokenizer) == pins["tokenizer"] and pins["device"] == mx.device_info()["device_name"]
          and pins["mlx"] == mx.__version__ and sha(Path(utils.__file__)) ==
          "3a847a0d3bb8d29ff52367f00715d11a7f748aaac80c79a49f18f3cb139d58c7", "runtime identity")
    files = [Path(stream.__file__), *(Path(__file__).with_name(f + ".py") for f in (
        "bench_qwen4_experts", "capture_qwen4_mlx")), *(Path(q4.__file__).with_name(f + ".py") for f in (
            "qwen4_exp", "base", "cache", "switch_layers", "activations", "gated_delta"))]
    check(all(sha(p) == pins["source"][p.name] for p in files), "MLX sources")
    seqs, meta = windows(args.data, "test", Tokenizer.from_file(str(args.tokenizer)), 16, 257)
    check(meta == pins["inputs"] == control["identity"]["inputs"], "window identity")
    check({p.name for p in args.packed.glob("model*.safetensors")} ==
          {k for k in lock["sha256"] if k.endswith(".safetensors")}, "unexpected checkpoint files")
    signatures = {}
    for key, expected in lock["sha256"].items():
        path = args.packed / key
        signatures[path] = identity(path)
        check(sha(path) == expected, f"packed source mismatch: {key}")
    mx.set_memory_limit(40 * 2**30)
    mx.set_cache_limit(2**30)
    model, size = load(args.packed)
    check(size == 33811775840 and not model.training, "packed parameter census")
    scorer = mlx_decode.DecodeScorer(model)
    mixer, head, sig = projections(args.bf16, refit)
    signatures.update(sig)
    hidden = mx.load(str(args.states / "state-40.safetensors"))["decode"]
    check(dense.digest(hidden) == control["layers"][-1]["residual_sha256"], "wrong dense residuals")
    sources = [Path(__file__), Path(mlx_decode.__file__), Path(dense.__file__),
               Path(__file__).with_name("inspect_w8_readout.py"), Path(utils.__file__)]
    bound = dict(model=lock["repository"], revision=lock["revision"], source_sha256=PACK, dense_sha256=RECORDED,
                 mlx=pins["mlx"], device=pins["device"], text_bytes=size, inputs=meta, census=census(model),
                 program={p.name: sha(p) for p in sources}, prefix=192, suffix=64, vocab=248320,
                 arms=list(ARMS), columns=["kl", "top1", "nll"])
    progress = args.out / "progress.json"
    if args.resume:
        run = json.loads(progress.read_bytes(), object_pairs_hook=unique)
        check(run["identity"] == bound and [r["index"] for r in run["windows"]] == list(range(len(run["windows"])))
              and len(run["windows"]) < 16, "partial panel provenance")
    else:
        args.out.mkdir(parents=True)
        run = dict(identity=bound, windows=[])
        run["screen"] = screen(model, scorer, mx.array(seqs[:1, :-1]), args.out / "timing.json")
        save_json(progress, run)
    for i in range(len(run["windows"]), 16):
        ids, labels = mx.array(seqs[i:i+1, :-1]), mx.array(seqs[i, -64:])
        ref = mlx_decode.decode_head(mixer, head, hidden[i:i+1, 192:])[0]
        check(dense.digest(ref) == control["windows"][i]["serial_sha256"], "changed dense vocabulary")
        row = panel(model, scorer, ids, labels, ref, i)
        if not i:
            for k in ARMS:
                check(run["screen"]["controls"][k] == {"logits": row[k]["logits"], "cache": fingerprint(row[k]["cache"])},
                      "different timed window")
        run["windows"].append(row)
        check(all(identity(p) == sig for p, sig in signatures.items()), "input changed")
        save_json(progress, run)
        print("matched packed window", i, flush=True)
        if args.yield_to_waiters and i < 15 and (time.monotonic() - start > 720 or
                                                subprocess.run(["gpulock", "waiting"]).returncode == 0):
            raise SystemExit(75)
    run["peak_bytes"] = mx.get_peak_memory()
    save_json(args.out / "results.json", run)


if __name__ == "__main__":
    main()
