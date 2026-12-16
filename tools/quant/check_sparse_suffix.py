"""Check packed Qwen4 live routing and sparse attention across key-count boundaries."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from bench_qwen4_stream import Routed, Tokenizer, check, identity, q4, save_json, sha, windows
import check_packed_suffix as short
from check_qwen4_decode import digest
from check_w8_states import unique
from drinkme import mlx_decode
from report_packed_suffix import ARCHIVE, CENSUS


PREFIXES = (1001, 2017, 4089, 8163, 1019, 2047, 4096, 8190)
TOKENS = "3735735b4ded1c8a96e167919bbc82302a8909feb94b2e9bddbf19c1335945be"
ARMS = ("serial", "batched", "fixed_width")


def snapshots(cache, length):
    states = []
    for c in cache:
        if isinstance(c, q4.CacheList):
            check(c[0].offset == c[1].offset == length, "cache did not advance")
            arrays = [a for kv in c.caches for a in kv.keys_and_values()]
            check(all(a.shape[2] == length for a in arrays), "wrong visible KV length")
        else:
            arrays = c.cache
        states.append([digest(a) for a in arrays])
    check(len(states) == 40 and sum(map(len, states)) == 102, "incomplete cache")
    return states


class ObserveMask:
    """Record the target indexer's visibility before the attention call."""

    def __init__(self, indexer):
        self.indexer = indexer
        self.token_budget = indexer.token_budget
        self.masks = []

    def __call__(self, x, cache):
        mask = self.indexer(x, cache)
        self.masks.append((cache.offset, x.shape[1], mask))
        return mask

    def summary(self, prefix):
        rows = []
        for end, width, mask in self.masks:
            if mask is None:
                check(end <= self.token_budget, "missing indexer selection")
                mask = mx.arange(end) <= mx.arange(end - width, end)[:, None]
            rows.append(mx.pad(mask.reshape(width, end), [(0, 0), (0, prefix + 64 - end)]))
        visible = np.array(mx.concatenate(rows))
        lens = np.arange(prefix + 1, prefix + 65)
        count = np.minimum(lens // 4, 512) * 4 + lens % 4
        check(visible.shape == (64, prefix + 64) and visible.dtype == np.bool_
              and np.array_equal(visible.sum(axis=1), count)
              and not (visible & (np.arange(prefix + 64) >= lens[:, None])).any(), "noncausal or incomplete mask")
        for seen, n in zip(visible, lens, strict=True):
            complete = seen[:n // 4 * 4].reshape(-1, 4)
            check((complete == complete[:, :1]).all() and seen[n // 4 * 4:n].all(), "broken sparse block")
        return sha256(np.packbits(visible).tobytes()).hexdigest()


class ObserveLayer:
    def __init__(self, layer):
        self.layer = layer
        self.routes = []

    def __getattr__(self, key):
        return getattr(self.layer, key)

    def __call__(self, *args):
        out, ids = self.layer(*args)
        self.routes.append(ids)
        return out, ids


def fixed_width(offset, length, gqa):
    # Intervention: the same sparse mask and projections, but group
    # consecutive queries without checking for a kernel transition.
    width = min(8, 32 // gqa)
    for i in range(0, length, width):
        yield i, min(length, i + width)


def observed(model, scorer, base, tail, follow, arm, prefix):
    cache = deepcopy(base)
    serial = arm == "serial"
    taps, masks, saved = [], [], []
    if not serial:
        layers = [ObserveLayer(layer) for layer in scorer.layers]
        taps = [v.routes for v in layers]
        saved.append((scorer, "layers", scorer.layers))
        scorer.layers = layers
    try:
        for layer in model.layers if serial else scorer.layers:
            if serial:
                tap = Routed(layer.mlp.switch_mlp)
                saved.append((layer.mlp, "switch_mlp", tap.bank))
                layer.mlp.switch_mlp = tap
                taps.append(tap.calls)
            full = layer.layer_type == "full_attention" if serial else layer.full
            if full:
                attn = layer.self_attn if serial else layer.attn
                saved.append((attn, "indexer", attn.indexer))
                masks.append(ObserveMask(attn.indexer))
                attn.indexer = masks[-1]
        group = fixed_width if arm == "fixed_width" else mlx_decode._query_groups
        with patch.object(mlx_decode, "_query_groups", group):
            logits, _ = short.evaluate(model, scorer, cache, tail, arm)
    finally:
        for owner, key, value in reversed(saved):
            setattr(owner, key, value)
    routes = []
    for calls in taps:
        check(len(calls) == (64 if serial else 1), "unexpected layer calls")
        a = np.array(mx.concatenate(calls, axis=1))
        check(a.shape == (1, 64, 8) and a.dtype.kind in "iu" and a.min() >= 0 and a.max() < 256
              and (np.diff(np.sort(a.astype(int), axis=-1)) > 0).all(), "invalid ordered expert IDs")
        routes.append(a.astype("<u2")[0])
    check(len(routes) == 40 and len(masks) == 10, "missing layer observations")
    state = snapshots(cache, prefix + 64)
    next_row = model(follow, cache=cache)
    short.evaluate_cache(next_row, cache)
    check(next_row.shape == (1, 1, 248320) and mx.all(mx.isfinite(next_row)).item(), "bad follow-up")
    trace = dict(logits=digest(logits), cache=state, continuation=digest(next_row),
                 ordered=[sha256(a.tobytes()).hexdigest() for a in routes],
                 visible=[m.summary(prefix) for m in masks])
    return trace, np.stack(routes), np.asarray(logits.view(mx.uint16)).copy()


def compare(reference, trial):
    ids, other = reference[1], trial[1]
    bits, changed = reference[2], trial[2]
    def argmax(a):
        return (a.astype("<u4") << 16).view("<f4").argmax(axis=1)
    return dict(changed_values=int(np.count_nonzero(bits != changed)),
                changed_rows=np.flatnonzero(np.any(bits != changed, axis=1)).tolist(),
                changed_top1=np.flatnonzero(argmax(bits) != argmax(changed)).tolist(),
                changed_routes=(ids != other).any(axis=2).sum(axis=1).tolist(),
                changed_sets=(np.sort(ids, axis=2) != np.sort(other, axis=2)).any(axis=2).sum(axis=1).tolist())


def measure(model, scorer, base, tail, prefix, control, out):
    events = []
    for rep in range(-1, 5):
        for arm in reversed(ARMS[:2]) if rep % 2 else ARMS[:2]:
            cache = deepcopy(base)
            short.evaluate_cache(tail, cache)
            y, elapsed = short.evaluate(model, scorer, cache, tail, arm)
            record = [rep, arm, elapsed, digest(y), short.fingerprint(snapshots(cache, prefix + 64))]
            events.append(record)
            save_json(out, events)
            check(record[3:] == [control["logits"], short.fingerprint(control["cache"])], "timed arm differs")
            del cache, y
    return events


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("packed", "tokenizer", "data", "results", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--yield-to-waiters", action="store_true")
    args = p.parse_args()
    check(args.out.exists() == args.resume and not (args.out / "results.json").exists(), "new run or resume")
    source = args.results / "qwen4-oq4e-source.json"
    parent = args.results / "qwen4-oq4e-decode.json"
    refit = args.results / "qwen4-w8-refit.json"
    check(sha(source) == short.PACK and sha(parent) == ARCHIVE and sha(refit) == short.dense.REFIT, "parent receipts")
    lock = json.loads(source.read_bytes(), object_pairs_hook=unique)
    pins = json.loads(parent.read_bytes(), object_pairs_hook=unique)["identity"]
    controls = json.loads(refit.read_bytes(), object_pairs_hook=unique)["identity"]
    check(sha(args.tokenizer) == controls["tokenizer"] and mx.__version__ == pins["mlx"]
          and mx.device_info()["device_name"] == pins["device"] and mx.device_info()["architecture"] == "applegpu_g17s",
          "wrong device, runtime or tokenizer")
    for name in ("qwen4_exp", "base", "cache", "switch_layers", "gated_delta", "activations"):
        path = Path(q4.__file__).with_name(name + ".py")
        check(sha(path) == controls["source"][path.name], "changed model source")
    for path in (Path(short.__file__), Path(short.dense.__file__), Path(short.utils.__file__),
                 Path(short.stream.__file__), Path(__file__).with_name("capture_qwen4_mlx.py")):
        check(sha(path) == {**pins["program"], **controls["source"]}[path.name], "changed evaluation source")
    seqs, meta = windows(args.data, "test", Tokenizer.from_file(str(args.tokenizer)), 8, 8257)
    check(meta["tokens_sha256"] == TOKENS and meta["source_sha256"] == pins["inputs"]["source_sha256"], "test rows")
    check({p.name for p in args.packed.glob("model*.safetensors")} ==
          {k for k in lock["sha256"] if k.endswith(".safetensors")}, "different shards")
    sig = {}
    for k, expected in lock["sha256"].items():
        path = args.packed / k
        sig[path] = identity(path)
        check(sha(path) == expected, "wrong packed source")
    mx.set_memory_limit(42 * 2**30)
    mx.set_cache_limit(2**30)
    model, size = short.load(args.packed)
    check(size == pins["text_bytes"] and short.census(model) == pins["census"] == CENSUS, "text model census")
    scorer = mlx_decode.DecodeScorer(model, sparse=True)
    bound = dict(parent=ARCHIVE, model=short.PACK, device=pins["device"], mlx=pins["mlx"], text_bytes=size,
                 inputs=meta, prefixes=list(PREFIXES), suffix=64, prefill_chunk=512, vocab=248320, arms=list(ARMS),
                 script=sha(Path(__file__)), module=sha(Path(mlx_decode.__file__)))
    progress = args.out / "progress.json"
    if args.resume:
        run = json.loads(progress.read_bytes(), object_pairs_hook=unique)
        check(run["identity"] == bound and [w["index"] for w in run["windows"]] == list(range(len(run["windows"]))),
              "restart mismatch")
    else:
        args.out.mkdir(parents=True)
        run = dict(identity=bound, windows=[])
        save_json(progress, run)
    for i in range(len(run["windows"]), len(PREFIXES)):
        prefix = PREFIXES[i]
        ids = mx.array(seqs[i:i+1, :prefix+65])
        base = model.make_cache()
        for lo in range(0, prefix, 512):
            h = model.model(ids[:, lo:min(prefix, lo+512)], cache=base)
            short.evaluate_cache(h, base)
        before = short.fingerprint(snapshots(base, prefix))
        row = dict(index=i, prefix=prefix, base=before, tokens=digest(ids))
        for arm in ARMS:
            trial = observed(model, scorer, base, ids[:, prefix:-1], ids[:, -1:], arm, prefix)
            row[arm] = trial[0]
            if arm == "serial":
                reference = trial
            else:
                row[arm + "_delta"] = compare(reference, trial)
            save_json(args.out / f"window-{i}.json", row)
            check(arm != "batched" or row[arm] == row["serial"], f"serial mismatch: {i}")
        if i == 3:
            row["timings"] = measure(model, scorer, base, ids[:, prefix:-1], prefix, row["serial"],
                                     args.out / "timing.json")
        check(short.fingerprint(snapshots(base, prefix)) == before, "prefill state changed")
        check(all(identity(path) == x for path, x in sig.items()), "source changed")
        save_json(args.out / f"window-{i}.json", row)
        run["windows"].append(row)
        save_json(progress, run)
        print("matched", i, prefix, "fixed-width changed", len(row["fixed_width_delta"]["changed_rows"]),
              "rows", flush=True)
        del base, reference, trial, ids, h
        mx.clear_cache()
        if args.yield_to_waiters and i < 7 and subprocess.run(["gpulock", "waiting"]).returncode == 0:
            raise SystemExit(75)
    run["peak_bytes"] = mx.get_peak_memory()
    save_json(args.out / "results.json", run)


if __name__ == "__main__":
    main()
