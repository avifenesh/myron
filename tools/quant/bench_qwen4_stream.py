"""Run the Qwen4 text stack layer by layer, quantizing only the routed banks.

Each arm carries its own residuals and recomputes routing. The 41 GB BF16
hash table is gathered from the source shards for the exact prompt rows.
No checkpoint-provided Python is imported. Requires mlx-lm's qwen4_exp.
"""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm.models import qwen4_exp as q4
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
import numpy as np
from tokenizers import Tokenizer

from bench_qwen4_experts import expert_moments, make_bank, sha, PROJS
from capture_qwen4_mlx import windows


REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
LOCK = {
    "source.sha256": "b1ced9a2c47167db782018981ee5b6c7087dca76652d4e32c81673abc766f07e",
    "model.safetensors.index.json": "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947",
    "config.json": "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
}
TEXT = "model.language_model."
TABLE = TEXT + "layers.1.ple.ple_embedding.ngram_embedding."
TOKENIZER_SHA = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
DATA_SHA = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
TRAIN_SHA = "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"
ARMS = ("bf16", "stock64", "assign64", "grid64", "grid128", "moment64", "stock128", "mxfp8",
        "moment128", "oqfit64", "refit64")


def check(cond, message):
    if not cond:
        raise ValueError(message)


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


class Source:
    def __init__(self, root):
        self.root = root
        for key, digest in LOCK.items():
            check(sha(root / key) == digest, f"source lock mismatch: {key}")
        self.cfg = json.loads((root / "config.json").read_bytes())
        self.index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
        expected = {line[66:]: line[:64] for line in (root / "source.sha256").read_text().splitlines()}
        check(set(expected) == set(self.index.values()), "shard names differ")
        self.tables = {}
        self.signatures = {}
        for name, digest in expected.items():
            path = root / name
            before = identity(path)
            check(sha(path) == digest, f"shard mismatch: {name}")
            with path.open("rb") as f:
                length = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(length))
                header.pop("__metadata__", None)
            check(set(header) == {k for k, v in self.index.items() if v == name}, "index mismatch")
            for key, item in header.items():
                if key.startswith(TABLE):
                    check(item["dtype"] == "BF16" and item["shape"] == [1250028, 128], key)
                    shard = int(key.split("shard_")[1].split(".")[0])
                    self.tables[shard] = np.memmap(path, dtype="<u2", mode="r",
                                                  offset=8 + length + item["data_offsets"][0],
                                                  shape=tuple(item["shape"]))
            check(before == identity(path), f"shard changed during verification: {name}")
            self.signatures[path] = before
        check(set(self.tables) == set(range(128)), "incomplete PLE")
        self.used = {k for k in self.index if k.startswith(TABLE)}

    def take(self, *prefixes, skip_load=False):
        keys = {k for k in self.index if k.startswith(prefixes) and not k.startswith(TABLE)}
        check(keys and keys.isdisjoint(self.used), f"empty or overlapping stage: {prefixes}")
        self.used.update(keys)
        if skip_load:
            return
        raw = {}
        for name in sorted({self.index[k] for k in keys}):
            shard = mx.load(str(self.root / name))
            raw.update({k: shard[k] for k in keys if self.index[k] == name})
        return raw

    def verify_final(self):
        check(self.used == {k for k in self.index if k.startswith((TEXT, "lm_head."))},
              "text tensor coverage mismatch")
        check(len(self.used) == 1102, "wrong text tensor count")
        for path, sig in self.signatures.items():
            check(identity(path) == sig, "source changed during run")


def identity(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


class SelectedRows:
    """Keep the original MLX hash calculation; gather the addressed BF16 rows only."""
    def __init__(self, keys, values):
        self.keys = keys
        self.values = mx.array(values).view(mx.bfloat16)
        mx.eval(self.values)

    def __call__(self, indices):
        rows = np.array(indices)
        idx = np.searchsorted(self.keys, rows)
        check(np.all(idx < len(self.keys)) and np.array_equal(self.keys[idx], rows),
              "MLX addressed a row outside the independently calculated table")
        return self.values[mx.array(idx.astype(np.uint32))]


def gather_ple(src, table, ids, raw):
    prefix = TEXT + "layers.1.ple.ple_embedding."
    mult, offsets, sizes = (np.array(raw[prefix + name]) for name in
                            ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"))
    check(len(sizes) == 16 and len(mult) == 3 and sizes.sum() == 160003086, "unexpected PLE")
    check(np.array_equal(offsets, np.cumsum([0, *sizes[:-1]])), "bad PLE offsets")
    eos = table.eos_token_id
    history = np.pad(ids.astype(np.int64), ((0, 0), (2, 0)), constant_values=eos)
    last = history[:, 1:-1]
    older = np.where(last == eos, eos, history[:, :-2])
    pair = (ids.astype(np.int64) * mult[0]) ^ (last * mult[1])
    triple = pair ^ (older * mult[2])
    selected = [np.unique((pair if h < 8 else triple) % s) for h, s in enumerate(sizes)]
    absolute = np.concatenate([rows + off for rows, off in zip(selected, offsets, strict=True)])
    bank, row = np.divmod(absolute, 1250028)
    values = np.empty((len(row), 128), dtype="<u2")
    for b in np.unique(bank):
        locs = np.nonzero(bank == b)[0]
        values[locs] = src.tables[b][row[locs]]
    # Cross-check both a low and a high shard using MLX's own tensor reader.
    for b in (bank[0], bank[-1]):
        locs = np.nonzero(bank == b)[0][:16]
        key = TABLE + f"shard_{b}.weight"
        full = mx.load(str(src.root / src.index[key]))[key]
        reference = full[mx.array(row[locs].astype(np.uint32))]
        check(mx.array_equal(reference.view(mx.uint16), mx.array(values[locs])).item(), "mapped PLE mismatch")
    splits = np.split(values, np.cumsum([len(x) for x in selected[:-1]]))
    table.ngram_embedding = [SelectedRows(k, v) for k, v in zip(selected, splits, strict=True)]
    return dict(rows=len(values), addressed_shards=len(np.unique(bank)),
                rows_sha256=hashlib.sha256(absolute.astype("<i8").tobytes()).hexdigest(),
                payload_sha256=hashlib.sha256(values.tobytes()).hexdigest())


def loaded(module, params, prefix):
    entries = [(k.removeprefix(prefix), v) for k, v in params.items() if k.startswith(prefix)]
    check(bool(entries), f"empty module {prefix}")
    module.load_weights(entries, strict=True)
    module.eval()
    mx.eval(module.parameters())
    return module


def packed_bank(source, arm, directory, importance=None):
    start = time.perf_counter()
    bank = make_bank(source, arm, importance)
    arrays = dict(tree_flatten(bank.parameters()))
    elapsed = time.perf_counter() - start
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / "experts.safetensors"
        mx.save_safetensors(str(path), arrays)
        info = dict(payload=sum(v.nbytes for v in arrays.values()), file_bytes=path.stat().st_size,
                    sha256=sha(path), encode_s=elapsed)
        restored = mx.load(str(path))
        bank.load_weights(list(restored.items()), strict=True)
        mx.eval(bank.parameters())
        check(arrays.keys() == restored.keys() and all(
            v.dtype == restored[k].dtype and v.shape == restored[k].shape and mx.array_equal(v, restored[k]).item()
            for k, v in arrays.items()), f"changed packed bank after reload: {arm}")
        expected_bytes = 805_306_368 + (50_331_648 if arm.endswith("64") else 25_165_824)
        check(info["payload"] == expected_bytes, f"wrong packed bank size: {arm}")
    return bank, info


class Routed:
    def __init__(self, bank, calibration=None):
        self.bank = bank
        self.calls = []
        self.calibration = calibration

    def __call__(self, x, idx):
        self.calls.append(idx)
        if self.calibration is not None:
            self.calibration.append((x, idx))
        return self.bank(x, idx)


def advance(layer, hidden, ids, cached, bank, calibration=None):
    """Process each window independently. Each arm gets a fresh cache per layer/window."""
    tap = Routed(bank, calibration)
    layer.mlp.switch_mlp = tap
    out, routes = [], []
    for i in range(hidden.shape[0]):
        h = hidden[i:i+1]
        if cached:
            if layer.layer_type == "full_attention":
                cache = q4.CacheList(q4.KVCache(), q4.KVCache())
            else:
                cache = q4.ArraysCache(4 if layer.ple is not None else 2)
        else:
            cache = None
        parts = []
        for start, stop in ([(0, 192)] + [(j, j+1) for j in range(192, 256)] if cached else [(0, 256)]):
            x = h[:, start:stop]
            mask = create_attention_mask(x, cache[0] if cached and layer.layer_type == "full_attention" else None)
            conv = create_ssm_mask(x, cache if layer.layer_type == "linear_attention" else None)
            y = layer(x, ids=ids[i:i+1, start:stop], mask=mask, conv_mask=conv, cache=cache)
            mx.eval(y)
            parts.append(y)
        out.append(mx.concatenate(parts, axis=1))
        routes.append(mx.concatenate(tap.calls, axis=1))
        tap.calls.clear()
    y = mx.concatenate(out)
    choices = mx.sort(mx.concatenate(routes), axis=-1)
    mx.eval(y, choices)
    check(y.shape == hidden.shape and y.dtype == mx.bfloat16 and mx.all(mx.isfinite(y)).item(),
          "bad residuals")
    check(choices.shape == (*y.shape[:2], 8) and mx.all(choices[..., 1:] > choices[..., :-1]).item()
          and choices.max().item() < 256, "wrong route trace")
    layer.mlp.switch_mlp = bank
    return y, choices


def measure_layer(src, model, i, states, seqs, args, step, train=None):
    layer = model.layers[i]
    prefix = f"model.layers.{i}."
    raw = src.take(TEXT + f"layers.{i}.")
    if layer.ple is not None:
        rows = seqs[:, :-1]
        if train is not None:
            rows = np.concatenate([rows, train])
        step["ple"] = gather_ple(src, layer.ple.ple_embedding, rows, raw)
    params = model.sanitize(raw)
    check(all(k.startswith(prefix) for k in params), "unexpected key in layer")
    loaded(layer, params, prefix)
    dense = layer.mlp.switch_mlp
    source = {proj: mx.contiguous(dense[proj].weight) for proj in PROJS}
    mx.eval(source)
    ids = mx.array(seqs[:, :-1])
    importance = None
    if train is not None:
        calibration = []
        states["calibration"], _ = advance(
            layer, states["calibration"], mx.array(train), False, dense, calibration)
        x, idx = (mx.concatenate(rows) for rows in zip(*calibration, strict=True))
        importance, step["calibration"] = expert_moments(dense, x, idx)
        del calibration, x, idx
    ref = {}
    for arm in args.arms:
        if arm == "bf16":
            bank, info = dense, {"payload": sum(w.nbytes for w in source.values())}
        else:
            bank, info = packed_bank(source, arm, args.out, importance)
        for mode in ("prefill", "decode"):
            key = f"{arm}.{mode}"
            if key not in states:
                continue
            states[key], choices = advance(layer, states[key], ids, mode == "decode", bank)
            if mode == "decode":
                choices = choices[:, 192:]
            if arm == "bf16":
                ref[mode] = choices
            elif i == 0:
                check(mx.array_equal(ref[mode], choices).item(), "routing changed before first quantized bank")
            matched = (ref[mode][..., :, None] == choices[..., None, :]).any(axis=-1).sum(axis=-1)
            info[mode] = dict(positions=matched.size, same_set=int((matched == 8).sum().item()),
                              shared_slots=int(matched.sum().item()),
                              route_sha256=hashlib.sha256(np.array(choices).astype("<u4").tobytes()).hexdigest())
        step[arm] = info
    model.layers[i] = None


def score(ref, pred, labels):
    def logp(v):
        z = v.astype(mx.float32)
        return z - mx.logsumexp(z, axis=-1, keepdims=True)

    p, q = logp(ref), logp(pred)
    d = q - p
    terms = mx.where(mx.abs(d) < 0.5, mx.exp(p) * (mx.expm1(d) - d),
                     mx.exp(q) - mx.exp(p) * (1 + d))
    hit = mx.argmax(p, axis=-1) == mx.argmax(q, axis=-1)
    nll = -mx.take_along_axis(q, labels[:, None], axis=1)[:, 0]
    values = mx.stack([terms.sum(axis=-1), hit.astype(mx.float32), nll], axis=-1)
    return np.array(values, dtype=np.float64)


def finish(src, model, states, seqs, args):
    params = model.sanitize(src.take(TEXT + "hyper_connection_mixer.", "lm_head."))
    mixer = loaded(model.model.hyper_connection_mixer, params, "model.hyper_connection_mixer.")
    head = loaded(model.lm_head, params, "lm_head.")
    src.verify_final()
    results = {}
    tails = {a: [] for a in args.arms}
    for mode, n in (("prefill", args.windows), ("decode", args.cached)):
        if not n:
            continue
        samples = {a: [] for a in args.arms}
        for i in range(n):
            def predict(arm):
                h = states[f"{arm}.{mode}"][i:i+1]
                if mode == "prefill":
                    return head(mixer(h))[0]
                parts = [head(mixer(h[:, j:j+1]))[0] for j in range(192, 256)]
                return mx.concatenate(parts, axis=0)

            ref = predict("bf16")
            mx.eval(ref)
            check(ref.shape == (256 if mode == "prefill" else 64, 248320), "vocabulary or length")
            labels = mx.array(seqs[i, -len(ref):])
            for arm in args.arms:
                values = score(ref, predict(arm), labels)
                check(np.all(np.isfinite(values)), "nonfinite output")
                samples[arm].append(values)
                if mode == "prefill" and "refit64" in args.arms and i < args.cached:
                    tails[arm].append(values[-64:].mean(axis=0).tolist())
        results[mode] = {}
        for arm, windows_ in samples.items():
            flat = np.concatenate(windows_)
            avg = flat.mean(axis=0)
            results[mode][arm] = dict(positions=len(flat), kl=avg[0], top1=avg[1], nll=avg[2],
                                      p99_kl=np.quantile(flat[:, 0], .99),
                                      windows=np.stack(windows_).mean(axis=1).tolist())
            print(mode, arm, len(flat), avg, flush=True)
        check(results[mode]["bf16"]["kl"] == 0, "dense self-KL")
    if tails["bf16"]:
        results["tail"] = tails
    src.verify_final()
    return results


def history_digest(report):
    content = {k: report[k] for k in ("identity", "layers")}
    return hashlib.sha256(json.dumps(content, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save_state(directory, states, report):
    number = len(report["layers"])
    path = directory / f"state-{number:02d}.safetensors"
    tmp = directory / "saving.safetensors"
    mx.save_safetensors(str(tmp), states, metadata={"history_sha256": history_digest(report)})
    report["state_sha256"] = sha(tmp)
    os.replace(tmp, path)
    save_json(directory / "progress.json", report)
    if number > 0:
        (directory / f"state-{number-1:02d}.safetensors").unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="pinned Qwen4 BF16 directory with source.sha256")
    p.add_argument("tokenizer", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS[:6]))
    p.add_argument("--windows", type=int, default=16)
    p.add_argument("--cached", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--yield-to-waiters", action="store_true",
                   help="Exit 75 at a committed layer if gpulock has a waiter or after 24 minutes")
    args = p.parse_args()
    start = time.monotonic()
    check(0 <= args.cached <= args.windows and args.windows > 0, "invalid window counts")
    check(args.arms[0] == "bf16" and len(args.arms) == len(set(args.arms)), "put bf16 first; unique arms")
    check(sha(args.tokenizer) == TOKENIZER_SHA, "unexpected compatibility tokenizer")
    check(not (args.out / "results.json").exists(), "completed output")
    args.out.mkdir(parents=True, exist_ok=args.resume)
    mx.set_cache_limit(1024**3)
    mx.set_memory_limit(18 * 1024**3)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    seqs, meta = windows(args.data, "test", tokenizer, args.windows, 257)
    check(meta["source_sha256"] == DATA_SHA, "expected pinned test data")
    train = train_meta = None
    if any(a.startswith(("moment", "oqfit", "refit")) for a in args.arms):
        train, train_meta = windows(args.data, "train", tokenizer, 8, 256)
        check(train_meta["source_sha256"] == TRAIN_SHA, "expected pinned train data")
        check(len({x.tobytes() for x in [*train, *seqs[:, :-1]]}) == len(train) + len(seqs),
              "repeated calibration or test window")
    src = Source(args.root)
    model = q4.Model(q4.ModelArgs.from_dict(src.cfg))
    model.eval()
    files = [Path(__file__), Path(__file__).with_name("bench_qwen4_experts.py"),
             Path(__file__).with_name("capture_qwen4_mlx.py"), Path(q4.__file__)]
    if "oqfit64" in args.arms:
        from omlx import oq
        files.append(Path(oq.__file__))
        check(sha(files[-1]) == "8b71f607aa7d4ff52aad0220260c7368b8d3aec3598d9d126271c37c29201c3a",
              "unexpected oMLX weighted fit primitive")
    from drinkme import mlx_affine
    files.extend([Path(mlx_affine.__file__), *(Path(q4.__file__).with_name(name + ".py")
                                              for name in ("base", "switch_layers", "gated_delta", "cache", "activations"))])
    identity_ = dict(model="Qwen/Qwen4-35B-A3B", revision=REV, lock=LOCK, tokenizer=TOKENIZER_SHA,
                     source={f.name: sha(f) for f in files}, arms=args.arms, cached_windows=args.cached,
                     inputs=meta, calibration=train_meta, device=mx.device_info()["device_name"], mlx=mx.__version__,
                     scope="Full BF16 text stack; only routed weights change. Recompute top-8 for each arm.",
                     columns=["kl", "top1", "nll"], vocab=248320)
    embed = src.take(TEXT + "embed_tokens.")
    if args.resume:
        report = json.loads((args.out / "progress.json").read_bytes())
        check(identity_ == report["identity"], "resume provenance mismatch")
        next_layer = len(report["layers"])
        check(next_layer <= 40 and [s["index"] for s in report["layers"]] == list(range(next_layer)),
              "invalid layer history")
        path = args.out / f"state-{next_layer:02d}.safetensors"
        check(sha(path) == report["state_sha256"], "bad state")
        states, metadata = mx.load(str(path), return_metadata=True)
        check(metadata["history_sha256"] == history_digest(report), "changed layer history")
        expected = {f"{a}.prefill": args.windows for a in args.arms}
        if args.cached:
            expected.update({f"{a}.decode": args.cached for a in args.arms})
        if train is not None:
            expected["calibration"] = len(train)
        check(set(states) == set(expected) and all(
            v.shape == (expected[k], 256, 8192) and v.dtype == mx.bfloat16 for k, v in states.items()
        ), "incomplete or malformed residual streams")
        mx.eval(states)
        for i in range(next_layer):
            src.take(TEXT + f"layers.{i}.", skip_load=True)
            model.layers[i] = None
    else:
        report = dict(identity=identity_, layers=[])
        module = loaded(model.model.embed_tokens, model.sanitize(embed), "model.embed_tokens.")
        h = mx.tile(module(mx.array(seqs[:, :-1])), (1, 1, model.model.hc))
        mx.eval(h)
        states = {f"{a}.prefill": h for a in args.arms}
        if args.cached:
            states.update({f"{a}.decode": h[:args.cached] for a in args.arms})
        if train is not None:
            states["calibration"] = mx.tile(module(mx.array(train)), (1, 1, model.model.hc))
        save_state(args.out, states, report)
        del module, h
    del embed
    model.model.embed_tokens = None
    for i in range(len(report["layers"]), 40):
        t = time.monotonic()
        step = dict(index=i)
        measure_layer(src, model, i, states, seqs, args, step, train)
        step["seconds"] = time.monotonic() - t
        step["peak"] = mx.get_peak_memory()
        report["layers"].append(step)
        save_state(args.out, states, report)
        print("layer", i, round(step["seconds"], 2), "s; peak", step["peak"], "same prefill routes",
              [step[a]["prefill"]["same_set"] for a in args.arms], flush=True)
        gc.collect()
        mx.clear_cache()
        if args.yield_to_waiters and (time.monotonic() - start > 1440
                                     or subprocess.run(["gpulock", "waiting"]).returncode == 0):
            print("Yield at committed layer", i, flush=True)
            raise SystemExit(75)
    report["results"] = finish(src, model, states, seqs, args)
    report["text_tensors"] = len(src.used)
    save_json(args.out / "results.json", report)


if __name__ == "__main__":
    main()
