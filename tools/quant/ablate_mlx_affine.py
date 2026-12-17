"""Isolate tied embedding, attention, MLP and kernel contributions to W8 KL."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import tempfile
import time

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from bench_mlx_affine import SOURCES, build, digest, load_model, logits, metrics
from drinkme.mlx_affine import _assign, _error, quantize_affine8


TRAIN = "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"


def dataset(root, tok, split, count, size):
    rows = pq.read_table(root / f"wt2-{split}.parquet")["text"].to_pylist()
    ids = np.asarray(tok.encode("\n\n".join(rows), add_special_tokens=False).ids, dtype="<i4")
    if len(ids) < count * size:
        raise ValueError("overlapping windows")
    offsets = np.linspace(0, len(ids) - size, count, dtype=int)
    return [mx.array(ids[None, i:i+size]) for i in offsets], dict(
        offsets=offsets.tolist(), ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest())


class Moment:
    def __init__(self, module):
        self.module = module
        self.total = None

    def __call__(self, x):
        out = self.module(x)
        value = out if isinstance(self.module, nn.RMSNorm) else x
        s = mx.square(value.astype(mx.float32)).sum(axis=(0, 1))
        self.total = s if self.total is None else self.total + s
        return out


def moments(dense, train):
    taps = {}
    for idx, layer in enumerate(dense.model.layers):
        for owner in ("self_attn", "mlp"):
            group = layer[owner]
            for key, sub in list(group.items()):
                if isinstance(sub, nn.Linear):
                    name = f"model.layers.{idx}.{owner}.{key}"
                    taps[name] = (group, key, Moment(sub))
    taps["model.embed_tokens"] = (dense.model, "norm", Moment(dense.model.norm))
    try:
        for group, key, hook in taps.values():
            group[key] = hook
        for seq in train:
            out = dense.model(seq)
            mx.eval(out, [t.total for _, _, t in taps.values()])
    finally:
        for group, key, hook in taps.values():
            group[key] = hook.module
    diag = {name: t.total / t.total.mean() for name, (_, _, t) in taps.items()}
    mx.eval(diag)
    if len(diag) != len(dense.model.layers) * 7 + 1 or not all(mx.all(mx.isfinite(v)).item() for v in diag.values()):
        raise ValueError("invalid dense input moments")
    return diag


def experiment_pack(w, importance, method):
    if method == "stock64":
        return mx.quantize(w, 64, 8)
    if method == "oqfit":
        from omlx.oq import _weighted_affine_quantize
        return _weighted_affine_quantize(w, 64, 8, importance)
    if method in ("moment", "refit"):
        return quantize_affine8(w, 64, search=True, importance=importance, refit=method == "refit")
    # Control: position an integer code at zero before rounding the bias.
    if method != "zero":
        raise ValueError(method)
    dtype = w.dtype
    x = w.reshape(-1, 64).astype(mx.float32)
    q0, s0, b0 = quantize_affine8(w, 64, search=False)
    q = q0.view(mx.uint8).reshape(-1, 64).astype(mx.float32)
    s, b = (v.reshape(-1, 1).astype(mx.float32) for v in (s0, b0))
    best = _error(x, q, s, b, dtype).sum(axis=-1, keepdims=True)
    lo, hi = x.min(axis=-1, keepdims=True), x.max(axis=-1, keepdims=True)
    step = (hi - lo) / 255
    for factor in (1.0, 0.996, 1.004, 1.008, 1.016, 1.032):
        mag = (step * factor).astype(dtype).astype(mx.float32)
        for scale, bias in ((mag, lo), (-mag, hi)):
            code0 = mx.clip(mx.round(-bias / mx.maximum(mag, 1e-20) * mx.sign(scale)), 0, 255)
            bias = (-code0 * scale).astype(dtype).astype(mx.float32)
            candidate, err = _assign(x, scale, bias, dtype)
            score = err.sum(axis=-1, keepdims=True)
            take = (score < best) & (mag > 0) & mx.isfinite(score)
            best = mx.where(take, score, best)
            q, s, b = mx.where(take, candidate, q), mx.where(take, scale, s), mx.where(take, bias, b)
    return (q.astype(mx.uint8).view(mx.uint32).reshape(q0.shape),
            s.astype(dtype).reshape(s0.shape), b.astype(dtype).reshape(b0.shape))


def make_control(src, dense, diag, method, path, *, expected_bytes=633_364_480):
    cfg = json.loads((src / "config.json").read_bytes())
    cfg["quantization"] = dict(bits=8, group_size=64, mode="affine")
    arrays = {}
    start = time.monotonic()
    for key, w in tree_flatten(dense.parameters()):
        stem = key.removesuffix(".weight")
        if stem not in diag:
            arrays[key] = w
            continue
        parts = []
        rows = max(1, 2**21 // w.shape[1])
        for j in range(0, len(w), rows):
            chunk = experiment_pack(w[j:j+rows], diag[stem], method)
            mx.eval(chunk)
            parts.append(chunk)
        for suffix, group in zip(("weight", "scales", "biases"), zip(*parts), strict=True):
            arrays[f"{stem}.{suffix}"] = mx.concatenate(group)
        mx.eval(arrays)
    elapsed = time.monotonic() - start
    path.mkdir()
    (path / "config.json").write_text(json.dumps(cfg))
    pack = path / "model.safetensors"
    mx.save_safetensors(str(pack), arrays)
    model, _ = load_model(path, strict=True)
    restored = dict(tree_flatten(model.parameters()))
    if arrays.keys() != restored.keys() or not all(
        a.dtype == restored[k].dtype and mx.array_equal(a, restored[k]).item() for k, a in arrays.items()
    ):
        raise ValueError("reload mismatch")
    size = sum(w.nbytes for w in arrays.values())
    if size != expected_bytes:
        raise ValueError("unexpected bytes")
    return model, dict(payload_bytes=size, weights_sha256=digest(pack), encode_s=elapsed)


def stats_and_expanded(src, dense, packed, diag):
    model, _ = load_model(src)
    model.set_dtype(dense.model.norm.weight.dtype)
    model.eval()
    originals = dict(tree_flatten(dense.parameters()))
    layers = dict(packed.named_modules())
    sums = {}
    for name, module in model.named_modules():
        if name not in diag:
            continue
        region = "tied" if name == "model.embed_tokens" else name.split(".")[-2]
        q = layers[name]
        w = originals[name + ".weight"]
        r = mx.dequantize(q.weight, q.scales, q.biases, group_size=64, bits=8)
        module.weight = r
        e = (r.astype(mx.float32) - w.astype(mx.float32)).reshape(-1, 64)
        imp = mx.broadcast_to(diag[name], w.shape).reshape(-1, 64)
        s, b = q.scales.astype(mx.float32), q.biases.astype(mx.float32)
        near_zero = mx.abs(mx.clip(mx.round(-b / s), 0, 255) * s + b) / mx.abs(s)
        stats = mx.stack([mx.square(e).sum(), mx.square(w.astype(mx.float32)).sum(),
                          (imp * mx.square(e)).sum(), (imp * mx.square(w.astype(mx.float32)).reshape(-1, 64)).sum(),
                          mx.square(e.mean(axis=1)).sum(), near_zero.sum(), (e == 0).sum().astype(mx.float32)])
        values = np.array(stats, dtype=np.float64)
        sums[region] = sums.get(region, np.zeros(8)) + np.r_[values, w.size]
        mx.eval(r)
    diag_out = {}
    for region, (sse, power, wsse, wpower, bias, zero, exact, n) in sums.items():
        diag_out[region] = dict(nmse=sse / power, weighted_nmse=wsse / wpower, dc_share=bias * 64 / sse,
                                exact=exact / n, zero_distance_in_steps=zero * 64 / n)
    return model, diag_out


def substitute(stock, grid, part):
    # These are counterfactuals, not new serialized checkpoints.
    if part == "tied":
        stock.model.embed_tokens = grid.model.embed_tokens
    else:
        for s, g in zip(stock.model.layers, grid.model.layers, strict=True):
            s[part] = g[part]
    return stock


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--oqfit", action="store_true", help="include oMLX's weighted affine primitive")
    args = p.parse_args()
    if args.out.exists():
        p.error("use a fresh output")
    mx.set_cache_limit(1024**3)
    src = args.root / "qwen3-0.6b"
    dtype = mx.float16 if args.fp16 else mx.bfloat16
    hashes = {**SOURCES, "wt2-train.parquet": TRAIN}
    for name, value in hashes.items():
        if digest(args.root / name) != value:
            raise ValueError(f"source changed: {name}")
    tok = Tokenizer.from_file(str(src / "tokenizer.json"))
    train, train_info = dataset(args.root, tok, "train", 8, 256)
    test, test_info = dataset(args.root, tok, "test", 32, 257)
    report = dict(source=hashes, mlx=mx.__version__, dtype=str(dtype), train=train_info, test=test_info,
                  device=mx.device_info()["device_name"], order=["kl", "top1", "nll"],
                  packs={}, errors={}, results={})
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        root = Path(tmp)
        models = {}
        for key in ("dense", "stock64", "assign64", "grid64"):
            models[key], report["packs"][key] = build(src, root / key, dtype, key)
        diag = moments(models["dense"], train)
        methods = ["zero", "moment"]
        if args.oqfit:
            from omlx import oq
            report["oq_primitive_sha256"] = digest(Path(oq.__file__))
            methods.append("oqfit")
        for key in methods:
            models[key], report["packs"][key] = make_control(src, models["dense"], diag, key, root / key)
            print(key, report["packs"][key], flush=True)
        for key in ("stock64", "assign64", "grid64", *methods):
            expanded, report["errors"][key] = stats_and_expanded(src, models["dense"], models[key], diag)
            if key in ("stock64", "grid64"):
                models[key + ".expanded"] = expanded
        for part in ("tied", "self_attn", "mlp"):
            model, _ = load_model(root / "stock64")
            models["grid_only." + part] = substitute(model, models["grid64"], part)
        gc.collect()
        mx.clear_cache()
        for single in (False, True):
            mode = "decode" if single else "prefill"
            rows = {k: [] for k in models}
            for ids in (test[:8] if single else test):
                labels = ids[0, 193:] if single else ids[0, 1:]
                ref = logits(models["dense"], ids, single)
                mx.eval(ref)
                for name, model in models.items():
                    pred = logits(model, ids, single)
                    rows[name].append(metrics(ref, pred, labels).mean(axis=0).tolist())
            if np.max(np.array(rows["dense"])[:, 0]) != 0:
                raise ValueError("nonzero dense self-KL")
            report["results"][mode] = rows
            for k, v in rows.items():
                print(dtype, mode, k, np.mean(v, axis=0), flush=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
