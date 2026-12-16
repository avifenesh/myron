"""Measure reloaded MLX W8 packs on fixed, disjoint WikiText-2 test windows."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import platform
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pyarrow.parquet as pq
from mlx.utils import tree_flatten
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model
from tokenizers import Tokenizer

from drinkme.mlx_affine import quantize_affine8


SOURCES = {
    "qwen3-0.6b/model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "qwen3-0.6b/config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "qwen3-0.6b/tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "wt2-test.parquet": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
}
ARMS = ("dense", "stock64", "assign64", "grid64", "stock32", "grid128")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while data := f.read(2**20):
            h.update(data)
    return h.hexdigest()


def build(src, path, dtype, arm):
    model, config = load_model(src)
    model.set_dtype(dtype)
    model.eval()
    original = dict(tree_flatten(model.parameters()))
    mx.eval(original)
    n_params = sum(w.size for w in original.values())
    if n_params != 596_049_920 or not model.args.tie_word_embeddings:
        raise ValueError("unexpected source architecture or untied head")
    packed = 0
    start = time.perf_counter()
    if arm != "dense":
        method = arm.rstrip("0123456789")
        g = int(arm[len(method):])
        config["quantization"] = {"bits": 8, "group_size": g, "mode": "affine"}
        nn.quantize(model, **config["quantization"])
        for name, layer in model.named_modules():
            if isinstance(layer, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
                w = original[name + ".weight"]
                if method != "stock":
                    layer.weight, layer.scales, layer.biases = quantize_affine8(w, g, search=method == "grid")
                packed += w.size
                mx.eval(layer.parameters())
        if packed != 595_984_384:
            raise ValueError(f"unexpected number of quantized weights: {packed}")
    params = dict(tree_flatten(model.parameters()))
    mx.eval(params)
    elapsed = time.perf_counter() - start
    payload = sum(w.nbytes for w in params.values())
    if packed and payload != packed + 4 * (packed // g) + 2 * (n_params - packed):
        raise ValueError("packed payload differs from the accounting contract")
    path.mkdir()
    weights = path / "model.safetensors"
    (path / "config.json").write_text(json.dumps(config, sort_keys=True))
    mx.save_safetensors(str(weights), params)
    loaded, _ = load_model(path)
    loaded.eval()
    restored = dict(tree_flatten(loaded.parameters()))
    if params.keys() != restored.keys() or not all(
        a.dtype == restored[k].dtype and a.shape == restored[k].shape for k, a in params.items()
    ):
        raise ValueError("reload changed parameter layout")
    if not mx.all(mx.stack([mx.array_equal(a, restored[k]) for k, a in params.items()])).item():
        raise ValueError("reload changed parameter values")
    return loaded, dict(weights_sha256=digest(weights), params=n_params, packed=packed,
                        safetensors_bytes=weights.stat().st_size, payload_bytes=payload,
                        whole_bpw=8 * payload / n_params, encode_s=elapsed)


def logits(model, ids, single):
    if not single:
        return model(ids[:, :-1])[0]
    cache = make_prompt_cache(model)
    mx.eval(model(ids[:, :192], cache=cache))
    rows = []
    for j in range(192, 256):
        rows.append(model(ids[:, j:j+1], cache=cache)[0])
        mx.eval(rows[-1])
    return mx.concatenate(rows, axis=0)


def metrics(ref, pred, labels):
    def logp(x):
        x = x.astype(mx.float32)
        return x - mx.logsumexp(x, axis=-1, keepdims=True)

    p, q = logp(ref), logp(pred)
    # Sum p * log(p/q) + q - p to avoid cancellation near agreement.
    d = q - p
    kl = mx.sum(mx.exp(p) * (mx.expm1(d) - d), axis=-1)
    hit = mx.argmax(ref, axis=-1) == mx.argmax(pred, axis=-1)
    nll = -mx.take_along_axis(q, labels[:, None], axis=1)[:, 0]
    values = np.array(mx.stack([kl, hit.astype(mx.float32), nll], axis=1), dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("non-finite evaluation")
    return values


def measure(model, prompt, length):
    cache = make_prompt_cache(model)
    mx.eval(prompt)
    mx.synchronize()
    mx.reset_peak_memory()
    before = mx.get_active_memory()
    start = time.perf_counter()
    token = mx.argmax(model(prompt, cache=cache)[:, -1, :], axis=-1, keepdims=True)
    mx.eval(token)
    mid = time.perf_counter()
    for _ in range(length):
        token = mx.argmax(model(token, cache=cache)[:, -1, :], axis=-1, keepdims=True)
        mx.eval(token)
    end = time.perf_counter()
    return dict(prefill_s=mid - start, decode_s=end - mid, peak_extra_bytes=mx.get_peak_memory() - before)


def run(args, root, ids, offsets, dtype):
    models, result = {}, {}
    for arm in args.arms:
        models[arm], meta = build(args.source / "qwen3-0.6b", root / arm, dtype, arm)
        print(dtype, arm, meta, flush=True)
        result[arm] = dict(meta, timing=[], quality={})
    gc.collect()
    mx.clear_cache()
    for single in (False, True):
        mode = "decode" if single else "prefill"
        chosen = offsets[:args.single_windows] if single else offsets
        if not chosen:
            continue
        rows = {arm: [] for arm in models}
        for off in chosen:
            seq = mx.array(ids[None, off:off + 257])
            labels = seq[0, 193:] if single else seq[0, 1:]
            ref = logits(models["dense"], seq, single)
            mx.eval(ref)
            for arm, model in models.items():
                pred = logits(model, seq, single)
                rows[arm].append(metrics(ref, pred, labels))
        for arm, windows in rows.items():
            flat = np.concatenate(windows)
            avg = flat.mean(axis=0)
            info = dict(positions=len(flat), kl=avg[0], top1=avg[1], nll=avg[2],
                        p99_kl=np.quantile(flat[:, 0], 0.99),
                        windows=np.stack(windows).mean(axis=1).tolist())
            result[arm]["quality"][mode] = info
            print(dtype, arm, mode, avg, flush=True)
        if result["dense"]["quality"][mode]["kl"] > 1e-8:
            raise ValueError("non-reproducible teacher")
    mx.clear_cache()
    for model in models.values():
        measure(model, mx.array(ids[None, :256]), 8)
    for i in range(args.repeats):
        for order in (args.arms, args.arms[::-1]):
            offset = offsets[i % len(offsets)]
            for arm in order:
                trial = measure(models[arm], mx.array(ids[None, offset:offset + 256]), 64)
                result[arm]["timing"].append(trial)
    for arm, item in result.items():
        for phase, n in (("prefill", 256), ("decode", 64)):
            times = [trial[phase + "_s"] for trial in item["timing"]]
            item[phase + "_tps"] = n * len(times) / sum(times)
        print(dtype, arm, "prefill/decode", item["prefill_tps"], item["decode_tps"], flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--windows", type=int, default=32)
    p.add_argument("--single-windows", type=int, default=8)
    p.add_argument("--repeats", type=int, default=4)
    args = p.parse_args()
    if (args.out.exists() or "dense" not in args.arms or len(set(args.arms)) != len(args.arms)
            or not 0 <= args.single_windows <= args.windows or min(args.windows, args.repeats) < 1):
        p.error("use a fresh output, unique arms including dense, and valid counts")
    for name, sha in SOURCES.items():
        if digest(args.source / name) != sha:
            raise ValueError(f"source digest mismatch: {name}")
    texts = pq.read_table(args.source / "wt2-test.parquet")["text"].to_pylist()
    tok = Tokenizer.from_file(str(args.source / "qwen3-0.6b/tokenizer.json"))
    ids = np.asarray(tok.encode("\n\n".join(texts), add_special_tokens=False).ids, dtype="<i4")
    if len(ids) < args.windows * 257:
        p.error("too many disjoint windows")
    offsets = np.linspace(0, len(ids) - 257, args.windows, dtype=int).tolist()
    dtype = mx.float16 if args.fp16 else mx.bfloat16
    report = dict(versions={k: importlib.metadata.version(k) for k in ("mlx", "mlx-lm", "numpy", "tokenizers")},
                  os=platform.mac_ver()[0], device=mx.device_info()["device_name"],
                  source=SOURCES, dtype=str(dtype), offsets=offsets, ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                  model="Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca",
                  eval="Salesforce/wikitext@b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test",
                  window_metrics=["kl", "top1", "nll"], prefill_tokens=256, decode_steps=64)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        report["arms"] = run(args, Path(tmp), ids, offsets, dtype)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
