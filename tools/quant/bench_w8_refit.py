"""Compare stored affine refitting with the weighted grid and oMLX on Qwen3."""

import argparse
import gc
import hashlib
import json
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from ablate_mlx_affine import TRAIN, dataset, make_control, moments, stats_and_expanded
from bench_mlx_affine import SOURCES, build, digest, logits, metrics
from mlx.utils import tree_flatten
from mlx_lm import utils
from mlx_lm.models import cache, qwen3
from omlx import oq
from report_w8 import OQ, require
from tokenizers import Tokenizer

from drinkme import mlx_affine

PINS = {
    "utils": "3a847a0d3bb8d29ff52367f00715d11a7f748aaac80c79a49f18f3cb139d58c7",
    "cache": "cd154b304a8e5ccc09ca7459cdf40c95ea0eaaf536dd4c7efb3fb5402c7ef016",
    "qwen3": "7e29b7055d8e526a0ede6e2740a3038ad24d0cef6a1abb446c411d3fbd0efa2d",
    "oq": OQ,
}


def tensor_hash(named):
    """Independent of safetensors header order; include all parameter names and types."""
    h = hashlib.sha256()
    for k, t in sorted(named.items()):
        h.update(json.dumps([k, str(t.dtype), t.shape]).encode())
        h.update(np.asarray(t.view(mx.uint8)).tobytes())
    return h.hexdigest()


def audit(models, diag):
    """Check all actual decoded groups after reload, including ties on stored bytes."""
    dense = dict(tree_flatten(models["dense"].parameters()))
    layers = [dict(models[k].named_modules()) for k in ("moment", "refit")]
    totals = np.zeros(4, dtype=np.int64)
    for name in diag:
        w = dense[name + ".weight"]
        left, right = (m[name] for m in layers)
        rows = max(1, 2**21 // w.shape[1])
        for j in range(0, len(w), rows):
            s = slice(j, j + rows)
            target = w[s].astype(mx.float32)
            scores, packs = [], []
            for layer in (left, right):
                pack = (layer.weight[s], layer.scales[s], layer.biases[s])
                packs.append(pack)
                r = mx.dequantize(*pack, group_size=64, bits=8).astype(mx.float32)
                scores.append((mx.square(r - target) * diag[name]).reshape(-1, 64).sum(axis=1))
            a, b = scores
            same = mx.ones(a.shape, dtype=mx.bool_)
            for v, u in zip(*packs, strict=True):
                same = same & (v.view(mx.uint8) == u.view(mx.uint8)).reshape(a.size, -1).all(axis=1)
            require(mx.all(mx.isfinite(a) & mx.isfinite(b)).item(), f"nonfinite loss: {name}")
            totals += np.asarray(mx.stack([(b < a).sum(), (b == a).sum(), (b > a).sum(),
                                           ((a == b) & ~same).sum()]), dtype=np.int64)
    require(sum(totals[:3]) == 595_984_384 // 64 and not any(totals[2:]), str(totals))
    return dict(zip(("improved", "tied", "worse", "ties_changed"), totals.tolist(), strict=True))


def run(root, tmp, fp16):
    modules = (utils, cache, qwen3, oq)
    pins = {m.__name__.split(".")[-1]: digest(Path(m.__file__)) for m in modules}
    require(pins == PINS, "use the pinned mlx-lm and oMLX sources")
    hashes = {**SOURCES, "wt2-train.parquet": TRAIN}
    for name, sha in hashes.items():
        require(digest(root / name) == sha, f"source changed: {name}")
    src = root / "qwen3-0.6b"
    tok = Tokenizer.from_file(str(src / "tokenizer.json"))
    train, train_meta = dataset(root, tok, "train", 8, 256)
    test, test_meta = dataset(root, tok, "test", 32, 257)
    require(not {tuple(x[0].tolist()) for x in train} & {tuple(x[0, :256].tolist()) for x in test},
            "train/test duplicate")
    dtype = mx.float16 if fp16 else mx.bfloat16
    report = {
        "source": hashes, "pins": pins, "mlx": mx.__version__, "dtype": str(dtype), "numpy": np.__version__,
        "device": mx.device_info()["device_name"], "encoder": digest(Path(mlx_affine.__file__)),
        "train": train_meta, "test": test_meta, "columns": ["kl", "top1", "nll"],
        "packs": {}, "results": {}, "errors": {},
    }
    models = {}
    for k in ("dense", "stock64"):
        models[k], report["packs"][k] = build(src, tmp / k, dtype, k)
    start = time.perf_counter()
    diag = moments(models["dense"], train)
    report["calibration_s"] = time.perf_counter() - start
    report["moments_sha256"] = tensor_hash(diag)
    for k in ("moment", "oqfit", "refit"):
        models[k], report["packs"][k] = make_control(src, models["dense"], diag, k, tmp / k)
        print(k, report["packs"][k], flush=True)
    for k, model in models.items():
        report["packs"][k]["tensors_sha256"] = tensor_hash(dict(tree_flatten(model.parameters())))
        report["packs"][k]["safetensors_bytes"] = (tmp / k / "model.safetensors").stat().st_size
        if k != "dense":
            expanded, report["errors"][k] = stats_and_expanded(src, models["dense"], model, diag)
            del expanded
    report["groups"] = audit(models, diag)
    print("loss checks", report["groups"], flush=True)
    gc.collect()
    mx.clear_cache()
    # The final 64 positions are also scored separately during prefill, for a
    # comparison with cached steps on exactly the same contexts and labels.
    for mode in ("prefill", "tail", "decode"):
        report["results"][mode] = {k: [] for k in models}
    for single in (False, True):
        mode = "decode" if single else "prefill"
        results = report["results"]
        for ids in test:
            ref = logits(models["dense"], ids, single)
            mx.eval(ref)
            labels = ids[0, 193:] if single else ids[0, 1:]
            for k, model in models.items():
                values = metrics(ref, logits(model, ids, single), labels)
                require(values.shape == (len(labels), 3), "alignment")
                if k == "dense":
                    require((values[:, 0] == 0).all() and (values[:, 1] == 1).all(), "teacher mismatch")
                results[mode][k].append(values.mean(axis=0).tolist())
                if not single:
                    results["tail"][k].append(values[-64:].mean(axis=0).tolist())
        for k, v in results[mode].items():
            print(dtype, mode, k, np.mean(v, axis=0), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fp16", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        p.error("use a fresh output path")
    mx.set_cache_limit(1024**3)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        report = run(args.root, Path(tmp), args.fp16)
    with args.out.open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
