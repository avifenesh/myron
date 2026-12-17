"""Apply the same W8 up-projection rules to every layer of two other architectures.

Primary contrast: conditional vs refit, full validation prefill. Also score
the first position, the remaining 255, and the final 64 in both kernel shapes.
All choices, including the 99% cutoff, are fixed before reading validation.
"""

import argparse
import gc
import hashlib
import json
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from ablate_mlx_affine import dataset, make_control, moments
from bench_mlx_affine import digest, load_model
from bench_w8_refit import PINS, cache, oq, tensor_hash, utils
from bench_w8_swiglu import KEYS, evaluate
from mlx.utils import tree_flatten
from mlx_lm.models import llama, qwen2
from report_w8 import COLUMNS, SPLITS, require
from tokenizers import Tokenizer
from w8_transfer_sources import ARMS, SCRIPTS, SOURCES, VARIANTS, payload

from drinkme import mlx_affine, mlx_swiglu


def arrays(model):
    return dict(tree_flatten(model.parameters()))


def sources(pin):
    module = {"llama": llama, "qwen2": qwen2}[pin["module"]]
    for m in (utils, cache, oq, module):
        sha = pin["model_sha256"] if m is module else PINS[m.__name__.split(".")[-1]]
        require(digest(Path(m.__file__)) == sha, "changed dependency")
    return {p.name: digest(p) for p in [*(Path(__file__).with_name(name) for name in SCRIPTS),
                                       Path(mlx_affine.__file__), Path(mlx_swiglu.__file__)]}


def inputs(root, tok, split, n, width):
    require(digest(root / f"wt2-{split}.parquet") == SPLITS[split], "different corpus")
    rows, meta = dataset(root, tok, split, n, width)
    contexts = [np.asarray(row[0, :256], dtype="<i4").tobytes() for row in rows]
    return rows, {**meta, "source_sha256": SPLITS[split],
                  "contexts": [hashlib.sha256(v).hexdigest() for v in contexts]}


def capture(model, train):
    """Capture one dense trajectory; retain only the aligned SwiGLU inputs."""
    mlps = [layer.mlp for layer in model.model.layers]
    projections = [mlp.gate_proj for mlp in mlps]
    rows = [[] for _ in mlps]
    try:
        for mlp, layer, dest in zip(mlps, projections, rows, strict=True):
            def record(x, layer=layer, dest=dest):
                gate = layer(x)
                dest.append((x, gate))
                return gate
            mlp.gate_proj = record
        for seq in train:
            mx.eval(model.model(seq), [v[-1] for v in rows])
    finally:
        for mlp, layer in zip(mlps, projections, strict=True):
            mlp.gate_proj = layer
    require(all(len(v) == 8 for v in rows), "gate coverage")
    return rows


def refine(models, train, pin):
    captures = capture(models["dense"], train)
    edits = {k: {} for k in VARIANTS}
    stats = []
    _, width, hidden, *_ = pin["layout"]
    for i, groups in enumerate(captures):
        x, gate = [mx.concatenate(col, axis=0).reshape(2048, -1) for col in zip(*groups, strict=True)]
        w = models["dense"].model.layers[i].mlp.up_proj.weight
        orig = models["refit"].model.layers[i].mlp.up_proj
        pack = tuple(orig[k] for k in KEYS)
        require(x.shape == (2048, width) and gate.shape == (2048, hidden) and w.shape == (hidden, width),
                "wrong up geometry")
        h = mlx_swiglu.up_importance(x, gate)
        selected = h.max(axis=1, keepdims=True) >= 0.99 * width
        row = {"index": i, "selected": selected.sum().item(),
               "capture_sha256": tensor_hash({"x": x, "g": gate}), "moment_sha256": tensor_hash({"h": h})}

        def error(values, h=h, w=w):
            r = mx.dequantize(*values, group_size=64, bits=8).astype(mx.float32)
            return (h * mx.square(r - w.astype(mx.float32))).reshape(-1, 64).sum(axis=1)

        base = error(pack)
        mx.eval(base)
        previous = base
        trial = pack
        for tag in VARIANTS:
            if tag == "concentrated":
                # Restrict the already fitted anchored candidate, exactly as on Qwen3.
                trial = tuple(mx.where(selected, a, b) for a, b in zip(trial, pack, strict=True))
            else:
                trial = mlx_swiglu.refine_up8(w, pack, x, gate, anchor=tag == "anchor")
            loss = error(trial)
            same = mx.ones(base.shape, dtype=mx.bool_)
            for key, a, b in zip(KEYS, trial, pack, strict=True):
                same = same & (a.view(mx.uint8) == b.view(mx.uint8)).reshape(base.size, -1).all(axis=1)
                edits[tag][f"model.layers.{i}.mlp.up_proj.{key}"] = a
            require(mx.all(mx.isfinite(loss) & (same | (loss < base))).item(), "changed tie or worse group")
            if tag == "concentrated":
                require(mx.array_equal(loss, mx.where(selected, previous.reshape(hidden, -1),
                                                      base.reshape(hidden, -1)).flatten()).item(), "row mask")
            else:
                require(mx.all(loss <= previous).item(), "anchor regression")
            row[tag] = int((loss < base).sum().item())
            previous = loss
        stats.append(row)
    return edits, stats


def reload(values, config, folder):
    folder.mkdir()
    (folder / "config.json").write_bytes(config.read_bytes())
    f = folder / "model.safetensors"
    mx.save_safetensors(str(f), values)
    loaded, _ = load_model(folder, strict=True)
    actual = arrays(loaded)
    require(tensor_hash(actual) == tensor_hash(values), "changed parameters after reload")
    return loaded


def run(root, src, pin, dtype, tmp):
    report = {"model": pin, "code": sources(pin), "dtype": str(dtype), "mlx": mx.__version__,
              "device": mx.device_info()["device_name"], "columns": COLUMNS}
    require({p.name for p in src.glob("model*.safetensors")} == {"model.safetensors"}
            and all(digest(src / k) == v for k, v in pin["source"].items()), "changed model")
    tok = Tokenizer.from_file(str(src / "tokenizer.json"))
    train, report["train"] = inputs(root, tok, "train", 8, 256)
    teacher, _ = load_model(src, strict=True)
    teacher.set_dtype(dtype)
    teacher.eval()
    raw = arrays(teacher)
    layers, _, _, total, packed = pin["layout"]
    require(teacher.args.tie_word_embeddings and len(teacher.model.layers) == layers
            and sum(v.size for v in raw.values()) == total and all(v.dtype == dtype for v in raw.values()),
            "dense layout")
    dense = reload(raw, src / "config.json", tmp / "dense")
    del raw, teacher
    models = {"dense": dense}
    diag = moments(dense, train)
    weights = {k.removesuffix(".weight"): v for k, v in arrays(dense).items() if v.ndim == 2}
    require(weights.keys() == diag.keys() and sum(v.size for v in weights.values()) == packed, "moments")
    report["moments_sha256"] = tensor_hash(diag)
    seconds = {}
    for tag in ("stock64", "oqfit", "refit"):
        models[tag], info = make_control(src, dense, diag, tag, tmp / tag, expected_bytes=payload(pin))
        seconds[tag] = info["encode_s"]
    report["encode_s"] = seconds
    start = time.monotonic()
    edits, report["layers"] = refine(models, train, pin)
    report["intervention_s"] = time.monotonic() - start
    base = arrays(models["refit"])
    for tag, change in edits.items():
        require(len(change) == 3 * layers and change.keys() <= base.keys(), "up coverage")
        models[tag] = reload({**base, **change}, tmp / "refit/config.json", tmp / tag)
    del edits, base
    report["packs"] = {}
    require(tuple(models) == ARMS, "arm order")
    for tag, model in models.items():
        a = arrays(model)
        f = tmp / tag / "model.safetensors"
        size = sum(v.nbytes for v in a.values())
        require(size == (total * 2 if tag == "dense" else payload(pin)), "payload")
        report["packs"][tag] = {"payload_bytes": size, "safetensors_bytes": f.stat().st_size,
                                "weights_sha256": digest(f), "tensors_sha256": tensor_hash(a)}
    print(pin["repo"], dtype, "frozen", {k: sum(r[k] for r in report["layers"])
                                         for k in ("selected", *VARIANTS)}, flush=True)
    gc.collect()
    mx.clear_cache()
    seqs, report["validation"] = inputs(root, tok, "validation", 32, 257)
    require(len(set(report["train"]["contexts"] + report["validation"]["contexts"])) == 40, "leakage")
    report["results"] = evaluate(models, seqs)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("model", choices=SOURCES)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("use a fresh output path")
    mx.set_cache_limit(1024**3)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        result = run(args.data, args.source, SOURCES[args.model], mx.float16 if args.fp16 else mx.bfloat16, Path(tmp))
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
