"""Frozen FP16 Qwen3 task check. No calibration on questions, no tuning or sampling.

Primary comparison: conditional vs refit, correct option count per split.
Score the final prompt logits, with the full answer-letter set in source order.
Also record unrestricted first-token accuracy and full-vocabulary divergence.
"""

import argparse
import json
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
from bench_mlx_affine import build, digest, metrics
from bench_w8_refit import tensor_hash
from bench_w8_swiglu import KEYS, capture, load_packs, reload_pack
from inspect_w8_starts import setup
from mlx.utils import tree_flatten
from report_w8 import require
from w8_choice_data import ARMS, COLS, INPUTS, SPLITS, TEMPLATE, prompts

from drinkme import mlx_affine, mlx_swiglu


def freeze(root, results, reuse, temp):
    parent = results / "qwen3-w8-fp16-refit.json"
    validation = results / "qwen3-w8-fp16-swiglu.json"
    base, extra = (json.loads(p.read_bytes()) for p in (parent, validation))
    require(base["encoder"] == digest(Path(mlx_affine.__file__)) and base["mlx"] == mx.__version__
            and base["dtype"] == str(mx.float16) and base["device"] == mx.device_info()["device_name"]
            and extra["parent_sha256"] == digest(parent) and extra["layer"] == 27
            and extra["source_sha256"] == digest(Path(mlx_swiglu.__file__)), "wrong frozen arithmetic")
    if reuse:
        models, _, train = load_packs(root, reuse, base)
    else:
        models, _, train, _, _ = setup(root, temp, parent)
    models["stock64"], _ = build(root / "qwen3-0.6b", temp / "stock64", mx.float16, "stock64")
    layer = extra["layer"]
    x, gate = capture(models["dense"], train, layer)
    require(tensor_hash({"inputs": x, "gate": gate}) == extra["observation"]["input_sha256"],
            "changed training rows")
    proj = models["refit"].model.layers[layer].mlp.up_proj
    weight = models["dense"].model.layers[layer].mlp.up_proj.weight
    pack = mlx_swiglu.refine_up8(weight, tuple(proj[k] for k in KEYS), x, gate, anchor=False)
    models["conditional"], _ = reload_pack((reuse or temp) / "refit", models["refit"], pack,
                                           temp / "conditional", layer)
    hashes = {}
    for name in ARMS:
        expected = (extra if name == "conditional" else base)["packs"][name]
        actual = dict(tree_flatten(models[name].parameters()))
        hashes[name] = tensor_hash(actual)
        require(hashes[name] == expected["tensors_sha256"]
                and sum(v.nbytes for v in actual.values()) == expected["payload_bytes"], "different task pack")
    return models, {"parent_sha256": digest(parent), "validation_sha256": digest(validation),
                    "tensors_sha256": hashes, "device": base["device"], "mlx": base["mlx"], "dtype": base["dtype"]}


def score(models, ids, size, gold):
    """One unpadded prefill per model, scored against a separate dense prefill that the dense arm has to repeat.

    No state is reused between questions.
    """
    tokens = mx.array([ids])
    label = mx.array([32 + gold])
    reference = models["dense"](tokens)[:, -1, :]
    mx.eval(reference)
    row = {}
    for name in ARMS:
        logits = models[name](tokens)[:, -1, :]
        require(logits.shape == (1, 151936) and logits.dtype == mx.float16, "different vocabulary or dtype")
        kl, top1, nll = metrics(reference, logits, label)[0]
        require(name != "dense" or (kl == 0 and top1 == 1), "teacher failed self-comparison")
        best = mx.argmax(logits, axis=1).item()
        values = logits[0, 32:32 + size].tolist()
        require(np.isfinite(values).all() and top1 == (best == (row["dense"][2] if row else best)),
                "inconsistent prediction")
        row[name] = [kl, nll, best, values]
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "results", "datasets", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("split", choices=SPLITS)
    p.add_argument("--reuse", type=Path, help="verified train-only dense, refit and oqfit folders")
    args = p.parse_args()
    if args.out.exists():
        p.error("use a new output path")
    mx.set_cache_limit(1024**3)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        models, report = freeze(args.data, args.results, args.reuse, Path(tmp))
        rows = prompts(args.data / "qwen3-0.6b", args.datasets, args.split)
        report.update(split=args.split, source_sha256=SPLITS[args.split][0], template_sha256=TEMPLATE,
                      inputs_sha256=INPUTS[args.split], columns=COLS, rows=[],
                      code={f.name: digest(f) for f in (Path(__file__), Path(__file__).with_name("w8_choice_data.py"))})
        for meta, ids in rows:
            data = score(models, ids, *meta[-2:])
            report["rows"].append([meta, data])
        print(args.split, len(rows), {k: sum(np.argmax(values[k][3]) == meta[-1] for meta, values in report["rows"])
                                      for k in ARMS}, flush=True)
    with args.out.open("x") as f:
        json.dump(report, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
