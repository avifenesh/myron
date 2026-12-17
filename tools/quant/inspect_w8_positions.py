"""Locate the FP16 prefill gap by context length and Qwen3 projection family."""

import argparse
import json
import tempfile
from itertools import pairwise
from pathlib import Path

import mlx.core as mx
import numpy as np
from ablate_mlx_affine import TRAIN, dataset, make_control, moments, substitute
from bench_mlx_affine import SOURCES, build, digest, load_model, logits, metrics
from bench_w8_refit import PINS, cache, oq, qwen3, tensor_hash, utils
from mlx.utils import tree_flatten
from report_w8 import require
from tokenizers import Tokenizer

from drinkme import mlx_affine

EDGES = (0, 1, 2, 4, 8, 16, 32, 64, 128, 192, 256)
REGIONS = ("tied", "self_attn", "mlp")


def run(root, tmp, receipt):
    base = json.loads(receipt.read_bytes())
    hashes = {**SOURCES, "wt2-train.parquet": TRAIN}
    require(base["source"] == hashes and all(digest(root / k) == h for k, h in hashes.items()), "source")
    require(base["dtype"] == str(mx.float16) and base["mlx"] == mx.__version__
            and base["device"] == mx.device_info()["device_name"], "arithmetic")
    pins = {m.__name__.split(".")[-1]: digest(Path(m.__file__)) for m in (utils, cache, qwen3, oq)}
    require(pins == PINS == base["pins"] and digest(Path(mlx_affine.__file__)) == base["encoder"], "code")
    src = root / "qwen3-0.6b"
    tok = Tokenizer.from_file(str(src / "tokenizer.json"))
    train, train_info = dataset(root, tok, "train", 8, 256)
    test, test_info = dataset(root, tok, "test", 32, 257)
    require(train_info == base["train"] and test_info == base["test"], "windows")
    dense, _ = build(src, tmp / "dense", mx.float16, "dense")
    diag = moments(dense, train)
    require(tensor_hash(diag) == base["moments_sha256"], "moments")
    models = {"dense": dense}
    for k in ("oqfit", "refit"):
        models[k], _ = make_control(src, dense, diag, k, tmp / k)
    for name, model in models.items():
        require(tensor_hash(dict(tree_flatten(model.parameters()))) == base["packs"][name]["tensors_sha256"],
                f"changed tensors: {name}")
    # Replace exactly one family, in each direction. These interventions are
    # diagnostics on the same packed tensors, not additional fitted weights.
    for incumbent, other in (("oqfit", "refit"), ("refit", "oqfit")):
        for part in REGIONS:
            model, _ = load_model(tmp / incumbent, strict=True)
            models[f"{incumbent}.swap_{part}"] = substitute(model, models[other], part)
    by_window = {k: [] for k in models}
    for i, ids in enumerate(test):
        ref = logits(dense, ids, False)
        mx.eval(ref)
        for name, model in models.items():
            rows = metrics(ref, logits(model, ids, False), ids[0, 1:])
            if name in base["packs"]:
                for phase, part in (("prefill", rows), ("tail", rows[192:])):
                    require(part.mean(axis=0).tolist() == base["results"][phase][name][i],
                            f"unreproduced {phase} {name} {i}")
            by_window[name].append([rows[a:b].mean(axis=0).tolist() for a, b in pairwise(EDGES)])
    for name, data in by_window.items():
        print(name, np.asarray(data).mean(axis=0)[:, 0], flush=True)
    return {"parent_sha256": digest(receipt), "edges": EDGES, "columns": base["columns"], "rows": by_window}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "receipt", "out"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error("use a fresh output path")
    mx.set_cache_limit(1024**3)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        report = run(args.root, Path(tmp), args.receipt)
    with args.out.open("x") as out:
        json.dump(report, out, allow_nan=False, separators=(",", ":"))
        out.write("\n")


if __name__ == "__main__":
    main()
