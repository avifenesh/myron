"""Intervene on FP16 Qwen3 MLP projections at fresh, training-only window starts."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
import pyarrow.parquet as pq
from ablate_mlx_affine import TRAIN, dataset, make_control, moments
from bench_mlx_affine import SOURCES, build, digest, metrics
from bench_w8_refit import PINS, cache, oq, qwen3, tensor_hash, utils
from mlx.utils import tree_flatten
from report_w8 import require
from tokenizers import Tokenizer

from drinkme import mlx_affine

PROJS = ("gate_proj", "up_proj", "down_proj")


def starts(root, tok, calibration):
    corpus = pq.read_table(root / "wt2-train.parquet")["text"].to_pylist()
    ids = np.asarray(tok.encode("\n\n".join(corpus), add_special_tokens=False).ids, dtype="<i4")
    require(hashlib.sha256(ids.tobytes()).hexdigest() == calibration["ids_sha256"], "training tokens")
    offsets = np.arange(64, dtype=int) * (len(ids) // 64) + len(ids) // 128
    require(min(abs(int(i) - j) for i in offsets for j in calibration["offsets"]) > 256, "overlap")
    seqs = ids[offsets[:, None] + np.arange(2)]
    return mx.array(seqs[:, :1]), mx.array(seqs[:, 1]), {
        "offsets": offsets.tolist(), "rows_sha256": hashlib.sha256(seqs.tobytes()).hexdigest(),
        "distinct_inputs": len(set(seqs[:, 0].tolist())),
    }


def setup(root, tmp, receipt):
    parent = json.loads(receipt.read_bytes())
    for name, h in {**SOURCES, "wt2-train.parquet": TRAIN}.items():
        if name != "wt2-test.parquet":
            require(digest(root / name) == parent["source"][name] == h, name)
    require(parent["dtype"] == str(mx.float16) and parent["device"] == mx.device_info()["device_name"]
            and parent["mlx"] == mx.__version__, "arithmetic")
    require(digest(Path(mlx_affine.__file__)) == parent["encoder"] and parent["pins"] == PINS ==
            {m.__name__.split(".")[-1]: digest(Path(m.__file__)) for m in (utils, cache, qwen3, oq)}, "code")
    src = root / "qwen3-0.6b"
    tok = Tokenizer.from_file(str(src / "tokenizer.json"))
    train, train_meta = dataset(root, tok, "train", 8, 256)
    require(train_meta == parent["train"], "calibration rows")
    dense, _ = build(src, tmp / "dense", mx.float16, "dense")
    diag = moments(dense, train)
    require(tensor_hash(diag) == parent["moments_sha256"], "calibration moments")
    models = {"dense": dense}
    for k in ("oqfit", "refit"):
        models[k], _ = make_control(src, dense, diag, k, tmp / k)
    for k, model in models.items():
        require(tensor_hash(dict(tree_flatten(model.parameters()))) == parent["packs"][k]["tensors_sha256"],
                f"packed weights: {k}")
    return models, tok, train, diag, train_meta


def run(root, tmp, receipt):
    models, tok, _, _, train_meta = setup(root, tmp, receipt)
    ids, labels, rows = starts(root, tok, train_meta)
    x = models["refit"]
    ref = models["dense"](ids)[:, 0]
    mx.eval(ref)

    def measure(model):
        return metrics(ref, model(ids)[:, 0], labels).tolist()

    controls = {k: measure(model) for k, model in models.items()}
    require(all(r[0] == 0 and r[1] == 1 for r in controls["dense"]), "teacher")
    swaps = {}
    for i, layer in enumerate(x.model.layers):
        for proj in PROJS:
            original = layer.mlp[proj]
            try:
                for src in ("dense", "oqfit"):
                    layer.mlp[proj] = models[src].model.layers[i].mlp[proj]
                    swaps[f"{i}.{proj}.{src}"] = measure(x)
            finally:
                layer.mlp[proj] = original
    require(measure(x) == controls["refit"], "mutation across arms")
    for src in ("dense", "oqfit"):
        ordered = sorted((float(np.mean(v, axis=0)[0]), k) for k, v in swaps.items() if k.endswith(src))
        print(src, ordered[:6], "largest", ordered[-3:])
    print("controls", {k: np.mean(v, axis=0) for k, v in controls.items()})
    return {"parent_sha256": digest(receipt), "rows": rows, "columns": ["kl", "top1", "nll"],
            "controls": controls, "swaps": swaps}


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
