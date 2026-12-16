"""Evaluate gate-conditioned W8 up grids on disjoint Qwen3 validation windows."""

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from ablate_mlx_affine import dataset
from bench_mlx_affine import digest, load_model, logits, metrics
from bench_w8_refit import PINS, cache, oq, qwen3, tensor_hash, utils
from inspect_w8_starts import setup
from mlx.utils import tree_flatten
from mlx_lm.models.activations import swiglu
from report_w8 import SPLITS, require
from tokenizers import Tokenizer

from drinkme import mlx_affine, mlx_swiglu

KEYS = ("weight", "scales", "biases")
ARMS = ("dense", "oqfit", "refit", "conditional", "anchor", "concentrated")


def selected_layer(sweep, parent):
    require(sweep["parent_sha256"] == digest(parent), "training intervention changed parent")
    winners = []
    for arm in ("dense", "oqfit"):
        scores = {k: np.mean(v, axis=0)[0] for k, v in sweep["swaps"].items() if k.endswith("." + arm)}
        require(len(scores) == 84, "incomplete training sweep")
        winner = min(scores, key=scores.get)
        require(".up_proj." in winner, "winner is not an up projection")
        winners.append(int(winner.split(".")[0]))
    require(winners[0] == winners[1], "training controls disagree")
    return winners[0]


def capture(model, train, index):
    layer = model.model.layers[index].mlp
    projection = layer.gate_proj
    rows = []

    def record(x):
        gate = projection(x)
        rows.append((x, gate))
        return gate

    try:
        layer.gate_proj = record
        for ids in train:
            mx.eval(model.model(ids), rows[-1])
    finally:
        layer.gate_proj = projection
    require(len(rows) == len(train) == 8, "wrong number of MLP calls")
    return tuple(mx.concatenate(group, axis=0).reshape(2048, -1) for group in zip(*rows, strict=True))


def load_packs(root, packed, parent):
    """Reuse exact reloaded controls between interrupted diagnostics, never their logits."""
    tok = Tokenizer.from_file(str(root / "qwen3-0.6b/tokenizer.json"))
    for file, expected in parent["source"].items():
        if file != "wt2-test.parquet":
            require(digest(root / file) == expected, file)
    require(parent["pins"] == PINS ==
            {m.__name__.split(".")[-1]: digest(Path(m.__file__)) for m in (utils, cache, qwen3, oq)},
            "changed dependency")
    train, training = dataset(root, tok, "train", 8, 256)
    require(training == parent["train"], "training changed")
    models = {}
    for name in ARMS[:3]:
        folder = packed / name
        require(digest(folder / "model.safetensors") == parent["packs"][name]["weights_sha256"], name)
        models[name], _ = load_model(folder, strict=True)
        models[name].eval()
        require(tensor_hash(dict(tree_flatten(models[name].parameters()))) ==
                parent["packs"][name]["tensors_sha256"], f"{name} pack")
    return models, tok, train


def reload_pack(src, model, pack, folder, index):
    prefix = f"model.layers.{index}.mlp.up_proj."
    values = dict(tree_flatten(model.parameters()))
    rows = {prefix + k: v for k, v in zip(KEYS, pack, strict=True)}
    require(rows.keys() <= values.keys(), "unknown projection")
    values.update(rows)
    folder.mkdir()
    shutil.copyfile(src / "config.json", folder / "config.json")
    f = folder / "model.safetensors"
    mx.save_safetensors(str(f), values)
    loaded, _ = load_model(folder, strict=True)
    loaded.eval()
    actual = dict(tree_flatten(loaded.parameters()))
    require(actual.keys() == values.keys() and all(
        actual[k].dtype == v.dtype and actual[k].shape == v.shape
        and mx.array_equal(actual[k].view(mx.uint8), v.view(mx.uint8)).item() for k, v in values.items()),
        "changed parameters after reload")
    return loaded, {"weights_sha256": digest(f), "safetensors_bytes": f.stat().st_size,
                    "payload_bytes": sum(t.nbytes for t in actual.values()), "tensors_sha256": tensor_hash(actual)}


def fit(models, tmp, packed, x, g, index):
    base = models["refit"]
    dense = models["dense"].model.layers[index].mlp
    weight = dense.up_proj.weight
    original = tuple(base.model.layers[index].mlp.up_proj[k] for k in KEYS)
    h = mlx_swiglu.up_importance(x, g)
    concentrated = h.max(axis=1, keepdims=True) >= 0.99 * x.shape[1]
    target = swiglu(g, dense.up_proj(x)).astype(mx.float32)
    start = mx.arange(0, len(x), 256)
    pilot = x[start]
    ordinary = mx.square(x.astype(mx.float32)).sum(axis=0)
    ordinary /= ordinary.sum()
    sensitive = h / h.shape[1]
    error = mx.square(swiglu(g, base.model.layers[index].mlp.up_proj(x)).astype(mx.float32) - target)
    channel = int(mx.argmax(error[start].sum(axis=0)).item())
    axis = int(mx.argmax(sensitive[channel]).item())
    gated = mx.square(g[:, channel].astype(mx.float32) * mx.sigmoid(g[:, channel].astype(mx.float32)))
    observation = {
        "channel": channel, "axis": axis, "start_count": len(start),
        "input_mean_at_start": pilot[:, axis].astype(mx.float32).mean().item(),
        "gate_mean_at_start": g[start, channel].astype(mx.float32).mean().item(),
        "gate_energy_at_start": (gated[start].sum() / gated.sum()).item(),
        "ordinary_share": ordinary[axis].item(), "conditional_share": sensitive[channel, axis].item(),
        "concentrated_rows": int(concentrated.sum().item()),
        "input_sha256": tensor_hash({"inputs": x, "gate": g}), "importance_sha256": tensor_hash({"h": h}),
    }
    packs = {}
    for name in ("conditional", "anchor", "concentrated"):
        begin = time.perf_counter()
        if name != "concentrated":
            candidate = mlx_swiglu.refine_up8(weight, original, x, g, anchor=name == "anchor")
        else:
            candidate = tuple(mx.where(concentrated, a, b) for a, b in zip(candidate, original, strict=True))
        mx.eval(candidate)
        seconds = time.perf_counter() - begin
        model, info = reload_pack(packed / "refit", base, candidate, tmp / name, index)
        models[name] = model
        packs[name] = {**info, "extra_encode_s": seconds}
    diagnostics = {}
    for key, model in models.items():
        proj = model.model.layers[index].mlp.up_proj
        y = proj(x)
        diff = mx.square(swiglu(g, y).astype(mx.float32) - target)
        diag = {"start_sse": diff[start].sum().item(), "sse": diff.sum().item(),
                "up_mean_at_start": y[start, channel].astype(mx.float32).mean().item()}
        if key != "dense":
            pack = tuple(proj[k] for k in KEYS)
            r = mx.dequantize(*pack, group_size=64, bits=8)
            diag["decoded_value"] = r[channel, axis].item()
            diag["group_loss"] = (h * mx.square(r.astype(mx.float32) - weight.astype(mx.float32))).reshape(
                -1, 64).sum(axis=1)
        else:
            diag["decoded_value"] = weight[channel, axis].item()
        diagnostics[key] = diag
    reference = diagnostics["refit"]["group_loss"]
    for key, diag in diagnostics.items():
        if key != "dense":
            loss = diag.pop("group_loss")
            diag["groups_better"] = int((loss < reference).sum().item())
            diag["groups_worse"] = int((loss > reference).sum().item())
            require(mx.all(mx.isfinite(loss)).item() and (key == "oqfit" or diag["groups_worse"] == 0),
                    "conditional objective regression")
    return observation, packs, diagnostics


def evaluate(models, seqs):
    out = {phase: {name: [] for name in models} for phase in ("prefill", "first", "rest", "tail", "decode")}
    for single in (False, True):
        for ids in seqs:
            ref = logits(models["dense"], ids, single)
            mx.eval(ref)
            labels = ids[0, 193:] if single else ids[0, 1:]
            for name, model in models.items():
                rows = metrics(ref, logits(model, ids, single), labels)
                if name == "dense":
                    require((rows[:, 0] == 0).all() and (rows[:, 1] == 1).all(), "teacher self-check")
                for phase, values in ({"decode": rows} if single else {
                    "prefill": rows, "first": rows[:1], "rest": rows[1:], "tail": rows[192:],
                }).items():
                    out[phase][name].append(values.mean(axis=0).tolist())
    for mode, arms in out.items():
        print(mode, {k: np.mean(v, axis=0).tolist() for k, v in arms.items()}, flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "parent", "sweep", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--reuse", type=Path, help="directory containing the unchanged dense, refit and oqfit packs")
    args = p.parse_args()
    if args.out.exists():
        p.error("use a fresh output path")
    parent = json.loads(args.parent.read_bytes())
    require(parent["encoder"] == digest(Path(mlx_affine.__file__)) and parent["mlx"] == mx.__version__
            and parent["dtype"] == str(mx.float16) and parent["device"] == mx.device_info()["device_name"],
            "arithmetic mismatch")
    index = selected_layer(json.loads(args.sweep.read_bytes()), args.parent)
    mx.set_cache_limit(1024**3)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        tmp = Path(temp)
        if args.reuse:
            models, tok, train = load_packs(args.root, args.reuse, parent)
        else:
            models, tok, train, _, _ = setup(args.root, tmp, args.parent)
        x, g = capture(models["dense"], train, index)
        observation, packs, diagnostics = fit(models, tmp, args.reuse or tmp, x, g, index)
        print("training", observation, diagnostics, flush=True)
        # All arms and the trained layer are frozen before reading validation.
        require(digest(args.root / "wt2-validation.parquet") == SPLITS["validation"], "validation source")
        seqs, meta = dataset(args.root, tok, "validation", 32, 257)
        ids = [np.asarray(t[0, :256], dtype="<i4").tobytes() for t in (*train, *seqs)]
        require(len(set(ids)) == len(ids) and set(models) == set(ARMS), "missing or duplicated inputs")
        result = {"parent_sha256": digest(args.parent), "sweep_sha256": digest(args.sweep),
                  "source_sha256": digest(Path(mlx_swiglu.__file__)), "layer": index,
                  "observation": observation, "packs": packs, "diagnostics": diagnostics,
                  "columns": parent["columns"], "validation": {**meta, "source_sha256": SPLITS["validation"],
                  "rows_sha256": hashlib.sha256(b"".join(ids[8:])).hexdigest()}, "results": evaluate(models, seqs)}
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
