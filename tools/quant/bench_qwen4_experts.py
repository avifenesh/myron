"""Compare packed W8 decoders on Qwen4 BF16 expert banks at frozen oQ4e routes."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from statistics import median
import time

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.switch_layers import SwitchGLU
import numpy as np

from drinkme.mlx_affine import quantize_affine8


SHARD_SHA = "29ff0d4b9865f8f3eb8f9b880838d694784f2d30e073ce9778db59d221be74bb"
ARMS = ("bf16", "stock64", "assign64", "grid64", "stock128", "grid128", "mxfp8")
PROJS = ("gate_proj", "up_proj", "down_proj")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while piece := f.read(2**20):
            h.update(piece)
    return h.hexdigest()


def make_bank(source, arm, importance=None):
    bank = SwitchGLU(2048, 512, 256)
    for proj in PROJS:
        bank[proj].weight = source[proj]
    if arm != "bf16":
        mode = "mxfp8" if arm == "mxfp8" else "affine"
        g = 32 if arm == "mxfp8" else (128 if arm.endswith("128") else 64)
        for proj in PROJS:
            q = bank[proj].to_quantized(group_size=g, bits=8, mode=mode)
            if arm.startswith(("grid", "assign", "moment", "refit")):
                weights = importance[proj] if arm.startswith(("moment", "refit")) else None
                q.weight, q.scales, q.biases = quantize_affine8(
                    source[proj], g, search=not arm.startswith("assign"), importance=weights,
                    refit=arm.startswith("refit"))
            elif arm == "oqfit64":
                from omlx.oq import _weighted_affine_quantize
                parts = []
                # Two experts per chunk to match the 2**21-weight MLX limit.
                for i in range(0, len(source[proj]), 2):
                    parts.append(_weighted_affine_quantize(
                        source[proj][i:i+2], g, 8, importance[proj][i:i+2]))
                q.weight, q.scales, q.biases = (mx.concatenate(block) for block in zip(*parts, strict=True))
            mx.eval(q.parameters())
            bank[proj] = q
    bank.eval()
    mx.eval(bank.parameters())
    return bank


def expert_moments(bank, x, idx, prior=16):
    """Diagonal input moments on routed rows, shrunk on experts with little support."""
    # Down inputs depend on both the gate and the up projection. Capture them
    # in gather order, paired with the actual (possibly sorted) expert IDs.
    down = bank.down_proj
    captured = []

    def tap(values, indices, **kwargs):
        captured.append((values.reshape(-1, 512), indices.flatten()))
        return down(values, indices, **kwargs)

    bank.down_proj = tap
    try:
        bank(x, idx)
    finally:
        bank.down_proj = down
    ((z, z_idx),) = captured
    flat = idx.flatten()
    ids = np.array(flat)
    count = np.bincount(ids, minlength=256)
    if count.shape != (256,) or not np.array_equal(np.sort(ids), np.sort(np.array(z_idx))):
        raise ValueError("wrong expert order or coverage in the down projection")

    def shrink(values, experts, fallback):
        # Accumulate rows in a fixed order. Metal scatter-add uses unordered
        # floating-point atomics, which can perturb a close grid decision.
        values = np.array(values.astype(mx.float32))
        ids = np.array(experts)
        sums = np.zeros((256, values.shape[-1]), dtype=np.float64)
        np.add.at(sums, ids, np.square(values))
        mean = sums / np.maximum(sums.mean(axis=1, keepdims=True), 1e-30)
        weights = (count[:, None] * mean + prior * fallback) / (count[:, None] + prior)
        return mx.array(weights.astype(np.float32))

    inputs = x.reshape(-1, 2048).astype(mx.float32)
    global_x = np.array(mx.square(inputs).mean(axis=0))
    global_x /= max(float(global_x.mean()), 1e-30)
    gu = shrink(mx.repeat(inputs, idx.shape[-1], axis=0), flat, global_x)
    # Hidden channels of different experts share no coordinate system.
    d = shrink(z, z_idx, 1.0)
    return dict(gate_proj=gu, up_proj=gu, down_proj=d), dict(
        assignments=int(count.sum()), seen=int((count > 0).sum()), prior=prior,
        counts=count.tolist(), moments_sha256=hashlib.sha256(
            np.array(gu).tobytes() + np.array(d).tobytes()).hexdigest())


def inputs(root, manifest, layer, tag):
    path = root / f"{tag}.safetensors"
    if sha(path) != next(r["capture_sha256"] for r in manifest["windows"] if r["split"] == tag):
        raise ValueError("capture digest mismatch")
    data = mx.load(str(path))
    return tuple(data[f"l{layer}.{name}"] for name in ("x", "idx", "w"))


def forward(bank, x, idx, w):
    y = bank(x, idx)
    return (y.astype(mx.float32) * w[..., None]).sum(axis=-2)


def evaluate(bank, rows):
    out = []
    for i in range(len(rows[0])):
        y = forward(bank, *(v[i:i+1] for v in rows))
        mx.eval(y)
        out.append(y)
    return mx.concatenate(out)


def measure(bank, rows, n):
    args = [a[:1, :n] for a in rows]
    mx.eval(args)
    mx.eval(forward(bank, *args))
    count = 25 if n == 1 else 4
    start = time.perf_counter_ns()
    for _ in range(count):
        mx.eval(forward(bank, *args))
    return (time.perf_counter_ns() - start) / (count * 1e6)


def test_layer(weights, layer, manifest, args):
    key = f"model.language_model.layers.{layer}.mlp.experts."
    gu = weights[key + "gate_up_proj"]
    src = dict(gate_proj=mx.contiguous(gu[:, :512]), up_proj=mx.contiguous(gu[:, 512:]),
               down_proj=weights[key + "down_proj"])
    if not all(x.dtype == mx.bfloat16 for x in src.values()):
        raise ValueError("expected original BF16")
    mx.eval(src)
    captures = {tag: inputs(args.routes, manifest, layer, tag) for tag in ("train", "validation", "test")}
    counts = np.bincount(np.array(captures["train"][1]).ravel(), minlength=256)
    selected = np.argsort(-counts, kind="stable")[:4].tolist()
    seen = {tag: len(np.unique(np.array(row[1]))) for tag, row in captures.items()}
    banks, result, references = {}, {}, {}
    for arm in ARMS:
        start = time.perf_counter()
        bank = make_bank(src, arm)
        seconds = time.perf_counter() - start
        size = sum(a.nbytes for _, a in tree_flatten(bank.parameters()))
        result[arm] = dict(payload_bytes=size, bpw=8 * size / (256 * 2048 * 512 * 3), encode_s=seconds,
                           one_ms=[], block_ms=[])
        if arm != "bf16":
            fixture = {k: v[mx.array(selected)] for k, v in tree_flatten(bank.parameters())}
            path = args.out / f"l{layer}-{arm}.safetensors"
            mx.save_safetensors(str(path), fixture)
            result[arm]["sample_sha256"] = sha(path)
        for split in ("validation", "test"):
            y = evaluate(bank, captures[split])
            if arm == "bf16":
                references[split] = y
            ref = references[split]
            num = np.array(mx.sum(mx.square(y - ref), axis=(1, 2))).astype(np.float64)
            den = np.array(mx.sum(mx.square(ref), axis=(1, 2))).astype(np.float64)
            if not np.all(np.isfinite(num)) or np.min(den) <= 0:
                raise ValueError("invalid output")
            result[arm][split] = dict(nmse=num.sum()/den.sum(), sse=num.tolist(), energy=den.tolist())
        print(layer, arm, "bytes", size, "encode", round(seconds, 3), "test",
              result[arm]["test"]["nmse"], "peak", mx.get_peak_memory(), flush=True)
        banks[arm] = bank
        mx.clear_cache()
    for i in range(3):
        for order in (ARMS, ARMS[::-1]):
            rows = [a[i:i+1] for a in captures["test"]]
            for arm in order:
                for n, key in ((1, "one_ms"), (256, "block_ms")):
                    result[arm][key].append(measure(banks[arm], rows, n))
    for arm, item in result.items():
        print(layer, arm, "median ms", median(item["one_ms"]), median(item["block_ms"]), flush=True)
    return dict(arms=result, seen=seen, cpu_experts=selected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shard", type=Path)
    p.add_argument("routes", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if sha(args.shard) != SHARD_SHA:
        raise ValueError("Qwen4 BF16 source digest mismatch")
    args.out.mkdir(parents=True, exist_ok=False)
    mx.set_cache_limit(1024**3)
    weights = mx.load(str(args.shard))
    manifest = json.loads((args.routes / "manifest.json").read_bytes())
    report = dict(shard_sha256=SHARD_SHA, revision="c93e56b88723044caa5fb44d752795e41f7a0cc8",
                  routes=manifest, model="Qwen/Qwen4-35B-A3B", layers={})
    for layer in (11, 12):
        report["layers"][str(layer)] = test_layer(weights, layer, manifest, args)
        gc.collect()
        mx.clear_cache()
        (args.out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
