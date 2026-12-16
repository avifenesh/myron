"""Separate top-8 changes from weight reconstruction and packed arithmetic on Qwen4.

The locked arms are interventions on a known BF16 trajectory, not deployable
encoders. Every arm still propagates its own four-stream residual and KV state.
"""
from __future__ import annotations

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

import mlx.core as mx
from mlx_lm.models.switch_layers import SwitchGLU
import numpy as np

import bench_qwen4_stream as stream
from bench_qwen4_stream import (PROJS, TEXT, Source, Tokenizer, advance, check, finish, gather_ple,
                                history_digest, loaded, packed_bank, q4, save_json, save_state, sha, windows)
from drinkme import mlx_affine


PARENT = "63dc0974ae8f9d2716d94f15270331fb572be8dc01a86c8e402cd0dda92f2ba4"
PACKS = ("stock64", "assign64", "grid64")
STEPS = ("live", "ids", "weights", "expanded", "expanded_ids")
ARMS = ["bf16"] + [f"{pack}.{step}" for pack in PACKS for step in STEPS]


class FixedSupport:
    """The original router softmax, evaluated on a supplied set of expert IDs."""
    def __init__(self, module, references, freeze_weights=False):
        self.module = module
        self.references = iter(references)
        self.freeze_weights = freeze_weights

    def __call__(self, x):
        ref, idx = next(self.references)
        check(ref.shape == x.shape and x.dtype == ref.dtype, "reference chunk mismatch")
        m = self.module
        logits = m.gate((ref if self.freeze_weights else x).astype(mx.float32))
        w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
        y = (self.switch_mlp(x, idx) * w[..., None]).sum(axis=-2).astype(x.dtype)
        return y + mx.sigmoid(m.shared_expert_gate(x)) * m.shared_expert(x)


def intervene(layer, inputs, ids, cached, bank, references, freeze_weights):
    original = layer.mlp
    layer.mlp = fixed = FixedSupport(original, references, freeze_weights)
    try:
        out = advance(layer, inputs, ids, cached, bank)
        check(next(fixed.references, None) is None, "unused reference chunks")
        return out
    finally:
        layer.mlp = original


def expand(bank):
    """Read the identical reloaded pack, then run the BF16 gather_mm path."""
    dense = SwitchGLU(2048, 512, 256)
    for proj in PROJS:
        p = bank[proj]
        check(p.bits == 8 and p.group_size == 64 and p.mode == "affine", "unexpected codec")
        dense[proj].weight = mx.dequantize(p.weight, p.scales, p.biases, group_size=64, bits=8)
        check(dense[proj].weight.dtype == mx.bfloat16, "wrong expanded dtype")
    dense.eval()
    mx.eval(dense.parameters())
    return dense


def ratio(reference, value):
    x = reference.astype(mx.float32)
    y = value.astype(mx.float32)
    error = mx.square(y - x).sum(axis=-1).sum()
    energy = mx.square(x).sum(axis=-1).sum()
    mx.eval(error, energy)
    check(energy.item() > 0 and mx.isfinite(error).item(), "invalid residual energy")
    return error.item() / energy.item()


def signature(choices):
    return sha256(np.array(choices).astype("<u4").tobytes()).hexdigest()


def layer_step(src, model, states, seqs, out, parent):
    i = parent["index"]
    layer = model.layers[i]
    raw = src.take(TEXT + f"layers.{i}.")
    if layer.ple is not None:
        mapped = gather_ple(src, layer.ple.ple_embedding, seqs[:, :-1], raw)
        check(mapped["addressed_shards"] == 128, "PLE coverage")
    loaded(layer, model.sanitize(raw), f"model.layers.{i}.")
    dense = layer.mlp.switch_mlp
    source = {name: mx.contiguous(dense[name].weight) for name in PROJS}
    mx.eval(source)
    ids = mx.array(seqs[:, :-1])
    step = dict(index=i, packs={}, modes={})
    if layer.ple is not None:
        step["ple"] = mapped
    references = {}
    for mode in ("prefill", "decode"):
        cache = mode == "decode"
        x = states[f"bf16.{mode}"]
        calls = []
        y, choices = advance(layer, x, ids, cache, dense, calls)
        check(len(calls) == (8 * 65 if cache else 16), "wrong dense call order")
        replay, same = intervene(layer, x, ids, cache, dense, calls, True)
        check(mx.array_equal(y, replay).item() and mx.array_equal(choices, same).item(),
              "BF16 forced-route control diverged")
        references[mode] = calls, choices
        states[f"bf16.{mode}"] = y
        trace = signature(choices[:, 192:] if cache else choices)
        check(trace == parent["bf16"][mode]["route_sha256"], "dense trace changed")
        step["modes"][mode] = {"bf16": dict(route_sha256=trace, residual_nmse=0.)}
        del replay, same, x, y
    for pack in PACKS:
        bank, meta = packed_bank(source, pack, out)
        for field in ("payload", "file_bytes", "sha256"):
            check(meta[field] == parent[pack][field], f"{i} {pack} changed {field}")
        step["packs"][pack] = meta
        expanded = expand(bank)
        for mode, (calls, choices) in references.items():
            cache = mode == "decode"
            start = 192 if cache else 0
            for label in STEPS:
                key = f"{pack}.{label}"
                x = states[f"{key}.{mode}"]
                weights = expanded if label.startswith("expanded") else bank
                if label in ("ids", "weights", "expanded_ids"):
                    y, idx = intervene(layer, x, ids, cache, weights, calls, label == "weights")
                    check(mx.array_equal(idx, choices).item(), "forced routes changed")
                else:
                    y, idx = advance(layer, x, ids, cache, weights)
                trace = signature(idx[:, start:])
                if label == "live":
                    check(trace == parent[pack][mode]["route_sha256"], f"{i} {key} {mode} trace changed")
                if i == 0 and label in ("ids", "weights", "expanded_ids"):
                    control = "expanded" if label.startswith("expanded") else "live"
                    check(mx.array_equal(y, states[f"{pack}.{control}.{mode}"]).item(),
                          "first-layer intervention should be a no-op")
                states[f"{key}.{mode}"] = y
                d = states[f"bf16.{mode}"][:, start:]
                same = mx.all(idx[:, start:] == choices[:, start:], axis=-1)
                step["modes"][mode][key] = dict(route_sha256=trace, same_set=int(same.sum().item()),
                                               residual_nmse=ratio(d, y[:, start:]))
                del x, y, idx
        layer.mlp.switch_mlp = dense
        del expanded, bank
    model.layers[i] = None
    return step


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "tokenizer", "data", "parent", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", type=int, choices=range(1, 41))
    p.add_argument("--yield-to-waiters", action="store_true")
    args = p.parse_args()
    start = time.monotonic()
    check(sha(args.parent) == PARENT, "expected the original 40-layer comparison")
    prior = json.loads(args.parent.read_bytes())
    base = prior["identity"]
    check(sha(args.tokenizer) == base["tokenizer"], "wrong tokenizer")
    check(base["mlx"] == mx.__version__ and base["device"] == mx.device_info()["device_name"],
          "changed arithmetic or device")
    token, args.windows, args.cached, args.arms = Tokenizer.from_file(str(args.tokenizer)), 16, 8, ARMS
    seqs, provenance = windows(args.data, "test", token, args.windows, 257)
    check(provenance == base["inputs"], "unexpected test rows")
    for file in (Path(stream.__file__), Path(mlx_affine.__file__), *(
            Path(__file__).with_name(n) for n in ("bench_qwen4_experts.py", "capture_qwen4_mlx.py")), *(
            Path(q4.__file__).with_name(n + ".py") for n in
            ("qwen4_exp", "base", "switch_layers", "gated_delta", "cache", "activations"))):
        check(sha(file) == base["source"][file.name], f"changed dependency {file.name}")
    ident = dict(parent_sha256=PARENT, ablation_sha256=sha(Path(__file__)), arms=ARMS,
                 inputs=provenance, cached_windows=args.cached, device=base["device"], mlx=base["mlx"],
                 columns=base["columns"], vocab=base["vocab"], revision=base["revision"])
    check(not (args.out / "results.json").exists() and args.out.exists() == args.resume, "bad resume")
    args.out.mkdir(parents=True, exist_ok=args.resume)
    mx.set_memory_limit(18 * 2**30)
    mx.set_cache_limit(2**30)
    src = Source(args.root)
    model = q4.Model(q4.ModelArgs.from_dict(src.cfg))
    model.eval()
    embed = src.take(TEXT + "embed_tokens.")
    if args.resume:
        report = json.loads((args.out / "progress.json").read_bytes())
        check(report["identity"] == ident, "resume signature changed")
        n = len(report["layers"])
        check(n <= 40 and [x["index"] for x in report["layers"]] == list(range(n)), "layer gap")
        file = args.out / f"state-{n:02d}.safetensors"
        check(sha(file) == report["state_sha256"], "state changed")
        states, info = mx.load(str(file), return_metadata=True)
        check(info["history_sha256"] == history_digest(report), "history changed")
        names = {f"{arm}.{mode}": count for mode, count in (("prefill", 16), ("decode", 8)) for arm in ARMS}
        check(names.keys() == states.keys() and all(v.shape == (names[k], 256, 8192) and v.dtype == mx.bfloat16
                                                   for k, v in states.items()), "invalid state")
        mx.eval(states)
        for i in range(n):
            src.take(TEXT + f"layers.{i}.", skip_load=True)
            model.layers[i] = None
    else:
        report = dict(identity=ident, layers=[])
        emb = loaded(model.model.embed_tokens, model.sanitize(embed), "model.embed_tokens.")
        h = mx.tile(emb(mx.array(seqs[:, :-1])), (1, 1, model.model.hc))
        mx.eval(h)
        states = {f"{arm}.{mode}": h[:count] for mode, count in (("prefill", 16), ("decode", 8)) for arm in ARMS}
        save_state(args.out, states, report)
        del emb, h
    del embed
    model.model.embed_tokens = None
    for i in range(len(report["layers"]), 40):
        t = time.monotonic()
        row = layer_step(src, model, states, seqs, args.out, prior["layers"][i])
        row.update(peak=mx.get_peak_memory(), seconds=time.monotonic() - t)
        report["layers"].append(row)
        save_state(args.out, states, report)
        print(i, round(row["seconds"], 2), "s", row["peak"], "bytes", flush=True)
        gc.collect()
        mx.clear_cache()
        if args.stop_after == i + 1:
            return
        if args.yield_to_waiters and (time.monotonic() - start > 1440 or
                                      subprocess.run(["gpulock", "waiting"]).returncode == 0):
            raise SystemExit(75)
    report["results"] = finish(src, model, states, seqs, args)
    for mode, scores in report["results"].items():
        for key in ("bf16", *PACKS):
            name = key if key == "bf16" else f"{key}.live"
            check(scores[name] == prior["results"][mode][key], f"failed to reproduce {mode} {key}")
    report["text_tensors"] = len(src.used)
    save_json(args.out / "results.json", report)


if __name__ == "__main__":
    main()
