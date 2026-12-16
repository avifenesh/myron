"""Collect routed layer inputs on an oQ4e prefix, without running any checkpoint Python."""

import argparse
import hashlib
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models import qwen4_exp as q4
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.utils import load_model
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer


class CheckScale(q4.Model):
    def sanitize(self, weights):
        key = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
        scale = weights.pop(key)
        if scale.shape != (1,) or scale.dtype != mx.bfloat16 or scale.item() != 1.0:
            raise ValueError("Only the identity n-gram multiplier may be elided")
        return super().sanitize(weights)


def load(root):
    mx.set_cache_limit(1024**3)
    model, config = load_model(root, strict=True, lazy=True, get_model_classes=lambda config: (CheckScale, q4.ModelArgs))
    model.eval()
    if config["model_type"] != "qwen4_moe" or len(model.layers) != 40:
        raise ValueError("unexpected source model")
    size = sum(a.nbytes for _, a in tree_flatten(model.parameters()))
    print("Strict text load, identity PLE scale, parameters (bytes)", size, flush=True)
    return model, size


def windows(base, split, tokenizer, count, length):
    path = base / f"wt2-{split}.parquet"
    rows = pq.read_table(path)["text"].to_pylist()
    ids = tokenizer.encode("\n\n".join(rows), add_special_tokens=False).ids
    if len(ids) < count * length:
        raise ValueError("not enough tokens")
    starts = np.linspace(0, len(ids) - length, count, dtype=int)
    seqs = np.asarray([ids[p:p+length] for p in starts], dtype="<i4")
    return seqs, dict(split=split, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                      offsets=starts.tolist(), tokens_sha256=hashlib.sha256(seqs.tobytes()).hexdigest())


class Tap(nn.Module):
    def __init__(self, mlp, sink):
        super().__init__()
        self.mlp = mlp
        self._sink = sink

    def __call__(self, x):
        scores = self.mlp.gate(x.astype(mx.float32))
        idx = mx.argpartition(-scores, 7, axis=-1)[..., :8]
        w = mx.softmax(mx.take_along_axis(scores, idx, axis=-1), axis=-1)
        self._sink.append((x, idx, w))
        return self.mlp(x)


def capture(model, seqs):
    captures = {layer: [] for layer in (11, 12)}
    for i, sink in captures.items():
        model.layers[i].mlp = Tap(model.layers[i].mlp, sink)
    try:
        for seq in seqs:
            ids = mx.array(seq[None])
            h = model.model.embed_tokens(ids)
            mask, conv_mask = create_attention_mask(h), create_ssm_mask(h, cache=None)
            h = mx.tile(h, (1, 1, model.model.hc))
            for layer in model.layers[:13]:
                h = layer(h, mask=mask, conv_mask=conv_mask, cache=None, ids=ids)
            mx.eval(h, captures[11][-1], captures[12][-1])
    finally:
        for i in captures:
            model.layers[i].mlp = model.layers[i].mlp.mlp
    out = {}
    for layer, sink in captures.items():
        for name, xs in zip(("x", "idx", "w"), zip(*sink), strict=True):
            a = mx.concatenate(xs)
            if not mx.all(mx.isfinite(a)).item():
                raise ValueError("nonfinite activation")
            out[f"l{layer}.{name}"] = a
        idx, w = out[f"l{layer}.idx"], out[f"l{layer}.w"]
        if mx.max(mx.abs(w.sum(axis=-1) - 1)).item() > 1e-5:
            raise ValueError("non-normalized route mass")
        print(layer, out[f"l{layer}.x"].shape, out[f"l{layer}.x"].dtype,
              "experts hit", len(np.unique(np.array(idx))), "peak", mx.get_peak_memory(), flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
              (args.tokenizer, args.checkpoint / "config.json", args.checkpoint / "model.safetensors.index.json",
               Path(q4.__file__))}
    if hashes["tokenizer.json"] != "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e":
        raise ValueError("expected pinned compatibility tokenizer")
    model, size = load(args.checkpoint)
    report = dict(prefix="Qwen4-35B-A3B-oQ4e-mtp text-only", source=hashes, loaded_text_bytes=size,
                  device=mx.device_info()["device_name"], mlx=mx.__version__, windows=[])
    seen = set()
    for split, count in (("train", 8), ("validation", 8), ("test", 16)):
        seqs, meta = windows(args.data, split, tokenizer, count, 256)
        for row in seqs:
            if row.tobytes() in seen:
                raise ValueError("overlapping full token window")
            seen.add(row.tobytes())
        arrays = capture(model, seqs)
        path = args.out / (split + ".safetensors")
        mx.save_safetensors(str(path), arrays)
        meta["capture_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        report["windows"].append(meta)
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
