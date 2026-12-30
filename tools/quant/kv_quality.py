#!/usr/bin/env python3
"""Score 8-bit KV against native KV on real text: the same tokens through the model in prefill chunks, with the
global layers' cache native, packed to 8 bits in every layer, and packed in all but the last (the engine's default).

usage: kv_quality.py MODEL PANEL.jsonl [--tokens 65536] [--chunk 2048] [--out FILE]
Per configuration: KL(native || configuration) over the full vocabulary, same top token, and perplexity of the text.
Run with the engine's Python and PYTHONPATH holding the engine and this directory's parent.
"""
import argparse
import json
import math
import os
import sys
import types

import mlx.core as mx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from context_depth_profile import Profile

KINDS = ("native", "affine8-all", "affine8-skiplast")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("panel")
    ap.add_argument("--tokens", type=int, default=65536)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.out and not os.path.isdir(os.path.dirname(args.out) or "."):
        ap.error(f"--out: the directory of {args.out} does not exist")
    profile = Profile(types.SimpleNamespace(model=args.model, format="affine8", chunk=args.chunk,
                                            capture="1,13,25,37,49", real_depths="", final_layer=False))
    lm = profile.lm
    from omlx.turboquant_kv import quantized_cache_class
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    texts = []
    with open(args.panel, encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            texts.append(json.loads(line)["text"])
    ids = []
    for text in texts:
        ids.extend(tokenizer.encode(text, add_special_tokens=False))
        if len(ids) > args.tokens:
            break
    while len(ids) <= args.tokens:  # a short panel repeats
        ids.extend(ids[: args.tokens + 1 - len(ids)])
    ids = ids[: args.tokens + 1]
    packed = quantized_cache_class("affine8")

    def make(kind):
        cache = lm.make_cache()
        full = [i for i, c in enumerate(cache) if isinstance(c, profile.vlm_cache.KVCache)]
        if kind != "native":
            for i in full[:-1] if kind == "affine8-skiplast" else full:
                cache[i] = packed.from_cache(cache[i], bits=8.0)
        return cache

    caches = {kind: make(kind) for kind in KINDS}
    total = {kind: {"kl": 0.0, "same": 0, "nll": 0.0} for kind in KINDS}
    chunks, positions = [], 0
    for start in range(0, args.tokens, args.chunk):
        end = min(start + args.chunk, args.tokens)
        x = mx.array(ids[start:end])[None]
        y = mx.array(ids[start + 1:end + 1])
        row = {"start": start}
        ref_lp = ref_top = None
        for kind in KINDS:
            out = lm(x, cache=caches[kind])
            logits = getattr(out, "logits", out)[0].astype(mx.float32)
            lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            nll = -mx.take_along_axis(lp, y[:, None], axis=-1).sum()
            top = mx.argmax(lp, axis=-1)
            if kind == "native":
                kl, same = mx.array(0.0), mx.array(lp.shape[0])
                mx.eval(lp, top)
                ref_lp, ref_top = lp, top
            else:
                kl = (mx.exp(ref_lp) * (ref_lp - lp)).sum()
                same = (top == ref_top).sum()
            mx.eval(nll, kl, same, [c.state for c in caches[kind]])
            count = lp.shape[0]
            total[kind]["kl"] += kl.item()
            total[kind]["same"] += int(same.item())
            total[kind]["nll"] += nll.item()
            row[kind] = {"kl": round(kl.item() / count, 6), "same": round(same.item() / count, 5),
                         "ppl": round(math.exp(nll.item() / count), 4)}
            del out, logits, lp, top
        positions += count
        chunks.append(row)
        print(json.dumps(row), flush=True)
    report = {"model": os.path.basename(args.model.rstrip("/")), "tokens": positions, "chunk": args.chunk,
              "summary": {kind: {"kl": round(total[kind]["kl"] / positions, 6),
                                 "same_top_token": round(total[kind]["same"] / positions, 5),
                                 "perplexity": round(math.exp(total[kind]["nll"] / positions), 4)} for kind in KINDS},
              "chunks": chunks}
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
