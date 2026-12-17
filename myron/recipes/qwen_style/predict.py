"""Reload the complete trained classifier and label one raw text."""

import argparse
import json
from pathlib import Path

import torch

from myron.quant.affine import checkpoint
from myron.quant.affine.qwen import Shards, load_base, tokenizer
from . import adapter
from .data import batch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--length", type=int, default=512)
    args = parser.parse_args()
    if not args.text.strip() or not 1 <= args.length <= 2048:
        parser.error("Provide nonempty text and a length of 1 to 2048")
    config = json.loads((args.adapter / "style.json").read_bytes())
    name, profile = config["model"], config["profile"]
    ids = tokenizer(name, args.source).encode(args.text, add_special_tokens=False).ids[:args.length]
    if not ids:
        parser.error("No text tokens")
    if (args.source / "drinkme.json").is_file():
        base = checkpoint.load(args.source, name, profile)
    else:
        base = load_base(Shards(name, args.source), profile)
    model, labels = adapter.load(base, args.adapter, name=name, profile=profile)
    inputs = batch([(ids, 0)])
    del inputs["labels"]
    with torch.no_grad():
        scores = model(**inputs)["logits"][0].softmax(-1)
    print(json.dumps({"label": labels[scores.argmax().item()], "tokens": len(ids),
                      "probabilities": dict(zip(labels, scores.tolist(), strict=True))},
                     allow_nan=False, ensure_ascii=False))


if __name__ == "__main__":
    main()
