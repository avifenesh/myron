"""Reload the complete trained classifier and label one raw text."""

import argparse
import json
from pathlib import Path

import torch

from myron.quant.affine import checkpoint
from myron.quant.affine.qwen import Shards, load_base, tokenizer
from . import adapter
from .data import batch


def trained_length(adapter_dir: Path, config: dict) -> int | None:
    """The token length used at train time: style.json, or the run's history.json for older adapters."""
    if "length" in config:
        return int(config["length"])
    history = adapter_dir.parent / "history.json"
    if history.is_file():
        value = json.loads(history.read_bytes()).get("length")
        return None if value is None else int(value)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--length", type=int, default=None,
                        help="Token length to truncate to; defaults to the length the classifier was trained with")
    args = parser.parse_args()
    config = json.loads((args.adapter / "style.json").read_bytes())
    length = args.length if args.length is not None else trained_length(args.adapter, config)
    if length is None:
        parser.error(f"{args.adapter} records no trained length (style.json or ../history.json); pass --length")
    if not args.text.strip() or not 1 <= length <= 2048:
        parser.error("Provide nonempty text and a length of 1 to 2048")
    name, profile = config["model"], config["profile"]
    ids = tokenizer(name, args.source).encode(args.text, add_special_tokens=False).ids[:length]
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
