"""Train rank-16 PEFT adapters and a classification head on one CUDA GPU."""

import argparse
import json
from pathlib import Path
import random
import time

import torch

from drinkme.training import adapter, checkpoint
from drinkme.training.data import batch, read_rows
from drinkme.training.qwen import SOURCES, Classifier, Shards, download, load_base, tokenizer


def evaluate(model, rows, micro):
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for i in range(0, len(rows), micro):
            inputs = batch(rows[i:i + micro])
            logits = model(**inputs)["logits"]
            predictions.append(logits)
            targets.append(inputs["labels"])
    model.train()
    scores, labels = torch.cat(predictions), torch.cat(targets)
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite validation logits")
    counts = torch.zeros((scores.shape[1],) * 2, dtype=torch.long)
    for label, pred in zip(labels.tolist(), scores.argmax(-1).tolist(), strict=True):
        counts[label, pred] += 1
    denom = counts.sum(1) + counts.sum(0)
    return dict(accuracy=(counts.trace() / len(labels)).item(),
                macro_f1=(2 * counts.diag() / denom.clamp_min(1)).mean().item(),
                confusion=counts.tolist())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=SOURCES, required=True)
    p.add_argument("--profile", choices=["a100", "l4"], required=True)
    p.add_argument("--source", type=Path, help="Local drinkme pack or pinned original BF16 directory")
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--validation", type=Path)
    p.add_argument("--labels", type=Path, help="JSON list in class-ID order; defaults to 18 numbered classes")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--length", type=int, default=512)
    p.add_argument("--micro", type=int, default=1)
    p.add_argument("--accumulate", type=int, default=8)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--head-lr", type=float, default=5e-4)
    p.add_argument("--last-layers", type=int, help="Limit adapters to the last N blocks")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output directory")
    if min(args.micro, args.accumulate, args.epochs, args.rank) < 1 or not 1 <= args.length <= 2048:
        p.error("Expected positive training sizes and length <= 2048")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        p.error("Use a BF16-capable NVIDIA GPU")
    labels = json.loads(args.labels.read_bytes()) if args.labels else [str(i) for i in range(18)]
    if (not isinstance(labels, list) or len(labels) < 2 or not all(isinstance(x, str) and x for x in labels)
            or len(set(labels)) != len(labels)):
        p.error("Expected distinct class names in label order")
    root = args.source or download(args.model)
    tok = tokenizer(args.model, root)
    rows = read_rows(args.train, tok, args.length, len(labels))
    val = read_rows(args.validation, tok, args.length, len(labels)) if args.validation else []
    if not {tuple(x) for x, _ in rows}.isdisjoint({tuple(x) for x, _ in val}):
        p.error("Train and validation overlap after tokenization and truncation")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    print(f"Loading {SOURCES[args.model].repo} for {torch.cuda.get_device_name()}", flush=True)
    if (root / "drinkme.json").is_file():
        base = checkpoint.load(root, args.model, args.profile)
    else:
        base = load_base(Shards(args.model, root), args.profile)
    model = Classifier(base, rank=args.rank, labels=len(labels), last_layers=args.last_layers).train()
    trainable = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": trainable, "lr": args.lr},
                                   {"params": model.head.parameters(), "lr": args.head_lr}], fused=True)
    print(f"{sum(t.numel() for t in model.parameters() if t.requires_grad):,} trainable parameters", flush=True)
    history = []
    for epoch in range(args.epochs):
        rng.shuffle(rows)
        step_size = args.micro * args.accumulate
        t0 = time.perf_counter()
        for i in range(0, len(rows), step_size):
            samples = rows[i:i + step_size]
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.
            for j in range(0, len(samples), args.micro):
                items = samples[j:j + args.micro]
                output = model(**batch(items))
                loss = output["loss"] * (len(items) / len(samples))
                loss.backward()
                step_loss += loss.detach()
            torch.nn.utils.clip_grad_norm_(trainable + list(model.head.parameters()), 1., error_if_nonfinite=True)
            optimizer.step()
            print(f"epoch {epoch + 1}, rows {i + len(samples)}/{len(rows)}, loss {float(step_loss):.5f}", flush=True)
        elapsed = time.perf_counter() - t0
        row = dict(epoch=epoch + 1, seconds=elapsed, peak_gib=torch.cuda.max_memory_allocated() / 2**30)
        if val:
            row.update(evaluate(model, val, args.micro))
        history.append(row)
        print(json.dumps(row), flush=True)
    adapter.save(model, args.out, name=args.model, profile=args.profile, label_names=labels)
    (args.out / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
