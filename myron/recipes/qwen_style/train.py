"""Train rank-16 PEFT adapters and a classification head on one CUDA GPU."""

import argparse
from dataclasses import asdict
import hashlib
import json
from math import ceil, isfinite
import os
from pathlib import Path
import random

import torch

from myron.backends.torch_cuda.runner import CudaEngineRunner, TorchTrainState
from myron.protocol import ParityReport, RunConfig, SliceMetric
from .data import batch, check_splits, read_rows
from .model import Classifier, configure_attention


@torch.no_grad()
def scores_for(model, rows, micro):
    was_training = model.training
    predictions, targets = [], []
    model.eval()
    try:
        for i in range(0, len(rows), micro):
            inputs = batch(rows[i:i + micro], device=model.head.weight.device)
            logits = model(**inputs)["logits"]
            predictions.append(logits)
            targets.append(inputs["labels"])
    finally:
        model.train(was_training)
    scores, labels = torch.cat(predictions), torch.cat(targets)
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite validation logits")
    return scores.cpu(), labels.cpu()


def evaluate(model, rows, micro):
    scores, labels = scores_for(model, rows, micro)
    counts = torch.zeros((scores.shape[1],) * 2, dtype=torch.long)
    for label, pred in zip(labels.tolist(), scores.argmax(-1).tolist(), strict=True):
        counts[label, pred] += 1
    denom = counts.sum(1) + counts.sum(0)
    return dict(accuracy=(counts.trace() / len(labels)).item(),
                macro_f1=(2 * counts.diag() / denom.clamp_min(1)).mean().item(),
                confusion=counts.tolist(), cross_entropy=torch.nn.functional.cross_entropy(scores, labels).item(),
                logits_sha256=hashlib.sha256(scores.contiguous().numpy().tobytes()).hexdigest())


class StyleRecipe:
    """One runner step owns a possibly short group of microbatches."""
    def __init__(self, model, rows, val, micro, accumulate, epochs, head_lr, audit=None):
        self.model = model
        self.rows, self.val = rows, val
        self.micro, self.accumulate, self.epochs, self.head_lr = micro, accumulate, epochs, head_lr
        self.audit = audit
        self.last_validation = None

    def build_state(self, cfg):
        backbone = [p for p in self.model.backbone.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW([
            {"params": backbone}, {"params": self.model.head.parameters(), "lr_mult": self.head_lr / cfg.lr},
        ], lr=cfg.lr, fused=next(self.model.parameters()).is_cuda)
        if self.audit is not None:
            self.audit.watch(optimizer, cfg)
        return TorchTrainState(model=self.model, optimizer=optimizer)

    def build_data(self, cfg):
        rng = random.Random(cfg.seed)
        step_size = self.micro * self.accumulate
        order = list(self.rows)
        groups = []
        for _ in range(self.epochs):
            rng.shuffle(order)
            groups.extend(order[i:i+step_size] for i in range(0, len(order), step_size))
        return groups, {"macro_f1": self.val} if self.val else {}

    @torch.no_grad()
    def parity_gate(self, state):
        model = state.model
        model.eval()
        sample = batch(self.rows[:1], device=model.head.weight.device)
        with model.backbone.disable_adapter():
            control = model(**sample)["logits"]
        candidate = model(**sample)["logits"]
        model.train()
        delta = (candidate - control).abs().max().item()
        ok = torch.equal(candidate, control) and bool(torch.isfinite(candidate).all())
        return ParityReport(ok, delta, delta, float(ok), 0., "zero-init PEFT vs frozen text trunk")

    def forward_and_loss(self, state, samples):
        # CudaEngineRunner calls backward once per group. Accumulate early
        # microbatches immediately to avoid keeping their activations alive.
        device = state.model.head.weight.device
        total = 0.
        for j in range(0, len(samples), self.micro):
            items = samples[j:j + self.micro]
            loss = state.model(**batch(items, device=device))["loss"] * (len(items) / len(samples))
            if j + self.micro < len(samples):
                loss.backward()
                total += loss.detach()
        return loss + total, {"examples": len(samples), "tokens": sum(len(t) for t, _ in samples)}

    def evaluate_slice(self, state, name, samples):
        result = evaluate(state.model, samples, self.micro)
        self.last_validation = result
        return SliceMetric(result["macro_f1"], len(samples),
                           {"accuracy": result["accuracy"], "cross_entropy": result["cross_entropy"]})


def add_arguments(p):
    p.set_defaults(func=run)
    p.add_argument("--model", choices=("q38", "q4"), required=True)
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
    p.add_argument("--warmup", type=int, default=0, help="Linear warmup optimizer steps (default: none)")
    p.add_argument("--min-lr-ratio", type=float, default=1.,
                   help="Cosine decay to this fraction of the learning rate (default 1: constant)")
    p.add_argument("--pool-layers", type=lambda s: [int(x) for x in s.split(",")],
                   help="Comma-separated hidden-state indices to pool and concatenate (default: final state only)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--verify-updates", action="store_true",
                   help="Audit a packed run: hash frozen weights and check LoRA and head updates (extra reads)")
    return p


def run(args):
    from myron.quant.affine import checkpoint
    from myron.quant.affine.qwen import SOURCES, Shards, download, load_base, tokenizer
    from . import adapter
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("The Qwen style recipe uses one GPU")
    if args.out.exists():
        raise ValueError("Choose a new output directory")
    if args.last_layers is not None and not 1 <= args.last_layers <= SOURCES[args.model].layers:
        raise ValueError("Adapter depth exceeds the backbone or is not positive")
    if min(args.micro, args.accumulate, args.epochs, args.rank) < 1 or not 1 <= args.length <= 2048:
        raise ValueError("Expected positive training sizes and length <= 2048")
    if not all(isfinite(x) and x > 0 for x in (args.lr, args.head_lr)):
        raise ValueError("Learning rates must be positive and finite")
    if args.warmup < 0 or not (isfinite(args.min_lr_ratio) and 0 <= args.min_lr_ratio <= 1):
        raise ValueError("Expected a nonnegative warmup and a minimum learning-rate ratio in [0, 1]")
    check_splits(args.train, args.validation)
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise ValueError("Use a BF16-capable NVIDIA GPU")
    configure_attention(args.model)
    labels = json.loads(args.labels.read_bytes()) if args.labels else [str(i) for i in range(18)]
    if (not isinstance(labels, list) or len(labels) < 2 or not all(isinstance(x, str) and x for x in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("Expected distinct class names in label order")
    root = args.source or download(args.model)
    tok = tokenizer(args.model, root)
    rows = read_rows(args.train, tok, args.length, len(labels))
    val = read_rows(args.validation, tok, args.length, len(labels)) if args.validation else []
    per_epoch = ceil(len(rows) / (args.micro * args.accumulate))
    if args.verify_updates and (not val or not (root / "drinkme.json").is_file() or per_epoch * args.epochs < 2):
        raise ValueError("Update verification requires a pack, validation data and at least two optimizer steps")
    if not {tuple(x) for x, _ in rows}.isdisjoint({tuple(x) for x, _ in val}):
        raise ValueError("Train and validation overlap after tokenization and truncation")
    torch.manual_seed(args.seed)
    print(f"Loading {SOURCES[args.model].repo} for {torch.cuda.get_device_name()}", flush=True)
    if (root / "drinkme.json").is_file():
        base = checkpoint.load(root, args.model, args.profile)
    else:
        base = load_base(Shards(args.model, root), args.profile)
    model = Classifier(base, rank=args.rank, labels=len(labels), last_layers=args.last_layers,
                       pool_layers=args.pool_layers).train()
    print(f"{sum(t.numel() for t in model.parameters() if t.requires_grad):,} trainable parameters", flush=True)
    if args.warmup >= per_epoch * args.epochs:
        raise ValueError("Warmup must be shorter than the run")
    cfg = RunConfig(run_dir=args.out, total_steps=per_epoch * args.epochs, lr=args.lr, primary_metric="macro_f1",
                    warmup_steps=args.warmup, min_lr_ratio=args.min_lr_ratio, grad_accum=1,
                    eval_every=per_epoch if val else 0,
                    ckpt_every=0, save_trainable_only=True, torch_require_finite_update=True, seed=args.seed)
    audit = None
    if args.verify_updates:
        from .verify import UpdateAudit
        audit = UpdateAudit(model, rows, args.lr, args.head_lr)
    recipe = StyleRecipe(model, rows, val, args.micro, args.accumulate, args.epochs, args.head_lr, audit)
    receipt = CudaEngineRunner(cfg).run(recipe)
    if receipt.completed_steps != cfg.total_steps:
        raise RuntimeError("Incomplete classifier run")
    adapter.save(model, args.out / "adapter", name=args.model, profile=args.profile, label_names=labels)
    # Record the trained token length next to the adapter so predict truncates the same way.
    style_path = args.out / "adapter" / "style.json"
    style = json.loads(style_path.read_bytes())
    style["length"] = args.length
    style_path.write_text(json.dumps(style, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    history = asdict(receipt)
    history["manifest_sha256"] = model.manifest_sha256
    history["length"] = args.length
    history["schedule"] = dict(warmup=args.warmup, min_lr_ratio=args.min_lr_ratio, epochs=args.epochs)
    if args.pool_layers is not None:
        history["pool_layers"] = list(args.pool_layers)
    if val:
        if recipe.last_validation is None:
            raise RuntimeError("Missing final validation")
        history["validation"] = recipe.last_validation
    if audit is not None:
        from myron.quant.affine.qwen import sha256
        history["verification"] = audit.finish(model, receipt.completed_steps)
        history["verification"].update(micro=args.micro, accumulate=args.accumulate, epochs=args.epochs,
                                       warmup=args.warmup, min_lr_ratio=args.min_lr_ratio,
                                       seed=args.seed, train_sha256=sha256(args.train),
                                       validation_sha256=sha256(args.validation), label_names=labels)
    (args.out / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
    print(json.dumps(history), flush=True)
    return 0


if __name__ == "__main__":
    run(add_arguments(argparse.ArgumentParser()).parse_args())
