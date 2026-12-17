"""Supervised training smoke and timing. This does not measure generalization."""

import argparse
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
from statistics import median
import time

from safetensors.torch import save as serialize
import torch

from myron.quant.affine import checkpoint
from myron.quant.affine.qwen import SOURCES, Shards, load_base, sha256, tokenizer
from myron.recipes.qwen_style import adapter
from myron.recipes.qwen_style.data import batch, check_splits, read_rows
from myron.recipes.qwen_style.model import Classifier, configure_attention


def fingerprint(base):
    # Same canonical, metadata-free safetensors serialization as export().
    return [hashlib.sha256(serialize({k: v.cpu() for k, v in layer.state_dict().items()})).hexdigest()
            for layer in base.layers]


def log(out, **event):
    line = json.dumps(event, allow_nan=False)
    with (out / "events.jsonl").open("a") as f:
        f.write(line + "\n")
    print(line if len(line) < 1300 else line[:170], flush=True)


@torch.no_grad()
def check_restore(model, pack, path, name, profile):
    model.eval()
    expected = model(**pack)["logits"].clone()
    labels = [str(i) for i in range(18)]
    adapter.save(model, path, name=name, profile=profile, label_names=labels)
    for p in model.parameters():
        if p.requires_grad:
            p.zero_()
    if adapter.restore(model, path, name=name, profile=profile) != labels:
        raise ValueError("Label order changed")
    actual = model(**pack)["logits"]
    if not torch.equal(actual, expected) or not actual.isfinite().all():
        raise ValueError(f"Classifier restore changed logits: {(actual-expected).abs().max().item()}")
    model.train()
    return hashlib.sha256(actual.cpu().numpy().tobytes()).hexdigest()


def train(model, rows, args, out):
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if set(k for k in params if ".lora_" not in k) != {"head.weight", "head.bias"}:
        raise ValueError("Unexpected trainable parameters")
    layer_ids = {int(k.split(".layers.")[1].split(".")[0]) for k in params if ".lora_" in k}
    depth = SOURCES[args.model].layers
    if layer_ids != set(range(depth - (args.last_layers or depth), depth)):
        raise ValueError("Adapters do not cover the requested layers")
    optimizer = torch.optim.AdamW([
        {"params": [v for k, v in params.items() if ".lora_" in k], "lr": 1.e-4},
        {"params": model.head.parameters(), "lr": 5.e-4},
    ], fused=True)
    log(out, trainable=sum(t.numel() for t in params.values()), adapted_layers=len(layer_ids),
        adapter_matrices=len(params) - 2, adapter_dtype=str(next(iter(params.values())).dtype),
        resident_gib=torch.cuda.memory_allocated() / 2**30)
    step = 0
    for length, micro in args.shapes:
        torch.cuda.reset_peak_memory_stats()
        runs = []
        for i in range(args.repeats + 2):
            items = [(rows[(step * 17 + j) % len(rows)][0][:length], rows[(step * 17 + j) % len(rows)][1])
                     for j in range(micro)]
            if any(len(x) != length for x, _ in items):
                raise ValueError("Short benchmark input")
            data = batch(items)
            torch.cuda.synchronize()
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            scores = model(**data)
            if scores["logits"].shape != (micro, 18):
                raise ValueError("Wrong output shape")
            loss = scores["loss"]
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params.values(), 1., error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if not loss.isfinite() or norm.item() == 0:
                raise ValueError("Invalid training step")
            if step == 1:
                if any(p.grad is None for p in params.values()):
                    raise ValueError("A trainable tensor was disconnected")
                norms = torch.stack([p.grad.float().norm() for p in params.values()])
                if not (torch.isfinite(norms) & (norms > 0)).all():
                    raise ValueError("Invalid or zero gradient on step two")
                log(out, nonzero_finite_gradients=len(params), minimum_grad_norm=norms.min().item(),
                    maximum_grad_norm=norms.max().item())
            if i >= 2:
                runs.append(elapsed)
            log(out, step=step, warmup=i < 2, micro=micro, length=length, loss=loss.item(),
                grad_norm=norm.item(), elapsed=elapsed)
            step += 1
        log(out, shape=[micro, length], measured_steps=len(runs), median_step_s=median(runs),
            tokens_per_second=micro * length / median(runs), examples_per_second=micro / median(runs),
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
        if len(runs) and step == args.repeats + 2:
            result = check_restore(model, data, out / "adapter", args.model, args.profile)
            log(out, restored_logits_sha256=result, exact_reload=True)
        del scores, loss, data
        gc.collect()
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=SOURCES)
    p.add_argument("profile", choices=("a100", "l4"))
    p.add_argument("source", type=Path)
    p.add_argument("train", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--shapes", default="512:1,1024:1,2048:1", help="length:microbatch pairs")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--last-layers", type=int)
    p.add_argument("--verified", action="store_true", help="Already hashed this source in staging")
    p.add_argument("--fingerprint", action="store_true")
    args = p.parse_args()
    args.shapes = [tuple(map(int, item.split(":"))) for item in args.shapes.split(",")]
    if args.repeats < 1 or not all(1 <= n <= 2048 and m > 0 for n, m in args.shapes):
        p.error("Invalid shape or repeats")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(20261216)
    torch.set_num_threads(4)
    configure_attention(args.model)
    src = SOURCES[args.model]
    log(args.out, repo=src.repo, revision=src.revision, profile=args.profile,
        device=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
        device_gib=torch.cuda.get_device_properties(0).total_memory / 2**30, cuda=torch.version.cuda,
        versions={k: importlib.metadata.version(k) for k in ("torch", "transformers", "peft", "triton",
                                                            "fla-core", "safetensors", "tokenizers")},
        train_sha256=sha256(args.train), last_layers=args.last_layers, seed=20261216)
    check_splits(args.train, None)
    rows = read_rows(args.train, tokenizer(args.model, args.tokenizer or args.source), max(n for n, _ in args.shapes))
    if (args.source / "drinkme.json").is_file():
        base = checkpoint.load(args.source, args.model, args.profile, verify=not args.verified)
        log(args.out, manifest=sha256(args.source / "drinkme.json"))
    else:
        base = load_base(Shards(args.model, args.source, verify=not args.verified), args.profile)
    log(args.out, base_bytes=sum(v.nbytes for v in base.state_dict().values()),
        peak_load_gib=torch.cuda.max_memory_allocated() / 2**30)
    if args.fingerprint:
        log(args.out, layers=fingerprint(base))
    model = Classifier(base, last_layers=args.last_layers).train()
    try:
        train(model, rows, args, args.out)
    except torch.cuda.OutOfMemoryError:
        log(args.out, failure="out_of_memory", free_bytes=torch.cuda.mem_get_info()[0])
        raise
    log(args.out, complete=True)


if __name__ == "__main__":
    main()
