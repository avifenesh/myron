"""Four-GPU signature training microbenchmark using only synthetic token IDs.

PYTHONPATH=. torchrun --standalone --nproc-per-node 4 benchmarks/signature_batching_check.py \
    --output benchmarks/receipts/signature_batching_wrx.json

Requires the two public snapshots in the local HF cache, transformers and peft.
The optimizer uses zero LR to keep parameters identical across trials. Timing
includes the backward pass, coalesced gradient reduction, finite check, clipping
and AdamW. Data preparation, EMA and checkpoint IO are excluded.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import peft
import torch
import torch.distributed as dist
import transformers
from torch import nn
from transformers import AutoModel

from myron.backends.torch_cuda.dist import DistContext
from myron.backends.torch_cuda.finite_update import check_and_clip
from myron.recipes.orthogonal_signature import (
    OrthogonalSignatureClassifier,
    SignatureBatch,
    compute_orthogonal_signature_loss,
)
from myron.recipes.signature_batching import SignatureBatching, plan_signature_chunks

CASES = {
    "deberta": ("microsoft/deberta-v3-large", "64a8c8eab3e352a784c658aef62be1662607476f", 32),
    "qwen": ("Qwen/Qwen3-Embedding-4B", "5cf2132abc99cad020ac570b19d031efec650f2b", 24),
}
WIDTH = 320
SEED = 42


def model_for(case: str, device: torch.device) -> OrthogonalSignatureClassifier:
    torch.manual_seed(SEED)
    name, rev, _ = CASES[case]
    base = AutoModel.from_pretrained(
        name, revision=rev, local_files_only=True, dtype=torch.float32 if case == "deberta" else torch.bfloat16
    )
    cfg = base.config
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    n = cfg.num_hidden_layers
    depths = tuple(round(x) for x in np.linspace(max(2, n // 6), n, 6))
    if case == "qwen":
        from peft import LoraConfig, get_peft_model

        base = get_peft_model(
            base,
            LoraConfig(r=32, lora_alpha=64, target_modules="all-linear", lora_dropout=0.05, bias="none"),
        )
    return OrthogonalSignatureClassifier(base, int(cfg.hidden_size), depths).to(device)


def synthetic_batch(count: int, skew: bool, ctx: DistContext) -> SignatureBatch:
    gen = torch.Generator().manual_seed(103 + ctx.rank)
    seq = torch.full((count,), WIDTH)
    if skew:
        seq = (56 + (WIDTH - 56) * torch.linspace(0, 1, count).pow(1.8)).round().long()
        seq = seq[torch.randperm(count, generator=gen)]
    ids = torch.randint(100, 31000, (count, WIDTH), generator=gen)
    valid = torch.arange(WIDTH)[None, :] < seq[:, None]
    ids.masked_fill_(~valid, 0)
    labels = torch.arange(count) % (count // 2)
    groups = torch.arange(count) // 4
    return SignatureBatch(*(x.to(ctx.device) for x in (ids, valid.long(), labels, labels // 3, groups)))


def maximum(ctx, values):
    data = torch.tensor(values, dtype=torch.float64, device=ctx.device)
    if ctx.is_distributed:
        dist.all_reduce(data, op=dist.ReduceOp.MAX)
    return data.tolist()


def diagnostics(model, batch, ctx, params, reference=None):
    # Keep the training planner on, with all stochastic submodules disabled.
    model.eval()
    model.training = True
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        cosine = model(batch.input_ids, batch.attention_mask)[0]
        logits = model.head.scale() * cosine
        drift = None
        if model.training_batching is not None and model.training_batching.packed_qwen3:
            altered = batch.input_ids.clone()
            altered[0, 0] = (altered[0, 0] + 9) % 31000
            other = model(altered, batch.attention_mask)[0]
            drift = maximum(ctx, [(other[1:] - cosine[1:]).abs().max().item()])[0]
            if drift != 0.0:
                raise RuntimeError("Changing row zero influenced another row")
    loss, _ = compute_orthogonal_signature_loss(model, batch)
    loss.backward()
    ctx.all_reduce_trainable_grads(params)
    grads = torch.cat([p.grad.detach().float().flatten() for p in params if p.grad is not None])
    model.zero_grad(set_to_none=True)
    model.train()
    if reference is None:
        return logits, loss.detach(), grads
    ref_logits, ref_loss, ref_grad = reference
    # Norms of differences avoid cancellation on near-identical gradients.
    d = (ref_grad - grads).norm() / ref_grad.norm().clamp_min(1e-12)
    c = nn.functional.cosine_similarity(grads, ref_grad, dim=0)
    loss_error, logit_error, grad_error, minus_cos = maximum(
        ctx, [(ref_loss - loss).abs().item(), (ref_logits - logits).abs().max().item(), d.item(), -c.item()]
    )
    return {
        "other_row_max_abs": drift,
        "loss_abs_max": loss_error,
        "logit_abs_max": logit_error,
        "grad_rel_l2": grad_error,
        "grad_cos": -minus_cos,
    }


def time_steps(model, batch, ctx, params, args, fused):
    opt = torch.optim.AdamW(params, lr=0.0, betas=(0.9, 0.95), fused=True if fused else None)
    torch.manual_seed(SEED + ctx.rank)
    elapsed = []
    reduced = []
    for i in range(args.warmup + args.steps):
        opt.zero_grad(set_to_none=True)
        if i == args.warmup:
            torch.cuda.reset_peak_memory_stats()
        ctx.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss, _ = compute_orthogonal_signature_loss(model, batch)
        loss.backward()
        fence = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        fence.record()
        ctx.all_reduce_trainable_grads(params)
        check_and_clip(params, loss.item(), 1.0, ctx)
        opt.step()
        end.record()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - start) * 1e3
        if i >= args.warmup:
            step_ms, reduce_opt_ms = maximum(ctx, [dt, fence.elapsed_time(end)])
            elapsed.append(step_ms)
            reduced.append(reduce_opt_ms)
    peak = maximum(ctx, [torch.cuda.max_memory_allocated() / 2**30])[0]
    opt.zero_grad(set_to_none=True)
    med = statistics.median(elapsed)
    return {
        "median_ms": med,
        "samples_ms": elapsed,
        "reduce_clip_optim_ms": statistics.median(reduced),
        "global_rows_s": ctx.world_size * batch.input_ids.shape[0] * 1e3 / med,
        "peak_gib": peak,
    }


def measure(case, ctx, args):
    name, rev, count = CASES[case]
    model = model_for(case, ctx.device)
    params = [p for p in model.parameters() if p.requires_grad]
    ctx.broadcast_trainable_params(params)
    result = {
        "model": name,
        "revision": rev,
        "batch_per_rank": count,
        "width": WIDTH,
        "trainable_parameters": sum(p.numel() for p in params),
        "regimes": {},
    }
    for regime in ("uniform", "skewed"):
        batch = synthetic_batch(count, regime == "skewed", ctx)
        profiles = [("baseline", None, False), ("fused", None, True)]
        for chunks in (1, 2, 3, 4):
            if regime == "uniform" and chunks in (2, 3):
                continue
            profiles.append((f"bf16_{chunks}", SignatureBatching(max_chunks=chunks, backbone_bf16=True), True))
        if regime == "skewed":
            for chunk_count in (2, 3, 4):
                profiles.append((f"native_{chunk_count}", SignatureBatching(max_chunks=chunk_count), True))
        if case == "qwen":
            for amp in (False, True):
                label = "packed_bf16" if amp else "packed_native"
                profiles.append((label, SignatureBatching(backbone_bf16=amp, packed_qwen3=True), True))
        rows = {}
        reference = None
        for label, policy, fused in profiles:
            model.training_batching = policy
            chunks = plan_signature_chunks(batch.attention_mask, policy) if policy else ()
            if reference is None:
                reference = diagnostics(model, batch, ctx, params)
            comparison = diagnostics(model, batch, ctx, params, reference) if policy else {}
            torch.cuda.empty_cache()
            metrics = time_steps(model, batch, ctx, params, args, fused)
            base_ms = rows.get("baseline", metrics)["median_ms"]
            tokens = sum(len(c.rows) * c.width for c in chunks) or count * WIDTH
            if policy and policy.packed_qwen3 and regime == "skewed":
                tokens = int(batch.attention_mask.sum())
            rows[label] = dict(
                policy=asdict(policy) if policy else None,
                fused_adamw=fused,
                chunks=len(chunks) or 1,
                tokens_per_rank=tokens,
                speedup=base_ms / metrics["median_ms"],
                fidelity=comparison,
                **metrics,
            )
            if ctx.is_main:
                print(
                    case,
                    regime,
                    label,
                    round(metrics["median_ms"], 2),
                    round(rows[label]["speedup"], 3),
                    comparison,
                    flush=True,
                )
        result["regimes"][regime] = {"valid_tokens": int(batch.attention_mask.sum()), "results": rows}
        del reference
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=list(CASES), action="append")
    parser.add_argument("--steps", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    if args.warmup < 1 or args.steps < 3:
        parser.error("use at least one warmup and three timed updates")
    ctx = DistContext.detect_and_init()
    try:
        if ctx.device.type != "cuda" or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Requires BF16-capable CUDA devices")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        report = {
            "workload": "Synthetic token IDs only. Zero-LR full training steps, no data IO, EMA or checkpointing.",
            "fidelity": "Dropout disabled. Maximum absolute errors across ranks, gradients after averaging before clipping.",
            "timing": "Median of rank-maximum synchronized step wall times. Peak includes the reference gradient.",
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(ctx.device),
            "world_size": ctx.world_size,
            "seed": SEED,
            "warmup": args.warmup,
            "steps": args.steps,
            "cases": {},
        }
        for case in args.case or CASES:
            report["cases"][case] = measure(case, ctx, args)
            gc.collect()
            torch.cuda.empty_cache()
            if ctx.is_main:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
            ctx.barrier()
    finally:
        ctx.cleanup()


if __name__ == "__main__":
    main()
