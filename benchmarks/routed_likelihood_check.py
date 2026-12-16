"""Four-rank routed-likelihood benchmark with synthetic tokens and zero learning rate.

PYTHONPATH=. torchrun --standalone --nproc-per-node 4 benchmarks/routed_likelihood_check.py \
    --output benchmarks/receipts/routed_likelihood_wrx.json

Requires a locally cached public Qwen3-4B-Base snapshot. Measures matched
mid-length batches and a full-width memory stress case, separately. All
candidates use the same weights, hard negatives, upstream loss and token IDs.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
import transformers
from transformers import AutoModelForCausalLM

from myron.backends.torch_cuda.dist import DistContext
from myron.backends.torch_cuda.finite_update import check_and_clip
from myron.recipes.routed_likelihood import (
    RoutedAuthorCausalLM,
    RoutedLikelihoodBatch,
    compute_routed_likelihood_loss,
)

MODEL = "Qwen/Qwen3-4B-Base"
REVISION = "906bfd4b4dc7f14ee4320094d8b41684abff8539"
BATCH = 16
TILE = 768


def maximum(ctx, values):
    tensor = torch.tensor(values, device=ctx.device, dtype=torch.float64)
    if ctx.is_distributed:
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return tensor.tolist()


def build(ctx):
    torch.manual_seed(42)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=REVISION,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to(ctx.device)
    base.config.use_cache = False
    model = RoutedAuthorCausalLM(base, vocab_tile_tokens=TILE).train()
    # Avoid testing only the zero-update initialization of the adapters.
    with torch.no_grad():
        for layer in model.routed_layers:
            layer.lora_b.normal_(0.0, 0.001)
    return model


def configure(model, head, bf16, checkpoint):
    model.training_head = head
    model.adapter_bf16 = bf16
    for layer in model.routed_layers:
        layer.training_bf16 = bf16
    if checkpoint:
        model.causal_lm.activation_checkpointing_enable(
            {"use_reentrant": False}, every_n_layers=checkpoint
        )
    else:
        model.causal_lm.activation_checkpointing_disable()
    actual = sum(int(m.gradient_checkpointing) for m in model.trunk.layers)
    expected = len(range(0, len(model.trunk.layers), checkpoint)) if checkpoint else 0
    if actual != expected:
        raise RuntimeError("Requested checkpoint schedule was not applied")


def batch_for(ctx, width):
    g = torch.Generator().manual_seed(128 + ctx.rank)
    ids = torch.randint(200, 120000, (BATCH, width), generator=g)
    lengths = torch.full((BATCH,), width)
    if width != 288:
        lengths -= torch.arange(BATCH) % 5
    valid = torch.arange(width)[None, :] < lengths[:, None]
    ids.masked_fill_(~valid, 0)
    pos = (torch.arange(BATCH) + ctx.rank * 3) % 18
    neg = (pos + 1) % 18
    return RoutedLikelihoodBatch(
        *(x.to(ctx.device) for x in (ids, valid.long(), pos, neg))
    )


def forward_backward(ctx, model, batch, flag):
    # Vote before entering gradient collectives even if one device lacked memory.
    flag.zero_()
    loss = None
    try:
        loss, _ = compute_routed_likelihood_loss(
            model, batch, margin_gamma=0.4, margin_weight=0.65
        )
        loss.backward()
    except torch.cuda.OutOfMemoryError:
        flag.fill_(1)
    if ctx.is_distributed:
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
    return None if flag.item() else loss.detach()


def trial(ctx, model, batch, params, flag, reference, args, fused):
    model.zero_grad(set_to_none=True)
    for layer in model.routed_layers:
        layer.drop.p = 0.0
    loss = forward_backward(ctx, model, batch, flag)
    if loss is None:
        return {"fits": False}, reference
    ctx.all_reduce_trainable_grads(params)
    grad = torch.cat([p.grad.detach().flatten() for p in params])
    if reference is None:
        reference = (loss, grad)
    loss_ref, grad_ref = reference
    loss_err, grad_rel, neg_cos = maximum(
        ctx,
        [
            (loss_ref - loss).abs().item(),
            ((grad_ref - grad).norm() / grad_ref.norm()).item(),
            -torch.nn.functional.cosine_similarity(grad_ref, grad, dim=0).item(),
        ],
    )
    del grad
    for layer in model.routed_layers:
        layer.drop.p = 0.05
    opt = torch.optim.AdamW(
        params, lr=0.0, betas=(0.9, 0.95), fused=True if fused else None
    )
    torch.manual_seed(142 + ctx.rank)
    times = []
    for i in range(args.warmup + args.steps):
        opt.zero_grad(set_to_none=True)
        if i == args.warmup:
            torch.cuda.reset_peak_memory_stats()
        ctx.barrier()
        torch.cuda.synchronize()
        tick = time.perf_counter()
        loss = forward_backward(ctx, model, batch, flag)
        if loss is None:
            return {"fits": False}, reference
        ctx.all_reduce_trainable_grads(params)
        check_and_clip(params, loss.item(), 1.0, ctx)
        opt.step()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - tick) * 1e3
        if i >= args.warmup:
            times.extend(maximum(ctx, [dt]))
    med = statistics.median(times)
    peak = maximum(ctx, [torch.cuda.max_memory_allocated() / 2**30])[0]
    return {
        "fits": True,
        "median_ms": med,
        "samples_ms": times,
        "global_rows_s": ctx.world_size * BATCH * 1000 / med,
        "peak_gib": peak,
        "grad_rel_l2": grad_rel,
        "grad_cos": -neg_cos,
        "loss_abs_max": loss_err,
    }, reference


def measure(ctx, model, params, width, args, *, fp32):
    batch = batch_for(ctx, width)
    flag = torch.zeros(1, device=ctx.device)
    results = {}
    reference = None
    candidates = [
        ("baseline", "standard", False, 1, False),
        ("fused", "standard", False, 1, True),
        ("recompute", "recompute", False, 1, True),
        ("precompute", "precompute", False, 1, True),
        ("bf16", "standard", True, 1, True),
        ("bf16_recompute", "recompute", True, 1, True),
        ("bf16_precompute", "precompute", True, 1, True),
    ]
    for every in (2, 4, 0):
        for head in ("standard", "precompute"):
            candidates.append((f"bf16_{head}_cp{every}", head, True, every, True))
    reference_tag = "baseline"
    if fp32:
        reference_tag = "fp32_reference"
        candidates = [(reference_tag, "standard", False, 1, False)]
        for every in (2, 4, 8):
            for head in ("standard", "precompute"):
                candidates.append((f"fp32_{head}_cp{every}", head, False, every, True))
    for name, head, bf16, every, fused in candidates:
        configure(model, head, bf16, every)
        metrics, reference = trial(
            ctx, model, batch, params, flag, reference, args, fused
        )
        model.zero_grad(set_to_none=True)
        model._set_routes(None)
        gc.collect()
        torch.cuda.empty_cache()
        if metrics["fits"]:
            metrics["speedup"] = (
                results.get(reference_tag, metrics)["median_ms"] / metrics["median_ms"]
            )
        elif name == reference_tag:
            raise RuntimeError("The reference workload does not fit")
        results[name] = {
            "training_head": head,
            "adapter_bf16": bf16,
            "checkpoint_every": every,
            "fused_adamw": fused,
            **metrics,
        }
        if ctx.is_main:
            print(
                width,
                name,
                {k: v for k, v in metrics.items() if k != "samples_ms"},
                flush=True,
            )
    return {"tokens_per_rank": int(batch.attention_mask.sum()), "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument(
        "--resume-fp32",
        action="store_true",
        help="Append the FP32 adapter sweep to a completed first sweep with matching settings.",
    )
    args = parser.parse_args()
    if args.steps < 3 or args.warmup < 1:
        parser.error("use at least one warmup and three measurements")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    ctx = DistContext.detect_and_init()
    try:
        if ctx.device.type != "cuda" or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Requires BF16-capable CUDA devices")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.set_per_process_memory_fraction(0.92, ctx.device)
        model = build(ctx)
        params = [p for p in model.parameters() if p.requires_grad]
        ctx.broadcast_trainable_params(params)
        report = {
            "model": MODEL,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "revision": REVISION,
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(ctx.device),
            "world_size": ctx.world_size,
            "batch_per_rank": BATCH,
            "tile": TILE,
            "warmup": args.warmup,
            "steps": args.steps,
            "trainable_parameters": sum(p.numel() for p in params),
            "workload": "Synthetic token IDs, two routes, zero LR, rank-maximum synchronized wall time including finite checks and AdamW.",
            "memory": "92% allocator limit. Includes reference gradient. Checkpoint every zero disables checkpointing.",
            "fidelity": "Same weights with nonzero adapters, dropout disabled, gradient after all-reduce and before clipping.",
            "widths": {},
        }
        if args.resume_fp32:
            prior = json.loads(args.output.read_text())
            for k, v in report.items():
                if k != "widths" and prior.get(k) != v:
                    raise ValueError(f"Mismatched first sweep: {k}")
            if set(prior["widths"]) != {"152", "288"} or any(
                len(block["results"]) != 13 or "baseline" not in block["results"]
                for block in prior["widths"].values()
            ):
                raise ValueError("Expected two complete, unextended first sweeps")
            report["widths"] = prior["widths"]
        report["references"] = (
            "fp32_* ratios compare to fp32_reference. Other ratios compare to baseline."
        )
        for fp32 in [True] if args.resume_fp32 else [False, True]:
            for width in (288, 152):
                block = measure(ctx, model, params, width, args, fp32=fp32)
                if fp32:
                    earlier = report["widths"][str(width)]
                    if earlier["tokens_per_rank"] != block["tokens_per_rank"]:
                        raise ValueError("Changed workload")
                    earlier["results"].update(block["results"])
                else:
                    report["widths"][str(width)] = block
                if ctx.is_main:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                    tmp = args.output.with_suffix(".json.tmp")
                    tmp.write_text(
                        json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
                        + "\n"
                    )
                    tmp.replace(args.output)
                ctx.barrier()
    finally:
        ctx.cleanup()


if __name__ == "__main__":
    main()
