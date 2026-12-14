#!/usr/bin/env python3
"""Real CUDA hardware benchmark & parity certification for Slices 1 & 2 (V = 248,320 Qwen4 vocab)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from myron.adapters import DeltaSidecar, inject_lora
from myron.backends.torch_cuda import CudaEngineRunner, LengthMatchedGroupSampler
from myron.backends.torch_cuda.kernels import chunked_linear_cross_entropy, fused_shortlist_topk_kl
from myron.backends.torch_cuda.samplers import measure_step_bubble
from myron.contracts import pack_topk_logits, unpack_topk_logits
from myron.protocol import RunConfig
from myron.recipes import SftBatch, SftPreferenceRecipe

GIB = 1024.0**3


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def _bench_fn(fn, warmup: int = 2, iters: int = 6) -> tuple[float, float]:
    """Return (peak_delta_gib, median_ms) for fn()."""
    _clear_cuda()
    base_bytes = torch.cuda.memory_allocated()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    _clear_cuda()
    base_bytes = torch.cuda.memory_allocated()
    times_ms: list[float] = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times_ms.append(float(ev0.elapsed_time(ev1)))

    peak_delta_gib = max(0.0, float(torch.cuda.max_memory_allocated() - base_bytes) / GIB)
    times_ms.sort()
    median_ms = times_ms[len(times_ms) // 2]
    return round(peak_delta_gib, 4), round(median_ms, 3)


def bench_vocab_roofline(
    device: torch.device,
    vocab_size: int = 248_320,
    d_model: int = 2048,
    k_top: int = 128,
    chunk_size: int = 2048,
) -> list[dict[str, Any]]:
    torch.manual_seed(42)
    weight = torch.randn((vocab_size, d_model), device=device, dtype=torch.bfloat16) * 0.02
    results: list[dict[str, Any]] = []

    for n_tokens in (2048, 4096, 8192, 16384):
        hidden_base = torch.randn((n_tokens, d_model), device=device, dtype=torch.bfloat16)
        targets = torch.randint(0, vocab_size, (n_tokens,), device=device, dtype=torch.int64)
        targets[::16] = -100

        # Pre-built offline Top-128 teacher distribution
        tk_ids = torch.randint(0, vocab_size, (n_tokens, k_top), device=device, dtype=torch.int64)
        raw_exp = -torch.sort(
            torch.empty((n_tokens, k_top), device=device, dtype=torch.float32).exponential_(1.8),
            dim=-1,
        ).values
        p_tk = torch.softmax(raw_exp, dim=-1) * 0.965
        tk_lp = torch.log(p_tk.clamp(min=1e-12))
        t_tail = torch.full((n_tokens,), 0.035, device=device, dtype=torch.float32)

        row: dict[str, Any] = {"n_tokens": n_tokens, "vocab_size": vocab_size, "d_model": d_model}

        # 1. Unchunked PyTorch Linear + CrossEntropy
        def run_unchunked_ce() -> None:
            h = hidden_base.detach().requires_grad_(True)
            logits = F.linear(h, weight).float()
            loss = F.cross_entropy(logits, targets, ignore_index=-100)
            loss.backward()

        try:
            gib, ms = _bench_fn(run_unchunked_ce)
            row["unchunked_ce"] = {
                "status": "ok",
                "peak_delta_gib": gib,
                "median_ms": ms,
                "tok_per_s": round(n_tokens / (ms / 1000.0)),
            }
        except torch.cuda.OutOfMemoryError:
            _clear_cuda()
            row["unchunked_ce"] = {"status": "oom", "peak_delta_gib": None, "median_ms": None}

        # 2. Unchunked Dual-Logit Teacher + Student KL + CE
        def run_unchunked_kl() -> None:
            h = hidden_base.detach().requires_grad_(True)
            with torch.no_grad():
                t_logits = F.linear(h, weight).float()
                t_probs = torch.softmax(t_logits, dim=-1)
                del t_logits
            s_logits = F.linear(h, weight).float()
            ce = F.cross_entropy(s_logits, targets, ignore_index=-100)
            log_q = F.log_softmax(s_logits, dim=-1)
            kl = -(t_probs * log_q).sum(dim=-1).mean()
            (0.5 * ce + 0.5 * kl).backward()

        try:
            gib, ms = _bench_fn(run_unchunked_kl)
            row["unchunked_2model_kl"] = {
                "status": "ok",
                "peak_delta_gib": gib,
                "median_ms": ms,
                "tok_per_s": round(n_tokens / (ms / 1000.0)),
            }
        except torch.cuda.OutOfMemoryError:
            _clear_cuda()
            row["unchunked_2model_kl"] = {"status": "oom", "peak_delta_gib": None, "median_ms": None}

        # 3. myron chunked_linear_cross_entropy
        def run_myron_ce() -> None:
            h = hidden_base.detach().requires_grad_(True)
            loss = chunked_linear_cross_entropy(
                h, weight, targets, ignore_index=-100, chunk_size=chunk_size
            )
            loss.backward()

        gib_ce, ms_ce = _bench_fn(run_myron_ce)
        row["myron_chunked_ce"] = {
            "status": "ok",
            "peak_delta_gib": gib_ce,
            "median_ms": ms_ce,
            "tok_per_s": round(n_tokens / (ms_ce / 1000.0)),
        }

        # 4. myron fused_shortlist_topk_kl (1-GEMM Shortlist + DPACE + Top-128 Soft-KL + Hard CE)
        def run_myron_shortlist_kl() -> None:
            h = hidden_base.detach().requires_grad_(True)
            out = fused_shortlist_topk_kl(
                h,
                weight,
                targets,
                tk_ids,
                tk_lp,
                t_tail,
                alpha_kl=0.5,
                temperature=1.0,
                shortlist_m=16,
                chunk_size=chunk_size,
            )
            out.total_loss.backward()

        gib_kl, ms_kl = _bench_fn(run_myron_shortlist_kl)
        row["myron_fused_shortlist_kl"] = {
            "status": "ok",
            "peak_delta_gib": gib_kl,
            "median_ms": ms_kl,
            "tok_per_s": round(n_tokens / (ms_kl / 1000.0)),
        }

        if row["unchunked_2model_kl"]["status"] == "ok":
            row["vram_reduction_vs_unchunked_kl_x"] = round(
                row["unchunked_2model_kl"]["peak_delta_gib"] / max(1e-4, gib_kl), 2
            )
            row["speedup_vs_unchunked_kl_x"] = round(
                row["unchunked_2model_kl"]["median_ms"] / max(1e-4, ms_kl), 2
            )

        results.append(row)
        _clear_cuda()

    return results


def verify_248k_cuda_gradient_parity(device: torch.device) -> dict[str, Any]:
    torch.manual_seed(77)
    n_tok, d_model, vocab, k_top = 512, 1024, 248_320, 128
    h_fp32 = torch.randn((n_tok, d_model), device=device, dtype=torch.float32, requires_grad=True)
    w_fp32 = (torch.randn((vocab, d_model), device=device, dtype=torch.float32) * 0.02).requires_grad_(
        False
    )
    targets = torch.randint(0, vocab, (n_tok,), device=device)

    with torch.no_grad():
        z_t = F.linear(h_fp32, w_fp32)
        lp_full = F.log_softmax(z_t, dim=-1)
        tk_lp, tk_ids = torch.topk(lp_full, k=k_top, dim=-1)
        t_tail = (1.0 - tk_lp.exp().sum(dim=-1)).clamp(min=0.0)
        del z_t, lp_full

    # Dense autograd fp32 reference
    z_ref = F.linear(h_fp32, w_fp32)
    ce_ref = F.cross_entropy(z_ref, targets)
    lq_full = F.log_softmax(z_ref, dim=-1)
    lq_tk = lq_full.gather(1, tk_ids)
    q_tail = (1.0 - lq_tk.exp().sum(dim=-1)).clamp(min=1e-7)
    p_tk = tk_lp.exp()
    kl_ref = (
        (p_tk * (tk_lp - lq_tk)).sum(dim=-1)
        + t_tail * (torch.log(t_tail.clamp(min=1e-12)) - torch.log(q_tail))
    ).mean()
    tot_ref = 0.5 * ce_ref + 0.5 * kl_ref
    tot_ref.backward()
    g_ref = h_fp32.grad.detach().clone()
    del z_ref, lq_full

    h_k = h_fp32.detach().clone().requires_grad_(True)
    out_k = fused_shortlist_topk_kl(
        h_k, w_fp32, targets, tk_ids, tk_lp, t_tail, alpha_kl=0.5, shortlist_m=16, chunk_size=128
    )
    out_k.total_loss.backward()
    g_k = h_k.grad.detach()

    loss_abs_err = float(torch.abs(out_k.total_loss.detach() - tot_ref.detach()).item())
    grad_max_err = float(torch.max(torch.abs(g_k - g_ref)).item())
    cos_sim = float(F.cosine_similarity(g_k.flatten(), g_ref.flatten(), dim=0).item())
    return {
        "vocab_size": vocab,
        "loss_abs_err_fp32": loss_abs_err,
        "grad_max_abs_err_fp32": grad_max_err,
        "grad_cosine_sim_fp32": cos_sim,
        "passed": loss_abs_err < 1e-5 and grad_max_err < 1e-5 and cos_sim > 0.999999,
    }


def bench_sampler_and_shard_and_runner(device: torch.device, tmp_dir: Path) -> dict[str, Any]:
    # 1. 4-Rank Skewed-Length Straggler Bubble (2,048 sequences from 512 to 16,384 tokens)
    rng = random.Random(2026)
    lengths = [int(512 * (2 ** rng.uniform(0.0, 5.0))) for _ in range(2048)]
    naive_rep = measure_step_bubble(list(range(2048)), lengths, world_size=4, per_rank_batch_size=4)
    matched_order = LengthMatchedGroupSampler(
        lengths, world_size=4, per_rank_batch_size=4, seed=2026
    ).build_epoch_order(0)
    matched_rep = measure_step_bubble(matched_order, lengths, world_size=4, per_rank_batch_size=4)

    # 2. Bit-Packed Top-128 Shard Compression at V = 248,320
    np_rng = np.random.default_rng(19)
    t_len = 4096
    raw = -np.sort(np_rng.exponential(2.0, size=(t_len, 128)), axis=-1)[:, ::-1]
    p = np.exp(raw)
    p = p / (np.sum(p, axis=-1, keepdims=True) * 1.03)
    lp = np.log(p).astype(np.float32)
    ids = np_rng.integers(0, 248_320, size=(t_len, 128), dtype=np.int64)
    shard = pack_topk_logits(
        np_rng.integers(0, 248_320, size=(t_len,), dtype=np.int32),
        np.ones((t_len,), dtype=np.uint8),
        ids,
        lp,
    )
    _, u_lp, _ = unpack_topk_logits(shard)

    # 3. CUDA Kill/Resume Bit-Exact Parity with LoRA + DeltaSidecar
    class MiniCudaModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(4096, 512)
            self.q_proj = nn.Linear(512, 512)
            self.sidecar = DeltaSidecar(512, bottleneck=32)
            self.head = nn.Linear(512, 4096, bias=False)

    def build_cuda_model():
        torch.manual_seed(909)
        m = MiniCudaModel().to(device=device, dtype=torch.bfloat16)
        inject_lora(m, target_suffixes=("q_proj",), rank=16, alpha=32.0, use_dora=True)
        m.sidecar.to(device=device, dtype=torch.float32)
        for p_sc in m.sidecar.parameters():
            p_sc.requires_grad_(True)
        return (
            m,
            lambda x: m.sidecar(m.q_proj(m.emb(x)))[0].to(torch.bfloat16),
            m.head.weight,
        )

    torch.manual_seed(303)
    batches = [
        SftBatch(
            input_ids=torch.randint(0, 4096, (8, 128), device=device),
            labels=torch.randint(0, 4096, (8, 128), device=device),
        )
        for _ in range(16)
    ]
    eval_slices = {"software": batches[:3], "prose": batches[3:6]}

    r_full = CudaEngineRunner(
        RunConfig(
            run_dir=tmp_dir / "cuda_full",
            total_steps=10,
            lr=3e-4,
            warmup_steps=2,
            grad_accum=2,
            eval_every=5,
            ckpt_every=5,
            ema_decay=0.99,
            seed=777,
        )
    ).run(SftPreferenceRecipe(build_cuda_model, batches, eval_slices, chunk_size=512))

    CudaEngineRunner(
        RunConfig(
            run_dir=tmp_dir / "cuda_resume",
            total_steps=10,
            stop_at_step=5,
            lr=3e-4,
            warmup_steps=2,
            grad_accum=2,
            eval_every=5,
            ckpt_every=5,
            ema_decay=0.99,
            seed=777,
        )
    ).run(SftPreferenceRecipe(build_cuda_model, batches, eval_slices, chunk_size=512))

    r_res = CudaEngineRunner(
        RunConfig(
            run_dir=tmp_dir / "cuda_resume",
            total_steps=10,
            lr=3e-4,
            warmup_steps=2,
            grad_accum=2,
            eval_every=5,
            ckpt_every=5,
            ema_decay=0.99,
            seed=777,
        )
    ).run(SftPreferenceRecipe(build_cuda_model, batches, eval_slices, chunk_size=512))

    resume_diff = abs(r_full.final_loss - r_res.final_loss)

    return {
        "straggler_sampler": {
            "naive_random_bubble_pct": round(naive_rep.straggler_bubble_fraction * 100.0, 2),
            "length_matched_bubble_pct": round(matched_rep.straggler_bubble_fraction * 100.0, 2),
            "bubble_reduction_x": round(
                naive_rep.straggler_bubble_fraction
                / max(1e-6, matched_rep.straggler_bubble_fraction),
                2,
            ),
        },
        "topk_shard_248k": {
            "bytes_per_token": round(shard.packed_bytes / t_len, 2),
            "dense_fp16_bytes_per_token": 248_320 * 2,
            "compression_vs_fp16_x": round(shard.compression_ratio_vs_fp16(248_320), 2),
            "logprob_mae_nats": round(float(np.mean(np.abs(u_lp - lp))), 5),
        },
        "cuda_kill_resume": {
            "uninterrupted_step10_loss": round(r_full.final_loss, 8),
            "resumed_from_step5_loss": round(r_res.final_loss, 8),
            "abs_loss_diff": resume_diff,
            "bit_exact_passed": resume_diff < 1e-7,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/myron_cuda_bench"))
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for bench_slice1_2_cuda.py")

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)

    t0 = time.perf_counter()
    parity = verify_248k_cuda_gradient_parity(device)
    roofline = bench_vocab_roofline(device)
    systems = bench_sampler_and_shard_and_runner(device, args.work_dir)
    elapsed = round(time.perf_counter() - t0, 2)

    receipt = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "gpu_name": props.name,
            "gpu_count": torch.cuda.device_count(),
            "compute_capability": f"{props.major}.{props.minor}",
            "total_vram_gib": round(props.total_memory / GIB, 2),
            "cpu_count": os.cpu_count(),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "elapsed_seconds": elapsed,
        "parity_248k_fp32": parity,
        "vocab_248k_roofline": roofline,
        "systems_verification": systems,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
