#!/usr/bin/env python3
"""CUDA Hardware Benchmark & Certification for Slice 4 (Online RL: GRPO / DAPO / Dr.GRPO / GSPO):
1. 248,320-vocab per-token logprob memory & throughput (`myron chunked_token_logprobs` vs unchunked TRL GRPO log_softmax)
2. Adapter delta broadcast latency & payload size (`LoRA + DeltaSidecar` vs full base model weights + post-sync logprob parity)
3. End-to-end CUDA RLVR policy optimization comparison (`DAPO` Clip-Higher + Active-Token Norm vs `GSPO` sequence ratio, 0-GiB Ref-KL)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from myron.adapters import DeltaSidecar, inject_lora
from myron.backends.torch_cuda import CudaEngineRunner
from myron.backends.torch_cuda.kernels import chunked_token_logprobs
from myron.backends.torch_cuda.rollout_sync import (
    AdapterDeltaSyncManager,
    InProcessRolloutTransport,
)
from myron.protocol import RunConfig
from myron.recipes import GrpoGroupPromptBatch, OnlineGrpoRecipe, SftBatch

GIB = 1024.0**3
MIB = 1024.0**2


def _clear_cuda() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()


def _bench_cuda(fn, warmup: int = 2, iters: int = 6) -> tuple[float, float]:
    _clear_cuda()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    _clear_cuda()
    base = torch.cuda.memory_allocated()
    times: list[float] = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        times.append(float(e0.elapsed_time(e1)))
    peak_gib = max(0.0, float(torch.cuda.max_memory_allocated() - base) / GIB)
    times.sort()
    return round(peak_gib, 4), round(times[len(times) // 2], 3)


def bench_248k_rl_token_logprobs(device: torch.device) -> list[dict[str, Any]]:
    """Compare unchunked TRL-style F.log_softmax(logits) vs myron chunked_token_logprobs at V=248,320."""
    torch.manual_seed(41)
    vocab_size, d_model = 248_320, 2048
    weight = torch.randn((vocab_size, d_model), device=device, dtype=torch.bfloat16) * 0.02
    rows: list[dict[str, Any]] = []

    for n_tokens in (4096, 8192, 16384):
        hidden_base = torch.randn((n_tokens, d_model), device=device, dtype=torch.bfloat16)
        targets = torch.randint(0, vocab_size, (n_tokens,), device=device, dtype=torch.int64)
        targets[::8] = -100
        adv_weights = torch.randn((n_tokens,), device=device, dtype=torch.float32)

        def run_unchunked_rl_logp() -> None:
            h = hidden_base.detach().requires_grad_(True)
            z = F.linear(h, weight).float()
            lp = F.log_softmax(z, dim=-1)
            picked = lp.gather(1, targets.clamp(min=0).unsqueeze(1)).squeeze(1)
            loss = (picked * adv_weights * (targets != -100).float()).sum()
            loss.backward()

        try:
            u_gib, u_ms = _bench_cuda(run_unchunked_rl_logp)
            unchunked_res = {
                "status": "ok",
                "peak_delta_gib": u_gib,
                "median_ms": u_ms,
                "tok_per_s": round(n_tokens / (u_ms / 1000.0)),
            }
        except torch.cuda.OutOfMemoryError:
            _clear_cuda()
            unchunked_res = {"status": "oom", "peak_delta_gib": None, "median_ms": None}

        def run_myron_rl_logp() -> None:
            h = hidden_base.detach().requires_grad_(True)
            picked = chunked_token_logprobs(h, weight, targets, ignore_index=-100, chunk_size=1024)
            loss = (picked * adv_weights).sum()
            loss.backward()

        m_gib, m_ms = _bench_cuda(run_myron_rl_logp)
        myron_res = {
            "status": "ok",
            "peak_delta_gib": m_gib,
            "median_ms": m_ms,
            "tok_per_s": round(n_tokens / (m_ms / 1000.0)),
        }

        row: dict[str, Any] = {
            "n_tokens": n_tokens,
            "vocab_size": vocab_size,
            "unchunked_trl_style_logprobs": unchunked_res,
            "myron_chunked_token_logprobs": myron_res,
        }
        if unchunked_res["status"] == "ok" and unchunked_res["peak_delta_gib"] is not None:
            row["vram_reduction_x"] = round(unchunked_res["peak_delta_gib"] / max(1e-4, m_gib), 2)
        rows.append(row)
        _clear_cuda()

    return rows


def bench_delta_sync_and_rlvr_climb(device: torch.device, work_dir: Path) -> dict[str, Any]:
    """Measure LoRA+DeltaSidecar sync latency (in-memory & PEFT safetensors) + DAPO/GSPO RLVR climb."""
    torch.manual_seed(606)
    vocab, d_model, n_layers = 1024, 1024, 6

    class RlTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, d_model)
            self.layers = nn.ModuleList(
                [
                    nn.ModuleDict(
                        {
                            "q_proj": nn.Linear(d_model, d_model, bias=False),
                            "v_proj": nn.Linear(d_model, d_model, bias=False),
                            "o_proj": nn.Linear(d_model, d_model, bias=False),
                            "sidecar": DeltaSidecar(d_model, bottleneck=32),
                        }
                    )
                    for _ in range(n_layers)
                ]
            )
            self.head = nn.Linear(d_model, vocab, bias=False)

        def backbone(self, ids: torch.Tensor) -> torch.Tensor:
            x = self.emb(ids)
            steps = torch.arange(1, ids.shape[1] + 1, device=ids.device, dtype=x.dtype).view(1, -1, 1)
            x = x + (x.cumsum(dim=1) / steps)
            for lyr in self.layers:
                h = lyr["o_proj"](F.silu(lyr["q_proj"](x)) + lyr["v_proj"](x))
                x, _ = lyr["sidecar"](x + h)
                x = x.to(self.emb.weight.dtype)
            return x

    def make_actor():
        torch.manual_seed(818)
        m = RlTransformer().to(device=device, dtype=torch.bfloat16)
        inject_lora(m, target_suffixes=("q_proj", "v_proj", "o_proj"), rank=16, alpha=32.0)
        for lyr in m.layers:
            lyr["sidecar"].to(device=device, dtype=torch.float32)
            for p in lyr["sidecar"].parameters():
                p.requires_grad_(True)
        return m, m.backbone, m.head.weight

    actor, actor_bb, actor_head = make_actor()
    replica, rep_bb, rep_head = make_actor()
    full_model_bytes = sum(p.numel() * p.element_size() for p in actor.parameters())

    # 1. Pure in-memory GPU-to-GPU delta sync latency
    mem_mgr = AdapterDeltaSyncManager(transports=[InProcessRolloutTransport([replica])])
    mem_mgr.sync(actor)  # warmup
    mem_times = [mem_mgr.sync(actor).elapsed_ms for _ in range(10)]
    mem_times.sort()

    # 2. Disk-staged PEFT safetensors + replica delta sync latency (vLLM / SGLang load_inplace path)
    disk_mgr = AdapterDeltaSyncManager(
        transports=[InProcessRolloutTransport([replica])],
        staging_root=work_dir / "vllm_lora_staging",
    )
    disk_rec = disk_mgr.sync(actor)

    # Check post-sync parity probe
    probe_ids = torch.randint(0, vocab, (4, 32), device=device)
    with torch.no_grad():
        lp_a = chunked_token_logprobs(actor_bb(probe_ids[:, :-1]), actor_head, probe_ids[:, 1:])
        lp_r = chunked_token_logprobs(rep_bb(probe_ids[:, :-1]), rep_head, probe_ids[:, 1:])
    parity_err = float(torch.max(torch.abs(lp_a - lp_r)).item())
    del actor, replica
    _clear_cuda()

    # 3. End-to-End CUDA RLVR Run (DAPO vs GSPO on rule-based verifiable modular-checksum task)
    # Task: given prompt [a, b, c, d], reward tokens in {target_1, target_2} + penalize repetition!
    prompts = [
        GrpoGroupPromptBatch(
            prompt_ids=torch.tensor(
                [[10, 20, 30, 40], [15, 25, 35, 45], [12, 22, 32, 42], [18, 28, 38, 48]],
                device=device,
                dtype=torch.int64,
            ),
            prompt_meta=((100, 101), (200, 201), (300, 301), (400, 401)),
        )
    ]
    held_out_slice = [
        SftBatch(
            input_ids=torch.randint(0, vocab, (4, 24), device=device),
            labels=torch.randint(0, vocab, (4, 24), device=device),
        )
    ]

    def rule_verifier(comp_1d: torch.Tensor, targets_pair: object) -> float:
        t0, t1 = targets_pair  # type: ignore[misc]
        hits = ((comp_1d == int(t0)) | (comp_1d == int(t1))).float().mean().item()
        # Diversity bonus if both target symbols appear (prevents trivial 1-token repetition collapse)
        both = 0.25 if (bool((comp_1d == int(t0)).any()) and bool((comp_1d == int(t1)).any())) else 0.0
        return float(hits + both)

    mode_results: dict[str, Any] = {}
    for mode in ("dapo", "gspo"):
        _clear_cuda()
        base_alloc = torch.cuda.memory_allocated()
        run_d = work_dir / f"rl_{mode}"
        recipe = OnlineGrpoRecipe(
            model_builder=make_actor,
            prompt_batches=prompts,
            eval_slices={"held_out_general": held_out_slice},
            reward_verifier=rule_verifier,
            group_size=8,
            gen_len=16,
            mode=mode,  # type: ignore[arg-type]
            eps_low=0.20,
            eps_high=0.28,
            kl_beta=0.02,
            chunk_size=512,
        )
        CudaEngineRunner(
            RunConfig(
                run_dir=run_d,
                total_steps=30,
                lr=4e-3,
                warmup_steps=3,
                eval_every=15,
                ckpt_every=30,
                seed=2026,
            )
        ).run(recipe)
        peak_train_gib = round(max(0.0, float(torch.cuda.max_memory_allocated() - base_alloc) / GIB), 4)

        logs = [
            json.loads(line)
            for line in (run_d / "log.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        step_logs = [x for x in logs if x.get("event") == "step"]
        mode_results[mode] = {
            "step1_reward": round(float(step_logs[0]["mean_reward"]), 4),
            "step30_reward": round(float(step_logs[-1]["mean_reward"]), 4),
            "final_kl_div": round(float(step_logs[-1]["kl_div"]), 5),
            "peak_vram_gib_with_0gib_ref_kl": peak_train_gib,
        }

    return {
        "delta_weight_sync": {
            "full_model_mib": round(full_model_bytes / MIB, 2),
            "adapter_delta_mib": round(disk_rec.payload_bytes / MIB, 3),
            "payload_reduction_x": round(full_model_bytes / max(1, disk_rec.payload_bytes), 2),
            "in_memory_gpu_sync_median_ms": round(mem_times[len(mem_times) // 2], 4),
            "peft_safetensors_stage_and_sync_ms": disk_rec.elapsed_ms,
            "post_sync_parity_max_logprob_err": parity_err,
        },
        "rlvr_modes_30steps": mode_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/myron_slice4_bench"))
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    t0 = time.perf_counter()

    logprob_roofline = bench_248k_rl_token_logprobs(device)
    sync_and_rl = bench_delta_sync_and_rlvr_climb(device, args.work_dir)

    receipt = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "gpu_name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "total_vram_gib": round(props.total_memory / GIB, 2),
            "cpu_count": os.cpu_count(),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "rl_248k_token_logprobs": logprob_roofline,
        "delta_sync_and_rlvr": sync_and_rl,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
