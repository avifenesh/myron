"""Blackwell CUDA benchmark for zero-sync Triton chunked_head and RoutedAuthorMTP training_head."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from myron.backends.torch_cuda.kernels.chunked_head import (
    chunked_frozen_head_logprobs,
    chunked_linear_cross_entropy,
    chunked_token_logprobs,
)
from myron.recipes.routed_mtp import (
    RoutedAuthorMTP,
    RoutedMTPBatch,
    compute_routed_mtp_loss,
)


class _LegacySyncChunkedTokenLogprobs(torch.autograd.Function):
    """Exact pre-Triton baseline with per-tile .item() host-device syncs and FP32 [tile, V] copy."""

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int,
        chunk_size: int,
    ) -> torch.Tensor:
        orig_shape = hidden.shape[:-1]
        d_model = hidden.shape[-1]
        vocab_size = weight.shape[0]
        h_2d = hidden.reshape(-1, d_model)
        t_1d = targets.reshape(-1)
        n_rows = h_2d.shape[0]
        logp_out = torch.zeros((n_rows,), device=h_2d.device, dtype=torch.float32)
        lse_saved = torch.zeros((n_rows,), device=h_2d.device, dtype=torch.float32)
        tile_rows = min(max(1, n_rows), chunk_size)
        buf_io = torch.empty(
            (tile_rows, vocab_size), device=h_2d.device, dtype=weight.dtype
        )
        buf_fp32 = torch.empty(
            (tile_rows, vocab_size), device=h_2d.device, dtype=torch.float32
        )
        w_t = weight.t()
        for s in range(0, n_rows, chunk_size):
            e = min(n_rows, s + chunk_size)
            c_len = e - s
            t_c = t_1d[s:e]
            v_c = t_c != ignore_index
            if not bool(v_c.any().item()):
                continue
            h_w = h_2d[s:e].to(weight.dtype)
            io_slice = buf_io[:c_len]
            torch.mm(h_w, w_t, out=io_slice)
            z = buf_fp32[:c_len].copy_(io_slice)
            lse = torch.logsumexp(z, dim=-1)
            safe_t = t_c.clamp(min=0)
            gold_z = z.gather(1, safe_t.unsqueeze(1)).squeeze(1)
            lse_saved[s:e] = lse
            logp_out[s:e] = torch.where(v_c, gold_z - lse, torch.zeros_like(lse))
        del buf_fp32, buf_io
        ctx.save_for_backward(h_2d, weight, t_1d, lse_saved)
        ctx.orig_shape = orig_shape
        ctx.ignore_index = ignore_index
        ctx.chunk_size = chunk_size
        return logp_out.reshape(*orig_shape)

    @staticmethod
    def backward(ctx, grad_logp: torch.Tensor):
        h_2d, weight, t_1d, lse_saved = ctx.saved_tensors
        need_gh = bool(ctx.needs_input_grad[0])
        need_gw = bool(ctx.needs_input_grad[1])
        n_rows, d_model = h_2d.shape
        vocab_size = weight.shape[0]
        chunk_size = ctx.chunk_size
        ignore_index = ctx.ignore_index
        g_1d = grad_logp.reshape(-1).float()
        grad_h = torch.zeros_like(h_2d) if need_gh else None
        grad_w = torch.zeros_like(weight, dtype=torch.float32) if need_gw else None
        tile_rows = min(max(1, n_rows), chunk_size)
        buf_io = torch.empty(
            (tile_rows, vocab_size), device=h_2d.device, dtype=weight.dtype
        )
        buf_fp32 = torch.empty(
            (tile_rows, vocab_size), device=h_2d.device, dtype=torch.float32
        )
        pos_ones = torch.ones((tile_rows, 1), device=h_2d.device, dtype=torch.float32)
        w_t = weight.t()
        for s in range(0, n_rows, chunk_size):
            e = min(n_rows, s + chunk_size)
            c_len = e - s
            t_c = t_1d[s:e]
            v_c = t_c != ignore_index
            g_c = g_1d[s:e] * v_c.float()
            if not bool((g_c != 0.0).any().item()):
                continue
            h_w = h_2d[s:e].to(weight.dtype)
            io_slice = buf_io[:c_len]
            torch.mm(h_w, w_t, out=io_slice)
            z = buf_fp32[:c_len].copy_(io_slice)
            z.sub_(lse_saved[s:e].unsqueeze(1)).exp_().neg_()
            safe_t = t_c.clamp(min=0)
            z.scatter_add_(1, safe_t.unsqueeze(1), pos_ones[:c_len])
            z.mul_(g_c.unsqueeze(1))
            z_cast = io_slice.copy_(z)
            if grad_h is not None:
                torch.mm(z_cast, weight, out=grad_h[s:e])
            if grad_w is not None:
                grad_w.add_((z_cast.t() @ h_w).float())
        del buf_fp32, buf_io
        out_h = grad_h.reshape(*ctx.orig_shape, d_model) if grad_h is not None else None
        out_w = grad_w.to(weight.dtype) if grad_w is not None else None
        return out_h, out_w, None, None, None


class _SyntheticTrunk(nn.Module):
    def __init__(self, vocab: int, hidden: int, device: torch.device) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden, device=device, dtype=torch.bfloat16)
        self.p1 = nn.Linear(
            hidden, hidden, bias=False, device=device, dtype=torch.bfloat16
        )
        self.p2 = nn.Linear(
            hidden, hidden, bias=False, device=device, dtype=torch.bfloat16
        )

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        use_cache: bool = False,
        return_dict: bool = True,
    ):
        h1 = F.silu(self.p1(inputs_embeds))
        h2 = self.p2(h1)

        class _Out:
            last_hidden_state = h2
            hidden_states = (
                (inputs_embeds, h1, h1, h2, h2) if output_hidden_states else None
            )

        return _Out()


class _SyntheticFrozenCausalLM(nn.Module):
    """Synthetic frozen 2-layer 2560-d BF16 trunk + 151,936-vocab head (no pretrained weights)."""

    def __init__(
        self,
        vocab: int = 151936,
        hidden: int = 2560,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        dev = device or torch.device("cuda")
        self.model = _SyntheticTrunk(vocab, hidden, dev)
        self.lm_head = nn.Linear(
            hidden, vocab, bias=False, device=dev, dtype=torch.bfloat16
        )


def _bench_fn(
    fn: Callable[[], Any], warmup: int = 2, iters: int = 6
) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    times_ms: list[float] = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    inc_mib = (torch.cuda.max_memory_allocated() - base_mem) / (1024**2)
    return round(statistics.median(times_ms), 3), round(inc_mib, 2)


def bench_kernel_case(
    n_rows: int,
    hidden: int,
    vocab: int,
    tile: int,
    valid_ratio: float,
    interleaved: bool = False,
) -> dict[str, Any]:
    dev = torch.device("cuda")
    torch.manual_seed(691)
    h0 = (torch.randn(n_rows, hidden, device=dev, dtype=torch.bfloat16) * 0.2).detach()
    w_frozen = (
        torch.randn(vocab, hidden, device=dev, dtype=torch.bfloat16) * 0.05
    ).detach()
    targets = torch.randint(0, vocab, (n_rows,), device=dev)
    if valid_ratio < 1.0:
        if interleaved:
            seq_len = tile
            keep_len = round(seq_len * valid_ratio)
            t_2d = targets.view(-1, seq_len)
            t_2d[:, keep_len:] = -100
        else:
            n_valid_cut = round(n_rows * valid_ratio)
            targets[n_valid_cut:] = -100
    n_valid = int((targets != -100).sum().item())
    up = torch.randn(n_rows, device=dev, dtype=torch.float32)

    # Reference parity from legacy
    h_leg = h0.clone().requires_grad_(True)
    lp_leg = _LegacySyncChunkedTokenLogprobs.apply(h_leg, w_frozen, targets, -100, tile)
    (lp_leg * up).sum().backward()
    gh_leg = h_leg.grad.detach().clone()

    def _run_legacy() -> None:
        hx = h0.clone().requires_grad_(True)
        lp = _LegacySyncChunkedTokenLogprobs.apply(hx, w_frozen, targets, -100, tile)
        (lp * up).sum().backward()

    def _run_torch_nosync() -> tuple[torch.Tensor, torch.Tensor]:
        hx = h0.clone().requires_grad_(True)
        lp = chunked_token_logprobs(hx, w_frozen, targets, -100, tile, backend="torch")
        (lp * up).sum().backward()
        return lp.detach(), hx.grad.detach()

    def _run_triton_recompute() -> tuple[torch.Tensor, torch.Tensor]:
        hx = h0.clone().requires_grad_(True)
        lp = chunked_token_logprobs(hx, w_frozen, targets, -100, tile, backend="triton")
        (lp * up).sum().backward()
        return lp.detach(), hx.grad.detach()

    def _run_triton_frozen_precompute() -> tuple[torch.Tensor, torch.Tensor]:
        hx = h0.clone().requires_grad_(True)
        lp = chunked_frozen_head_logprobs(
            hx, w_frozen, targets, None, -100, tile, backend="triton"
        )
        (lp * up).sum().backward()
        return lp.detach(), hx.grad.detach()

    lp_tor, gh_tor = _run_torch_nosync()
    lp_tri, gh_tri = _run_triton_recompute()
    lp_pre, gh_pre = _run_triton_frozen_precompute()

    leg_ms, leg_mib = _bench_fn(_run_legacy)
    tor_ms, tor_mib = _bench_fn(_run_torch_nosync)
    tri_ms, tri_mib = _bench_fn(_run_triton_recompute)
    pre_ms, pre_mib = _bench_fn(_run_triton_frozen_precompute)

    # Also benchmark chunked_linear_cross_entropy (torch vs triton)
    def _run_ce_torch() -> torch.Tensor:
        hx = h0.clone().requires_grad_(True)
        loss = chunked_linear_cross_entropy(
            hx, w_frozen, targets, chunk_size=tile, backend="torch"
        )
        loss.backward()
        return hx.grad.detach()

    def _run_ce_triton() -> torch.Tensor:
        hx = h0.clone().requires_grad_(True)
        loss = chunked_linear_cross_entropy(
            hx, w_frozen, targets, chunk_size=tile, backend="triton"
        )
        loss.backward()
        return hx.grad.detach()

    gh_ce_tor = _run_ce_torch()
    gh_ce_tri = _run_ce_triton()
    ce_tor_ms, ce_tor_mib = _bench_fn(_run_ce_torch)
    ce_tri_ms, ce_tri_mib = _bench_fn(_run_ce_triton)

    return {
        "shape": {
            "rows": n_rows,
            "valid_rows": n_valid,
            "hidden": hidden,
            "vocab": vocab,
            "tile": tile,
        },
        "legacy_sync_fp32buf": {
            "median_ms": leg_ms,
            "valid_tok_per_s": round(n_valid / (leg_ms / 1000.0), 1),
            "incremental_mib": leg_mib,
        },
        "torch_nosync_fp32buf": {
            "median_ms": tor_ms,
            "valid_tok_per_s": round(n_valid / (tor_ms / 1000.0), 1),
            "speedup_vs_legacy": round(leg_ms / tor_ms, 3),
            "incremental_mib": tor_mib,
            "lp_max_abs_err": round(float((lp_tor - lp_leg).abs().max().item()), 7),
            "dh_max_abs_err": round(
                float((gh_tor.float() - gh_leg.float()).abs().max().item()), 7
            ),
        },
        "triton_recompute_default": {
            "median_ms": tri_ms,
            "valid_tok_per_s": round(n_valid / (tri_ms / 1000.0), 1),
            "speedup_vs_legacy": round(leg_ms / tri_ms, 3),
            "incremental_mib": tri_mib,
            "scratch_cut_ratio": round(leg_mib / max(tri_mib, 1e-3), 3),
            "lp_max_abs_err": round(float((lp_tri - lp_leg).abs().max().item()), 7),
            "dh_max_abs_err": round(
                float((gh_tri.float() - gh_leg.float()).abs().max().item()), 7
            ),
            "dh_cos_sim": round(
                float(
                    F.cosine_similarity(
                        gh_tri.float().flatten(), gh_leg.float().flatten(), dim=0
                    ).item()
                ),
                8,
            ),
        },
        "triton_frozen_precompute": {
            "median_ms": pre_ms,
            "valid_tok_per_s": round(n_valid / (pre_ms / 1000.0), 1),
            "speedup_vs_legacy": round(leg_ms / pre_ms, 3),
            "incremental_mib": pre_mib,
            "lp_max_abs_err": round(float((lp_pre - lp_leg).abs().max().item()), 7),
            "dh_cos_sim": round(
                float(
                    F.cosine_similarity(
                        gh_pre.float().flatten(), gh_leg.float().flatten(), dim=0
                    ).item()
                ),
                8,
            ),
        },
        "chunked_linear_ce_frozen_head": {
            "torch_median_ms": ce_tor_ms,
            "torch_incremental_mib": ce_tor_mib,
            "triton_median_ms": ce_tri_ms,
            "triton_incremental_mib": ce_tri_mib,
            "speedup_triton_vs_torch": round(ce_tor_ms / ce_tri_ms, 3),
            "dh_cos_sim": round(
                float(
                    F.cosine_similarity(
                        gh_ce_tri.float().flatten(), gh_ce_tor.float().flatten(), dim=0
                    ).item()
                ),
                8,
            ),
        },
    }


def bench_routed_author_mtp_e2e() -> dict[str, Any]:
    dev = torch.device("cuda")
    torch.manual_seed(1217)
    vocab, hidden = 151936, 2560
    bsz, seq_len, n_cands, horizons = 8, 304, 4, 4
    base_lm = _SyntheticFrozenCausalLM(vocab=vocab, hidden=hidden, device=dev)

    ids = torch.randint(0, vocab, (bsz, seq_len), device=dev)
    att = torch.ones((bsz, seq_len), device=dev, dtype=torch.long)
    att[:, 190:] = 0  # realistic ~62.5% valid density matching Stage 7 NTL passages!
    cands = torch.randint(0, 18, (bsz, n_cands), device=dev)
    w_mask = torch.ones((bsz, seq_len), device=dev, dtype=torch.float32)
    batch = RoutedMTPBatch(
        input_ids=ids,
        attention_mask=att,
        candidate_authors=cands,
        word_start_mask=w_mask,
    )
    valid_mtp_preds = int(
        sum(
            int((att[:, k:] * att[:, :-k]).sum().item()) * n_cands
            for k in range(1, horizons + 1)
        )
    )

    def _build_arm(training_head: str, adapter_bf16: bool) -> RoutedAuthorMTP:
        torch.manual_seed(777)
        m = RoutedAuthorMTP(
            base_lm,
            n_authors=18,
            horizons=horizons,
            n_heads=16,
            rank=24,
            alpha=48.0,
            vocab_tile_tokens=512,
            training_head=training_head,
            adapter_bf16=adapter_bf16,
        ).to(dev)
        m.train()
        return m

    # Baseline: monkey-patch legacy sync chunked logprobs temporarily to measure exact pre-PR step time
    import myron.recipes.routed_mtp as rmtp_mod

    orig_ctl = rmtp_mod.chunked_token_logprobs
    m_leg = _build_arm("recompute", False)
    try:
        rmtp_mod.chunked_token_logprobs = (
            lambda h, w, t, ignore_index=-100, chunk_size=512: (
                _LegacySyncChunkedTokenLogprobs.apply(h, w, t, ignore_index, chunk_size)
            )
        )
        torch.manual_seed(901)
        loss_leg, _ = compute_routed_mtp_loss(m_leg, batch)
        loss_leg.backward()
        grads_leg = torch.cat(
            [
                p.grad.detach().float().flatten()
                for p in m_leg.parameters()
                if p.grad is not None
            ]
        )

        def _step_leg(mod: RoutedAuthorMTP = m_leg) -> None:
            mod.zero_grad(set_to_none=True)
            loss, _ = compute_routed_mtp_loss(mod, batch)
            loss.backward()

        leg_ms, _ = _bench_fn(_step_leg, warmup=2, iters=6)
        leg_peak_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
    finally:
        rmtp_mod.chunked_token_logprobs = orig_ctl
    del m_leg
    torch.cuda.empty_cache()

    arms: dict[str, Any] = {
        "legacy_sync_fp32buf_recompute": {
            "median_step_ms": leg_ms,
            "valid_mtp_tok_per_s": round(valid_mtp_preds / (leg_ms / 1000.0), 1),
            "peak_allocated_mib": leg_peak_mib,
        }
    }

    for arm_name, thead, abf16 in [
        ("triton_recompute_default", "recompute", False),
        ("triton_precompute_fp32_lora", "precompute", False),
        ("triton_precompute_bf16_lora", "precompute", True),
    ]:
        m = _build_arm(thead, abf16)
        torch.manual_seed(901)
        loss_a, _ = compute_routed_mtp_loss(m, batch)
        loss_a.backward()
        grads_a = torch.cat(
            [
                p.grad.detach().float().flatten()
                for p in m.parameters()
                if p.grad is not None
            ]
        )
        loss_err = float(
            (loss_a.detach().float() - loss_leg.detach().float()).abs().item()
        )
        g_cos = float(F.cosine_similarity(grads_a, grads_leg, dim=0).item())

        def _step_m(mod: RoutedAuthorMTP = m) -> None:
            mod.zero_grad(set_to_none=True)
            loss, _ = compute_routed_mtp_loss(mod, batch)
            loss.backward()

        ms, _ = _bench_fn(_step_m, warmup=2, iters=6)
        peak_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        arms[arm_name] = {
            "median_step_ms": ms,
            "valid_mtp_tok_per_s": round(valid_mtp_preds / (ms / 1000.0), 1),
            "speedup_vs_legacy": round(leg_ms / ms, 3),
            "peak_allocated_mib": peak_mib,
            "loss_abs_err_vs_legacy": round(loss_err, 7),
            "all_param_grad_cos_vs_legacy": round(g_cos, 7),
        }
        del m
        torch.cuda.empty_cache()

    return {
        "workload": {
            "batch_rows": bsz,
            "seq_len": seq_len,
            "valid_len": 190,
            "candidates_per_row": n_cands,
            "horizons": horizons,
            "valid_mtp_vocab_predictions_per_step": valid_mtp_preds,
            "vocab_size": vocab,
            "hidden_size": hidden,
            "vocab_tile_tokens": 512,
        },
        "arms": arms,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        default="benchmarks/receipts/chunked_head_triton_blackwell.json",
    )
    args = ap.parse_args()

    import triton

    dev_props = torch.cuda.get_device_properties(0)
    receipt = {
        "benchmark": "chunked_head_triton_and_routed_mtp_precompute",
        "command": "python benchmarks/bench_chunked_head_triton_cuda.py",
        "environment": {
            "hardware": dev_props.name,
            "compute_capability": f"{dev_props.major}.{dev_props.minor}",
            "total_vram_mib": round(dev_props.total_memory / (1024**2), 2),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "triton_version": triton.__version__,
        },
        "kernel_cases": {
            "qwen3_152k_full_valid": bench_kernel_case(16384, 2560, 151936, 512, 1.0),
            "qwen3_152k_62p5_contiguous_valid": bench_kernel_case(
                16384, 2560, 151936, 512, 0.625, interleaved=False
            ),
            "qwen3_152k_62p5_interleaved_valid": bench_kernel_case(
                16384, 2560, 151936, 512, 0.625, interleaved=True
            ),
            "qwen38_248k_full_valid": bench_kernel_case(16384, 2560, 248320, 1024, 1.0),
        },
        "routed_author_mtp_e2e": bench_routed_author_mtp_e2e(),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
