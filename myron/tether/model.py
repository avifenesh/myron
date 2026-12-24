"""Qwen4-35B-A3B Tether (v1, v2, v3 & v4): Zero-KV Target-State Block Drafter.

Architectural progression (all 0.00 bytes draft KV cache at any sequence length or concurrency):
  - v1: 1-stream mixed hidden conditioning + 4 strided QSA KV caches + Top-64 TokenFeedbackCell.
  - v2 (`hc_count = 4`): Zero-compute pre-final-mixer 4-stream Hyper-Connection state `[..., 8192]`
        + 5 strided QSA KV caches `(11, 19, 27, 35, 39)` + clean `pre_head_norm`.
  - v3 (`tether_version = 3`): GDN state readout + Dynamic Causal Conv + Rank-256 Trilinear Selector.
  - v4 (`tether_version = 4`, Unified Zero-KV Target-State & Lexical-Memory Tether):
      1. Zero-param O(1) Target PLE 3-gram Lookup Tether (`layers[1].ple.ple_embedding`, `20.5B` params
         already resident in RAM/VRAM) at both Layer-0 input and sequential `TokenFeedbackCell`, trained
         with coordinated `20%` PLE-dropout for zero-page-fault SSD-offload compatibility.
      2. Zero-copy `Sink(8) + Local(120)` (`W = 128`) QSA KV cross-attention over Qwen4's top 5 upper-half
         semantic attention layers `(23, 27, 31, 35, 39)` (`0.00 B` draft KV cache, `0` GDN matrix traffic).
      3. Native `d_draft = 2048`, `intermediate_size = 4096` trunk with split `gate_proj` + `up_proj`
         (unlocking oMLX's fused `vk_swiglu_sg8` & `vk_qmm_sg8` Metal kernels across 100% of trunk projections)
         + `GroupedDynamicCausalConv` + `0`-vocab-param Top-64 `lm_head` `TokenFeedbackCell` (`d_fb = 768`)
         + 2-stage DAgger on-policy self-rollout.
"""

from __future__ import annotations

import warnings
import dataclasses
import json
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def compact_draft_enabled(cfg, device: torch.device) -> bool:
    if not cfg.use_trilinear_selector or cfg.vocab_size != 248320:
        return False
    default = "98304" if torch.cuda.get_device_capability(device) == (12, 1) else "0"
    limit = int(os.getenv("QWEN4_TETHER_DRAFT_VOCAB_LIMIT", default))
    if limit not in (0, 98304):
        raise ValueError("Draft vocab limit must be 0 or 98304")
    return limit != 0


def compact_head_rows(weight: torch.Tensor) -> torch.Tensor:
    if weight.shape[0] < 248320:
        raise ValueError("Compact head requires a complete vocabulary")
    return torch.cat((weight[:98304], weight[248000:248320]), dim=0)


def global_draft_topk(logits: torch.Tensor, k: int, topk=torch.topk):
    vals, ids = topk(logits, k)
    return vals, torch.where(ids < 98304, ids, ids + 149696)


if _HAS_TRITON:

    @triton.jit
    def _zc_rmsnorm_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        eps,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        m = cols < D
        x = tl.load(x_ptr + row * D + cols, mask=m, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + cols, mask=m, other=0.0).to(tl.float32)
        rrms = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        y = (x * rrms) * (1.0 + w)
        tl.store(y_ptr + row * D + cols, y.to(x_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _per_stream_zc_rmsnorm_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        eps,
        HC: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        hc_idx = pid % HC
        cols = tl.arange(0, BLOCK_D)
        m = cols < D
        x = tl.load(x_ptr + pid * D + cols, mask=m, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + hc_idx * D + cols, mask=m, other=0.0).to(tl.float32)
        rrms = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
        y = (x * rrms) * (1.0 + w)
        tl.store(y_ptr + pid * D + cols, y.to(x_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _dyn_conv_k2_kernel(
        x_ptr,
        dyn_ptr,
        base_ptr,
        y_ptr,
        K_LEN,
        H: tl.constexpr,
        G: tl.constexpr,
        GS: tl.constexpr,
        SET_IDX: tl.constexpr,
        GP: tl.constexpr = 0,
    ):
        # GP: G rounded up to a power of two (tl.arange needs one); extra groups are masked off.
        pid = tl.program_id(0).to(tl.int64)
        t = pid % K_LEN
        g_offs = tl.arange(0, GP if GP > 0 else G)[:, None]
        s_offs = tl.arange(0, GS)[None, :]
        c_offs = g_offs * GS + s_offs
        g_ok = g_offs < G
        c_ok = g_ok & (s_offs < GS)

        x0 = tl.load(x_ptr + pid * H + c_offs, mask=c_ok, other=0.0).to(tl.float32)
        b0 = tl.load(base_ptr + (SET_IDX * 2 + 0) * H + c_offs, mask=c_ok, other=0.0).to(tl.float32)
        d0 = tl.load(dyn_ptr + ((pid * 2 + SET_IDX) * 2 + 0) * G + g_offs, mask=g_ok, other=0.0).to(tl.float32)
        acc = (b0 + d0) * x0

        if t > 0:
            x1 = tl.load(x_ptr + (pid - 1) * H + c_offs, mask=c_ok, other=0.0).to(tl.float32)
            b1 = tl.load(base_ptr + (SET_IDX * 2 + 1) * H + c_offs, mask=c_ok, other=0.0).to(tl.float32)
            d1 = tl.load(dyn_ptr + ((pid * 2 + SET_IDX) * 2 + 1) * G + g_offs, mask=g_ok, other=0.0).to(tl.float32)
            acc += (b1 + d1) * x1

        tl.store(y_ptr + pid * H + c_offs, acc.to(x_ptr.dtype.element_ty), mask=c_ok)

    @triton.jit
    def _trilinear_select_greedy_kernel(
        top_vals_ptr,
        top_ids_ptr,
        proj_ptr,
        bonus_ptr,
        pcb_ptr,
        scb_ptr,
        out_ptr,
        rec_k_out_ptr,
        conf_out_ptr,
        FIXED_COST: tl.constexpr,
        MIN_K: tl.constexpr,
        PROB_SQ: tl.constexpr,
        CONF_SCALE: tl.constexpr,
        K_BLK: tl.constexpr,
        C: tl.constexpr,
        R: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        pred = tl.load(bonus_ptr + b).to(tl.int64)
        c_offs = tl.arange(0, C)[:, None]
        r_offs = tl.arange(0, R)[None, :]
        c_1d = tl.arange(0, C)
        survival = 1.0
        expected = 1.0
        best_rate = -1.0
        prefix = 1

        for s in tl.static_range(K_BLK):
            row = b * K_BLK + s
            cand_ids = tl.load(top_ids_ptr + row * C + c_1d).to(tl.int64)
            unary = tl.load(top_vals_ptr + row * C + c_1d).to(tl.float32)
            pj = tl.load(proj_ptr + row * R + r_offs).to(tl.float32)
            pc = tl.load(pcb_ptr + pred * R + r_offs).to(tl.float32)
            sc = tl.load(scb_ptr + cand_ids[:, None] * R + r_offs).to(tl.float32)
            scores = unary + tl.sum((pc * pj) * sc, axis=1)
            pick = tl.argmax(scores, axis=0)
            pred = tl.sum(tl.where(c_1d == pick, cand_ids, 0), axis=0)
            tl.store(out_ptr + row, pred)
            if rec_k_out_ptr is not None or conf_out_ptr is not None:
                # C equals the exact shortlist length, so no lanes are padded.
                shifted = scores - tl.max(scores, axis=0)
                if conf_out_ptr is not None:
                    tl.store(conf_out_ptr + row, 1.0 / tl.sum(tl.exp(shifted), axis=0))
                if rec_k_out_ptr is not None:
                    prob = 1.0 / tl.sum(tl.exp(shifted * CONF_SCALE), axis=0)
                    survival *= prob * prob if PROB_SQ else prob
                    expected += survival
                    rate = expected / (FIXED_COST + s + 1)
                    prefix = tl.where(rate > best_rate, s + 1, prefix)
                    best_rate = tl.maximum(best_rate, rate)
        if rec_k_out_ptr is not None:
            tl.store(rec_k_out_ptr + b, tl.maximum(prefix, MIN_K))

    @triton.jit
    def _indexed_gdn_readout_kernel(
        q_ptr,
        ssm_pool_ptr,
        slot_ids_ptr,
        y_ptr,
        ssm_stride_slot,
        ssm_stride_hv,
        ssm_stride_dv,
        num_slots,
        SCALE: tl.constexpr,
        K_LEN: tl.constexpr,
        HK: tl.constexpr,
        HV: tl.constexpr,
        DV: tl.constexpr,
        DK: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        hv = tl.program_id(1).to(tl.int64)
        v_blk = tl.program_id(2).to(tl.int64)
        v_offs = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)
        v_mask = v_offs < DV

        slot_id = tl.load(slot_ids_ptr + b).to(tl.int64)
        valid = (slot_id > 0) & (slot_id < num_slots)
        if not valid:
            z = tl.zeros([BLOCK_V], dtype=tl.bfloat16)
            for k_i in tl.static_range(K_LEN):
                y_off = ((b * K_LEN + k_i) * HV + hv) * DV + v_offs
                tl.store(y_ptr + y_off, z, mask=v_mask)
            return

        kh = hv // (HV // HK)
        dk_offs = tl.arange(0, DK)
        s_ptrs = (
            ssm_pool_ptr
            + slot_id * ssm_stride_slot
            + hv * ssm_stride_hv
            + v_offs[:, None].to(tl.int64) * ssm_stride_dv
            + dk_offs[None, :].to(tl.int64)
        )
        s_tile = tl.load(s_ptrs, mask=v_mask[:, None], other=0.0).to(tl.float32)

        for k_i in tl.static_range(K_LEN):
            q_off = ((b * K_LEN + k_i) * HK + kh) * DK + dk_offs
            qk = tl.load(q_ptr + q_off).to(tl.float32)
            q_scale = tl.rsqrt(tl.sum(qk * qk, axis=0) + 1e-6) * SCALE
            q_norm = qk * q_scale
            yk = tl.sum(s_tile * q_norm[None, :], axis=1)
            y_off = ((b * K_LEN + k_i) * HV + hv) * DV + v_offs
            tl.store(y_ptr + y_off, yk.to(tl.bfloat16), mask=v_mask)

    @triton.jit
    def _paged_kv_cross_attn_kernel(
        q_ptr,
        kvc_ptr,
        bt_ptr,
        anchor_pos_ptr,
        out_ptr,
        kv_stride_blk,
        kv_stride_h,
        kv_stride_tok,
        bt_stride_b,
        bt_cols,
        num_kv_blocks,
        k_scale,
        v_scale,
        QK_SCALE: tl.constexpr,
        HKV: tl.constexpr,
        M_Q: tl.constexpr,
        M_PAD: tl.constexpr,
        D_HALF: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        WIN: tl.constexpr,
        SINK: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        kv_h = tl.program_id(1).to(tl.int64)

        m_offs = tl.arange(0, M_PAD)
        m_mask = m_offs < M_Q
        d_lo = tl.arange(0, D_HALF)
        d_hi = D_HALF + tl.arange(0, D_HALF)
        D_FULL: tl.constexpr = 2 * D_HALF

        q_base = q_ptr + (b * HKV + kv_h) * (M_Q * D_FULL)
        q_lo = tl.load(
            q_base + m_offs[:, None] * D_FULL + d_lo[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        q_hi = tl.load(
            q_base + m_offs[:, None] * D_FULL + d_hi[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        anc = tl.maximum(tl.load(anchor_pos_ptr + b).to(tl.int64), 0)
        actual_len = tl.minimum(tl.cast(WIN, tl.int64), anc + 1)

        m_i = tl.full([M_PAD], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([M_PAD], dtype=tl.float32)
        acc_lo = tl.zeros([M_PAD, D_HALF], dtype=tl.float32)
        acc_hi = tl.zeros([M_PAD, D_HALF], dtype=tl.float32)
        eff_qk_scale = QK_SCALE * k_scale

        for start_n in range(0, actual_len, BLOCK_N):
            offs_n = (start_n + tl.arange(0, BLOCK_N)).to(tl.int64)
            in_win = offs_n < actual_len
            if SINK > 0:
                seq_pos = tl.where(
                    (anc >= WIN) & (offs_n >= SINK),
                    anc - (WIN - 1) + offs_n,
                    offs_n,
                )
            else:
                seq_pos = tl.where(
                    anc >= WIN,
                    anc - (WIN - 1) + offs_n,
                    offs_n,
                )
            safe_pos = tl.maximum(seq_pos, 0)
            blk_num = tl.minimum(safe_pos // PAGE_SIZE, bt_cols - 1)
            blk_off = safe_pos % PAGE_SIZE

            phys_blk = tl.load(
                bt_ptr + b * bt_stride_b + blk_num,
                mask=in_win,
                other=0,
            ).to(tl.int64)
            load_kv = in_win & (phys_blk > 0) & (phys_blk < num_kv_blocks)
            valid_kv = load_kv | (offs_n == 0)
            phys_safe = tl.where(load_kv, phys_blk, 0)

            row_ptrs = (
                kvc_ptr
                + phys_safe[:, None] * kv_stride_blk
                + kv_h * kv_stride_h
                + blk_off[:, None] * kv_stride_tok
            )
            k_lo = tl.load(row_ptrs + d_lo[None, :], mask=load_kv[:, None], other=0.0).to(tl.bfloat16)
            k_hi = tl.load(row_ptrs + d_hi[None, :], mask=load_kv[:, None], other=0.0).to(tl.bfloat16)

            qk = (tl.dot(q_lo, tl.trans(k_lo)) + tl.dot(q_hi, tl.trans(k_hi))) * eff_qk_scale
            qk = tl.where(valid_kv[None, :], qk, float("-inf"))

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new[:, None])
            p = tl.where(valid_kv[None, :], p, 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)

            v_lo = tl.load(row_ptrs + (D_FULL + d_lo)[None, :], mask=load_kv[:, None], other=0.0).to(tl.bfloat16)
            v_hi = tl.load(row_ptrs + (D_FULL + d_hi)[None, :], mask=load_kv[:, None], other=0.0).to(tl.bfloat16)
            p_bf16 = p.to(tl.bfloat16)
            acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf16, v_lo)
            acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf16, v_hi)
            m_i = m_new

        inv_l = (1.0 / tl.maximum(l_i, 1e-12)) * v_scale
        out_lo = (acc_lo * inv_l[:, None]).to(tl.bfloat16)
        out_hi = (acc_hi * inv_l[:, None]).to(tl.bfloat16)

        out_base = out_ptr + (b * HKV + kv_h) * (M_Q * D_FULL)
        tl.store(
            out_base + m_offs[:, None] * D_FULL + d_lo[None, :],
            out_lo,
            mask=m_mask[:, None],
        )
        tl.store(
            out_base + m_offs[:, None] * D_FULL + d_hi[None, :],
            out_hi,
            mask=m_mask[:, None],
        )


@dataclasses.dataclass
class Qwen4TetherConfig:
    model_type: str = "qwen4_tether"
    tether_version: int = 2
    target_model_type: str = "qwen4_moe"
    hidden_size: int = 2048
    hc_count: int = 4
    use_anchor_residual: bool = False
    clamp_feedback_gate: bool = False
    d_draft: int = 1280
    intermediate_size: int = 3584
    num_draft_layers: int = 5
    max_block_size: int = 8
    default_block_size: int = 8
    target_kv_layer_ids: tuple[int, ...] = (11, 19, 27, 35, 39)
    target_num_kv_heads: int = 2
    target_head_dim: int = 256
    cross_num_q_heads: int = 8
    self_num_heads: int = 20
    self_head_dim: int = 64
    rotary_dim: int = 64
    rope_theta: float = 10_000_000.0
    kv_window_size: int = 512
    rms_norm_eps: float = 1e-6
    vocab_size: int = 248320
    teacher_top_k: int = 128
    # The target's served logits are softcap * tanh(multiplier * z / softcap) (Glimmer: 0.196, 20).
    # Training and drafting must apply the same map to the student's logits (1.0 / 0.0: raw z).
    logit_multiplier: float = 1.0
    logit_softcap: float = 0.0
    shortlist_k: int = 64
    base_loss_share: float = 0.50
    dpace_survival_floor: float = 0.25
    feedback_from_slot0: bool = False
    slot0_weight_boost: float = 2.0
    # v3 Zero-KV GDN state readout + Dynamic Causal Conv + Fused Trilinear Selector
    use_gdn_state_readout: bool = False
    target_gdn_layer_ids: tuple[int, ...] = (10, 18, 26, 34, 38)
    target_gdn_num_k_heads: int = 16
    target_gdn_num_v_heads: int = 32
    target_gdn_head_k_dim: int = 128
    target_gdn_head_v_dim: int = 128
    use_dynamic_conv: bool = False
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    use_trilinear_selector: bool = False
    selector_rank: int = 256
    selector_top_k: int = 16
    # v4 Unified Zero-KV Target-PLE + Sink+Local QSA Window + Split-SwiGLU sg8 + Top-64 Feedback
    kv_sink_tokens: int = 0
    use_ple_ngram: bool = False
    ple_in_feedback: bool = False
    ple_embed_dim: int = 2048
    ple_dropout: float = 0.30
    eos_token_id: int = 248044
    split_swiglu_proj: bool = False
    feedback_dim: int = 0
    # Per target KV layer: True when that target layer has no positional encoding (NoPE). Its keys
    # carry no rotation, so the draft query is not rotated either. Empty means every layer is RoPE.
    target_kv_nope: tuple[bool, ...] = ()
    target_family: str = "qwen4"
    # Reader of the target caches: "tether" (learned q norm, static gate) or "glimmer" (GlimmerKvRead: the
    # target layer's own read op with the Tether's own projections).
    cross_reader: str = "tether"
    qk_scale_factor: float = 0.0
    # Glimmer's own post-attention norm uses 1e-8; a trained reader whose gate closes drives the norm input to ~0,
    # where 1e-8 gives non-finite gradients in bf16 (phase-1 blocks 5, 7, g13). 1e-5 in fp32 keeps the forward at
    # cos >= 0.9999 against the target layer (tools/tether/glimmer_reader_check.py).
    reader_post_norm_eps: float = 1e-5
    # Per target KV layer: the window the read covers (0: the whole context up to the anchor). Empty: the
    # global kv_window_size / kv_sink_tokens window for every layer.
    target_kv_windows: tuple[int, ...] = ()
    # Draft slot s queries at anchor + query_pos_offset + s (1: the position of the token it continues).
    query_pos_offset: int = 0
    use_token_feedback: bool = True
    # Baseline for read-set studies: every reader returns zero (the drafter sees only the final state and token).
    no_read: bool = False
    # Second reader per draft layer (Nemotron stage-A "SSM reader" analog): aux_kv_layer_ids[i] is read by draft
    # layer i before its main reader, with the local window aux_kv_windows[i]. Dropped at the stage conversion.
    aux_kv_layer_ids: tuple[int, ...] = ()
    aux_kv_windows: tuple[int, ...] = ()
    # Nemotron dual-state output: pre_head_norm(anchor_hidden + out_proj(...)) when use_anchor_residual.
    residual_output_norm: bool = False
    # Token-feedback cell input: state_norm(state) (True) or the raw state as in dual_state (False; overflows bf16)
    feedback_norm_state_input: bool = True

    @classmethod
    def v1_compat_defaults(cls) -> dict[str, Any]:
        """Defaults for v1 checkpoints (`config.json` without `tether_version` / `hc_count`)."""
        return {
            "tether_version": 1,
            "hc_count": 1,
            "use_anchor_residual": True,
            "clamp_feedback_gate": True,
            "d_draft": 1024,
            "intermediate_size": 2816,
            "num_draft_layers": 4,
            "target_kv_layer_ids": (15, 23, 31, 39),
            "self_num_heads": 16,
            "self_head_dim": 64,
            "kv_window_size": 1024,
            "teacher_top_k": 64,
            "shortlist_k": 64,
            "base_loss_share": 0.35,
            "dpace_survival_floor": 0.20,
            "feedback_from_slot0": False,
            "slot0_weight_boost": 1.0,
        }

    @classmethod
    def v3_defaults(cls) -> Qwen4TetherConfig:
        """Zero-KV Tether v3: GDN recurrent state readout + Dynamic Causal Conv + Fused Rank-256 Selector."""
        return cls(
            tether_version=3,
            hc_count=4,
            use_anchor_residual=False,
            clamp_feedback_gate=False,
            d_draft=1280,
            intermediate_size=3584,
            num_draft_layers=5,
            target_kv_layer_ids=(11, 19, 27, 35, 39),
            kv_window_size=512,
            teacher_top_k=128,
            shortlist_k=16,
            base_loss_share=0.45,
            dpace_survival_floor=0.25,
            feedback_from_slot0=True,
            slot0_weight_boost=1.8,
            use_gdn_state_readout=True,
            target_gdn_layer_ids=(10, 18, 26, 34, 38),
            target_gdn_num_k_heads=16,
            target_gdn_num_v_heads=32,
            target_gdn_head_k_dim=128,
            target_gdn_head_v_dim=128,
            use_dynamic_conv=True,
            conv_kernel_size=2,
            conv_group_size=16,
            use_trilinear_selector=True,
            selector_rank=256,
            selector_top_k=16,
        )

    @classmethod
    def glimmer_defaults(cls, num_draft_layers: int = 5, *, d_draft: int = 2048,
                         kv_window_size: int = 1024, kv_sink_tokens: int = 16) -> Qwen4TetherConfig:
        """A small Tether for Muse Glimmer 1.5 (dense, 52 layers, 3 sliding RoPE : 1 full NoPE).

        It reads the upper full-attention layers, which are NoPE and hold the whole context; one
        hidden stream of width 6656; no n-gram table; the target's vocabulary and EOS.
        """
        nope_layers = tuple(range(3, 52, 4))  # 3, 7, ..., 51: Glimmer's full-attention layers
        kv_layers = nope_layers[-num_draft_layers:]
        return cls(
            tether_version=4,
            target_model_type="muse_glimmer_text",
            target_family="glimmer",
            hidden_size=6656,
            hc_count=1,
            use_anchor_residual=False,
            clamp_feedback_gate=False,
            d_draft=d_draft,
            intermediate_size=2 * d_draft,
            num_draft_layers=num_draft_layers,
            target_kv_layer_ids=kv_layers,
            target_kv_nope=(True,) * len(kv_layers),
            target_num_kv_heads=2,
            target_head_dim=128,
            cross_num_q_heads=8,
            self_num_heads=d_draft // 128,
            self_head_dim=128,
            rotary_dim=128,
            rope_theta=500_000.0,
            kv_window_size=kv_window_size,
            kv_sink_tokens=kv_sink_tokens,
            rms_norm_eps=1e-5,
            vocab_size=202048,
            eos_token_id=200001,
            teacher_top_k=128,
            shortlist_k=64,
            base_loss_share=0.50,
            dpace_survival_floor=0.25,
            feedback_from_slot0=True,
            slot0_weight_boost=1.8,
            use_dynamic_conv=True,
            use_ple_ngram=False,
            split_swiglu_proj=True,
            feedback_dim=768,
        )

    @classmethod
    def v4_defaults(
        cls,
        num_draft_layers: int = 5,
        *,
        use_gdn_state_readout: bool = False,
        use_trilinear_selector: bool = False,
        kv_window_size: int = 128,
        kv_sink_tokens: int = 8,
    ) -> Qwen4TetherConfig:
        """Unified Pure Zero-KV Tether v4: Target PLE 3-gram + Sink+Local QSA KV (+ optional Zero-KV GDN state readout)
        + d_draft=2048 split-SwiGLU (`vk_swiglu_sg8`) + Dynamic Conv + (Fused Rank-256 Selector or Top-64 Feedback)."""
        if use_gdn_state_readout and num_draft_layers == 5:
            kv_layers = (11, 19, 27, 35, 39)
            gdn_layers = (10, 18, 26, 34, 38)
        else:
            all_upper_qsa = (15, 19, 23, 27, 31, 35, 39)
            kv_layers = (
                all_upper_qsa[-num_draft_layers:]
                if num_draft_layers <= len(all_upper_qsa)
                else (23, 27, 31, 35, 39)
            )
            gdn_layers = (10, 18, 26, 34, 38)
        return cls(
            tether_version=4,
            hc_count=4,
            use_anchor_residual=False,
            clamp_feedback_gate=False,
            d_draft=2048,
            intermediate_size=4096,
            num_draft_layers=num_draft_layers,
            target_kv_layer_ids=kv_layers,
            cross_num_q_heads=8,
            self_num_heads=16,
            self_head_dim=128,
            kv_window_size=kv_window_size,
            kv_sink_tokens=kv_sink_tokens,
            teacher_top_k=128,
            shortlist_k=(16 if use_trilinear_selector else 64),
            base_loss_share=(0.45 if use_trilinear_selector else 0.50),
            dpace_survival_floor=0.25,
            feedback_from_slot0=True,
            slot0_weight_boost=2.0,
            use_gdn_state_readout=use_gdn_state_readout,
            target_gdn_layer_ids=gdn_layers,
            target_gdn_num_k_heads=16,
            target_gdn_num_v_heads=32,
            target_gdn_head_k_dim=128,
            target_gdn_head_v_dim=128,
            use_dynamic_conv=True,
            conv_kernel_size=2,
            conv_group_size=16,
            use_trilinear_selector=use_trilinear_selector,
            selector_rank=256,
            selector_top_k=16,
            use_ple_ngram=True,
            ple_in_feedback=False,
            ple_embed_dim=2048,
            ple_dropout=0.30,
            eos_token_id=248044,
            split_swiglu_proj=True,
            feedback_dim=(0 if use_trilinear_selector else 768),
        )

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["target_kv_layer_ids"] = list(self.target_kv_layer_ids)
        d["target_gdn_layer_ids"] = list(self.target_gdn_layer_ids)
        d["target_kv_nope"] = [bool(x) for x in self.target_kv_nope]
        d["architectures"] = ["Qwen4TetherModel"]
        d["dtype"] = "bfloat16"
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Qwen4TetherConfig:
        valid = {f.name for f in dataclasses.fields(cls)}
        merged: dict[str, Any] = {}
        if "tether_version" not in d and "hc_count" not in d:
            merged.update(cls.v1_compat_defaults())
        for k, v in d.items():
            if k in valid:
                merged[k] = v
        if "feedback_norm_state_input" not in d and d.get("use_token_feedback", True):
            # Before the flag existed the cell read the raw state exactly when the gate was clamped (dual_state).
            # Infer that, and say so: a runtime must not guess this differently.
            inferred = not bool(merged.get("clamp_feedback_gate", False))
            warnings.warn(f"tether config has token feedback but no feedback_norm_state_input; inferred {inferred} "
                          "from clamp_feedback_gate (write the flag into config.json)", stacklevel=2)
            merged["feedback_norm_state_input"] = inferred
        if "target_kv_layer_ids" in merged:
            merged["target_kv_layer_ids"] = tuple(int(x) for x in merged["target_kv_layer_ids"])
        if "target_gdn_layer_ids" in merged:
            merged["target_gdn_layer_ids"] = tuple(int(x) for x in merged["target_gdn_layer_ids"])
        if "target_kv_nope" in merged:
            merged["target_kv_nope"] = tuple(bool(x) for x in merged["target_kv_nope"])
        for key in ("aux_kv_layer_ids", "aux_kv_windows"):
            if key in merged:
                merged[key] = tuple(int(x) for x in merged[key])
        if "target_kv_windows" in merged:
            merged["target_kv_windows"] = tuple(int(x) for x in merged["target_kv_windows"])
        return cls(**merged)

    def save_pretrained(self, save_dir: str | Path) -> None:
        p = Path(save_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "config.json").write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_pretrained(cls, load_dir: str | Path) -> Qwen4TetherConfig:
        p = Path(load_dir)
        cfg_path = p / "config.json" if p.is_dir() else p
        return cls.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))


class Qwen4ZeroCenteredRMSNorm(nn.Module):
    """Exact Qwen4 `(1.0 + weight) * x * rsqrt(mean(x^2) + eps)` RMSNorm (zero-initialized weight)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _HAS_TRITON and x.is_cuda and not torch.is_grad_enabled() and not x.requires_grad:
            d = x.shape[-1]
            if d <= 4096:
                x_c = x.contiguous()
                y = torch.empty_like(x_c)
                n_rows = x_c.numel() // d
                if n_rows > 0:
                    _zc_rmsnorm_kernel[(n_rows,)](
                        x_c,
                        self.weight,
                        y,
                        self.eps,
                        D=d,
                        BLOCK_D=triton.next_power_of_2(d),
                    )
                return y
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * (1.0 + self.weight.float())).to(x.dtype)


class PerStreamZeroCenteredRMSNorm(nn.Module):
    """Per-stream zero-centered RMSNorm normalizing each of `hc_count` streams of width `hidden_size`."""

    def __init__(self, hc_count: int, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hc_count, hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _HAS_TRITON and x.is_cuda and not torch.is_grad_enabled() and not x.requires_grad:
            d = self.hidden_size
            if d <= 4096:
                x_c = x.contiguous()
                y = torch.empty_like(x_c)
                n_rows = x_c.numel() // d
                if n_rows > 0:
                    _per_stream_zc_rmsnorm_kernel[(n_rows,)](
                        x_c,
                        self.weight,
                        y,
                        self.eps,
                        HC=self.hc_count,
                        D=d,
                        BLOCK_D=triton.next_power_of_2(d),
                    )
                return y
        orig_shape = x.shape
        x4 = x.view(*orig_shape[:-1], self.hc_count, self.hidden_size).float()
        normed = x4 * torch.rsqrt(x4.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        scaled = (normed * (1.0 + self.weight.float())).to(x.dtype)
        return scaled.reshape(orig_shape)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_partial_neox_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply NeoX RoPE on leading `rotary_dim = cos.shape[-1]` channels of `x: [..., head_dim]`."""
    rot_dim = cos.shape[-1]
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    rotated = (x_rot * cos) + (rotate_half(x_rot) * sin)
    return torch.cat((rotated, x_pass), dim=-1)


def compute_qwen4_ple_ngram_ids(
    prev2_ids: torch.Tensor,
    prev1_ids: torch.Tensor,
    curr_ids: torch.Tensor,
    layer_multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    head_offsets: torch.Tensor,
    *,
    eos_token_id: int = 248044,
    heads_per_ngram: int = 8,
) -> torch.Tensor:
    """Bit-exact stateless Qwen4 Layer-1 PLE 2-gram + 3-gram hash (`[..., 16]` int64) with 0 host syncs.

    Algebraically identical to `Qwen4ExpNGramEmbedding.compute_ngram_ids` / `_ngram_indices` on
    a 2-token context `[prev2_ids, prev1_ids]` followed by `curr_ids`, honoring EOS segment resets.
    """
    p2 = prev2_ids.long()
    p1 = prev1_ids.long()
    c0 = curr_ids.long()
    eff_p1 = p1
    eff_p2 = torch.where(p1 == eos_token_id, torch.full_like(p2, eos_token_id), p2)

    m0 = layer_multipliers[0].long()
    m1 = layer_multipliers[1].long()
    m2 = layer_multipliers[2].long()
    mix2 = torch.bitwise_xor(c0 * m0, eff_p1 * m1).unsqueeze(-1)
    mix3 = torch.bitwise_xor(mix2, (eff_p2 * m2).unsqueeze(-1))

    s2 = vocab_sizes[:heads_per_ngram].long()
    o2 = head_offsets[:heads_per_ngram].long()
    s3 = vocab_sizes[heads_per_ngram : 2 * heads_per_ngram].long()
    o3 = head_offsets[heads_per_ngram : 2 * heads_per_ngram].long()

    ids2 = torch.remainder(mix2, s2) + o2
    ids3 = torch.remainder(mix3, s3) + o3
    return torch.cat((ids2, ids3), dim=-1)


class Qwen4PartialRotaryEmbedding(nn.Module):
    """Exact 1D text RoPE matching Qwen4ExpTextRotaryEmbedding when MRoPE axes equal `(pos, pos, pos)`."""

    def __init__(self, rotary_dim: int = 64, rope_theta: float = 10_000_000.0):
        super().__init__()
        self.rotary_dim = rotary_dim
        self.rope_theta = rope_theta
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """`position_ids: [B, Q]` -> `(cos, sin)` each `[B, 1, Q, rotary_dim]` in `dtype`."""
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype).unsqueeze(1)
        sin = emb.sin().to(dtype).unsqueeze(1)
        return cos, sin


class GroupedDynamicCausalConv(nn.Module):
    """Input-dependent 2-pass grouped causal convolution matching DFlash2 & `omlx_dflash2_conv` Metal kernel."""

    def __init__(self, hidden_size: int, kernel_size: int = 2, group_size: int = 16):
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.group_size = group_size
        self.groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(torch.zeros(2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(hidden_size, 2 * kernel_size * self.groups, bias=False)

    def _convolve(self, hidden: torch.Tensor, dyn_set: torch.Tensor, base_set: torch.Tensor) -> torch.Tensor:
        """`hidden: [N, K, H]`, `dyn_set: [N, K, KS, G]`, `base_set: [KS, H]` -> `[N, K, H]`."""
        n_rows, k_len, _ = hidden.shape
        blocks = hidden.view(n_rows, k_len, self.groups, self.group_size).float()
        dyn_f = dyn_set.float().unsqueeze(-1)  # [N, K, KS, G, 1]
        base_f = base_set.float().view(self.kernel_size, self.groups, self.group_size)
        acc = torch.zeros_like(blocks)
        for offset in range(self.kernel_size):
            if offset == 0:
                vals = blocks
            elif offset < k_len:
                vals = F.pad(blocks[:, :-offset], (0, 0, 0, 0, offset, 0))
            else:
                continue
            k_eff = base_f[offset].view(1, 1, self.groups, self.group_size) + dyn_f[:, :, offset]
            acc = acc + k_eff * vals
        return acc.to(hidden.dtype).reshape(hidden.shape)

    def prepare(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = hidden.shape  # [B, M, K, H]
        flat = hidden.reshape(-1, orig_shape[-2], orig_shape[-1])
        dyn = self.kernel_projection(flat).view(flat.shape[0], flat.shape[1], 2, self.kernel_size, self.groups)
        if (
            _HAS_TRITON
            and flat.is_cuda
            and not torch.is_grad_enabled()
            and not flat.requires_grad
            and self.kernel_size == 2
        ):
            flat_c = flat.contiguous()
            dyn_c = dyn.contiguous()
            out = torch.empty_like(flat_c)
            n_tot = flat_c.shape[0] * flat_c.shape[1]
            if n_tot > 0:
                _dyn_conv_k2_kernel[(n_tot,)](
                    flat_c,
                    dyn_c,
                    self.base_kernel,
                    out,
                    flat_c.shape[1],
                    H=self.hidden_size,
                    G=self.groups,
                    GS=self.group_size,
                    SET_IDX=0,
                    GP=triton.next_power_of_2(self.groups),
                )
            return out.view(orig_shape), dyn_c
        prepared = self._convolve(flat, dyn[:, :, 0], self.base_kernel[0]).view(orig_shape)
        return prepared, dyn[:, :, 1]

    def finish(self, hidden: torch.Tensor, dyn_second: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden.shape
        flat = hidden.reshape(-1, orig_shape[-2], orig_shape[-1])
        if (
            _HAS_TRITON
            and flat.is_cuda
            and not torch.is_grad_enabled()
            and not flat.requires_grad
            and self.kernel_size == 2
            and dyn_second.ndim == 5
        ):
            flat_c = flat.contiguous()
            out = torch.empty_like(flat_c)
            n_tot = flat_c.shape[0] * flat_c.shape[1]
            if n_tot > 0:
                _dyn_conv_k2_kernel[(n_tot,)](
                    flat_c,
                    dyn_second,
                    self.base_kernel,
                    out,
                    flat_c.shape[1],
                    H=self.hidden_size,
                    G=self.groups,
                    GS=self.group_size,
                    SET_IDX=1,
                    GP=triton.next_power_of_2(self.groups),
                )
            return out.view(orig_shape)
        return self._convolve(flat, dyn_second, self.base_kernel[1]).view(orig_shape)


class TargetKvCrossAttention(nn.Module):
    """Zero-copy GQA cross-attention over a frozen target attention layer's `(K_ctx, V_ctx)`.

    RoPE target layers store rotated keys, so the draft query is rotated to its anchor position.
    NoPE target layers (Glimmer's full-attention layers) store unrotated keys; the query is not rotated.
    """

    def __init__(self, cfg: Qwen4TetherConfig, nope: bool = False):
        super().__init__()
        self.nope = nope
        self.num_kv_heads = cfg.target_num_kv_heads
        self.num_q_heads = cfg.cross_num_q_heads
        self.head_dim = cfg.target_head_dim
        self.pre_norm = Qwen4ZeroCenteredRMSNorm(cfg.d_draft, eps=cfg.rms_norm_eps)
        self.q_proj = nn.Linear(cfg.d_draft, self.num_q_heads * self.head_dim, bias=False)
        self.q_norm = Qwen4ZeroCenteredRMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.o_proj = nn.Linear(self.num_q_heads * self.head_dim, cfg.d_draft, bias=False)
        self.gate = nn.Parameter(torch.ones(cfg.d_draft))

    def forward_paged_triton(
        self,
        h: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        anchor_pos: torch.Tensor,
        q_cos_sin: tuple[torch.Tensor, torch.Tensor],
        *,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
        kv_window_size: int = 512,
        kv_sink_tokens: int = 4,
    ) -> torch.Tensor:
        """Zero-copy in-place Triton paged FP8/BF16 KV cross-attention (`0` intermediate KV buffers)."""
        batch, num_anchors, block_size, _ = h.shape
        q_len = num_anchors * block_size
        q = self.q_proj(self.pre_norm(h)).view(batch, q_len, self.num_q_heads, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)
        if not self.nope:
            cos, sin = q_cos_sin
            q = apply_partial_neox_rope(q, cos, sin)

        group_size = self.num_q_heads // self.num_kv_heads
        m_q = group_size * q_len
        m_pad = max(16, triton.next_power_of_2(m_q))
        q_g = q.reshape(batch, self.num_kv_heads, m_q, self.head_dim).contiguous()
        out_g = torch.empty_like(q_g)

        kvc_view = kv_cache.view(torch.float8_e4m3fn) if kv_cache.dtype == torch.uint8 else kv_cache
        page_size = int(kvc_view.shape[2])
        _paged_kv_cross_attn_kernel[(batch, self.num_kv_heads)](
            q_g,
            kvc_view,
            block_table,
            anchor_pos,
            out_g,
            int(kvc_view.stride(0)),
            int(kvc_view.stride(1)),
            int(kvc_view.stride(2)),
            int(block_table.stride(0)),
            int(block_table.shape[1]),
            int(kvc_view.shape[0]),
            float(k_scale),
            float(v_scale),
            QK_SCALE=float(self.head_dim ** -0.5),
            HKV=self.num_kv_heads,
            M_Q=m_q,
            M_PAD=m_pad,
            D_HALF=self.head_dim // 2,
            PAGE_SIZE=page_size,
            WIN=int(kv_window_size),
            SINK=int(kv_sink_tokens),
            BLOCK_N=32,
            num_warps=4,
            num_stages=2,
        )
        attended = out_g.view(batch, self.num_q_heads, q_len, self.head_dim)
        merged = attended.transpose(1, 2).reshape(batch, num_anchors, block_size, self.num_q_heads * self.head_dim)
        return self.o_proj(merged) * torch.tanh(self.gate).to(h.dtype)

    def forward(
        self,
        h: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        q_cos_sin: tuple[torch.Tensor, torch.Tensor],
        *,
        bool_attn_mask: torch.Tensor | None = None,
        flex_block_mask: Any | None = None,
        flex_fn: Callable[..., torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """`h: [B, M, K, d_draft]`, `k_ctx/v_ctx: [B, H_kv=2, L_ctx, D_h=256]`."""
        batch, num_anchors, block_size, _ = h.shape
        q_len = num_anchors * block_size
        q = self.q_proj(self.pre_norm(h)).view(batch, q_len, self.num_q_heads, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)
        if not self.nope:
            cos, sin = q_cos_sin
            q = apply_partial_neox_rope(q, cos, sin)

        k_in = k_ctx.to(q.dtype)
        v_in = v_ctx.to(q.dtype)
        if flex_block_mask is not None and flex_fn is not None:
            attended = flex_fn(
                q,
                k_in,
                v_in,
                block_mask=flex_block_mask,
                enable_gqa=self.num_q_heads != self.num_kv_heads,
            )
        elif not self.training and q_len <= 16 and self.num_q_heads % self.num_kv_heads == 0:
            group_size = self.num_q_heads // self.num_kv_heads
            q_g = q.reshape(batch, self.num_kv_heads, group_size * q_len, self.head_dim)
            scores = torch.matmul(q_g, k_in.transpose(-1, -2)) * (self.head_dim ** -0.5)
            scores_5d = scores.view(batch, self.num_kv_heads, group_size, q_len, -1)
            if bool_attn_mask is not None:
                if bool_attn_mask.shape[1] == 1:
                    mask_5d = bool_attn_mask.unsqueeze(2)
                else:
                    mask_5d = bool_attn_mask.view(
                        batch, self.num_kv_heads, group_size, bool_attn_mask.shape[2], -1
                    )
                scores_5d = scores_5d.masked_fill(~mask_5d, float("-inf"))
            probs = (
                torch.softmax(scores_5d.float(), dim=-1)
                .to(q.dtype)
                .view(batch, self.num_kv_heads, group_size * q_len, -1)
            )
            attended = torch.matmul(probs, v_in).view(batch, self.num_q_heads, q_len, self.head_dim)
        else:
            attended = F.scaled_dot_product_attention(
                q,
                k_in,
                v_in,
                attn_mask=bool_attn_mask,
                is_causal=False,
                enable_gqa=self.num_q_heads != self.num_kv_heads,
            )
        merged = attended.transpose(1, 2).reshape(batch, num_anchors, block_size, self.num_q_heads * self.head_dim)
        return self.o_proj(merged) * torch.tanh(self.gate).to(h.dtype)


class GlimmerKvRead(nn.Module):
    """A Tether reader that reads a Glimmer attention layer's cache the way the layer itself reads it.

    Mirrors MuseGlimmerAttention: q = rms(q_proj(pre_norm(h))) * qk_scale_factor (scaleless RMSNorm over
    head_dim; the stored keys are already normed), RoPE at the draft position on local layers (keys are
    stored rotated; global layers have no positions), logits = q.k * head_dim^-0.5, 16 query heads per KV
    head, read * sigmoid(gate_proj(pre_norm(h))), o_proj, then a centered RMSNorm (eps 1e-8) before the
    residual add. All projections are the Tether's own (randomly initialized); none of the target's
    weights is reused.
    """

    def __init__(self, cfg: "Qwen4TetherConfig", nope: bool = False, d_in: int | None = None):
        super().__init__()
        d = d_in or cfg.d_draft
        self.nope = nope
        self.num_kv_heads = cfg.target_num_kv_heads
        self.num_q_heads = cfg.cross_num_q_heads
        self.head_dim = cfg.target_head_dim
        self.qk_scale = float(cfg.qk_scale_factor or 1.0)
        self.eps = cfg.rms_norm_eps
        self.pre_norm = Qwen4ZeroCenteredRMSNorm(d, eps=cfg.rms_norm_eps)
        self.q_proj = nn.Linear(d, self.num_q_heads * self.head_dim, bias=False)
        self.gate_proj = nn.Linear(d, self.num_q_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_q_heads * self.head_dim, d, bias=False)
        self.post_norm = Qwen4ZeroCenteredRMSNorm(d, eps=cfg.reader_post_norm_eps)
        self.no_read = bool(getattr(cfg, "no_read", False))

    def read(self, x: torch.Tensor, k_ctx: torch.Tensor, v_ctx: torch.Tensor, q_cos_sin, mask) -> torch.Tensor:
        """x [B, Q, d] already pre-normed; k/v [B, Hkv, L, D]; mask [B, 1, Q, L] bool -> update [B, Q, d]."""
        b, ql, _ = x.shape
        q = self.q_proj(x).view(b, ql, self.num_q_heads, self.head_dim).float()
        q = (q * torch.rsqrt(q.pow(2).mean(-1, keepdim=True) + self.eps) * self.qk_scale).to(x.dtype).transpose(1, 2)
        if not self.nope:
            cos, sin = q_cos_sin
            q = apply_partial_neox_rope(q, cos, sin)
        rep = self.num_q_heads // self.num_kv_heads
        k = k_ctx.to(q.dtype).repeat_interleave(rep, dim=1)
        v = v_ctx.to(q.dtype).repeat_interleave(rep, dim=1)
        if mask is not None and mask.dtype == torch.bool:
            # a query with no visible key (a padded anchor) would give NaN; let it see key 0 (its loss is masked)
            empty = ~mask.any(-1, keepdim=True)
            if bool(empty.any()):
                mask = mask.clone()
                mask[..., :1] |= empty
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.head_dim ** -0.5)
        att = att.transpose(1, 2).reshape(b, ql, -1)
        att = att * torch.sigmoid(self.gate_proj(x))
        o = self.o_proj(att)
        return self.post_norm(o.float()).to(o.dtype)

    def forward(self, h, k_ctx, v_ctx, q_cos_sin, *, bool_attn_mask=None, flex_block_mask=None, flex_fn=None):
        if self.no_read:
            return torch.zeros_like(h)
        batch, num_anchors, block_size, _ = h.shape
        x = self.pre_norm(h).reshape(batch, num_anchors * block_size, -1)
        return self.read(x, k_ctx, v_ctx, q_cos_sin, bool_attn_mask).view(batch, num_anchors, block_size, -1)


class TargetGdnStateReadout(nn.Module):
    """Zero-KV O(1) fast-weight readout directly querying Qwen4's live Gated DeltaNet state `S_anchor`.

    `s_anchor` has shape `[B, M, Hv=32, Dv=128, Dk=128]` (or `[B, Hv, Dv, Dk]` when `M == 1`),
    identical in axis layout across vLLM `kv_cache[1]` and oMLX `ArraysCache[1]`.
    """

    def __init__(self, cfg: Qwen4TetherConfig):
        super().__init__()
        self.num_k_heads = cfg.target_gdn_num_k_heads
        self.num_v_heads = cfg.target_gdn_num_v_heads
        self.head_k_dim = cfg.target_gdn_head_k_dim
        self.head_v_dim = cfg.target_gdn_head_v_dim
        self.repeat_factor = self.num_v_heads // self.num_k_heads
        self.scale = self.head_k_dim ** -0.5

        self.pre_norm = Qwen4ZeroCenteredRMSNorm(cfg.d_draft, eps=cfg.rms_norm_eps)
        self.q_proj = nn.Linear(cfg.d_draft, self.num_k_heads * self.head_k_dim, bias=False)
        self.z_proj = nn.Linear(cfg.d_draft, self.num_v_heads, bias=False)
        self.z_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.head_norm = Qwen4ZeroCenteredRMSNorm(self.head_v_dim, eps=cfg.rms_norm_eps)
        self.o_proj = nn.Linear(self.num_v_heads * self.head_v_dim, cfg.d_draft, bias=False)
        self.gate = nn.Parameter(torch.ones(cfg.d_draft))

    def forward_indexed_triton(
        self,
        h: torch.Tensor,
        ssm_pool: torch.Tensor,
        slot_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-copy in-place Triton GDN fast-weight readout directly from `ssm_pool[slot_ids]` (`0` gather buffer)."""
        batch, num_anchors, block_size, _ = h.shape
        k_len = num_anchors * block_size
        x = self.pre_norm(h)
        q = self.q_proj(x).view(batch, k_len, self.num_k_heads, self.head_k_dim).contiguous()
        y = torch.empty(
            (batch, k_len, self.num_v_heads, self.head_v_dim),
            dtype=torch.bfloat16,
            device=h.device,
        )
        block_v = 32
        _indexed_gdn_readout_kernel[(batch, self.num_v_heads, self.head_v_dim // block_v)](
            q,
            ssm_pool,
            slot_ids,
            y,
            int(ssm_pool.stride(0)),
            int(ssm_pool.stride(1)),
            int(ssm_pool.stride(2)),
            int(ssm_pool.shape[0]),
            SCALE=float(self.scale),
            K_LEN=k_len,
            HK=self.num_k_heads,
            HV=self.num_v_heads,
            DV=self.head_v_dim,
            DK=self.head_k_dim,
            BLOCK_V=block_v,
            num_warps=4,
        )
        y = y.view(batch, num_anchors, block_size, self.num_v_heads, self.head_v_dim)
        y_normed = self.head_norm(y)
        z_gate = F.silu(self.z_proj(x).float() + self.z_bias.float()).to(h.dtype).unsqueeze(-1)
        merged = (y_normed * z_gate).reshape(batch, num_anchors, block_size, self.num_v_heads * self.head_v_dim)
        return self.o_proj(merged) * torch.tanh(self.gate).to(h.dtype)

    def forward(self, h: torch.Tensor, s_anchor: torch.Tensor) -> torch.Tensor:
        """`h: [B, M, K, d_draft]`, `s_anchor: [B, M, Hv, Dv, Dk]` or `[B, Hv, Dv, Dk]`."""
        batch, num_anchors, block_size, _ = h.shape
        if s_anchor.ndim == 4:
            s_anchor = s_anchor.unsqueeze(1)
            if num_anchors > 1:
                s_anchor = s_anchor.expand(batch, num_anchors, -1, -1, -1)

        x = self.pre_norm(h)
        q = self.q_proj(x).view(batch, num_anchors, block_size, self.num_k_heads, self.head_k_dim)
        qf = q.float()
        qf = (qf * torch.rsqrt(qf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)) * self.scale
        if self.repeat_factor > 1:
            qf = qf.repeat_interleave(self.repeat_factor, dim=-2)  # [B, M, K, Hv, Dk]

        n_bm = batch * num_anchors
        # [B*M, Hv, Dv, Dk] @ [B*M, Hv, Dk, K] -> [B*M, Hv, Dv, K] (keeps 2 MiB s_anchor stride-1 contiguous!)
        q_bhd = qf.to(h.dtype).permute(0, 1, 3, 4, 2).reshape(n_bm, self.num_v_heads, self.head_k_dim, block_size)
        s_c = s_anchor.to(h.dtype).reshape(n_bm, self.num_v_heads, self.head_v_dim, self.head_k_dim)
        y = torch.matmul(s_c, q_bhd).permute(0, 3, 1, 2).reshape(
            batch, num_anchors, block_size, self.num_v_heads, self.head_v_dim
        )
        y_normed = self.head_norm(y)
        z_gate = F.silu(self.z_proj(x).float() + self.z_bias.float()).to(h.dtype).unsqueeze(-1)
        merged = (y_normed * z_gate).reshape(batch, num_anchors, block_size, self.num_v_heads * self.head_v_dim)
        return self.o_proj(merged) * torch.tanh(self.gate).to(h.dtype)


class BlockSelfAttention(nn.Module):
    """Causal `K x K` intra-block self-attention + direct adjacent-slot `j - 1 -> j` highway."""

    def __init__(self, cfg: Qwen4TetherConfig):
        super().__init__()
        self.num_heads = cfg.self_num_heads
        self.head_dim = cfg.self_head_dim
        self.d_draft = cfg.d_draft
        self.pre_norm = Qwen4ZeroCenteredRMSNorm(cfg.d_draft, eps=cfg.rms_norm_eps)
        self.qkv_proj = nn.Linear(cfg.d_draft, 3 * cfg.d_draft, bias=False)
        self.o_proj = nn.Linear(cfg.d_draft, cfg.d_draft, bias=False)
        self.adj_proj = nn.Linear(cfg.d_draft, cfg.d_draft, bias=False)
        self.adj_gate = nn.Parameter(torch.ones(cfg.d_draft))

    def forward_prenormed(self, normed: torch.Tensor) -> torch.Tensor:
        batch, num_anchors, block_size, d_draft = normed.shape
        flat = normed.reshape(batch * num_anchors, block_size, d_draft)
        q, k, v = self.qkv_proj(flat).chunk(3, dim=-1)
        q = q.view(batch * num_anchors, block_size, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch * num_anchors, block_size, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch * num_anchors, block_size, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = self.o_proj(attn.transpose(1, 2).reshape(batch, num_anchors, block_size, d_draft))
        if block_size > 1:
            prev_slot = F.pad(normed[:, :, :-1, :], (0, 0, 1, 0))
            out = out + self.adj_proj(prev_slot) * torch.tanh(self.adj_gate).to(normed.dtype)
        return out

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.forward_prenormed(self.pre_norm(h))


class SwiGluMlp(nn.Module):
    def __init__(self, cfg: Qwen4TetherConfig):
        super().__init__()
        self.split_proj = cfg.split_swiglu_proj
        self.pre_norm = Qwen4ZeroCenteredRMSNorm(cfg.d_draft, eps=cfg.rms_norm_eps)
        if self.split_proj:
            self.gate_proj = nn.Linear(cfg.d_draft, cfg.intermediate_size, bias=False)
            self.up_proj = nn.Linear(cfg.d_draft, cfg.intermediate_size, bias=False)
        else:
            self.gate_up_proj = nn.Linear(cfg.d_draft, 2 * cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.d_draft, bias=False)

    def forward_prenormed(self, normed: torch.Tensor) -> torch.Tensor:
        if self.split_proj:
            return self.down_proj(F.silu(self.gate_proj(normed)) * self.up_proj(normed))
        gate, up = self.gate_up_proj(normed).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.forward_prenormed(self.pre_norm(h))


class TokenFeedbackCell(nn.Module):
    """Zero-vocab sequential token-feedback cell in target pre-lm_head space (v1/v2 & PLE-enhanced v4)."""

    def __init__(self, cfg: Qwen4TetherConfig):
        super().__init__()
        self.d_draft = cfg.d_draft
        self.eff_dim = cfg.feedback_dim if cfg.feedback_dim > 0 else cfg.d_draft
        self.clamp_gate = cfg.clamp_feedback_gate
        self.use_ple = cfg.use_ple_ngram and cfg.ple_in_feedback
        self.u_norm = Qwen4ZeroCenteredRMSNorm(cfg.d_draft, eps=cfg.rms_norm_eps)
        self.u_proj = nn.Linear(cfg.d_draft, self.eff_dim, bias=False) if cfg.feedback_dim > 0 else None
        self.tok_proj = nn.Linear(cfg.hidden_size, self.eff_dim, bias=False)
        if self.use_ple:
            self.ple_norm = Qwen4ZeroCenteredRMSNorm(cfg.ple_embed_dim, eps=cfg.rms_norm_eps)
            self.ple_proj = nn.Linear(cfg.ple_embed_dim, self.eff_dim, bias=False)
        else:
            self.ple_norm = None
            self.ple_proj = None
        self.gate_up = nn.Linear(3 * self.eff_dim, 2 * self.eff_dim, bias=False)
        self.state_proj = nn.Linear(self.eff_dim, self.eff_dim, bias=False)
        self.state_norm = Qwen4ZeroCenteredRMSNorm(self.eff_dim, eps=cfg.rms_norm_eps)
        self.norm_state_input = bool(getattr(cfg, "feedback_norm_state_input", True))
        self.out_proj = nn.Linear(self.eff_dim, cfg.hidden_size, bias=False)
        init_g = 0.25 if cfg.clamp_feedback_gate else 0.50
        self.gate = nn.Parameter(torch.full((cfg.hidden_size,), init_g))

    def _effective_gate(self, dtype: torch.dtype) -> torch.Tensor:
        g = torch.tanh(self.gate) if self.clamp_gate else self.gate
        return g.to(dtype)

    def project_u(self, u_slots: torch.Tensor) -> torch.Tensor:
        normed = self.u_norm(u_slots)
        return self.u_proj(normed) if self.u_proj is not None else normed

    def zero_state(self, batch_shape: tuple[int, ...], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros((*batch_shape, self.eff_dim), device=device, dtype=dtype)

    def step(
        self,
        u_feat_slot: torch.Tensor,
        prev_tok_normed_emb: torch.Tensor,
        state: torch.Tensor,
        *,
        ple_emb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_feat = self.tok_proj(prev_tok_normed_emb)
        if self.use_ple and self.ple_norm is not None and self.ple_proj is not None and ple_emb is not None:
            t_feat = t_feat + self.ple_proj(self.ple_norm(ple_emb.to(u_feat_slot.dtype)))
        s_in = self.state_norm(state) if self.norm_state_input else state  # raw: quadratic feedback, bf16 overflow
        g, up = self.gate_up(torch.cat((u_feat_slot, t_feat, s_in), dim=-1)).chunk(2, dim=-1)
        next_state = state + self.state_proj(F.silu(g) * up)
        delta = self.out_proj(self.state_norm(next_state)) * self._effective_gate(u_feat_slot.dtype)
        return delta, next_state

    def forward_teacher_prefix(
        self,
        u_slots: torch.Tensor,
        prev_tok_normed_embs: torch.Tensor,
        *,
        from_slot0: bool = False,
        prefix_ple_embs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, num_anchors, block_size, _ = u_slots.shape
        u_slice = u_slots if from_slot0 else u_slots[:, :, 1:, :]
        n_steps = block_size if from_slot0 else (block_size - 1)
        u_feat = self.project_u(u_slice)
        t_all = self.tok_proj(prev_tok_normed_embs)
        if (
            self.use_ple
            and self.ple_norm is not None
            and self.ple_proj is not None
            and prefix_ple_embs is not None
        ):
            t_all = t_all + self.ple_proj(self.ple_norm(prefix_ple_embs.to(u_slots.dtype)))
        state = self.zero_state((batch, num_anchors), u_slots.device, u_slots.dtype)
        gate = self._effective_gate(u_slots.dtype)
        deltas: list[torch.Tensor] = []
        for slot_offset in range(n_steps):
            s_in = self.state_norm(state) if self.norm_state_input else state  # raw: quadratic feedback, bf16 overflow
            g, up = self.gate_up(
                torch.cat((u_feat[:, :, slot_offset, :], t_all[:, :, slot_offset, :], s_in), dim=-1)
            ).chunk(2, dim=-1)
            state = state + self.state_proj(F.silu(g) * up)
            deltas.append(self.out_proj(self.state_norm(state)) * gate)
        return torch.stack(deltas, dim=2)


class TrilinearCandidateSelector(nn.Module):
    """Fused Rank-256 Trilinear Candidate Selector (`<pcb[pred], proj(u_slot), scb[cand]>`).

    Weight names (`predecessor_codebook`, `successor_codebook`, `hidden_projection`) match
    `DFlash2` and oMLX's single-launch 1-simdgroup Metal kernel `omlx_dflash2_select`.
    """

    def __init__(self, cfg: Qwen4TetherConfig):
        super().__init__()
        self.top_k = cfg.selector_top_k
        self.conf_fixed_cost = float(os.getenv("QWEN4_TETHER_CONF_FIXED_COST", "4.5"))
        self.conf_min_k = max(1, int(os.getenv("QWEN4_TETHER_CONF_MIN_K", "2")))
        self.conf_scale = float(os.getenv("QWEN4_TETHER_CONF_SCALE", "1"))
        self.conf_prob_sq = os.getenv(
            "QWEN4_TETHER_CONF_PROB_SQ", "1" if cfg.tether_version < 4 else "0"
        ) == "1"
        if not (math.isfinite(self.conf_fixed_cost) and self.conf_fixed_cost >= 0
                and math.isfinite(self.conf_scale) and self.conf_scale > 0):
            raise ValueError("Invalid Tether confidence cost or scale")
        self.rank = cfg.selector_rank
        self.hidden_size = cfg.hidden_size
        self.rms_norm_eps = cfg.rms_norm_eps
        self.predecessor_codebook = nn.Embedding(cfg.vocab_size, cfg.selector_rank)
        self.successor_codebook = nn.Embedding(cfg.vocab_size, cfg.selector_rank)
        self.hidden_projection = nn.Linear(cfg.d_draft, cfg.selector_rank, bias=False)
        self._has_target_basis = False
        self._target_embed: torch.Tensor | None = None
        self._target_lm_head: torch.Tensor | None = None
        self._pred_basis_proj: nn.Linear | None = None
        self._pred_basis_norm: Qwen4ZeroCenteredRMSNorm | None = None
        self._succ_basis_proj: nn.Linear | None = None
        self._succ_basis_norm: Qwen4ZeroCenteredRMSNorm | None = None

    @torch.no_grad()
    def bind_target_basis(
        self,
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        basis_scale: float = 0.25,
    ) -> None:
        """Attach factorized `2048 -> 256` target-embedding basis + zero-init residual delta tables for
        sample-efficient 248K-vocab training; folds cleanly into `[248320, 256]` codebooks on export!"""
        dev = self.hidden_projection.weight.device
        dt = self.hidden_projection.weight.dtype
        self._basis_scale = basis_scale
        self._target_embed = embed_weight.detach()
        self._target_lm_head = lm_head_weight.detach()
        self._pred_basis_proj = nn.Linear(self.hidden_size, self.rank, bias=False).to(device=dev, dtype=dt)
        self._pred_basis_norm = Qwen4ZeroCenteredRMSNorm(self.rank, eps=self.rms_norm_eps).to(device=dev, dtype=dt)
        self._succ_basis_proj = nn.Linear(self.hidden_size, self.rank, bias=False).to(device=dev, dtype=dt)
        self._succ_basis_norm = Qwen4ZeroCenteredRMSNorm(self.rank, eps=self.rms_norm_eps).to(device=dev, dtype=dt)

        for lin_mod, src_w in (
            (self._pred_basis_proj, embed_weight),
            (self._succ_basis_proj, lm_head_weight),
        ):
            _, _, v_mat = torch.pca_lowrank(src_w.detach().float(), q=self.rank, center=True, niter=2)
            # v_mat: [D=2048, R=256] orthonormal principal axes -> Linear weight is [R, D]
            lin_mod.weight.data.copy_(v_mat.T.contiguous().to(device=dev, dtype=dt))

        self.predecessor_codebook.weight.data.zero_()
        self.successor_codebook.weight.data.zero_()
        nn.init.normal_(self.hidden_projection.weight, mean=0.0, std=1e-3)
        self._has_target_basis = True

    def _lookup_pred(self, token_ids: torch.Tensor) -> torch.Tensor:
        delta = self.predecessor_codebook(token_ids)
        if not self._has_target_basis or self._target_embed is None:
            return delta
        assert self._pred_basis_proj is not None and self._pred_basis_norm is not None
        safe_ids = token_ids.clamp(min=0, max=self._target_embed.shape[0] - 1)
        raw = F.embedding(safe_ids, self._target_embed).to(self._pred_basis_proj.weight.dtype)
        basis = self._pred_basis_norm(self._pred_basis_proj(raw)) * self._basis_scale
        return basis + delta.to(basis.dtype)

    def _lookup_succ(self, token_ids: torch.Tensor) -> torch.Tensor:
        delta = self.successor_codebook(token_ids)
        if not self._has_target_basis or self._target_lm_head is None:
            return delta
        assert self._succ_basis_proj is not None and self._succ_basis_norm is not None
        safe_ids = token_ids.clamp(min=0, max=self._target_lm_head.shape[0] - 1)
        raw = F.embedding(safe_ids, self._target_lm_head).to(self._succ_basis_proj.weight.dtype)
        basis = self._succ_basis_norm(self._succ_basis_proj(raw)) * self._basis_scale
        return basis + delta.to(basis.dtype)

    @torch.no_grad()
    def export_folded_codebooks(self, chunk_rows: int = 8192) -> tuple[torch.Tensor, torch.Tensor]:
        """Fold factorized basis + residual delta into standalone `[V, R]` codebooks for zero-overhead inference."""
        if not self._has_target_basis or self._target_embed is None or self._target_lm_head is None:
            return self.predecessor_codebook.weight.detach(), self.successor_codebook.weight.detach()
        assert self._pred_basis_proj is not None and self._pred_basis_norm is not None
        assert self._succ_basis_proj is not None and self._succ_basis_norm is not None

        v_tot = self.predecessor_codebook.weight.shape[0]
        out_dt = self.predecessor_codebook.weight.dtype
        pcb_out = torch.empty_like(self.predecessor_codebook.weight, dtype=out_dt)
        scb_out = torch.empty_like(self.successor_codebook.weight, dtype=out_dt)
        n_emb = self._target_embed.shape[0]
        n_lm = self._target_lm_head.shape[0]
        dt_p = self._pred_basis_proj.weight.dtype
        dt_s = self._succ_basis_proj.weight.dtype

        for s in range(0, v_tot, chunk_rows):
            e = min(v_tot, s + chunk_rows)
            idx = torch.arange(s, e, device=pcb_out.device)
            raw_e = self._target_embed[idx.clamp(max=n_emb - 1)].to(dt_p)
            b_p = self._pred_basis_norm(self._pred_basis_proj(raw_e)) * self._basis_scale
            pcb_out[s:e] = (b_p + self.predecessor_codebook.weight[s:e].to(b_p.dtype)).to(out_dt)

            raw_l = self._target_lm_head[idx.clamp(max=n_lm - 1)].to(dt_s)
            b_s = self._succ_basis_norm(self._succ_basis_proj(raw_l)) * self._basis_scale
            scb_out[s:e] = (b_s + self.successor_codebook.weight[s:e].to(b_s.dtype)).to(out_dt)
        return pcb_out, scb_out

    @torch.no_grad()
    def init_from_target_embeddings(
        self,
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        *,
        target_rms: float = 0.15,
    ) -> None:
        """Warm-initialize codebooks via randomized top-256 PCA of Qwen4's embedding & unembedding matrices."""
        for emb_mod, src_w in (
            (self.predecessor_codebook, embed_weight),
            (self.successor_codebook, lm_head_weight),
        ):
            wf = src_w.detach().float()
            u_mat, s_vec, _ = torch.pca_lowrank(wf, q=self.rank, center=True, niter=2)
            proj = u_mat * s_vec.clamp_min(1e-6).sqrt().unsqueeze(0)
            rms = proj.pow(2).mean().sqrt().clamp_min(1e-6)
            proj = (proj / rms) * target_rms
            emb_mod.weight.data[: proj.shape[0]].copy_(proj.to(emb_mod.weight.dtype))
            if emb_mod.weight.shape[0] > proj.shape[0]:
                nn.init.normal_(emb_mod.weight.data[proj.shape[0] :], mean=0.0, std=target_rms)
        nn.init.normal_(self.hidden_projection.weight, mean=0.0, std=1e-3)

    def score_shortlist_parallel(
        self,
        u_final: torch.Tensor,
        prev_token_ids: torch.Tensor,
        shortlist_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Fully parallel training edge scores `[N, K, C]` (0 sequential loops!)."""
        proj = self.hidden_projection(u_final.to(self.hidden_projection.weight.dtype)).float()  # [N, K, R]
        pc = self._lookup_pred(prev_token_ids).float()  # [N, K, R]
        sc = self._lookup_succ(shortlist_ids).float()  # [N, K, C, R]
        return ((pc * proj).unsqueeze(-2) * sc).sum(dim=-1)

    def select_greedy(
        self,
        u_final: torch.Tensor,
        base_logits: torch.Tensor,
        bonus_token_ids: torch.Tensor,
        *,
        topk_fn: Callable[[torch.Tensor, int], tuple[torch.Tensor, torch.Tensor]] | None = None,
        need_confidences: bool = False,
        rec_k_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """CUDA-Graph-safe autoregressive greedy selection over Top-`top_k` candidates."""
        _, k_blk, vocab = base_logits.shape
        k_cand = min(self.top_k, vocab)
        top_vals, top_ids = (topk_fn or torch.topk)(base_logits, k_cand)
        if rec_k_out is not None and (
            rec_k_out.shape != (base_logits.shape[0],) or rec_k_out.dtype != torch.int32
            or rec_k_out.device != base_logits.device or not rec_k_out.is_contiguous()
        ):
            raise ValueError("rec_k_out must be a contiguous device int32 vector of length B")
        if (
            _HAS_TRITON
            and u_final.is_cuda
            and not torch.is_grad_enabled()
            and not self._has_target_basis
            and triton.next_power_of_2(k_cand) == k_cand
            and triton.next_power_of_2(self.rank) == self.rank
        ):
            proj_c = self.hidden_projection(u_final.to(self.hidden_projection.weight.dtype)).contiguous()
            bsz = base_logits.shape[0]
            out_ids = torch.empty((bsz, k_blk), dtype=torch.int64, device=base_logits.device)
            conf = torch.empty_like(out_ids, dtype=torch.float32) if need_confidences else None
            if bsz > 0:
                _trilinear_select_greedy_kernel[(bsz,)](
                    top_vals.contiguous(),
                    top_ids.contiguous(),
                    proj_c,
                    bonus_token_ids.contiguous(),
                    self.predecessor_codebook.weight,
                    self.successor_codebook.weight,
                    out_ids,
                    rec_k_out,
                    conf,
                    FIXED_COST=self.conf_fixed_cost,
                    MIN_K=min(k_blk, self.conf_min_k),
                    PROB_SQ=self.conf_prob_sq,
                    CONF_SCALE=self.conf_scale,
                    K_BLK=k_blk,
                    C=k_cand,
                    R=self.rank,
                )
            return out_ids, conf
        # Reference path for CPU, target-basis training and unaligned shortlists.
        if rec_k_out is not None:
            survival = expected = 1.0
            rates = []
        unary = top_vals.float()
        proj = self.hidden_projection(u_final.to(self.hidden_projection.weight.dtype)).float()  # [B, K, R]
        sc_all = self._lookup_succ(top_ids).float()  # [B, K, C, R]

        pred = bonus_token_ids.long()
        chosen: list[torch.Tensor] = []
        confs: list[torch.Tensor] = []
        for slot_idx in range(k_blk):
            pc = self._lookup_pred(pred).float()  # [B, R]
            edges = ((pc * proj[:, slot_idx, :]).unsqueeze(1) * sc_all[:, slot_idx, :, :]).sum(dim=-1)
            scores = unary[:, slot_idx, :] + edges  # [B, C]
            if rec_k_out is not None:
                prob = (scores * self.conf_scale).softmax(-1).amax(-1)
                survival = survival * (prob.square() if self.conf_prob_sq else prob)
                expected = expected + survival
                rates.append(expected / (self.conf_fixed_cost + slot_idx + 1))
            if need_confidences:
                probs = torch.softmax(scores, dim=-1)
                best_conf, best_idx = probs.max(dim=-1, keepdim=True)
                confs.append(best_conf.squeeze(1))
            else:
                best_idx = scores.argmax(dim=-1, keepdim=True)
            pred = top_ids[:, slot_idx, :].gather(1, best_idx).squeeze(1)
            chosen.append(pred)
        if rec_k_out is not None:
            best = torch.stack(rates, -1).argmax(-1) + 1
            rec_k_out.copy_(best.clamp_min(min(k_blk, self.conf_min_k)))
        conf_out = torch.stack(confs, dim=1) if need_confidences else None
        return torch.stack(chosen, dim=1), conf_out


class Qwen4TetherLayer(nn.Module):
    def __init__(self, cfg: Qwen4TetherConfig, index: int = 0):
        super().__init__()
        nope = bool(cfg.target_kv_nope[index]) if index < len(cfg.target_kv_nope) else False
        self.ctx_attn = GlimmerKvRead(cfg, nope=nope) if cfg.cross_reader == "glimmer" else TargetKvCrossAttention(cfg, nope=nope)
        self.aux_attn = GlimmerKvRead(cfg, nope=False) if index < len(cfg.aux_kv_layer_ids) else None
        self.gdn_attn = TargetGdnStateReadout(cfg) if cfg.use_gdn_state_readout else None
        self.attention_conv = (
            GroupedDynamicCausalConv(cfg.d_draft, cfg.conv_kernel_size, cfg.conv_group_size)
            if cfg.use_dynamic_conv
            else None
        )
        self.blk_attn = BlockSelfAttention(cfg)
        self.mlp_conv = (
            GroupedDynamicCausalConv(cfg.d_draft, cfg.conv_kernel_size, cfg.conv_group_size)
            if cfg.use_dynamic_conv
            else None
        )
        self.mlp = SwiGluMlp(cfg)

    def forward(
        self,
        h: torch.Tensor,
        kv_pair: tuple[torch.Tensor, torch.Tensor] | None,
        q_cos_sin: tuple[torch.Tensor, torch.Tensor],
        *,
        gdn_state: torch.Tensor | None = None,
        gdn_pool: torch.Tensor | None = None,
        gdn_slot_ids: torch.Tensor | None = None,
        paged_kv_cache: torch.Tensor | None = None,
        paged_block_table: torch.Tensor | None = None,
        paged_anchor_pos: torch.Tensor | None = None,
        paged_k_scale: float = 1.0,
        paged_v_scale: float = 1.0,
        kv_window_size: int = 512,
        kv_sink_tokens: int = 4,
        bool_attn_mask: torch.Tensor | None = None,
        flex_block_mask: Any | None = None,
        flex_fn: Callable[..., torch.Tensor] | None = None,
        aux_kv_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
        aux_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.aux_attn is not None and aux_kv_pair is not None:
            h = h + self.aux_attn(h, aux_kv_pair[0], aux_kv_pair[1], q_cos_sin, bool_attn_mask=aux_mask)
        if (
            _HAS_TRITON
            and not self.training
            and paged_kv_cache is not None
            and paged_block_table is not None
            and paged_anchor_pos is not None
            and h.is_cuda
        ):
            h = h + self.ctx_attn.forward_paged_triton(
                h,
                paged_kv_cache,
                paged_block_table,
                paged_anchor_pos,
                q_cos_sin,
                k_scale=paged_k_scale,
                v_scale=paged_v_scale,
                kv_window_size=kv_window_size,
                kv_sink_tokens=kv_sink_tokens,
            )
        else:
            assert kv_pair is not None
            h = h + self.ctx_attn(
                h,
                kv_pair[0],
                kv_pair[1],
                q_cos_sin,
                bool_attn_mask=bool_attn_mask,
                flex_block_mask=flex_block_mask,
                flex_fn=flex_fn,
            )
        if self.gdn_attn is not None:
            if (
                _HAS_TRITON
                and not self.training
                and gdn_pool is not None
                and gdn_slot_ids is not None
                and h.is_cuda
            ):
                h = h + self.gdn_attn.forward_indexed_triton(h, gdn_pool, gdn_slot_ids)
            elif gdn_state is not None:
                h = h + self.gdn_attn(h, gdn_state)

        if self.attention_conv is not None:
            normed_a = self.blk_attn.pre_norm(h)
            x_a, dyn_a = self.attention_conv.prepare(normed_a)
            h = h + self.attention_conv.finish(self.blk_attn.forward_prenormed(x_a), dyn_a)
        else:
            h = h + self.blk_attn(h)

        if self.mlp_conv is not None:
            normed_m = self.mlp.pre_norm(h)
            x_m, dyn_m = self.mlp_conv.prepare(normed_m)
            h = h + self.mlp_conv.finish(self.mlp.forward_prenormed(x_m), dyn_m)
        else:
            h = h + self.mlp(h)
        return h


class Qwen4TetherModel(nn.Module):
    """Qwen4-35B-A3B Tether draft head (supports v1, v2, v3, and v4 checkpoints)."""

    def __init__(self, config: Qwen4TetherConfig):
        super().__init__()
        self.config = config
        self.enorm = Qwen4ZeroCenteredRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if config.tether_version == 1:
            self.hnorm = Qwen4ZeroCenteredRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.in_proj = nn.Linear(2 * config.hidden_size, config.d_draft, bias=False)
            self.mask_embeddings = nn.Parameter(torch.empty(config.max_block_size, config.hidden_size))
        else:
            hc_dim = config.hc_count * config.hidden_size
            self.hc_norm = PerStreamZeroCenteredRMSNorm(config.hc_count, config.hidden_size, eps=config.rms_norm_eps)
            self.hc_proj = nn.Linear(hc_dim, 2 * config.d_draft, bias=False)
            self.tok_in_proj = nn.Linear(config.hidden_size, config.d_draft, bias=False)
            self.slot_hc_gate = nn.Parameter(torch.ones(config.max_block_size, config.d_draft))
            self.slot_ctx_bias = nn.Parameter(torch.zeros(config.max_block_size, config.d_draft))
            self.slot_ctx_scale = nn.Parameter(torch.full((config.max_block_size, config.d_draft), 0.5))
            self.slot_bonus_gate = nn.Parameter(torch.ones(config.max_block_size, config.d_draft))
            if config.use_ple_ngram:
                self.ple_in_norm = Qwen4ZeroCenteredRMSNorm(config.ple_embed_dim, eps=config.rms_norm_eps)
                self.ple_in_proj = nn.Linear(config.ple_embed_dim, config.d_draft, bias=False)
                self.slot_ple_gate = nn.Parameter(torch.ones(config.max_block_size, config.d_draft))

        self.slot_embeddings = nn.Parameter(torch.empty(config.max_block_size, config.d_draft))
        self.rotary_emb = Qwen4PartialRotaryEmbedding(config.rotary_dim, config.rope_theta)
        self.layers = nn.ModuleList([Qwen4TetherLayer(config, i) for i in range(config.num_draft_layers)])
        self.final_norm = Qwen4ZeroCenteredRMSNorm(config.d_draft, eps=config.rms_norm_eps)
        self.out_proj = nn.Linear(config.d_draft, config.hidden_size, bias=False)
        if not config.use_anchor_residual or config.residual_output_norm:
            self.pre_head_norm = Qwen4ZeroCenteredRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        if config.use_trilinear_selector:
            self.candidate_selector = TrilinearCandidateSelector(config)
            self.token_feedback = None
        else:
            self.candidate_selector = None
            self.token_feedback = TokenFeedbackCell(config) if config.use_token_feedback else None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if hasattr(self, "mask_embeddings"):
            nn.init.normal_(self.mask_embeddings, mean=0.0, std=0.02)
        nn.init.normal_(self.slot_embeddings, mean=0.0, std=0.02)
        residual_std = 0.02 / math.sqrt(2 * self.config.num_draft_layers)
        residual_linears: set[nn.Module] = set()
        for layer in self.layers:
            residual_linears.update(
                (layer.ctx_attn.o_proj, layer.blk_attn.o_proj, layer.blk_attn.adj_proj, layer.mlp.down_proj)
            )
            if layer.gdn_attn is not None:
                residual_linears.add(layer.gdn_attn.o_proj)
        if self.config.use_anchor_residual:
            residual_linears.add(self.out_proj)
        if self.token_feedback is not None:
            residual_linears.add(self.token_feedback.state_proj)
            residual_linears.add(self.token_feedback.out_proj)

        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                std = residual_std if mod in residual_linears else 0.02
                nn.init.normal_(mod.weight, mean=0.0, std=std)
            elif isinstance(mod, (Qwen4ZeroCenteredRMSNorm, PerStreamZeroCenteredRMSNorm)):
                nn.init.zeros_(mod.weight)

        for layer in self.layers:
            if hasattr(layer.ctx_attn, "gate"):
                nn.init.ones_(layer.ctx_attn.gate)
            nn.init.ones_(layer.blk_attn.adj_gate)
            if layer.gdn_attn is not None:
                nn.init.ones_(layer.gdn_attn.gate)
                nn.init.ones_(layer.gdn_attn.z_bias)
                nn.init.normal_(layer.gdn_attn.o_proj.weight, mean=0.0, std=1e-3)
            for conv in (layer.attention_conv, layer.mlp_conv):
                if conv is not None:
                    with torch.no_grad():
                        conv.base_kernel.zero_()
                        conv.base_kernel[:, 0, :].fill_(1.0)
                    nn.init.normal_(conv.kernel_projection.weight, mean=0.0, std=1e-3)

        if self.config.tether_version >= 2:
            nn.init.ones_(self.slot_hc_gate)
            nn.init.zeros_(self.slot_ctx_bias)
            nn.init.constant_(self.slot_ctx_scale, 0.5)
            with torch.no_grad():
                self.slot_bonus_gate.fill_(0.5)
                self.slot_bonus_gate[0].fill_(1.0)
                if hasattr(self, "slot_ple_gate"):
                    self.slot_ple_gate.fill_(0.5)
                    self.slot_ple_gate[0].fill_(1.0)

        if self.token_feedback is not None:
            init_g = 0.25 if self.config.clamp_feedback_gate else 0.50
            nn.init.constant_(self.token_feedback.gate, init_g)
        if self.candidate_selector is not None:
            nn.init.normal_(self.candidate_selector.predecessor_codebook.weight, mean=0.0, std=0.10)
            nn.init.normal_(self.candidate_selector.successor_codebook.weight, mean=0.0, std=0.10)
            nn.init.normal_(self.candidate_selector.hidden_projection.weight, mean=0.0, std=1e-3)

    @torch.no_grad()
    def warm_start_from_v2_state_dict(
        self,
        v2_sd: dict[str, torch.Tensor],
        *,
        embed_weight: torch.Tensor | None = None,
        lm_head_weight: torch.Tensor | None = None,
    ) -> tuple[int, list[str]]:
        """Load matching v2 trunk parameters into v3 while keeping identity/low-noise init on new v3 modules."""
        own = self.state_dict()
        loaded = 0
        skipped: list[str] = []
        for k, v in v2_sd.items():
            if k in own and own[k].shape == v.shape:
                own[k].copy_(v.to(device=own[k].device, dtype=own[k].dtype))
                loaded += 1
            else:
                skipped.append(k)
        has_loaded_selector = (
            "candidate_selector.predecessor_codebook.weight" in v2_sd
            and "candidate_selector.successor_codebook.weight" in v2_sd
            and "candidate_selector.hidden_projection.weight" in v2_sd
        )
        if (
            self.candidate_selector is not None
            and not has_loaded_selector
            and embed_weight is not None
            and lm_head_weight is not None
        ):
            self.candidate_selector.bind_target_basis(embed_weight, lm_head_weight)
        return loaded, skipped

    @torch.no_grad()
    def export_inference_state_dict(self, dtype: torch.dtype = torch.bfloat16) -> dict[str, torch.Tensor]:
        """Export clean inference `state_dict` folding any factorized training basis into `[V, R]` codebooks."""
        out: dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            if "._pred_basis_" in k or "._succ_basis_" in k:
                continue
            out[k] = v.detach().to(dtype).cpu().contiguous()
        if self.candidate_selector is not None and self.candidate_selector._has_target_basis:
            pcb_f, scb_f = self.candidate_selector.export_folded_codebooks()
            out["candidate_selector.predecessor_codebook.weight"] = pcb_f.to(dtype).cpu().contiguous()
            out["candidate_selector.successor_codebook.weight"] = scb_f.to(dtype).cpu().contiguous()
        return out

    def slot_query_positions(self, anchor_positions: torch.Tensor, block_size: int) -> torch.Tensor:
        """`anchor_positions: [B, M]` -> query positions `[B, M * K]` equal to `anchor_pos + slot_idx`."""
        offsets = torch.arange(block_size, device=anchor_positions.device, dtype=anchor_positions.dtype)
        pos = anchor_positions.unsqueeze(-1) + offsets.view(1, 1, block_size)
        return pos.reshape(anchor_positions.shape[0], -1)

    def build_layer_masks(self, anchor_positions: torch.Tensor, ctx_length: int, block_size: int, *,
                          ctx_valid_mask: torch.Tensor | None = None) -> list[torch.Tensor]:
        """One bool mask [B, 1, M*K, L] per target KV layer: keys <= anchor; on a layer with window W > 0 also
        key > (slot query position) - W, the target's own sliding window seen from the draft position."""
        cfg = self.config
        kv_pos = torch.arange(ctx_length, device=anchor_positions.device).view(1, 1, 1, -1)
        anc = anchor_positions.unsqueeze(-1).unsqueeze(-1)  # [B, M, 1, 1]
        qpos = anc + int(cfg.query_pos_offset) + torch.arange(block_size, device=anchor_positions.device).view(1, 1, -1, 1)
        base = kv_pos <= anc
        if ctx_valid_mask is not None:
            base = base & ctx_valid_mask.view(ctx_valid_mask.shape[0], 1, 1, -1)
        out, cache = [], {}
        wins = [int(cfg.target_kv_windows[i]) if i < len(cfg.target_kv_windows) else int(cfg.kv_window_size)
                for i in range(len(cfg.target_kv_layer_ids))]
        wins += [int(cfg.aux_kv_windows[i]) if i < len(cfg.aux_kv_windows) else 2048 for i in range(len(cfg.aux_kv_layer_ids))]
        for i, w in enumerate(wins):
            if w not in cache:
                if w > 0:
                    m = base & (kv_pos > qpos - w)
                elif w < 0:  # ablation: the first 16 positions plus the newest |w| (a windowed global read)
                    m = base & ((kv_pos < 16) | (kv_pos > anc - (-w))).expand(-1, -1, block_size, -1)
                else:
                    m = base.expand(-1, -1, block_size, -1)
                cache[w] = m.reshape(anchor_positions.shape[0], 1, -1, ctx_length)
            out.append(cache[w])
        return out

    def build_window_bool_mask(
        self,
        anchor_positions: torch.Tensor,
        ctx_length: int,
        block_size: int,
        *,
        ctx_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact causal + (optional `Sink(S) + Local(W - S)`) bounded window boolean mask `[B, 1, M*K, L_ctx]`."""
        kv_pos = torch.arange(ctx_length, device=anchor_positions.device, dtype=anchor_positions.dtype).view(1, 1, -1)
        anc = anchor_positions.unsqueeze(-1)  # [B, M, 1]
        win = self.config.kv_window_size
        sink = self.config.kv_sink_tokens
        if sink > 0:
            local_w = max(1, win - sink)
            valid = (kv_pos <= anc) & ((kv_pos < sink) | (kv_pos > (anc - local_w)))
        else:
            valid = (kv_pos <= anc) & (kv_pos > (anc - win))  # [B, M, L_ctx]
        if ctx_valid_mask is not None:
            valid = valid & ctx_valid_mask.unsqueeze(1)
        valid_q = valid.unsqueeze(2).expand(-1, -1, block_size, -1).reshape(anchor_positions.shape[0], 1, -1, ctx_length)
        return valid_q

    def _encode_inputs(
        self,
        bonus_embedding: torch.Tensor,
        anchor_hidden: torch.Tensor,
        k_blk: int,
        *,
        bonus_ple_emb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch, num_anchors, hidden_size = bonus_embedding.shape
        if self.config.tether_version == 1:
            if k_blk > 1:
                masks = self.mask_embeddings[1:k_blk].to(bonus_embedding.dtype)
                slot_tokens = torch.cat(
                    (
                        bonus_embedding.unsqueeze(2),
                        masks.view(1, 1, k_blk - 1, hidden_size).expand(batch, num_anchors, -1, -1),
                    ),
                    dim=2,
                )
            else:
                slot_tokens = bonus_embedding.unsqueeze(2)
            repeated_hidden = anchor_hidden.unsqueeze(2).expand(batch, num_anchors, k_blk, hidden_size)
            h = self.in_proj(torch.cat((self.enorm(slot_tokens), self.hnorm(repeated_hidden)), dim=-1))
            h = h + self.slot_embeddings[:k_blk].to(h.dtype).view(1, 1, k_blk, self.config.d_draft)
            return h, repeated_hidden

        hc_normed = self.hc_norm(anchor_hidden)
        hc_val, hc_ctx = self.hc_proj(hc_normed).chunk(2, dim=-1)
        b_feat = self.tok_in_proj(self.enorm(bonus_embedding))

        dt = hc_val.dtype
        d_d = self.config.d_draft
        g_hc = self.slot_hc_gate[:k_blk].to(dt).view(1, 1, k_blk, d_d)
        b_ctx = self.slot_ctx_bias[:k_blk].to(dt).view(1, 1, k_blk, d_d)
        s_ctx = self.slot_ctx_scale[:k_blk].to(dt).view(1, 1, k_blk, d_d)
        g_bon = self.slot_bonus_gate[:k_blk].to(dt).view(1, 1, k_blk, d_d)
        s_emb = self.slot_embeddings[:k_blk].to(dt).view(1, 1, k_blk, d_d)

        h = (
            hc_val.unsqueeze(2) * g_hc
            + F.silu(hc_ctx.unsqueeze(2) + b_ctx) * s_ctx
            + b_feat.unsqueeze(2) * g_bon
            + s_emb
        )
        if self.config.use_ple_ngram and bonus_ple_emb is not None:
            p_feat = self.ple_in_proj(self.ple_in_norm(bonus_ple_emb.to(dt)))
            g_ple = self.slot_ple_gate[:k_blk].to(dt).view(1, 1, k_blk, d_d)
            h = h + p_feat.unsqueeze(2) * g_ple
        return h, None

    def forward_features(
        self,
        bonus_embedding: torch.Tensor,
        anchor_hidden: torch.Tensor,
        kv_pairs: list[tuple[torch.Tensor, torch.Tensor]] | None,
        anchor_positions: torch.Tensor,
        *,
        bonus_ple_emb: torch.Tensor | None = None,
        gdn_states: list[torch.Tensor] | None = None,
        gdn_pools: list[torch.Tensor] | None = None,
        gdn_slot_ids: torch.Tensor | None = None,
        paged_kv_caches: list[torch.Tensor] | None = None,
        paged_block_table: torch.Tensor | None = None,
        paged_k_scales: list[float] | None = None,
        paged_v_scales: list[float] | None = None,
        block_size: int | None = None,
        bool_attn_mask: torch.Tensor | None = None,
        flex_block_mask: Any | None = None,
        flex_fn: Callable[..., torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(u_slots: [B, M, K, d_draft], base_hidden: [B, M, K, D])` in target pre-lm_head space.

        In v3 (`use_trilinear_selector=True`), `u_slots` is `final_norm(h)` so `candidate_selector`
        consumes unit-RMS draft features directly with zero extra normalization kernels.
        """
        k_blk = self.config.default_block_size if block_size is None else block_size
        h, repeated_hidden = self._encode_inputs(
            bonus_embedding, anchor_hidden, k_blk, bonus_ple_emb=bonus_ple_emb
        )

        q_pos = self.slot_query_positions(anchor_positions, k_blk) + int(self.config.query_pos_offset)
        q_cos_sin = self.rotary_emb(q_pos, h.dtype)
        paged_anc_1d = anchor_positions.reshape(-1) if paged_kv_caches is not None else None
        win_sz = int(self.config.kv_window_size)
        sink_sz = min(int(self.config.kv_sink_tokens), max(0, win_sz - 1))

        n_main = len(self.config.target_kv_layer_ids)
        for idx, layer in enumerate(self.layers):
            kv_p = kv_pairs[idx] if (kv_pairs is not None and idx < len(kv_pairs)) else None
            g_st = gdn_states[idx] if (gdn_states is not None and idx < len(gdn_states)) else None
            g_pool = gdn_pools[idx] if (gdn_pools is not None and idx < len(gdn_pools)) else None
            p_kvc = paged_kv_caches[idx] if (paged_kv_caches is not None and idx < len(paged_kv_caches)) else None
            p_ks = paged_k_scales[idx] if (paged_k_scales is not None and idx < len(paged_k_scales)) else 1.0
            p_vs = paged_v_scales[idx] if (paged_v_scales is not None and idx < len(paged_v_scales)) else 1.0
            h = layer(
                h,
                kv_p,
                q_cos_sin,
                gdn_state=g_st,
                gdn_pool=g_pool,
                gdn_slot_ids=gdn_slot_ids,
                paged_kv_cache=p_kvc,
                paged_block_table=paged_block_table,
                paged_anchor_pos=paged_anc_1d,
                paged_k_scale=p_ks,
                paged_v_scale=p_vs,
                kv_window_size=win_sz,
                kv_sink_tokens=sink_sz,
                bool_attn_mask=bool_attn_mask[idx] if isinstance(bool_attn_mask, (list, tuple)) else bool_attn_mask,
                flex_block_mask=flex_block_mask,
                flex_fn=flex_fn,
                aux_kv_pair=(kv_pairs[n_main + idx] if (layer.aux_attn is not None and kv_pairs is not None
                                                         and n_main + idx < len(kv_pairs)) else None),
                aux_mask=(bool_attn_mask[n_main + idx] if (layer.aux_attn is not None and isinstance(bool_attn_mask, (list, tuple))
                                                           and n_main + idx < len(bool_attn_mask)) else None),
            )
        u_normed = self.final_norm(h)
        projected = self.out_proj(u_normed)
        if self.config.use_anchor_residual and repeated_hidden is not None:
            base_hidden = repeated_hidden + projected
            if self.config.residual_output_norm:
                base_hidden = self.pre_head_norm(base_hidden)
        else:
            base_hidden = self.pre_head_norm(projected)
        u_out = u_normed if self.config.use_trilinear_selector else h
        return u_out, base_hidden

    def _rollout_feedback_dagger(
        self,
        u_slots: torch.Tensor,
        base_hidden: torch.Tensor,
        bonus_ids: torch.Tensor,
        bonus_embedding: torch.Tensor,
        *,
        embed_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        prev2_ids: torch.Tensor | None = None,
        prev1_ids: torch.Tensor | None = None,
        bonus_ple_emb: torch.Tensor | None = None,
        ple_keep_mask: torch.Tensor | None = None,
        ple_lookup_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor | None] | None = None,
        logit_chunk_anchors: int = 64,
    ) -> torch.Tensor:
        """Differentiable Stage-2 on-policy DAgger rollout of `TokenFeedbackCell` over student's own Top-K tokens."""
        assert self.token_feedback is not None
        batch, num_anchors, k_blk, hidden_dim = base_hidden.shape
        from_s0 = self.config.feedback_from_slot0
        fb_start = 0 if from_s0 else 1
        k_fb = k_blk - fb_start
        n_total = batch * num_anchors
        k_cand = min(self.config.shortlist_k, int(lm_head_weight.shape[0]))

        # Precompute Top-K shortlist & slot-0 greedy prediction from detached `base_hidden`
        top_ids_all = torch.empty((n_total, k_fb, k_cand), device=base_hidden.device, dtype=torch.long)
        top_vals_all = torch.empty((n_total, k_fb, k_cand), device=base_hidden.device, dtype=torch.float32)
        slot0_pred = torch.empty((n_total,), device=base_hidden.device, dtype=torch.long)
        b_flat = base_hidden.detach().reshape(n_total, k_blk, hidden_dim)
        with torch.no_grad():
            for start in range(0, n_total, logit_chunk_anchors):
                end = min(n_total, start + logit_chunk_anchors)
                b_logits = F.linear(b_flat[start:end].to(lm_head_weight.dtype), lm_head_weight)
                if not from_s0:
                    slot0_pred[start:end] = b_logits[:, 0, :].argmax(dim=-1)
                tv, ti = torch.topk(b_logits[:, fb_start:, :], k=k_cand, dim=-1)
                top_ids_all[start:end] = ti
                top_vals_all[start:end] = tv.float()
                del b_logits
            cand_w = F.embedding(top_ids_all, lm_head_weight)  # [N, K_fb, C, D]

        # Detach `u_slots` on DAgger steps so noisy student rollout tokens refine `TokenFeedbackCell`
        # without perturbing the parallel trunk's full-vocab `base_hidden` projection.
        u_slice = u_slots.detach() if from_s0 else u_slots.detach()[:, :, 1:, :]
        u_feat = self.token_feedback.project_u(u_slice).reshape(n_total, k_fb, -1)
        state = self.token_feedback.zero_state((n_total,), u_slots.device, u_slots.dtype)

        p2 = prev2_ids.reshape(n_total).long() if prev2_ids is not None else None
        p1 = prev1_ids.reshape(n_total).long() if prev1_ids is not None else None
        bon_flat = bonus_ids.reshape(n_total).long()
        bon_emb_flat = bonus_embedding.reshape(n_total, hidden_dim)
        b_ple_flat = bonus_ple_emb.reshape(n_total, -1) if bonus_ple_emb is not None else None
        keep_flat = ple_keep_mask.reshape(n_total, 1).to(u_slots.dtype) if ple_keep_mask is not None else None

        if from_s0:
            curr_id = bon_flat
        else:
            if p1 is not None:
                p2 = p1
            p1 = bon_flat
            curr_id = slot0_pred

        deltas_list: list[torch.Tensor] = []
        for s_off in range(k_fb):
            if from_s0 and s_off == 0:
                prev_emb = self.enorm(bon_emb_flat)
                step_ple = b_ple_flat
            else:
                with torch.no_grad():
                    raw_tok_emb = F.embedding(curr_id, embed_weight).to(u_slots.dtype)
                    step_ple = None
                    if (
                        self.token_feedback.use_ple
                        and ple_lookup_fn is not None
                        and p2 is not None
                        and p1 is not None
                    ):
                        step_ple = ple_lookup_fn(p2, p1, curr_id)
                        if step_ple is not None and keep_flat is not None:
                            step_ple = step_ple.to(u_slots.dtype) * keep_flat
                prev_emb = self.enorm(raw_tok_emb)

            delta_s, state = self.token_feedback.step(
                u_feat[:, s_off, :], prev_emb, state, ple_emb=step_ple
            )
            deltas_list.append(delta_s)

            if s_off + 1 < k_fb:
                with torch.no_grad():
                    d_scores = torch.bmm(
                        cand_w[:, s_off, :, :].to(delta_s.dtype),
                        delta_s.detach().unsqueeze(-1),
                    ).squeeze(-1).float()
                    scores = top_vals_all[:, s_off, :] + d_scores
                    best_idx = scores.argmax(dim=-1, keepdim=True)
                    next_tok = top_ids_all[:, s_off, :].gather(1, best_idx).squeeze(1)
                    if p1 is not None:
                        p2 = p1
                    p1 = curr_id
                    curr_id = next_tok

        return torch.stack(deltas_list, dim=1).view(batch, num_anchors, k_fb, hidden_dim)

    def forward_training(
        self,
        bonus_embedding: torch.Tensor,
        anchor_hidden: torch.Tensor,
        kv_pairs: list[tuple[torch.Tensor, torch.Tensor]],
        anchor_positions: torch.Tensor,
        teacher_prefix_embeddings: torch.Tensor | None = None,
        *,
        bonus_ple_emb: torch.Tensor | None = None,
        prefix_ple_embs: torch.Tensor | None = None,
        use_dagger: bool = False,
        bonus_ids: torch.Tensor | None = None,
        prev2_ids: torch.Tensor | None = None,
        prev1_ids: torch.Tensor | None = None,
        embed_weight: torch.Tensor | None = None,
        lm_head_weight: torch.Tensor | None = None,
        ple_lookup_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor | None] | None = None,
        gdn_states: list[torch.Tensor] | None = None,
        block_size: int | None = None,
        bool_attn_mask: torch.Tensor | None = None,
        flex_block_mask: Any | None = None,
        flex_fn: Callable[..., torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Compute `(base_hidden, deltas_or_None, u_slots)` for dual full-vocab + shortlist supervision."""
        ple_keep_mask: torch.Tensor | None = None
        eff_bonus_ple = bonus_ple_emb
        eff_prefix_ple = prefix_ple_embs
        if (
            self.training
            and self.config.use_ple_ngram
            and self.config.ple_dropout > 0.0
            and (bonus_ple_emb is not None or prefix_ple_embs is not None)
        ):
            batch, num_anchors, _ = bonus_embedding.shape
            ple_keep_mask = (
                torch.rand((batch, num_anchors), device=bonus_embedding.device) >= self.config.ple_dropout
            )
            if eff_bonus_ple is not None:
                eff_bonus_ple = eff_bonus_ple * ple_keep_mask.unsqueeze(-1).to(eff_bonus_ple.dtype)
            if eff_prefix_ple is not None:
                eff_prefix_ple = eff_prefix_ple * ple_keep_mask.view(batch, num_anchors, 1, 1).to(eff_prefix_ple.dtype)

        u_slots, base_hidden = self.forward_features(
            bonus_embedding,
            anchor_hidden,
            kv_pairs,
            anchor_positions,
            bonus_ple_emb=eff_bonus_ple,
            gdn_states=gdn_states,
            block_size=block_size,
            bool_attn_mask=bool_attn_mask,
            flex_block_mask=flex_block_mask,
            flex_fn=flex_fn,
        )
        if self.config.use_trilinear_selector or self.token_feedback is None:
            return base_hidden, None, u_slots  # no feedback cell (staged recipe, stage 1): base drafts only

        if use_dagger and bonus_ids is not None and embed_weight is not None and lm_head_weight is not None:
            deltas = self._rollout_feedback_dagger(
                u_slots,
                base_hidden,
                bonus_ids,
                bonus_embedding,
                embed_weight=embed_weight,
                lm_head_weight=lm_head_weight,
                prev2_ids=prev2_ids,
                prev1_ids=prev1_ids,
                bonus_ple_emb=eff_bonus_ple,
                ple_keep_mask=ple_keep_mask,
                ple_lookup_fn=ple_lookup_fn,
            )
            return base_hidden, deltas, u_slots

        assert teacher_prefix_embeddings is not None
        if self.config.feedback_from_slot0:
            full_prefix = torch.cat((bonus_embedding.unsqueeze(2), teacher_prefix_embeddings), dim=2)
            normed_prefix = self.enorm(full_prefix)
            deltas = self.token_feedback.forward_teacher_prefix(
                u_slots, normed_prefix, from_slot0=True, prefix_ple_embs=eff_prefix_ple
            )
        else:
            normed_prefix = self.enorm(teacher_prefix_embeddings)
            p_ple = eff_prefix_ple[:, :, 1:, :] if (eff_prefix_ple is not None and eff_prefix_ple.shape[2] == u_slots.shape[2]) else eff_prefix_ple
            deltas = self.token_feedback.forward_teacher_prefix(
                u_slots, normed_prefix, from_slot0=False, prefix_ple_embs=p_ple
            )
        return base_hidden, deltas, u_slots

    @torch.no_grad()
    def draft_greedy(
        self,
        bonus_token_ids: torch.Tensor,
        anchor_hidden: torch.Tensor,
        kv_pairs: list[tuple[torch.Tensor, torch.Tensor]] | None,
        anchor_positions: torch.Tensor,
        *,
        embed_fn: Callable[[torch.Tensor], torch.Tensor],
        lm_head_fn: Callable[[torch.Tensor], torch.Tensor],
        gather_lm_rows_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        topk_fn: Callable[[torch.Tensor, int], tuple[torch.Tensor, torch.Tensor]] | None = None,
        prev2_token_ids: torch.Tensor | None = None,
        prev1_token_ids: torch.Tensor | None = None,
        ple_lookup_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor | None] | None = None,
        gdn_states: list[torch.Tensor] | None = None,
        gdn_pools: list[torch.Tensor] | None = None,
        gdn_slot_ids: torch.Tensor | None = None,
        paged_kv_caches: list[torch.Tensor] | None = None,
        paged_block_table: torch.Tensor | None = None,
        paged_k_scales: list[float] | None = None,
        paged_v_scales: list[float] | None = None,
        block_size: int | None = None,
        bool_attn_mask: torch.Tensor | None = None,
        need_confidences: bool = False,
        rec_k_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """CUDA-graph-safe single-`lm_head` parallel draft + Top-64 PLE Feedback (v4/v2/v1) or Selector (v3)."""
        k_blk = self.config.default_block_size if block_size is None else block_size
        bonus_emb = embed_fn(bonus_token_ids)
        bonus_ple: torch.Tensor | None = None
        if (
            self.config.use_ple_ngram
            and ple_lookup_fn is not None
            and prev2_token_ids is not None
            and prev1_token_ids is not None
        ):
            bonus_ple = ple_lookup_fn(prev2_token_ids, prev1_token_ids, bonus_token_ids)

        u_slots, base_hidden = self.forward_features(
            bonus_emb.unsqueeze(1),
            anchor_hidden.unsqueeze(1),
            kv_pairs,
            anchor_positions.unsqueeze(1),
            bonus_ple_emb=(bonus_ple.unsqueeze(1) if bonus_ple is not None else None),
            gdn_states=gdn_states,
            gdn_pools=gdn_pools,
            gdn_slot_ids=gdn_slot_ids,
            paged_kv_caches=paged_kv_caches,
            paged_block_table=paged_block_table,
            paged_k_scales=paged_k_scales,
            paged_v_scales=paged_v_scales,
            block_size=k_blk,
            bool_attn_mask=bool_attn_mask,
        )
        u_slots = u_slots.squeeze(1)          # [B, K, d_draft]
        base_hidden = base_hidden.squeeze(1)  # [B, K, D]
        base_logits = lm_head_fn(base_hidden)  # [B, K, V] bf16

        if self.candidate_selector is not None:
            return self.candidate_selector.select_greedy(
                u_slots,
                base_logits,
                bonus_token_ids,
                need_confidences=need_confidences,
                topk_fn=topk_fn,
                rec_k_out=rec_k_out,
            )

        assert self.token_feedback is not None and gather_lm_rows_fn is not None
        k_cand = min(self.config.shortlist_k, base_logits.shape[-1])
        batch_sz = u_slots.shape[0]
        if self.config.feedback_from_slot0:
            if topk_fn is not None:
                top_base_vals, top_ids = topk_fn(base_logits, k_cand)
            else:
                top_base_vals, top_ids = torch.topk(base_logits, k=k_cand, dim=-1)
            top_base_logits = top_base_vals.float()
            cand_w = gather_lm_rows_fn(top_ids)
            u_feat = self.token_feedback.project_u(u_slots)
            state = self.token_feedback.zero_state((batch_sz,), u_slots.device, u_slots.dtype)
            chosen: list[torch.Tensor] = []
            confs: list[torch.Tensor] = []
            p2 = prev2_token_ids
            p1 = prev1_token_ids
            curr_tok = bonus_token_ids
            for slot_idx in range(k_blk):
                if slot_idx == 0:
                    prev_emb = self.enorm(bonus_emb)
                    step_ple = bonus_ple if self.token_feedback.use_ple else None
                else:
                    prev_emb = self.enorm(embed_fn(curr_tok))
                    step_ple = (
                        ple_lookup_fn(p2, p1, curr_tok)
                        if (self.token_feedback.use_ple and ple_lookup_fn is not None and p2 is not None and p1 is not None)
                        else None
                    )
                delta, state = self.token_feedback.step(
                    u_feat[:, slot_idx, :], prev_emb, state, ple_emb=step_ple
                )
                delta_scores = torch.bmm(
                    cand_w[:, slot_idx, :, :].to(delta.dtype),
                    delta.unsqueeze(-1),
                ).squeeze(-1).float()
                scores = top_base_logits[:, slot_idx, :] + delta_scores
                if need_confidences:
                    probs = torch.softmax(scores, dim=-1)
                    best_conf, best_idx = probs.max(dim=-1, keepdim=True)
                    confs.append(best_conf.squeeze(1))
                else:
                    best_idx = scores.argmax(dim=-1, keepdim=True)
                next_tok = top_ids[:, slot_idx, :].gather(1, best_idx).squeeze(1)
                chosen.append(next_tok)
                if p1 is not None:
                    p2 = p1
                p1 = curr_tok
                curr_tok = next_tok
            conf_out = torch.stack(confs, dim=1) if need_confidences else None
            return torch.stack(chosen, dim=1), conf_out

        if need_confidences:
            slot0_probs = torch.softmax(base_logits[:, 0, :].float(), dim=-1)
            conf0, tok0 = slot0_probs.max(dim=-1)
        else:
            tok0 = base_logits[:, 0, :].argmax(dim=-1)
            conf0 = None

        if k_blk == 1:
            return tok0.unsqueeze(1), (conf0.unsqueeze(1) if conf0 is not None else None)

        if topk_fn is not None:
            top_base_vals, top_ids = topk_fn(base_logits[:, 1:, :], k_cand)
        else:
            top_base_vals, top_ids = torch.topk(base_logits[:, 1:, :], k=k_cand, dim=-1)
        top_base_logits = top_base_vals.float()
        cand_w = gather_lm_rows_fn(top_ids)

        u_feat = self.token_feedback.project_u(u_slots[:, 1:, :])
        state = self.token_feedback.zero_state((batch_sz,), u_slots.device, u_slots.dtype)
        chosen = [tok0]
        confs = [conf0] if conf0 is not None else []
        p2 = prev1_token_ids
        p1 = bonus_token_ids

        for slot_offset in range(k_blk - 1):
            curr_tok = chosen[-1]
            prev_emb = self.enorm(embed_fn(curr_tok))
            step_ple = (
                ple_lookup_fn(p2, p1, curr_tok)
                if (self.token_feedback.use_ple and ple_lookup_fn is not None and p2 is not None and p1 is not None)
                else None
            )
            delta, state = self.token_feedback.step(
                u_feat[:, slot_offset, :], prev_emb, state, ple_emb=step_ple
            )
            delta_scores = torch.bmm(
                cand_w[:, slot_offset, :, :].to(delta.dtype),
                delta.unsqueeze(-1),
            ).squeeze(-1).float()
            scores = top_base_logits[:, slot_offset, :] + delta_scores
            if need_confidences:
                probs = torch.softmax(scores, dim=-1)
                best_conf, best_idx = probs.max(dim=-1, keepdim=True)
                confs.append(best_conf.squeeze(1))
            else:
                best_idx = scores.argmax(dim=-1, keepdim=True)
            next_tok = top_ids[:, slot_offset, :].gather(1, best_idx).squeeze(1)
            chosen.append(next_tok)
            if p1 is not None:
                p2 = p1
            p1 = curr_tok

        conf_out = torch.stack(confs, dim=1) if need_confidences else None
        return torch.stack(chosen, dim=1), conf_out


class _FrozenHeadTopKSoftKL(torch.autograd.Function):
    """Memory-optimal exact full-vocab Soft-KL over a frozen `[V, D]` `lm_head` (single chunked
    forward+gradient pass without storing `[N, 248320]` activations)."""

    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        lm_head_weight: torch.Tensor,
        target_top_ids: torch.Tensor,
        target_top_logprobs: torch.Tensor,
        row_weights: torch.Tensor,
        chunk_rows: int = 512,
    ) -> torch.Tensor:
        r_total, _ = hidden.shape
        grad_h = torch.empty_like(hidden)
        loss_sum = hidden.new_zeros((), dtype=torch.float32)

        for s in range(0, r_total, chunk_rows):
            e = min(r_total, s + chunk_rows)
            w_row = row_weights[s:e].float()
            if float(w_row.abs().max().item()) == 0.0:
                grad_h[s:e].zero_()
                continue
            h_c = hidden[s:e]
            t_ids = target_top_ids[s:e]
            t_lp = target_top_logprobs[s:e].float()
            t_p = t_lp.exp()

            logits = F.linear(h_c.to(lm_head_weight.dtype), lm_head_weight).float()
            lse = torch.logsumexp(logits, dim=-1, keepdim=True)
            log_q_top = logits.gather(-1, t_ids) - lse
            kl_rows = (t_p * (t_lp - log_q_top)).sum(dim=-1)
            loss_sum = loss_sum + (kl_rows * w_row).sum()

            probs = torch.exp(logits - lse)
            probs.scatter_add_(-1, t_ids, -t_p)
            probs.mul_(w_row.unsqueeze(-1))
            grad_h[s:e] = torch.matmul(probs.to(lm_head_weight.dtype), lm_head_weight).to(hidden.dtype)
            del logits, probs

        ctx.save_for_backward(grad_h)
        return loss_sum

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        (grad_h,) = ctx.saved_tensors
        return (grad_h.float() * grad_output.float()).to(grad_h.dtype), None, None, None, None, None


def served_logits(z: torch.Tensor, multiplier: float = 1.0, softcap: float = 0.0) -> torch.Tensor:
    """The target's output map: softcap * tanh(multiplier * z / softcap), or multiplier * z without a cap."""
    if softcap > 0.0:
        return torch.tanh(z.float() * (multiplier / softcap)) * softcap
    return z if multiplier == 1.0 else z * multiplier


class _FusedShortlistAndBaseKL(torch.autograd.Function):
    """Single-pass chunked full-vocab `248,320` projection computing BOTH:
      1) Inference-matched Top-K shortlist + DPACE survival weights (`w_chunk`), AND
      2) Unnormalized Top-128 Soft-KL loss + exact analytical `grad_h` (skipped under `no_grad`!).
    Eliminates duplicate `[N*K, 248320]` GEMM, `logsumexp`, and `argmax` passes (bit-identical math).
    """

    @staticmethod
    def forward(
        ctx: Any,
        b_flat: torch.Tensor,
        lm_head_weight: torch.Tensor,
        ids_flat: torch.Tensor,
        tlp_flat: torch.Tensor,
        tprob_flat: torch.Tensor,
        mask_flat: torch.Tensor,
        eff_shortlist_k: int,
        fb_start: int,
        use_selector: bool,
        inject_missing_gt: bool,
        survival_floor: float,
        slot0_weight_boost: float,
        logit_chunk_anchors: int,
        need_grad: bool,
        lk_lam: torch.Tensor | None = None,
        s_mult: float = 1.0,
        s_cap: float = 0.0,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        n_total, k_blk, _ = b_flat.shape
        k_fb = k_blk - fb_start

        shortlist_ids = torch.empty((n_total, k_fb, eff_shortlist_k), device=b_flat.device, dtype=torch.long)
        shortlist_base_logits = torch.empty((n_total, k_fb, eff_shortlist_k), device=b_flat.device, dtype=torch.float32)
        b_slot0_pred = torch.empty((n_total, 1), device=b_flat.device, dtype=torch.long)
        weights_all = torch.zeros((n_total, k_blk), device=b_flat.device, dtype=torch.float32)
        slot_base_hits = torch.zeros(k_blk, device=b_flat.device, dtype=torch.float32)
        slot_totals = torch.zeros(k_blk, device=b_flat.device, dtype=torch.float32)
        shortlist_recall_hits = torch.zeros((), device=b_flat.device, dtype=torch.float32)
        shortlist_recall_tot = torch.zeros((), device=b_flat.device, dtype=torch.float32)
        alpha_sum = torch.zeros(k_blk, device=b_flat.device, dtype=torch.float32)

        unnorm_kl_sum = b_flat.new_zeros((), dtype=torch.float32)
        grad_h_unnorm = torch.empty_like(b_flat) if need_grad else None

        for start in range(0, n_total, logit_chunk_anchors):
            end = min(n_total, start + logit_chunk_anchors)
            m_chunk = mask_flat[start:end]
            t_ids = ids_flat[start:end]
            t_lp = tlp_flat[start:end]
            t_p = tprob_flat[start:end]

            b_logits = F.linear(b_flat[start:end].to(lm_head_weight.dtype), lm_head_weight)
            b_deriv = None
            if s_cap > 0.0 or s_mult != 1.0:
                # Served logits f(z) = cap * tanh(mult * z / cap); the gradient takes f'(z) below.
                if s_cap > 0.0:
                    th_ = torch.tanh(b_logits.float() * (s_mult / s_cap))
                    b_logits = th_ * s_cap
                    b_deriv = (1.0 - th_ * th_).mul_(s_mult)
                    del th_
                else:
                    b_logits = b_logits.float() * s_mult
                    b_deriv = s_mult
            b_fb_logits = b_logits[:, fb_start:, :]
            top_vals, top_idx = torch.topk(b_fb_logits, k=eff_shortlist_k, dim=-1)
            top_vals_f = top_vals.float()

            if fb_start == 0:
                b_pred = top_idx[:, :, 0]
            else:
                b_pred_0 = b_logits[:, :fb_start, :].argmax(dim=-1)
                b_pred = torch.cat((b_pred_0, top_idx[:, :, 0]), dim=1)
            b_slot0_pred[start:end] = b_pred[:, 0:1]

            teacher_greedy_fb = t_ids[:, fb_start:, 0]
            in_top_raw = (top_idx == teacher_greedy_fb.unsqueeze(-1)).any(dim=-1)
            fb_mask = m_chunk[:, fb_start:]
            shortlist_recall_hits += (in_top_raw & fb_mask).float().sum()
            shortlist_recall_tot += fb_mask.float().sum()

            if inject_missing_gt and not use_selector:
                missing = (~in_top_raw) & fb_mask
                if missing.any():
                    gt_logit = b_fb_logits.gather(-1, teacher_greedy_fb.unsqueeze(-1)).squeeze(-1).float()
                    top_idx = top_idx.clone()
                    top_vals_f = top_vals_f.clone()
                    top_idx[:, :, -1] = torch.where(missing, teacher_greedy_fb, top_idx[:, :, -1])
                    top_vals_f[:, :, -1] = torch.where(missing, gt_logit, top_vals_f[:, :, -1])

            shortlist_ids[start:end] = top_idx
            shortlist_base_logits[start:end] = top_vals_f

            b_logits_f = b_logits.float()
            del b_logits, b_fb_logits
            b_lse = torch.logsumexp(b_logits_f, dim=-1, keepdim=True)
            log_q_top = b_logits_f.gather(-1, t_ids) - b_lse
            b_top_prob = log_q_top.exp()

            tv_accept = torch.minimum(t_p, b_top_prob).sum(dim=-1).clamp(0.0, 1.0)
            if use_selector:
                tv_eff = torch.maximum(tv_accept, in_top_raw.float() * 0.78)
            else:
                tv_eff = tv_accept
            ones = torch.ones((end - start, 1), device=tv_eff.device, dtype=torch.float32)
            cum_surv = torch.cumprod(torch.cat((ones, tv_eff[:, :-1]), dim=1), dim=1)
            w_chunk = cum_surv.clamp_min(survival_floor) * m_chunk.float()
            if slot0_weight_boost != 1.0:
                w_chunk[:, 0] = w_chunk[:, 0] * slot0_weight_boost
            weights_all[start:end] = w_chunk

            teacher_greedy = t_ids[:, :, 0]
            slot_base_hits += ((b_pred == teacher_greedy) & m_chunk).float().sum(dim=0)
            slot_totals += m_chunk.float().sum(dim=0)

            kl_rows = (t_p * (t_lp - log_q_top)).sum(dim=-1)
            alpha_sum += (tv_accept * m_chunk.float()).sum(dim=0)
            if lk_lam is not None:
                # LK hybrid (arXiv 2602.23881): lam * KL + (1 - lam) * TV per draft position, TV over
                # the teacher's top-k support (tokens outside it add nothing to sum min(p, q)).
                lam = lk_lam.view(1, -1).float()
                rows = lam * kl_rows + (1.0 - lam) * (1.0 - tv_accept)
            else:
                rows = kl_rows
            unnorm_kl_sum = unnorm_kl_sum + (rows * w_chunk).sum()

            if need_grad and grad_h_unnorm is not None:
                if float(w_chunk.abs().max().item()) == 0.0:
                    grad_h_unnorm[start:end].zero_()
                else:
                    probs = torch.exp(b_logits_f - b_lse)
                    if lk_lam is None:
                        probs.scatter_add_(-1, t_ids, -t_p)
                    else:
                        # d/dz [lam KL + (1-lam) TV] = lam (q - p) + (1-lam) q (A - m), with
                        # m = 1[x in top-k and q_x < p_x] and A = sum_x m_x q_x.
                        lam3 = lk_lam.view(1, -1, 1).float()
                        m_s = (b_top_prob < t_p).float()
                        a_sum = (m_s * b_top_prob).sum(dim=-1, keepdim=True)
                        probs.mul_(lam3 + (1.0 - lam3) * a_sum)
                        probs.scatter_add_(-1, t_ids, -(lam3 * t_p + (1.0 - lam3) * m_s * b_top_prob))
                    probs.mul_(w_chunk.unsqueeze(-1))
                    if b_deriv is not None:
                        probs.mul_(b_deriv)
                    grad_h_unnorm[start:end] = torch.matmul(
                        probs.to(lm_head_weight.dtype), lm_head_weight
                    ).to(b_flat.dtype)
                    del probs
            del b_logits_f, b_lse, log_q_top

        denom_base = weights_all.sum().clamp_min(1.0)
        mean_base_kl = unnorm_kl_sum / denom_base
        if need_grad and grad_h_unnorm is not None:
            ctx.save_for_backward(grad_h_unnorm, denom_base)
        ctx.mark_non_differentiable(
            shortlist_ids,
            shortlist_base_logits,
            b_slot0_pred,
            weights_all,
            slot_base_hits,
            slot_totals,
            shortlist_recall_hits,
            shortlist_recall_tot,
            alpha_sum,
        )
        return (
            mean_base_kl,
            shortlist_ids,
            shortlist_base_logits,
            b_slot0_pred,
            weights_all,
            slot_base_hits,
            slot_totals,
            shortlist_recall_hits,
            shortlist_recall_tot,
            alpha_sum,
        )

    @staticmethod
    def backward(ctx: Any, grad_mean_kl: torch.Tensor, *_unused: Any) -> tuple[torch.Tensor | None, ...]:
        grad_h_unnorm, denom_base = ctx.saved_tensors
        scale = grad_mean_kl.float() / denom_base.float()
        return (grad_h_unnorm.float() * scale).to(grad_h_unnorm.dtype), *(None,) * 16


def compute_dpace_tether_loss(
    base_hidden: torch.Tensor,
    deltas: torch.Tensor | None,
    teacher_mixed_h: torch.Tensor,
    target_top_ids: torch.Tensor,
    target_top_logprobs: torch.Tensor,
    lm_head_weight: torch.Tensor,
    valid_slot_mask: torch.Tensor,
    *,
    u_slots: torch.Tensor | None = None,
    bonus_ids: torch.Tensor | None = None,
    teacher_prefix_ids: torch.Tensor | None = None,
    candidate_selector: TrilinearCandidateSelector | None = None,
    shortlist_k: int = 64,
    base_loss_share: float = 0.50,
    survival_floor: float = 0.25,
    feedback_from_slot0: bool = False,
    slot0_weight_boost: float = 2.0,
    hidden_l1_weight: float = 0.04,
    inject_missing_gt: bool = True,
    logit_chunk_anchors: int = 256,
    lk_eta: float = 0.0,
    lk_alpha: torch.Tensor | None = None,
    student_logit: tuple[float, float] = (1.0, 0.0),
    teacher_logit: tuple[float, float] = (1.0, 0.0),
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact Inference-Matched Dual Distillation Loss supporting both v1/v2 `TokenFeedbackCell`
    and v3 `TrilinearCandidateSelector` (plus exact autoregressive unassisted `true_al` on val!).
    """
    batch, num_anchors, k_blk, hidden_dim = base_hidden.shape
    use_selector = candidate_selector is not None
    eff_shortlist_k = candidate_selector.top_k if use_selector else shortlist_k
    fb_start = 0 if (use_selector or feedback_from_slot0) else 1
    k_fb = k_blk - fb_start
    n_total = batch * num_anchors

    b_flat = base_hidden.reshape(n_total, k_blk, hidden_dim)
    th_flat = teacher_mixed_h.reshape(n_total, k_blk, hidden_dim)
    ids_flat = target_top_ids.reshape(n_total, k_blk, -1)
    tlp_flat = target_top_logprobs.reshape(n_total, k_blk, -1).float()
    tprob_flat = tlp_flat.exp()
    mask_flat = valid_slot_mask.reshape(n_total, k_blk)
    lk_lam = None
    if lk_eta > 0.0:
        # lam per draft position from the acceptance aggregated over the batch (stop-gradient); the
        # caller passes a running value (the previous batches'), 0.5 before the first.
        a_prev = lk_alpha if lk_alpha is not None else torch.full((k_blk,), 0.5)
        lk_lam = torch.exp(-lk_eta * a_prev.detach().float().to(base_hidden.device)).clamp(0.0, 1.0)

    # Single-pass Full-Vocab Top-128 Soft-KL + Top-K Shortlist + DPACE Survival
    (
        mean_base_kl,
        shortlist_ids,
        shortlist_base_logits,
        b_slot0_pred,
        weights_all,
        slot_base_hits,
        slot_totals,
        shortlist_recall_hits,
        shortlist_recall_tot,
        alpha_sum,
    ) = _FusedShortlistAndBaseKL.apply(
        b_flat,
        lm_head_weight,
        ids_flat,
        tlp_flat,
        tprob_flat,
        mask_flat,
        eff_shortlist_k,
        fb_start,
        use_selector,
        inject_missing_gt,
        survival_floor,
        slot0_weight_boost,
        logit_chunk_anchors,
        bool(b_flat.requires_grad and torch.is_grad_enabled()),
        lk_lam,
        float(student_logit[0]),
        float(student_logit[1]),
    )
    denom_base = weights_all.sum().clamp_min(1.0)
    norm_weights_base = (weights_all / denom_base).reshape(-1)
    r_rows = n_total * k_blk

    # Loss 1b: Direct pre-lm_head feature scale+direction matching to `teacher_mixed_h`
    # (teaches `pre_head_norm` & `out_proj` Qwen4's exact per-channel `hyper_connection_mixer` scale `RMS ~ 3.1`).
    if hidden_l1_weight > 0.0:
        l1_per_row = F.smooth_l1_loss(
            b_flat.reshape(r_rows, hidden_dim).float(),
            th_flat.reshape(r_rows, hidden_dim).float(),
            reduction="none",
            beta=0.5,
        ).mean(dim=-1)
        mean_hidden_l1 = (l1_per_row * norm_weights_base).sum()
    else:
        mean_hidden_l1 = mean_base_kl.new_zeros(())

    # Loss 2: Shortlist Soft-KL (`TrilinearCandidateSelector` in v3, `TokenFeedbackCell` in v1/v2)
    cand_w = F.embedding(shortlist_ids, lm_head_weight)  # [N, K_fb, C, D]
    with torch.no_grad():
        teacher_cand_logits = served_logits(torch.matmul(
            cand_w.to(th_flat.dtype),
            th_flat[:, fb_start:, :].unsqueeze(-1),
        ).squeeze(-1).float(), *teacher_logit)
        teacher_cand_lp = F.log_softmax(teacher_cand_logits, dim=-1)
        teacher_cand_p = teacher_cand_lp.exp()

    teacher_greedy_all = ids_flat[:, :, 0]  # [N, K]
    if use_selector:
        assert candidate_selector is not None and u_slots is not None and bonus_ids is not None
        # Detach `u_slots` so shortlist loss trains ONLY `candidate_selector` (0 gradient conflict
        # with `out_proj(u_slots)` / `mean_base_kl`, preserving 100% of trunk + GDN + conv capacity for Top-16 recall!).
        u_flat = u_slots.detach().reshape(n_total, k_blk, -1)
        b_ids_flat = bonus_ids.reshape(n_total, 1).long()
        if teacher_prefix_ids is not None:
            p_ids_flat = teacher_prefix_ids.reshape(n_total, k_blk - 1).long()
            prev_tok_ids = torch.cat((b_ids_flat, p_ids_flat), dim=1)  # [N, K] exact conditioned prefix
        else:
            prev_tok_ids = torch.cat((b_ids_flat, teacher_greedy_all[:, :-1]), dim=1)  # [N, K]
        delta_scores = candidate_selector.score_shortlist_parallel(u_flat, prev_tok_ids, shortlist_ids)
    elif deltas is None:  # no token feedback (staged recipe, stage 1): the shortlist is scored by the base drafts
        delta_scores = torch.zeros_like(shortlist_base_logits)
    else:
        d_flat = deltas.reshape(n_total, k_fb, hidden_dim)
        delta_scores = torch.matmul(
            cand_w.to(d_flat.dtype),
            d_flat.unsqueeze(-1),
        ).squeeze(-1).float()

    student_cand_logits = shortlist_base_logits + delta_scores
    student_cand_lp = F.log_softmax(student_cand_logits, dim=-1)

    shortlist_kl_rows = (teacher_cand_p * (teacher_cand_lp - student_cand_lp)).sum(dim=-1)
    if lk_lam is not None:
        # The served proposal is the shortlist argmax/sample: the same LK hybrid on its distribution.
        tv_sl = 1.0 - torch.minimum(teacher_cand_p, student_cand_lp.exp()).sum(dim=-1)
        lam_fb = lk_lam[fb_start:].view(1, -1)
        shortlist_kl_rows = lam_fb * shortlist_kl_rows + (1.0 - lam_fb) * tv_sl
    if use_selector:
        # Down-weight Slot 0 (`0.12`, where `base_logits` already saw `bonus_id` + `bonus_ple`) so shared
        # `hidden_projection` + codebooks dedicate ~98% of their gradient energy to Slots 1..7 transitions,
        # and combine Soft-KL with direct Top-16 Ground-Truth CE whenever GT is inside the Top-16 shortlist.
        slot_prof = torch.tensor(
            [0.12, 1.00, 1.00, 0.90, 0.80, 0.70, 0.60, 0.50, 0.45, 0.40, 0.35, 0.30][:k_fb],
            device=base_hidden.device,
            dtype=torch.float32,
        )
        if k_fb > slot_prof.numel():
            pad_p = torch.full((k_fb - slot_prof.numel(),), 0.30, device=base_hidden.device, dtype=torch.float32)
            slot_prof = torch.cat((slot_prof, pad_p), dim=0)
        fb_weights = mask_flat[:, fb_start:].float() * slot_prof.unsqueeze(0)
        denom_fb = fb_weights.sum().clamp_min(1.0)
        gt_match = shortlist_ids == teacher_greedy_all[:, fb_start:].unsqueeze(-1)
        in_top_all = gt_match.any(dim=-1)
        gt_cand_idx = gt_match.int().argmax(dim=-1, keepdim=True)
        hard_ce_rows = -student_cand_lp.gather(-1, gt_cand_idx).squeeze(-1)
        shortlist_loss_rows = torch.where(
            in_top_all,
            0.45 * shortlist_kl_rows + 0.55 * hard_ce_rows,
            0.50 * shortlist_kl_rows,
        )
        mean_shortlist_kl = (shortlist_loss_rows * (fb_weights / denom_fb)).sum()
        # `u_slots` is detached, so `candidate_selector` parameters are 100% disjoint from backbone;
        # use unit scale (1.0) on BOTH `mean_base_kl` and `mean_shortlist_kl` so neither the 393M backbone
        # nor the sparse 248K codebook row gradients are attenuated.
        loss = (
            1.0 * mean_base_kl
            + 1.0 * mean_shortlist_kl
            + hidden_l1_weight * mean_hidden_l1
        )
    else:
        fb_weights = weights_all[:, fb_start:]
        denom_fb = fb_weights.sum().clamp_min(1.0)
        mean_shortlist_kl = (shortlist_kl_rows * (fb_weights / denom_fb)).sum()
        loss = (
            base_loss_share * mean_base_kl
            + (1.0 - base_loss_share) * mean_shortlist_kl
            + hidden_l1_weight * mean_hidden_l1
        )

    true_al: float | None = None
    chain_slots: list[float] = []  # P(all slots up to d match the teacher's greedy token), per depth d
    t1_al: float | None = None
    t1_chain: list[float] = []
    with torch.no_grad():
        if use_selector and not inject_missing_gt:
            # Exact unassisted autoregressive rollout over Top-16 shortlist!
            assert candidate_selector is not None and u_slots is not None and bonus_ids is not None
            u_flat = u_slots.reshape(n_total, k_blk, -1)
            proj_v = candidate_selector.hidden_projection(
                u_flat.to(candidate_selector.hidden_projection.weight.dtype)
            ).float()
            sc_v = candidate_selector._lookup_succ(shortlist_ids).float()
            pred = bonus_ids.reshape(n_total).long()
            rollout_preds: list[torch.Tensor] = []
            for s_idx in range(k_blk):
                pc = candidate_selector._lookup_pred(pred).float()
                edges = ((pc * proj_v[:, s_idx, :]).unsqueeze(1) * sc_v[:, s_idx, :, :]).sum(dim=-1)
                scores = shortlist_base_logits[:, s_idx, :] + edges
                best_idx = scores.argmax(dim=-1, keepdim=True)
                pred = shortlist_ids[:, s_idx, :].gather(1, best_idx).squeeze(1)
                rollout_preds.append(pred)
            cond_fb_pred = torch.stack(rollout_preds, dim=1)  # [N, K]
            slot_cond_hits = ((cond_fb_pred == teacher_greedy_all) & mask_flat).float().sum(dim=0)

            # Exact per-anchor cumulative prefix acceptance length on anchors with slot 0 valid
            valid_anc = mask_flat[:, 0]
            if valid_anc.any():
                matches = ((cond_fb_pred == teacher_greedy_all) & mask_flat).float()
                cum_matches = torch.cumprod(matches, dim=1)
                true_al = float((1.0 + cum_matches[valid_anc].sum(dim=1).mean()).item())
                chain_slots = cum_matches[valid_anc].mean(dim=0).tolist()
        else:
            best_short_idx = student_cand_logits.argmax(dim=-1, keepdim=True)
            cond_fb_pred = shortlist_ids.gather(-1, best_short_idx).squeeze(-1)
            cond_fb_hits = ((cond_fb_pred == teacher_greedy_all[:, fb_start:]) & mask_flat[:, fb_start:]).float().sum(dim=0)
            slot_cond_hits = (
                cond_fb_hits
                if (use_selector or feedback_from_slot0)
                else torch.cat((slot_base_hits[:1], cond_fb_hits), dim=0)
            )
            if not inject_missing_gt:
                full_pred = cond_fb_pred if fb_start == 0 else torch.cat((b_slot0_pred, cond_fb_pred), dim=1)
                valid_anc = mask_flat[:, 0]
                if valid_anc.any():
                    matches = ((full_pred == teacher_greedy_all) & mask_flat).float()
                    cum_matches = torch.cumprod(matches, dim=1)
                    true_al = float((1.0 + cum_matches[valid_anc].sum(dim=1).mean()).item())
                    chain_slots = cum_matches[valid_anc].mean(dim=0).tolist()
                    # T=1 engine rule: slot d is accepted with probability p_target(drafted token) (one-hot q)
                    p_hit = (tlp_flat.exp() * (ids_flat == full_pred.unsqueeze(-1)).float()).sum(dim=-1) * mask_flat.float()
                    cum_p = torch.cumprod(p_hit, dim=1)
                    t1_al = float((1.0 + cum_p[valid_anc].sum(dim=1).mean()).item())
                    t1_chain = cum_p[valid_anc].mean(dim=0).tolist()

    safe_tot = slot_totals.clamp_min(1.0)
    cond_acc = (slot_cond_hits / safe_tot).tolist()
    base_acc = (slot_base_hits / safe_tot).tolist()
    exp_draft = 0.0
    prod = 1.0
    for a in cond_acc:
        prod *= a
        exp_draft += prod

    exp_cycle = true_al if true_al is not None else (1.0 + exp_draft)
    recall_k = float((shortlist_recall_hits / shortlist_recall_tot.clamp_min(1.0)).item())
    metrics = {
        "loss": float(loss.detach().item()),
        "base_kl": float(mean_base_kl.detach().item()),
        "hidden_l1": float(mean_hidden_l1.detach().item()),
        "cond_kl": float(mean_shortlist_kl.detach().item()),
        "recall64": recall_k,
        "slot0_acc": cond_acc[0] if cond_acc else 0.0,
        "slot1_acc": cond_acc[1] if len(cond_acc) > 1 else 0.0,
        "slot2_acc": cond_acc[2] if len(cond_acc) > 2 else 0.0,
        "slot3_acc": cond_acc[3] if len(cond_acc) > 3 else 0.0,
        "base_slot0_acc": base_acc[0] if base_acc else 0.0,
        "base_slot1_acc": base_acc[1] if len(base_acc) > 1 else 0.0,
        "expected_tokens_per_cycle": exp_cycle,
        "marginal_tokens_per_cycle": 1.0 + exp_draft,
        "chain_slots": chain_slots,
        "t1_tokens_per_cycle": t1_al,
        "t1_chain_slots": t1_chain,
        "n_chain_anchors": int(mask_flat[:, 0].sum().item()),
        # Acceptance alpha = sum min(p, q) on the teacher's top-k, per draft position (for LK's lam).
        "alpha_slots": (alpha_sum / safe_tot).tolist(),
    }
    return loss, metrics
