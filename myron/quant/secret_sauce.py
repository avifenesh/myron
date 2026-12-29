from __future__ import annotations

"""Controlled, sealed-holdout Secret-Sauce ablation on real DeepSeek-V4.1-Flash-1214 layers & activations.

Streams the official 1214 reference implementation up to target_layer on domain-stratified sequences (cal_v3),
splits sequences 50% FIT / 50% SEALED TEST within every domain, and compares 8 encoding arms across 16 sampled
experts (always including the layer's highest-energy super-expert, hot experts, medium experts, and RTAQ
decision-token experts) at multiple bitrates K and matched-byte asymmetric (K_gu, K_d) pairs.

Every arm outputs standard EXL3 tensors {trellis, suh, svh, mul1} with zero format or inference-kernel changes.
"""

import argparse
import json
import os
import random
import sys
import time
from typing import Dict, List


def _fmt_k(k_val: float):
    return int(k_val) if float(k_val).is_integer() else float(k_val)


def boost_decision_tokens(weights, is_decision, boost: float):
    """Weight one expert's decision tokens `boost` times its other tokens, keeping the total.

    The total is the data mass that the tau prior is weighed against. It must not differ between arms,
    or with the presence of a decision token among the expert's fit tokens.
    """
    boosted = (weights * boost).where(is_decision, weights)
    return boosted * (weights.sum() / boosted.sum().clamp_min(1e-12))


def run_ablation(
    ckpt_dir: str,
    cal_path: str,
    index_path: str,
    quant_scripts_dir: str,
    out_json: str,
    target_layer: int = 1,
    num_experts: int = 16,
    frac_seqs: float = 0.35,
    tau: float = 512.0,
    seed: int = 1214,
) -> Dict:
    import torch
    import torch.nn.functional as F
    from safetensors.torch import load_file
    from exllamav3.modules.quant.exl3 import LinearEXL3
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3, quantize_exl3_batch

    sys.path.insert(0, quant_scripts_dir)
    from dsv41q.exl3 import expert_forward_dense, mxfp4_dequant  # noqa: E402
    from dsv41q.stream import Streamer  # noqa: E402
    from p4_pass0 import coarse  # noqa: E402

    # RTAQ decision tokens in DeepSeek-V4.1-Flash-1214 (EOS, tool_calls_begin/end, tool_call_begin/end, <think>, </think>, DSML)
    DECISION_IDS = {1, 128806, 128807, 128808, 128809, 128814, 128821, 128822, 128825, 128829, 128838}

    d = load_file(cal_path)
    toks_all, offs = d["tokens"].tolist(), d["offsets"].tolist()
    seqs_all = [toks_all[offs[i]: offs[i + 1]] for i in range(len(offs) - 1)]
    idx_all = json.load(open(index_path))

    rng = random.Random(seed)
    by_dom: Dict[str, List[int]] = {}
    for i, rec in enumerate(idx_all):
        dom = coarse(rec["domain"])
        if dom != "random":
            by_dom.setdefault(dom, []).append(i)

    keep: List[int] = []
    role: Dict[int, str] = {}
    for dom, ids in sorted(by_dom.items()):
        rng.shuffle(ids)
        sub = ids[: max(4, round(len(ids) * frac_seqs))]
        for j, seq_id in enumerate(sub):
            keep.append(seq_id)
            role[seq_id] = "fit" if j % 2 == 0 else "test"
    keep.sort()

    seqs = [seqs_all[i] for i in keep]
    dom_names = sorted({coarse(idx_all[i]["domain"]) for i in keep})
    dom_to_id = {n: j for j, n in enumerate(dom_names)}

    fit_mask_list, dom_id_list, dec_mask_list = [], [], []
    for i in keep:
        sq = seqs_all[i]
        n = len(sq)
        fit_mask_list.append(torch.full((n,), role[i] == "fit", dtype=torch.bool))
        dom_id_list.append(torch.full((n,), dom_to_id[coarse(idx_all[i]["domain"])], dtype=torch.long))
        # Mark tokens at or within 2 steps before a decision/tool/thinking boundary
        d_flags = [False] * n
        for pos, tid in enumerate(sq):
            if tid in DECISION_IDS:
                for back in range(max(0, pos - 2), min(n, pos + 1)):
                    d_flags[back] = True
        dec_mask_list.append(torch.tensor(d_flags, dtype=torch.bool))

    fit_tok = torch.cat(fit_mask_list).cuda()
    test_tok = ~fit_tok
    dom_tok = torch.cat(dom_id_list).cuda()
    dec_tok = torch.cat(dec_mask_list).cuda()

    # Domain-balanced token weights on FIT tokens (mean = 1.0 over fit tokens)
    fit_weights = torch.zeros_like(dom_tok, dtype=torch.float32)
    n_doms = len(dom_names)
    for d_idx in range(n_doms):
        m = fit_tok & (dom_tok == d_idx)
        cnt = int(m.sum().item())
        if cnt > 0:
            fit_weights[m] = 1.0 / float(n_doms * cnt)
    fit_weights[fit_tok] *= float(int(fit_tok.sum().item())) / fit_weights[fit_tok].sum().clamp_min(1e-12)

    torch.set_default_dtype(torch.bfloat16)
    t_stream0 = time.perf_counter()
    streamer = Streamer(ckpt_dir, seqs)
    print(
        f"[secret_sauce] Streaming {len(seqs)} seqs ({int(fit_tok.numel()):,} tokens: "
        f"fit={int(fit_tok.sum()):,}, test={int(test_tok.sum()):,}, decision_toks={int(dec_tok.sum()):,}) "
        f"across domains={dom_names} to layer {target_layer}",
        flush=True,
    )
    for l in range(target_layer):
        blk_prev = streamer.load(l)
        streamer.run_layer(blk_prev)
        del blk_prev
        torch.cuda.empty_cache()

    blk = streamer.load(target_layer)
    limit = float(getattr(streamer.args, "swiglu_limit", 10.0))

    # Capture MoE input x [T, 5120] and router (weights [T, 6], indices [T, 6]) across all chunks at target_layer
    cap_x, cap_w, cap_idx = [], [], []

    def capture_moe(x, b):
        w, idx = b.ffn.gate(x, None)
        cap_x.append(x.detach().to(torch.float16).cpu())  # noqa: F821 (closure; the enclosing function deletes it later)
        cap_w.append(w.detach().to(torch.float32).cpu())  # noqa: F821 (closure; the enclosing function deletes it later)
        cap_idx.append(idx.detach().to(torch.int32).cpu())  # noqa: F821 (closure; the enclosing function deletes it later)
        return b.ffn.shared_experts(x)

    streamer.run_layer(blk, moe=capture_moe)
    torch.set_default_dtype(torch.float32)
    stream_sec = time.perf_counter() - t_stream0
    X_all = torch.cat(cap_x, dim=0).cuda()  # [T, 5120] fp16
    W_rout = torch.cat(cap_w, dim=0).cuda()  # [T, 6] fp32
    IDX_rout = torch.cat(cap_idx, dim=0).cuda()  # [T, 6] int32
    del cap_x, cap_w, cap_idx
    print(f"[secret_sauce] Captured layer {target_layer} MoE inputs ({X_all.size(0):,} tokens) in {stream_sec:.1f}s", flush=True)
    T_total, H_dim = X_all.shape
    E_total = blk.ffn.n_routed_experts

    # Build all-token prior Hessian on FIT tokens (domain-balanced)
    x_fit_f = X_all[fit_tok].float()
    w_fit_sqrt = fit_weights[fit_tok].sqrt().unsqueeze(-1)
    xw_all = x_fit_f * w_fit_sqrt
    H_all_prior = (xw_all.t() @ xw_all) / float(max(1, int(fit_tok.sum().item())))
    del x_fit_f, xw_all

    # Score experts on FIT tokens to select a stratified 16-expert panel:
    # (1 super-expert by out_energy, 4 RTAQ decision-heavy experts, 6 hot experts, 5 medium/cold experts)
    fit_counts = torch.zeros(E_total, dtype=torch.long, device="cuda")
    dec_counts = torch.zeros(E_total, dtype=torch.long, device="cuda")
    fit_idx_flat = IDX_rout[fit_tok].flatten().long()
    fit_counts.index_add_(0, fit_idx_flat, torch.ones_like(fit_idx_flat, dtype=torch.long))
    dec_fit_flat = IDX_rout[fit_tok & dec_tok].flatten().long()
    if dec_fit_flat.numel() > 0:
        dec_counts.index_add_(0, dec_fit_flat, torch.ones_like(dec_fit_flat, dtype=torch.long))

    # Quick energy scan on top-48 active experts to ensure we catch the layer's super-expert
    top48 = torch.topk(fit_counts, min(48, E_total)).indices.tolist()
    energies = {}
    for e in top48:
        mask_e = (IDX_rout == e) & fit_tok.unsqueeze(-1)
        t_pos, slot = mask_e.nonzero(as_tuple=True)
        if t_pos.numel() == 0:
            energies[e] = 0.0
            continue
        exp_mod = blk.ffn.experts[e]
        w1 = mxfp4_dequant(exp_mod.w1.weight, exp_mod.w1.scale)
        w3 = mxfp4_dequant(exp_mod.w3.weight, exp_mod.w3.scale)
        w2 = mxfp4_dequant(exp_mod.w2.weight, exp_mod.w2.scale)
        sub = t_pos[:2048]
        sub_g = W_rout[t_pos[:2048], slot[:2048]]
        y_e = expert_forward_dense(X_all[sub], sub_g, w1.half(), w3.half(), w2.half(), limit)
        energies[e] = float(y_e.square().sum().item())

    super_e = max(energies, key=energies.get)
    rtaq_ratio = (dec_counts.float() / fit_counts.clamp_min(20).float())
    # Only consider experts with >= 64 test tokens so held-out evaluation is low-variance
    test_counts = torch.zeros(E_total, dtype=torch.long, device="cuda")
    test_idx_flat = IDX_rout[test_tok].flatten().long()
    test_counts.index_add_(0, test_idx_flat, torch.ones_like(test_idx_flat, dtype=torch.long))
    eligible = [e for e in range(E_total) if int(fit_counts[e].item()) >= 80 and int(test_counts[e].item()) >= 64]

    selected: List[int] = []
    if super_e in eligible:
        selected.append(super_e)
    for e in sorted(eligible, key=lambda i: float(rtaq_ratio[i].item()), reverse=True):
        if e not in selected and len(selected) < 4:
            selected.append(e)
    by_freq = sorted([e for e in eligible if e not in selected], key=lambda i: int(fit_counts[i].item()), reverse=True)
    if by_freq:
        step = max(1, len(by_freq) // max(1, num_experts - len(selected)))
        for e in by_freq[::step]:
            if len(selected) < num_experts:
                selected.append(e)
    selected = sorted(selected[:num_experts])
    print(f"[secret_sauce] Selected {len(selected)} experts (super_e={super_e}): {selected}", flush=True)

    def recon_exl3(td: dict, inf: int, outf: int) -> torch.Tensor:
        lin = LinearEXL3(None, inf, outf, suh=td["suh"], svh=td["svh"], trellis=td["trellis"], mcg=td.get("mcg"), mul1=td.get("mul1"))
        return lin.get_weight_tensor().t()

    def make_h_dict(H_mat: torch.Tensor, count: int, key: str) -> dict:
        return {
            "H": H_mat.clone(),
            "count": int(count),
            "finalized": False,
            "num_total": int(count) * H_mat.shape[0],
            "inf_nan": torch.zeros(2, dtype=torch.long, device="cuda"),
            "device": torch.device("cuda"),
            "first_key": key,
        }

    # Define experimental arms: (arm_name, k_gu, k_d, cfg_dict)
    ARMS = [
        # --- 3.00 bpw group (exact same bytes as PixelML 3.0 bpw) ---
        ("K3.0_A0_identity_uncalib", 3.0, 3.0, {"identity": True, "no_refit": True}),
        ("K3.0_A1_v16_no_refit", 3.0, 3.0, {"no_refit": True}),
        ("K3.0_A2_v17_refit", 3.0, 3.0, {}),
        ("K3.0_A3_scaled_ldl", 3.0, 3.0, {"scaled_hessian": True}),
        ("K3.0_A4_swiglu_out_diag", 3.0, 3.0, {"swiglu_out_diag": True}),
        ("K3.0_A5_swiglu_gptaq", 3.0, 3.0, {"swiglu_gptaq": True}),
        ("K3.0_A6_COMBO_SAUCE", 3.0, 3.0, {"scaled_hessian": True, "swiglu_out_diag": True, "swiglu_gptaq": True, "decision_boost": 2.0}),
        # --- 2.00 bpw group (testing extreme K=2 survival where ~40% of deep experts live!) ---
        ("K2.0_A1_v16_no_refit", 2.0, 2.0, {"no_refit": True}),
        ("K2.0_A2_v17_refit", 2.0, 2.0, {}),
        ("K2.0_A6_COMBO_SAUCE", 2.0, 2.0, {"scaled_hessian": True, "swiglu_out_diag": True, "swiglu_gptaq": True, "decision_boost": 2.0}),
        # --- Matched 2.833 bpw Asymmetric Bit Split Shootout ((2*K_gu + K_d)/3 == 2.8333 bpw!) ---
        ("B2.83_gu3.0_d2.5_v17", 3.0, 2.5, {}),
        ("B2.83_gu2.5_d3.5_v17", 2.5, 3.5, {}),
        ("B2.83_gu2.5_d3.5_COMBO_SAUCE", 2.5, 3.5, {"scaled_hessian": True, "swiglu_out_diag": True, "swiglu_gptaq": True, "decision_boost": 2.0}),
        # --- Matched 2.333 bpw Asymmetric Bit Split ((2*2.0 + 3.0)/3 == 2.333 bpw vs uniform 2.50 bpw!) ---
        ("B2.50_gu2.5_d2.5_v17", 2.5, 2.5, {}),
        ("B2.33_gu2.0_d3.0_COMBO_SAUCE", 2.0, 3.0, {"scaled_hessian": True, "swiglu_out_diag": True, "swiglu_gptaq": True, "decision_boost": 2.0}),
    ]

    results_by_arm: Dict[str, Dict] = {
        name: {"k_gu": kgu, "k_d": kd, "avg_bpw": round((2.0 * kgu + kd) / 3.0, 4),
               "test_err_num": 0.0, "test_err_den": 0.0, "per_expert_rel_mse": [],
               "decision_err_num": 0.0, "decision_err_den": 0.0, "super_rel_mse": None, "sec_total": 0.0}
        for name, kgu, kd, _ in ARMS
    }

    # Prior tokens sample for down_proj prior
    fit_indices_all = fit_tok.nonzero(as_tuple=True)[0]
    prior_sample_idx = fit_indices_all[:: max(1, fit_indices_all.numel() // 1024)][:1024]
    x_prior = X_all[prior_sample_idx]

    work_dbg = os.path.join(os.environ.get("TMPDIR", "/tmp"), "drinkme_ss_dbg")
    os.makedirs(work_dbg, exist_ok=True)

    for idx_e, e in enumerate(selected):
        exp_mod = blk.ffn.experts[e]
        w1 = mxfp4_dequant(exp_mod.w1.weight, exp_mod.w1.scale)  # [2304, 5120] fp32
        w3 = mxfp4_dequant(exp_mod.w3.weight, exp_mod.w3.scale)  # [2304, 5120] fp32
        w2 = mxfp4_dequant(exp_mod.w2.weight, exp_mod.w2.scale)  # [5120, 2304] fp32

        # Extract FIT and SEALED TEST routed tokens for expert e
        fit_hits = (IDX_rout == e) & fit_tok.unsqueeze(-1)
        f_pos, f_slot = fit_hits.nonzero(as_tuple=True)
        x_f = X_all[f_pos]
        g_f = W_rout[f_pos, f_slot]
        w_dom_f = fit_weights[f_pos]
        is_dec_f = dec_tok[f_pos]

        test_hits = (IDX_rout == e) & test_tok.unsqueeze(-1)
        t_pos, t_slot = test_hits.nonzero(as_tuple=True)
        x_t = X_all[t_pos]
        g_t = W_rout[t_pos, t_slot]
        is_dec_t = dec_tok[t_pos]

        # Ground-truth native expert output on SEALED TEST tokens
        with torch.no_grad():
            y_test_ref = expert_forward_dense(x_t, g_t, w1.half(), w3.half(), w2.half(), limit)
            test_den = float(y_test_ref.square().sum().item())
            dec_den = float(y_test_ref[is_dec_t].square().sum().item()) if bool(is_dec_t.any()) else 0.0

            # Native fit intermediate activations a_f [N_f, 2304] and prior
            gf_raw = F.linear(x_f.half(), w1.half()).float()
            uf_raw = F.linear(x_f.half(), w3.half()).float()
            gf_cl = gf_raw.clamp(max=limit) if limit > 0 else gf_raw
            uf_cl = uf_raw.clamp(-limit, limit) if limit > 0 else uf_raw
            silu_gf = F.silu(gf_cl)
            a_f_native = (silu_gf * uf_cl * g_f.unsqueeze(-1))  # fp32 [N_f, 2304]
            y_fit_native = a_f_native @ w2.t()  # fp32 [N_f, 5120]

            gp_pr = F.linear(x_prior.half(), w1.half()).float()
            up_pr = F.linear(x_prior.half(), w3.half()).float()
            if limit > 0:
                gp_pr = gp_pr.clamp(max=limit)
                up_pr = up_pr.clamp(-limit, limit)
            a_prior_native = F.silu(gp_pr) * up_pr  # [1024, 2304]
            H_d_prior_unit = (a_prior_native.t() @ a_prior_native) / float(max(1, a_prior_native.size(0)))

            # SwiGLU exact first-order output Hessian diagonals for w1 (gate) and w3 (up)
            w2_col_sq = w2.square().sum(dim=0)  # [2304]
            sig_gf = torch.sigmoid(gf_cl)
            dsilu_gf = sig_gf * (1.0 + gf_cl * (1.0 - sig_gf))
            if limit > 0:
                dsilu_gf = torch.where(gf_raw <= limit, dsilu_gf, torch.zeros_like(dsilu_gf))
            uf_deriv_mask = torch.where(uf_raw.abs() <= limit, torch.ones_like(uf_raw), torch.zeros_like(uf_raw)) if limit > 0 else 1.0

            s_gate_diag = ((g_f.unsqueeze(-1) * uf_cl * dsilu_gf).square().mean(dim=0) * w2_col_sq).detach()
            s_up_diag = ((g_f.unsqueeze(-1) * silu_gf * uf_deriv_mask).square().mean(dim=0) * w2_col_sq).detach()

        n_fit_e = int(f_pos.numel())
        mean_g2 = float(g_f.square().mean().item())

        for arm_name, k_gu, k_d, cfg in ARMS:
            torch.cuda.synchronize()
            t_arm0 = time.perf_counter()

            # Build H_gu
            if cfg.get("identity"):
                H_gu_mat = torch.eye(H_dim, device="cuda", dtype=torch.float32) * float(n_fit_e)
                H_d_base = torch.eye(w2.size(1), device="cuda", dtype=torch.float32) * float(n_fit_e)
            else:
                tok_mult = boost_decision_tokens(w_dom_f, is_dec_f, cfg.get("decision_boost", 1.0))
                gx = x_f.float() * (g_f * tok_mult.sqrt()).unsqueeze(-1)
                H_gu_mat = (gx.t() @ gx) + (tau * mean_g2) * H_all_prior
                aw = a_f_native * tok_mult.sqrt().unsqueeze(-1)
                H_d_base = (aw.t() @ aw) + (tau * mean_g2) * H_d_prior_unit

            def make_qa(k_rate: float, seed_off: int, out_diag=None) -> dict:
                qa = {
                    "K": _fmt_k(k_rate),
                    "seed": seed + e * 17 + seed_off,
                    "devices": [0],
                    "device_ratios": None,
                    "apply_out_scales": None,
                    "debug_dir": work_dbg,
                    "mul1": True,
                }
                if cfg.get("no_refit"):
                    qa["no_refit"] = True
                if cfg.get("scaled_hessian"):
                    qa["scaled_hessian"] = True
                if out_diag is not None:
                    qa["out_hessian_diag"] = out_diag
                return qa

            out_diag_g = s_gate_diag if cfg.get("swiglu_out_diag") else None
            out_diag_u = s_up_diag if cfg.get("swiglu_out_diag") else None

            if cfg.get("scaled_hessian") or cfg.get("swiglu_out_diag"):
                # Quantize w1 and w3 with their individual scaled L and output Hessian diagonals
                _, _, t1 = quantize_exl3(w1.t().contiguous(), make_h_dict(H_gu_mat, n_fit_e, f"L{target_layer}.e{e}.w1"), make_qa(k_gu, 1, out_diag_g), return_weight_q=False)
                _, _, t3 = quantize_exl3(w3.t().contiguous(), make_h_dict(H_gu_mat, n_fit_e, f"L{target_layer}.e{e}.w3"), make_qa(k_gu, 2, out_diag_u), return_weight_q=False)
            else:
                h_shared = make_h_dict(H_gu_mat, n_fit_e, f"L{target_layer}.e{e}.w13")
                (_, t1), (_, t3) = quantize_exl3_batch(
                    [w1.t().contiguous(), w3.t().contiguous()],
                    [h_shared, h_shared],
                    [make_qa(k_gu, 1), make_qa(k_gu, 2)],
                )

            rw1 = recon_exl3(t1, H_dim, w1.size(0))  # [2304, 5120] fp16
            rw3 = recon_exl3(t3, H_dim, w3.size(0))  # [2304, 5120] fp16

            w2_target = w2
            H_d_use = H_d_base

            if cfg.get("swiglu_gptaq") and not cfg.get("identity"):
                with torch.no_grad():
                    gq_f = F.linear(x_f.half(), rw1).float()
                    uq_f = F.linear(x_f.half(), rw3).float()
                    if limit > 0:
                        gq_f = gq_f.clamp(max=limit)
                        uq_f = uq_f.clamp(-limit, limit)
                    a_f_quant = F.silu(gq_f) * uq_f * g_f.unsqueeze(-1)  # [N_f, 2304]

                    gq_pr = F.linear(x_prior.half(), rw1).float()
                    uq_pr = F.linear(x_prior.half(), rw3).float()
                    if limit > 0:
                        gq_pr = gq_pr.clamp(max=limit)
                        uq_pr = uq_pr.clamp(-limit, limit)
                    a_pr_q = F.silu(gq_pr) * uq_pr
                    H_d_pr_q = (a_pr_q.t() @ a_pr_q) / float(max(1, a_pr_q.size(0)))

                    aq_w = a_f_quant * tok_mult.sqrt().unsqueeze(-1)
                    an_w = a_f_native * tok_mult.sqrt().unsqueeze(-1)
                    H_qq = (aq_w.t() @ aq_w) + (tau * mean_g2) * H_d_pr_q
                    H_d_use = H_qq

                    # Ridge-damped GPTAQ cross-term: W2* = W2 + ((H_qq + lam I)^-1 (aq_w^T (an_w - aq_w)) W2^T)^T
                    # Strong damping prevents low-sample overfitting on cold experts while canceling systematic SwiGLU drift
                    lam = 0.15 * float(H_qq.diagonal().mean().item()) + 1e-6
                    H_reg = H_qq.clone()
                    H_reg.diagonal().add_(lam)
                    cross_rhs = (aq_w.t() @ (an_w - aq_w)) @ w2.t()  # [2304, 5120]
                    delta_w2_t = torch.linalg.solve(H_reg, cross_rhs)  # [2304, 5120]
                    w2_target = (w2.t() + delta_w2_t).t().contiguous()

            _, _, t2 = quantize_exl3(
                w2_target.t().contiguous(),
                make_h_dict(H_d_use, n_fit_e, f"L{target_layer}.e{e}.w2"),
                make_qa(k_d, 3),
                return_weight_q=False,
            )

            # End-to-end SwiGLU output svh polish on w2 (shrinkage-guarded ridge scalar per output channel)
            if cfg.get("swiglu_gptaq") and not cfg.get("identity") and n_fit_e >= 128:
                with torch.no_grad():
                    rw2_pre = recon_exl3(t2, w2.size(1), H_dim)
                    y_fit_q = (a_f_quant.half() @ rw2_pre.t()).float()
                    wt_col = tok_mult.unsqueeze(-1)
                    num_c = (wt_col * y_fit_q * y_fit_native).sum(dim=0)
                    den_c = (wt_col * y_fit_q * y_fit_q).sum(dim=0)
                    prior_s = 0.05 * float(den_c.mean().item()) + 1e-8
                    c_vec = ((num_c + prior_s) / (den_c + prior_s)).clamp(0.85, 1.18)
                    t2["svh"] = (t2["svh"].float() * c_vec).to(torch.half).contiguous()

            torch.cuda.synchronize()
            dt_arm = time.perf_counter() - t_arm0

            # Evaluate strictly on SEALED HELD-OUT TEST tokens
            with torch.no_grad():
                rw2 = recon_exl3(t2, w2.size(1), H_dim)
                y_test_q = expert_forward_dense(x_t, g_t, rw1, rw3, rw2, limit)
                diff_sq = (y_test_q - y_test_ref).square()
                err_num = float(diff_sq.sum().item())
                rel_mse = err_num / max(test_den, 1e-12)
                dec_num = float(diff_sq[is_dec_t].sum().item()) if bool(is_dec_t.any()) else 0.0

            rec = results_by_arm[arm_name]
            rec["test_err_num"] += err_num
            rec["test_err_den"] += test_den
            rec["per_expert_rel_mse"].append(rel_mse)
            rec["decision_err_num"] += dec_num
            rec["decision_err_den"] += dec_den
            rec["sec_total"] += dt_arm
            if e == super_e:
                rec["super_rel_mse"] = rel_mse

        print(
            f"  [expert {idx_e+1:2d}/{len(selected)}: e={e:3d} fit={n_fit_e:4d} test={int(t_pos.numel()):4d}] "
            f"K3: id={results_by_arm['K3.0_A0_identity_uncalib']['per_expert_rel_mse'][-1]:.5f} "
            f"v16={results_by_arm['K3.0_A1_v16_no_refit']['per_expert_rel_mse'][-1]:.5f} "
            f"v17={results_by_arm['K3.0_A2_v17_refit']['per_expert_rel_mse'][-1]:.5f} "
            f"SAUCE={results_by_arm['K3.0_A6_COMBO_SAUCE']['per_expert_rel_mse'][-1]:.5f} | "
            f"B2.83(2.5/3.5)={results_by_arm['B2.83_gu2.5_d3.5_COMBO_SAUCE']['per_expert_rel_mse'][-1]:.5f}",
            flush=True,
        )

    summary = {}
    print("\n=== HELD-OUT TEST SUMMARY (Layer", target_layer, "·", len(selected), "Experts) ===", flush=True)
    for arm_name, _, _, _ in ARMS:
        r = results_by_arm[arm_name]
        agg_rel_mse = r["test_err_num"] / max(r["test_err_den"], 1e-12)
        mean_exp_mse = sum(r["per_expert_rel_mse"]) / max(1, len(r["per_expert_rel_mse"]))
        dec_rel_mse = (r["decision_err_num"] / r["decision_err_den"]) if r["decision_err_den"] > 0 else None
        sec_per_exp = r["sec_total"] / max(1, len(selected))
        summary[arm_name] = {
            "avg_bpw": r["avg_bpw"],
            "k_gu": r["k_gu"],
            "k_d": r["k_d"],
            "energy_weighted_test_rel_mse": agg_rel_mse,
            "equal_expert_mean_test_rel_mse": mean_exp_mse,
            "decision_token_test_rel_mse": dec_rel_mse,
            "super_expert_test_rel_mse": r["super_rel_mse"],
            "sec_per_expert_sm120": sec_per_exp,
        }
        print(
            f"  {arm_name:30s} | bpw={r['avg_bpw']:.3f} | E-wt MSE={agg_rel_mse:.6f} "
            f"| Mean-Exp MSE={mean_exp_mse:.6f} | Super={r['super_rel_mse'] or -1:.6f} "
            f"| DecTok={dec_rel_mse or -1:.6f} | {sec_per_exp:.2f} s/exp",
            flush=True,
        )

    out_payload = {
        "model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "revision": "8108c1f477ea07125394e8be834696f6f9b13cfe",
        "layer": target_layer,
        "selected_experts": selected,
        "super_expert": super_e,
        "fit_tokens": int(fit_tok.sum().item()),
        "test_tokens": int(test_tok.sum().item()),
        "decision_tokens": int(dec_tok.sum().item()),
        "summary": summary,
    }
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(out_payload, f, indent=2)
    return out_payload


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("DRINKME_DSV41_CKPT", "./models/DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--cal", default=os.environ.get("DRINKME_DSV41_CAL", "./cal/cal_v3.safetensors"))
    ap.add_argument("--index", default=os.environ.get("DRINKME_DSV41_CAL_INDEX", "./cal/cal_v3_index.json"))
    ap.add_argument("--scripts", default=os.environ.get("DRINKME_DSV41_SCRIPTS", "./dsv41_quant"))
    ap.add_argument("--out", default="./runs/secret_sauce_L1.json")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--layer", type=int, default=1)
    ap.add_argument("--experts", type=int, default=16)
    ap.add_argument("--frac", type=float, default=0.35)
    args = ap.parse_args(argv)

    from .gpu_lease import lease_gpu

    with lease_gpu(args.gpu) as uuid:
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        run_ablation(
            ckpt_dir=args.ckpt,
            cal_path=args.cal,
            index_path=args.index,
            quant_scripts_dir=args.scripts,
            out_json=args.out,
            target_layer=args.layer,
            num_experts=args.experts,
            frac_seqs=args.frac,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
