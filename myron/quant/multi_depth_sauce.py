from __future__ import annotations

"""Single-stream multi-depth (L1, L18, L38) sealed-holdout Secret-Sauce & 2D (K_gu, K_d) Pareto experiment
on DeepSeek-V4.1-Flash-1214, with paired bootstrap 95% confidence intervals.
"""

import argparse
import contextlib
import json
import os
import random
import sys
import time
from typing import Dict, List, Tuple


def paired_bootstrap_ratio_ci(
    nums_a: List[float], nums_b: List[float], dens: List[float], n_boot: int = 4000, seed: int = 42
) -> Tuple[float, float, float]:
    """Bootstrap 95% CI on relative error ratio (agg_err_b / agg_err_a - 1.0) in percent."""
    rng = random.Random(seed)
    m = len(dens)
    pt_a = sum(nums_a) / max(sum(dens), 1e-30)
    pt_b = sum(nums_b) / max(sum(dens), 1e-30)
    pt_pct = 100.0 * (pt_b / max(pt_a, 1e-30) - 1.0)
    samples = []
    for _ in range(n_boot):
        na = nb = dn = 0.0
        for _ in range(m):
            i = rng.randrange(m)
            na += nums_a[i]
            nb += nums_b[i]
            dn += dens[i]
        ra = na / max(dn, 1e-30)
        rb = nb / max(dn, 1e-30)
        samples.append(100.0 * (rb / max(ra, 1e-30) - 1.0))
    samples.sort()
    lo = samples[int(0.025 * n_boot)]
    hi = samples[int(0.975 * n_boot)]
    return pt_pct, lo, hi


def run_multi_depth(
    ckpt_dir: str,
    cal_path: str,
    index_path: str,
    quant_scripts_dir: str,
    out_json: str,
    layers: List[int],
    num_experts: int = 8,
    frac_seqs: float = 0.25,
    tau: float = 512.0,
    devices: List[int] = [0],
    seed: int = 20261214,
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
        for j, sid in enumerate(sub):
            keep.append(sid)
            role[sid] = "fit" if j % 2 == 0 else "test"
    keep.sort()

    seqs = [seqs_all[i] for i in keep]
    dom_names = sorted({coarse(idx_all[i]["domain"]) for i in keep})
    dom_to_id = {n: j for j, n in enumerate(dom_names)}

    fit_m, dom_m, dec_m = [], [], []
    for i in keep:
        sq = seqs_all[i]
        n = len(sq)
        fit_m.append(torch.full((n,), role[i] == "fit", dtype=torch.bool))
        dom_m.append(torch.full((n,), dom_to_id[coarse(idx_all[i]["domain"])], dtype=torch.long))
        df = [False] * n
        for pos, tid in enumerate(sq):
            if tid in DECISION_IDS:
                for b in range(max(0, pos - 2), min(n, pos + 1)):
                    df[b] = True
        dec_m.append(torch.tensor(df, dtype=torch.bool))

    dev0 = torch.device(f"cuda:{devices[0]}")
    fit_tok = torch.cat(fit_m).to(dev0)
    test_tok = ~fit_tok
    dom_tok = torch.cat(dom_m).to(dev0)
    dec_tok = torch.cat(dec_m).to(dev0)

    fit_w = torch.zeros_like(dom_tok, dtype=torch.float32)
    for di in range(len(dom_names)):
        m = fit_tok & (dom_tok == di)
        c = int(m.sum().item())
        if c > 0:
            fit_w[m] = 1.0 / float(len(dom_names) * c)
    fit_w[fit_tok] *= float(int(fit_tok.sum().item())) / fit_w[fit_tok].sum().clamp_min(1e-12)

    def recon(td: dict, inf: int, outf: int) -> torch.Tensor:
        return LinearEXL3(
            None, inf, outf, suh=td["suh"], svh=td["svh"], trellis=td["trellis"], mcg=td.get("mcg"), mul1=td.get("mul1")
        ).get_weight_tensor().t()

    def mk_h(Hm: torch.Tensor, cnt: float, key: str) -> dict:
        return {
            "H": Hm.clone(),
            "count": max(1, int(round(cnt))),
            "finalized": False,
            "num_total": max(1, int(round(cnt))) * Hm.size(0),
            "inf_nan": torch.zeros(2, dtype=torch.long, device=dev0),
            "device": dev0,
            "first_key": key,
        }

    def refit_two_sided(W_kn: torch.Tensor, Q_kn: torch.Tensor, H_in: torch.Tensor, H_out: torch.Tensor, td: dict, rounds: int = 2):
        """Exact closed-form alternating suh/svh scale refit under tr((W - diag(r) Q diag(c))^T H_in (...) H_out)."""
        Q = Q_kn.float().clone()
        W = W_kn.float()
        su = td["suh"].float().clone()
        sv = td["svh"].float().clone()
        HinW_Hout = (H_in @ W) @ H_out
        for _ in range(rounds):
            Qt_Hin_Q = Q.t() @ (H_in @ Q)
            Ac = Qt_Hin_Q * H_out
            Ac.diagonal().add_(1e-5 * Ac.diagonal().mean().clamp_min(1e-12))
            bc = (Q * HinW_Hout).sum(dim=0)
            c = torch.linalg.solve(Ac, bc)
            c = torch.where(torch.isfinite(c) & (c > 0), c.clamp(0.7, 1.4), torch.ones_like(c))
            Q *= c.unsqueeze(0)
            sv *= c

            Q_Hout_Qt = (Q @ H_out) @ Q.t()
            Ar = Q_Hout_Qt * H_in
            Ar.diagonal().add_(1e-5 * Ar.diagonal().mean().clamp_min(1e-12))
            br = (Q * HinW_Hout).sum(dim=1)
            r = torch.linalg.solve(Ar, br)
            r = torch.where(torch.isfinite(r) & (r > 0), r.clamp(0.7, 1.4), torch.ones_like(r))
            Q *= r.unsqueeze(1)
            su *= r
        td["suh"] = su.to(torch.half).contiguous()
        td["svh"] = sv.to(torch.half).contiguous()

    def refit_cross_w2(W2_kn: torch.Tensor, Q2_kn: torch.Tensor, H_qq_damped: torch.Tensor, H_q_nat_damped: torch.Tensor, td: dict, rounds: int = 2):
        """Closed-form alternating suh/svh refit for w2 minimizing ||A_nat W2^T - A_q (diag(r) Q2_kn diag(c))||_F^2 + reg."""
        Q = Q2_kn.float().clone()
        W = W2_kn.float()
        su = td["suh"].float().clone()
        sv = td["svh"].float().clone()
        HW_cross = H_q_nat_damped @ W  # [2304, 5120]
        for _ in range(rounds):
            HQ = H_qq_damped @ Q
            num_c = (Q * HW_cross).sum(dim=0)
            den_c = (Q * HQ).sum(dim=0)
            c = torch.where(den_c > 1e-20, (num_c / den_c.clamp_min(1e-20)).clamp(0.80, 1.25), torch.ones_like(num_c))
            Q *= c.unsqueeze(0)
            sv *= c

            Ar = (Q @ Q.t()) * H_qq_damped
            Ar.diagonal().add_(1e-5 * Ar.diagonal().mean().clamp_min(1e-12))
            br = (Q * HW_cross).sum(dim=1)
            r = torch.linalg.solve(Ar, br)
            r = torch.where(torch.isfinite(r) & (r > 0), r.clamp(0.80, 1.25), torch.ones_like(r))
            Q *= r.unsqueeze(1)
            su *= r
        td["suh"] = su.to(torch.half).contiguous()
        td["svh"] = sv.to(torch.half).contiguous()

    # Arms tested across all 3 layers:
    # 1) Method shootout at (2, 3) [2.333 bpw] and (3, 3) [3.000 bpw]
    # 2) 2D Asymmetric Convex-Hull ladder across (2,2), (2,3), (2,4), (3,3), (3,4), (4,4), (4,5)
    ARMS = [
        ("2/3_E0_stock_p4", 2, 3, "E0_stock_p4"),
        ("2/3_E1_clean_sauce", 2, 3, "E1_clean_sauce"),
        ("2/3_E2_cross_refit", 2, 3, "E2_cross_refit"),
        ("2/3_E3_yaqa_2hess", 2, 3, "E3_yaqa_2hess"),
        ("2/3_E4_prior_gptaq", 2, 3, "E4_prior_gptaq"),
        ("2/3_E5_mxfp4_sig012", 2, 3, "E5_mxfp4_sig012"),
        ("3/3_E0_stock_p4", 3, 3, "E0_stock_p4"),
        ("3/3_E1_clean_sauce", 3, 3, "E1_clean_sauce"),
        ("3/3_E2_cross_refit", 3, 3, "E2_cross_refit"),
        ("3/3_E3_yaqa_2hess", 3, 3, "E3_yaqa_2hess"),
        ("3/3_E4_prior_gptaq", 3, 3, "E4_prior_gptaq"),
        ("3/3_E5_mxfp4_sig012", 3, 3, "E5_mxfp4_sig012"),
        # Remaining 2D frontier points (stock vs best candidate sauce E2_cross_refit)
        ("2/2_E0_stock_p4", 2, 2, "E0_stock_p4"),
        ("2/2_E2_cross_refit", 2, 2, "E2_cross_refit"),
        ("2/4_E2_cross_refit", 2, 4, "E2_cross_refit"),
        ("3/4_E0_stock_p4", 3, 4, "E0_stock_p4"),
        ("3/4_E2_cross_refit", 3, 4, "E2_cross_refit"),
        ("4/4_E0_stock_p4", 4, 4, "E0_stock_p4"),
        ("4/4_E2_cross_refit", 4, 4, "E2_cross_refit"),
        ("4/5_E2_cross_refit", 4, 5, "E2_cross_refit"),
    ]

    global_records = {
        name: {"k_gu": gu, "k_d": kd, "bpw": round((2.0 * gu + kd) / 3.0, 4), "mode": mode,
               "nums": [], "dens": [], "dec_nums": [], "dec_dens": [], "secs": []}
        for name, gu, kd, mode in ARMS
    }
    per_layer_out = {}
    work_dbg = os.path.join(os.environ.get("TMPDIR", "/tmp"), "drinkme_md_dbg")
    os.makedirs(work_dbg, exist_ok=True)

    max_layer = max(layers)
    target_set = set(layers)
    torch.set_default_dtype(torch.bfloat16)
    streamer = Streamer(ckpt_dir, seqs)
    limit = float(getattr(streamer.args, "swiglu_limit", 10.0))
    print(
        f"[multi_depth] Streaming {len(seqs)} seqs ({int(fit_tok.numel()):,} toks: "
        f"fit={int(fit_tok.sum()):,}, test={int(test_tok.sum()):,}, dec={int(dec_tok.sum()):,}) "
        f"through layers 0..{max_layer}, evaluating at {sorted(target_set)} on devices={devices}",
        flush=True,
    )

    fit_idx_all = fit_tok.nonzero(as_tuple=True)[0]
    prior_idx = fit_idx_all[:: max(1, fit_idx_all.numel() // 1024)][:1024]

    for l in range(max_layer + 1):
        t_l0 = time.perf_counter()
        torch.set_default_dtype(torch.bfloat16)
        blk = streamer.load(l)
        if l not in target_set:
            streamer.run_layer(blk)
            del blk
            torch.cuda.empty_cache()
            print(f"  [stream] advanced layer {l:2d} in {time.perf_counter() - t_l0:.1f}s", flush=True)
            continue

        # Capture MoE input AND advance native MoE stream in one pass so deeper layers receive exact native activations!
        cx, cw, ci = [], [], []
        orig_ffn = blk.ffn

        def cap_and_run_moe(x, b):
            w, idx = b.ffn.gate(x, None)
            cx.append(x.detach().to(torch.float16).cpu())  # noqa: F821 (closure; the enclosing function deletes it later)
            cw.append(w.detach().to(torch.float32).cpu())  # noqa: F821 (closure; the enclosing function deletes it later)
            ci.append(idx.detach().to(torch.int32).cpu())  # noqa: F821 (closure; the enclosing function deletes it later)
            return orig_ffn(x)

        streamer.run_layer(blk, moe=cap_and_run_moe)
        torch.set_default_dtype(torch.float32)

        X_all = torch.cat(cx, 0).to(dev0)
        W_rout = torch.cat(cw, 0).to(dev0)
        IDX_rout = torch.cat(ci, 0).to(dev0)
        del cx, cw, ci
        print(f"\n[Layer {l:2d}] Captured & advanced {X_all.size(0):,} tokens in {time.perf_counter() - t_l0:.1f}s", flush=True)

        E_total = blk.ffn.n_routed_experts
        xf_all = X_all[fit_tok].float() * fit_w[fit_tok].sqrt().unsqueeze(-1)
        H_all_prior = (xf_all.t() @ xf_all) / float(int(fit_tok.sum().item()))
        del xf_all
        x_prior = X_all[prior_idx]

        # Stratified expert selection at layer l: super-expert + top RTAQ decision expert + 6 quantile traffic experts
        fit_counts = torch.zeros(E_total, dtype=torch.long, device=dev0)
        test_counts = torch.zeros(E_total, dtype=torch.long, device=dev0)
        dec_counts = torch.zeros(E_total, dtype=torch.long, device=dev0)
        fit_counts.index_add_(0, IDX_rout[fit_tok].flatten().long(), torch.ones_like(IDX_rout[fit_tok].flatten(), dtype=torch.long))
        test_counts.index_add_(0, IDX_rout[test_tok].flatten().long(), torch.ones_like(IDX_rout[test_tok].flatten(), dtype=torch.long))
        if bool((fit_tok & dec_tok).any()):
            df_flat = IDX_rout[fit_tok & dec_tok].flatten().long()
            dec_counts.index_add_(0, df_flat, torch.ones_like(df_flat, dtype=torch.long))

        eligible = [e for e in range(E_total) if int(fit_counts[e].item()) >= 100 and int(test_counts[e].item()) >= 80]
        top32 = sorted(eligible, key=lambda e: int(fit_counts[e].item()), reverse=True)[:32]
        energies = {}
        for e in top32:
            tp, ts = ((IDX_rout == e) & fit_tok.unsqueeze(-1)).nonzero(as_tuple=True)
            em = blk.ffn.experts[e]
            w1 = mxfp4_dequant(em.w1.weight, em.w1.scale)
            w3 = mxfp4_dequant(em.w3.weight, em.w3.scale)
            w2 = mxfp4_dequant(em.w2.weight, em.w2.scale)
            ye = expert_forward_dense(X_all[tp[:1536]], W_rout[tp[:1536], ts[:1536]], w1.half(), w3.half(), w2.half(), limit)
            energies[e] = float(ye.square().sum().item()) * (float(tp.numel()) / float(min(1536, tp.numel())))
        super_e = max(energies, key=energies.get)
        rtaq_r = dec_counts.float() / fit_counts.clamp_min(25).float()

        selected = [super_e]
        for e in sorted(eligible, key=lambda i: float(rtaq_r[i].item()), reverse=True):
            if e not in selected and len(selected) < 3:
                selected.append(e)
        rem = sorted([e for e in eligible if e not in selected], key=lambda i: int(fit_counts[i].item()), reverse=True)
        if rem:
            step = max(1, len(rem) // max(1, num_experts - len(selected)))
            for e in rem[::step]:
                if len(selected) < num_experts:
                    selected.append(e)
        selected = sorted(selected[:num_experts])
        print(f"[Layer {l:2d}] Selected {len(selected)} experts (super_e={super_e}): {selected}", flush=True)

        layer_rec = {name: {"num": 0.0, "den": 0.0, "dec_num": 0.0, "dec_den": 0.0, "sec": 0.0} for name, _, _, _ in ARMS}

        for idx_e, e in enumerate(selected):
            em = blk.ffn.experts[e]
            w1 = mxfp4_dequant(em.w1.weight, em.w1.scale)  # [2304, 5120]
            w3 = mxfp4_dequant(em.w3.weight, em.w3.scale)
            w2 = mxfp4_dequant(em.w2.weight, em.w2.scale)  # [5120, 2304]

            fp, fs = ((IDX_rout == e) & fit_tok.unsqueeze(-1)).nonzero(as_tuple=True)
            tp, ts = ((IDX_rout == e) & test_tok.unsqueeze(-1)).nonzero(as_tuple=True)
            xf_e, gf_e, wf_e, df_e = X_all[fp], W_rout[fp, fs], fit_w[fp], dec_tok[fp]
            xt_e, gt_e, dt_e = X_all[tp], W_rout[tp, ts], dec_tok[tp]
            nf = int(fp.numel())
            mg2 = float(gf_e.square().mean().item())

            with torch.no_grad():
                y_ref = expert_forward_dense(xt_e, gt_e, w1.half(), w3.half(), w2.half(), limit)
                t_den = float(y_ref.square().sum().item())
                d_den = float(y_ref[dt_e].square().sum().item()) if bool(dt_e.any()) else 0.0

                gfr = F.linear(xf_e.half(), w1.half()).float()
                ufr = F.linear(xf_e.half(), w3.half()).float()
                gfc = gfr.clamp(max=limit)
                ufc = ufr.clamp(-limit, limit)
                af_nat = F.silu(gfc) * ufc * gf_e.unsqueeze(-1)

                gpr = F.linear(x_prior.half(), w1.half()).float()
                upr = F.linear(x_prior.half(), w3.half()).float()
                gpc = gpr.clamp(max=limit)
                upc = upr.clamp(-limit, limit)
                apr_nat = F.silu(gpc) * upc * (mg2 ** 0.5)  # scaled by sqrt(mean_g2)
                pr_scale = (tau / float(x_prior.size(0))) ** 0.5

                # Derivatives & Schur-Kronecker H_out factors
                G_w2 = w2.t() @ w2  # [2304, 2304] PSD
                w2_csq = G_w2.diagonal().clone()

                sig_f = torch.sigmoid(gfc)
                dsilu_f = torch.where(gfr <= limit, sig_f * (1.0 + gfc * (1.0 - sig_f)), torch.zeros_like(sig_f))
                umask_f = torch.where(ufr.abs() <= limit, torch.ones_like(ufr), torch.zeros_like(ufr))

                sig_p = torch.sigmoid(gpc)
                dsilu_p = torch.where(gpr <= limit, sig_p * (1.0 + gpc * (1.0 - sig_p)), torch.zeros_like(sig_p))
                umask_p = torch.where(upr.abs() <= limit, torch.ones_like(upr), torch.zeros_like(upr))

            # Cache (gu, mode_w13) -> (t1, t3, rw1, rw3, dt_13) so identical (w1, w3) aren't re-quantized across k_d!
            w13_cache = {}

            for arm_name, gu, kd, mode in ARMS:
                is_stock = (mode == "E0_stock_p4")
                sig_reg = 0.012 if mode == "E5_mxfp4_sig012" else 0.025
                use_2hess = (mode == "E3_yaqa_2hess")
                use_cross = mode in ("E2_cross_refit", "E3_yaqa_2hess", "E4_prior_gptaq", "E5_mxfp4_sig012")
                use_gptaq = (mode == "E4_prior_gptaq")

                tm = wf_e.clone()
                if not is_stock and bool(df_e.any()):
                    tm = torch.where(df_e, tm * 2.0, tm)
                    tm *= float(nf) / tm.sum().clamp_min(1e-12)
                sqrt_tm = tm.sqrt().unsqueeze(-1)

                w13_key = (gu, is_stock, sig_reg, use_2hess)
                if w13_key in w13_cache:
                    t1, t3, rw1, rw3, dt_13 = w13_cache[w13_key]
                else:
                    torch.cuda.synchronize()
                    t0_13 = time.perf_counter()
                    gx = xf_e.float() * (gf_e.unsqueeze(-1) * sqrt_tm)
                    H_gu = (gx.t() @ gx) + (tau * mg2) * H_all_prior

                    if is_stock:
                        qa1 = {"K": int(gu), "seed": 1000 * l + e * 17 + 1, "devices": devices, "device_ratios": None,
                               "apply_out_scales": None, "debug_dir": work_dbg, "mul1": True}
                        qa3 = dict(qa1, seed=1000 * l + e * 17 + 2)
                        hs = mk_h(H_gu, nf + tau, f"L{l}.e{e}.w13")
                        (_, t1), (_, t3) = quantize_exl3_batch([w1.t().contiguous(), w3.t().contiguous()], [hs, hs], [qa1, qa3])
                    else:
                        with torch.no_grad():
                            d1_f = sqrt_tm * gf_e.unsqueeze(-1) * ufc * dsilu_f
                            d1_p = pr_scale * (mg2 ** 0.5) * upc * dsilu_p
                            d1_all = torch.cat([d1_f, d1_p], dim=0)
                            d3_f = sqrt_tm * gf_e.unsqueeze(-1) * F.silu(gfc) * umask_f
                            d3_p = pr_scale * (mg2 ** 0.5) * F.silu(gpc) * umask_p
                            d3_all = torch.cat([d3_f, d3_p], dim=0)
                            s_gate = (d1_all.square().sum(0) / float(nf + tau)) * w2_csq
                            s_up = (d3_all.square().sum(0) / float(nf + tau)) * w2_csq

                        qa1 = {"K": int(gu), "seed": 1000 * l + e * 17 + 1, "devices": devices, "device_ratios": None,
                               "apply_out_scales": None, "debug_dir": work_dbg, "mul1": True,
                               "scaled_hessian": True, "sigma_reg": sig_reg, "out_hessian_diag": s_gate,
                               "key": f"L{l}.e{e}.w1"}
                        qa3 = {"K": int(gu), "seed": 1000 * l + e * 17 + 2, "devices": devices, "device_ratios": None,
                               "apply_out_scales": None, "debug_dir": work_dbg, "mul1": True,
                               "scaled_hessian": True, "sigma_reg": sig_reg, "out_hessian_diag": s_up,
                               "key": f"L{l}.e{e}.w3"}

                        if use_2hess:
                            with torch.no_grad():
                                H_out_1 = G_w2 * ((d1_all.t() @ d1_all) / float(nf + tau))
                                H_out_3 = G_w2 * ((d3_all.t() @ d3_all) / float(nf + tau))
                            qa1["H_out"] = H_out_1
                            qa1["no_refit"] = True
                            qa3["H_out"] = H_out_3
                            qa3["no_refit"] = True
                            wq1, _, t1 = quantize_exl3(w1.t().contiguous(), mk_h(H_gu, nf + tau, f"L{l}.e{e}.w1"), qa1, return_weight_q=True)
                            wq3, _, t3 = quantize_exl3(w3.t().contiguous(), mk_h(H_gu, nf + tau, f"L{l}.e{e}.w3"), qa3, return_weight_q=True)
                            Hin_damped = H_gu / float(nf + tau)
                            Hin_damped.diagonal().add_(sig_reg * Hin_damped.diagonal().mean())
                            Hout1_d = H_out_1 / H_out_1.diagonal().mean().clamp_min(1e-30)
                            Hout1_d.diagonal().add_(sig_reg)
                            Hout3_d = H_out_3 / H_out_3.diagonal().mean().clamp_min(1e-30)
                            Hout3_d.diagonal().add_(sig_reg)
                            refit_two_sided(w1.t(), wq1, Hin_damped, Hout1_d, t1)
                            refit_two_sided(w3.t(), wq3, Hin_damped, Hout3_d, t3)
                        else:
                            _, _, t1 = quantize_exl3(w1.t().contiguous(), mk_h(H_gu, nf + tau, f"L{l}.e{e}.w1"), qa1, return_weight_q=False)
                            _, _, t3 = quantize_exl3(w3.t().contiguous(), mk_h(H_gu, nf + tau, f"L{l}.e{e}.w3"), qa3, return_weight_q=False)

                    rw1 = recon(t1, 5120, 2304)
                    rw3 = recon(t3, 5120, 2304)
                    torch.cuda.synchronize()
                    dt_13 = time.perf_counter() - t0_13
                    w13_cache[w13_key] = (t1, t3, rw1, rw3, dt_13)

                torch.cuda.synchronize()
                t0_2 = time.perf_counter()
                if is_stock:
                    an_f_w = af_nat * sqrt_tm
                    an_p_w = apr_nat * pr_scale
                    an_all = torch.cat([an_f_w, an_p_w], dim=0)
                    Hd = an_all.t() @ an_all
                    qa2 = {"K": int(kd), "seed": 1000 * l + e * 17 + 3, "devices": devices, "device_ratios": None,
                           "apply_out_scales": None, "debug_dir": work_dbg, "mul1": True}
                    _, _, t2 = quantize_exl3(w2.t().contiguous(), mk_h(Hd, nf + tau, f"L{l}.e{e}.w2"), qa2, return_weight_q=False)
                else:
                    with torch.no_grad():
                        gqf = F.linear(xf_e.half(), rw1).float().clamp(max=limit)
                        uqf = F.linear(xf_e.half(), rw3).float().clamp(-limit, limit)
                        af_q = F.silu(gqf) * uqf * gf_e.unsqueeze(-1)

                        gqp = F.linear(x_prior.half(), rw1).float().clamp(max=limit)
                        uqp = F.linear(x_prior.half(), rw3).float().clamp(-limit, limit)
                        apr_q = F.silu(gqp) * uqp * (mg2 ** 0.5)

                        aq_all = torch.cat([af_q * sqrt_tm, apr_q * pr_scale], dim=0)
                        an_all = torch.cat([af_nat * sqrt_tm, apr_nat * pr_scale], dim=0)
                        H_qq = aq_all.t() @ aq_all

                        w2_in = w2
                        if use_gptaq:
                            H_reg = H_qq.clone()
                            H_reg.diagonal().add_(0.25 * float(H_qq.diagonal().mean().item()) + 1e-6)
                            rhs = (aq_all.t() @ (an_all - aq_all)) @ w2.t()
                            delta = torch.linalg.solve(H_reg, rhs)
                            w2_in = (w2.t() + 0.5 * delta).t().contiguous()

                    qa2 = {"K": int(kd), "seed": 1000 * l + e * 17 + 3, "devices": devices, "device_ratios": None,
                           "apply_out_scales": None, "debug_dir": work_dbg, "mul1": True,
                           "scaled_hessian": True, "sigma_reg": sig_reg}
                    if use_cross:
                        qa2["no_refit"] = True
                        wq2, _, t2 = quantize_exl3(w2_in.t().contiguous(), mk_h(H_qq, nf + tau, f"L{l}.e{e}.w2"), qa2, return_weight_q=True)
                        with torch.no_grad():
                            denom_cnt = float(nf + tau)
                            H_qq_m = H_qq / denom_cnt
                            d_add = sig_reg * float(H_qq_m.diagonal().mean().item())
                            H_qq_damped = H_qq_m.clone()
                            H_qq_damped.diagonal().add_(d_add)
                            H_q_nat_damped = (aq_all.t() @ an_all) / denom_cnt
                            H_q_nat_damped.diagonal().add_(d_add)
                            refit_cross_w2(w2.t(), wq2, H_qq_damped, H_q_nat_damped, t2)
                    else:
                        _, _, t2 = quantize_exl3(w2_in.t().contiguous(), mk_h(H_qq, nf + tau, f"L{l}.e{e}.w2"), qa2, return_weight_q=False)

                torch.cuda.synchronize()
                dt_tot = dt_13 + (time.perf_counter() - t0_2)

                with torch.no_grad():
                    rw2 = recon(t2, 2304, 5120)
                    yq = expert_forward_dense(xt_e, gt_e, rw1, rw3, rw2, limit)
                    dsq = (yq - y_ref).square()
                    en = float(dsq.sum().item())
                    dn = float(dsq[dt_e].sum().item()) if bool(dt_e.any()) else 0.0

                lr = layer_rec[arm_name]
                lr["num"] += en; lr["den"] += t_den
                lr["dec_num"] += dn; lr["dec_den"] += d_den
                lr["sec"] += dt_tot

                gr = global_records[arm_name]
                gr["nums"].append(en); gr["dens"].append(t_den)
                gr["dec_nums"].append(dn); gr["dec_dens"].append(d_den)
                gr["secs"].append(dt_tot)

            print(
                f"  [L{l:02d} e={e:3d} ({idx_e+1}/{len(selected)}) fit={nf:4d} test={int(tp.numel()):4d}] "
                f"2/3: stock={global_records['2/3_E0_stock_p4']['nums'][-1]/t_den:.5f} "
                f"clean={global_records['2/3_E1_clean_sauce']['nums'][-1]/t_den:.5f} "
                f"cross={global_records['2/3_E2_cross_refit']['nums'][-1]/t_den:.5f} "
                f"2hess={global_records['2/3_E3_yaqa_2hess']['nums'][-1]/t_den:.5f} | "
                f"2/4={global_records['2/4_E2_cross_refit']['nums'][-1]/t_den:.5f} vs "
                f"3/3_stock={global_records['3/3_E0_stock_p4']['nums'][-1]/t_den:.5f}",
                flush=True,
            )

        per_layer_out[str(l)] = {
            name: {
                "ewt_rel_mse": layer_rec[name]["num"] / max(layer_rec[name]["den"], 1e-12),
                "dectok_rel_mse": layer_rec[name]["dec_num"] / max(layer_rec[name]["dec_den"], 1e-12) if layer_rec[name]["dec_den"] > 0 else None,
                "sec_per_expert": layer_rec[name]["sec"] / len(selected),
            }
            for name, _, _, _ in ARMS
        }
        print(f"\n--- Layer {l:2d} Summary ---", flush=True)
        for name, _, _, _ in ARMS:
            s = per_layer_out[str(l)][name]
            print(f"  {name:24s} | E-wt={s['ewt_rel_mse']:.6f} | DecTok={s['dectok_rel_mse'] or -1:.6f} | {s['sec_per_expert']:.2f}s", flush=True)

        del blk, X_all, W_rout, IDX_rout, H_all_prior
        torch.cuda.empty_cache()

    # Global pooled summary + Paired Bootstrap 95% CIs across all layers * experts
    print("\n================ POOLED MULTI-DEPTH SUMMARY & PAIRED BOOTSTRAP 95% CIs ================", flush=True)
    global_summary = {}
    for name, gu, kd, mode in ARMS:
        gr = global_records[name]
        ewt = sum(gr["nums"]) / max(sum(gr["dens"]), 1e-12)
        mean_exp = sum(n / max(d, 1e-12) for n, d in zip(gr["nums"], gr["dens"])) / max(1, len(gr["nums"]))
        dect = sum(gr["dec_nums"]) / max(sum(gr["dec_dens"]), 1e-12) if sum(gr["dec_dens"]) > 0 else None
        sec = sum(gr["secs"]) / max(1, len(gr["secs"]))

        base_same_rate = f"{gu}/{kd}_E0_stock_p4"
        ci_vs_same_rate = None
        if base_same_rate in global_records and name != base_same_rate:
            pt, lo, hi = paired_bootstrap_ratio_ci(global_records[base_same_rate]["nums"], gr["nums"], gr["dens"])
            ci_vs_same_rate = {"pct_change": round(pt, 3), "ci95_lo": round(lo, 3), "ci95_hi": round(hi, 3)}

        ci_vs_33_stock = None
        pt33, lo33, hi33 = paired_bootstrap_ratio_ci(global_records["3/3_E0_stock_p4"]["nums"], gr["nums"], gr["dens"])
        ci_vs_33_stock = {"pct_change": round(pt33, 3), "ci95_lo": round(lo33, 3), "ci95_hi": round(hi33, 3)}

        global_summary[name] = {
            "bpw": gr["bpw"],
            "k_gu": gu,
            "k_d": kd,
            "mode": mode,
            "pooled_ewt_rel_mse": ewt,
            "pooled_mean_exp_rel_mse": mean_exp,
            "pooled_dectok_rel_mse": dect,
            "sec_per_expert": sec,
            "vs_same_rate_stock_ci95": ci_vs_same_rate,
            "vs_3_3_stock_ci95": ci_vs_33_stock,
        }
        ci_str = (
            f"vs {gu}/{kd}_stock: {ci_vs_same_rate['pct_change']:+.2f}% [{ci_vs_same_rate['ci95_lo']:+.2f}%, {ci_vs_same_rate['ci95_hi']:+.2f}%]"
            if ci_vs_same_rate else f"vs 3/3_stock: {ci_vs_33_stock['pct_change']:+.2f}%"
        )
        print(
            f"  {name:24s} | bpw={gr['bpw']:.3f} | E-wt={ewt:.6f} | MeanExp={mean_exp:.6f} "
            f"| DecTok={dect or -1:.6f} | {sec:.2f}s | {ci_str}",
            flush=True,
        )

    payload = {
        "model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "revision": "8108c1f477ea07125394e8be834696f6f9b13cfe",
        "layers": layers,
        "num_experts_per_layer": num_experts,
        "total_experts_evaluated": len(layers) * num_experts,
        "fit_tokens": int(fit_tok.sum().item()),
        "test_tokens": int(test_tok.sum().item()),
        "decision_tokens": int(dec_tok.sum().item()),
        "per_layer": per_layer_out,
        "global_summary": global_summary,
    }
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(payload, f, indent=2)
    return payload


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("DRINKME_DSV41_CKPT", "./models/DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--cal", default=os.environ.get("DRINKME_DSV41_CAL", "./cal/cal_v3.safetensors"))
    ap.add_argument("--index", default=os.environ.get("DRINKME_DSV41_CAL_INDEX", "./cal/cal_v3_index.json"))
    ap.add_argument("--scripts", default=os.environ.get("DRINKME_DSV41_SCRIPTS", "./dsv41_quant"))
    ap.add_argument("--out", default="./runs/multi_depth_sauce_L1_18_38.json")
    ap.add_argument("--gpus", default="1,2")
    ap.add_argument("--layers", default="1,18,38")
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--frac", type=float, default=0.22)
    args = ap.parse_args(argv)

    from .gpu_lease import lease_gpu

    gpu_ids = sorted({int(x) for x in args.gpus.split(",") if x.strip()})
    layer_ids = [int(x) for x in args.layers.split(",") if x.strip()]

    with contextlib.ExitStack() as stack:
        uuids = [stack.enter_context(lease_gpu(g)) for g in gpu_ids]
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(uuids)
        run_multi_depth(
            ckpt_dir=args.ckpt,
            cal_path=args.cal,
            index_path=args.index,
            quant_scripts_dir=args.scripts,
            out_json=args.out,
            layers=layer_ids,
            num_experts=args.experts,
            frac_seqs=args.frac,
            devices=list(range(len(uuids))),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
