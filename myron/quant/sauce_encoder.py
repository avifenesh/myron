from __future__ import annotations

"""Production Secret-Sauce SwiGLU EXL3 Encoder (E6_ULTIMATE_2HESS_GPTAQ).

Combines:
  1. Zero-sync batched anti-diagonal Schur-Kronecker two-sided LDLQ (`ldlq_2hess_pair`) for (w1, w3)
     with exact Gauss-Newton output Hessians H_out^(1,3) = (W2^T W2) o Cov(d^(1,3))
  2. Scaled input Hessians (`scaled_ldl`) + exact two-sided (H_in, H_out) alternating suh/svh scale refit
  3. Sequential quantized-intermediate Hessian H_qq = A_q^T A_q on [X_fit; X_prior]
  4. Prior-consistent damped SwiGLU-GPTAQ target compensation (beta=0.5, lam=0.25*diag_mean)
  5. Cross-Hessian end-to-end SwiGLU w2 suh/svh scale refit against H_{q,nat} = A_q^T A_nat

Outputs standard EXL3 tensors {trellis, suh, svh, mul1} with zero inference overhead or format changes.
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn.functional as F


def _fmt_k(k: float):
    return int(k) if float(k).is_integer() else float(k)


def swiglu(g, u, limit=0.0, activation="silu", jacobian=False):
    """Return A and, optionally, its gate and up partials in the original basis."""
    if activation == "inkling2":
        tg, tu = (g / 4).tanh(), (u / 25).tanh()
        gate, up = 4 * tg, 25 * tu
        s = g.sigmoid()  # Inkling caps only the linear factor
        a = gate * s * up
        if not jacobian:
            return a
        return a, up * s * (1 - tg.square() + gate * (1 - s)), gate * s * (1 - tu.square())
    if activation != "silu":
        raise ValueError(f"Unknown SwiGLU activation: {activation}")
    gate = g.clamp(max=limit) if limit > 0 else g
    up = u.clamp(-limit, limit) if limit > 0 else u
    f = F.silu(gate)
    if not jacobian:
        return f * up
    s = gate.sigmoid()
    df = s * (1 + gate * (1 - s))
    if limit > 0:
        df = torch.where(g <= limit, df, 0.0)
        return f * up, up * df, torch.where(u.abs() <= limit, f, 0.0)
    return f * up, up * df, f


def refit_two_sided(
    W_kn: torch.Tensor,
    Q_kn: torch.Tensor,
    H_in: torch.Tensor,
    H_out: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    rounds: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form alternating suh/svh scale refit under tr((W - diag(r) Q diag(c))^T H_in (...) H_out)."""
    Q = Q_kn.float().clone()
    W = W_kn.float()
    su = suh.float().reshape(W.shape[:-1]).clone()
    sv = svh.float().reshape(W.shape[:-2] + (W.size(-1),)).clone()
    HinW_Hout = (H_in @ W) @ H_out
    for _ in range(rounds):
        Ac = (Q.mT @ (H_in @ Q)) * H_out
        bc = (Q * HinW_Hout).sum(dim=-2)
        c = _refit_solve(Ac, bc)
        c = torch.where(torch.isfinite(c) & (c > 0), c.clamp(0.70, 1.40), torch.ones_like(c))
        Q *= c.unsqueeze(-2)
        sv *= c

        Ar = ((Q @ H_out) @ Q.mT) * H_in
        br = (Q * HinW_Hout).sum(dim=-1)
        r = _refit_solve(Ar, br)
        r = torch.where(torch.isfinite(r) & (r > 0), r.clamp(0.70, 1.40), torch.ones_like(r))
        Q *= r.unsqueeze(-1)
        su *= r
    return Q, su.to(torch.half).contiguous(), sv.to(torch.half).contiguous()


def _refit_solve(a, b):
    diag = a.diagonal(dim1=-2, dim2=-1)
    diag.add_(1e-5 * diag.mean(-1, keepdim=True).clamp_min(1e-12))
    if a.ndim == 2:
        return torch.linalg.solve(a, b)
    return torch.cholesky_solve(b.unsqueeze(-1), torch.linalg.cholesky(a)).squeeze(-1)


def refit_cross_w2(
    W2_kn: torch.Tensor,
    Q2_kn: torch.Tensor,
    H_qq_damped: torch.Tensor,
    H_q_nat_damped: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    rounds: int = 2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Closed-form alternating suh/svh refit for w2 against true unquantized SwiGLU target A_nat W2^T."""
    Q = Q2_kn.float().clone()
    W = W2_kn.float()
    su = suh.float().reshape(W.shape[:-1]).clone()
    sv = svh.float().reshape(W.shape[:-2] + (W.size(-1),)).clone()
    HW_cross = H_q_nat_damped @ W
    for _ in range(rounds):
        HQ = H_qq_damped @ Q
        num_c = (Q * HW_cross).sum(dim=-2)
        den_c = (Q * HQ).sum(dim=-2)
        c = torch.where(den_c > 1e-20, (num_c / den_c.clamp_min(1e-20)).clamp(0.80, 1.25), torch.ones_like(num_c))
        Q *= c.unsqueeze(-2)
        sv *= c

        Ar = (Q @ Q.mT) * H_qq_damped
        br = (Q * HW_cross).sum(dim=-1)
        r = _refit_solve(Ar, br)
        r = torch.where(torch.isfinite(r) & (r > 0), r.clamp(0.80, 1.25), torch.ones_like(r))
        Q *= r.unsqueeze(-1)
        su *= r
    return su.to(torch.half).contiguous(), sv.to(torch.half).contiguous()


def ldlq_2hess_pair_nosync(
    w1_r: torch.Tensor,
    L1_in: torch.Tensor,
    L1_out: torch.Tensor,
    w3_r: torch.Tensor,
    L3_in: torch.Tensor,
    L3_out: torch.Tensor,
    quant_args: dict,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-identical batched (w1, w3) anti-diagonal two-sided LDLQ with zero GPU->CPU .item() pipeline stalls."""
    from exllamav3.modules.quant.exl3_lib import quantize as qmod

    devices = quant_args["devices"]
    for d in devices:
        torch.cuda.synchronize(d)
    main_stream = qmod.get_quant_stream(devices[0])
    with torch.cuda.stream(main_stream):
        dev = L1_in.device
        w1 = w1_r.to(dev)
        w3 = w3_r.to(dev)
        size_k, size_n = w1.shape
        tiles_k, tiles_n = size_k // 16, size_n // 16

        Lk1 = L1_in.clone(); Lk1.diagonal().fill_(1.0)
        Ln1 = L1_out.clone(); Ln1.diagonal().fill_(1.0)
        Lk3 = L3_in.clone(); Lk3.diagonal().fill_(1.0)
        Ln3 = L3_out.clone(); Ln3.diagonal().fill_(1.0)

        F_both = torch.zeros((2, size_k, size_n), dtype=torch.float32, device=dev)
        wq_both = torch.zeros((2, size_k, size_n), dtype=torch.float32, device=dev)
        enc_both = torch.zeros((2, tiles_k, tiles_n, 256), dtype=torch.short, device=dev)

        W_both = torch.stack([w1, w3], dim=0)
        W4 = W_both.view(2, tiles_k, 16, tiles_n, 16)
        Q4 = wq_both.view(2, tiles_k, 16, tiles_n, 16)
        F4 = F_both.view(2, tiles_k, 16, tiles_n, 16)

        perm, perm_i = qmod.tensor_core_perm(dev), qmod.tensor_core_perm_i(dev)
        ar16 = torch.arange(16, device=dev)
        full_a = torch.arange(tiles_k, device=dev)

        steps = tiles_k + tiles_n - 1
        for s in range(steps - 1, -1, -1):
            a_lo = max(0, s - (tiles_n - 1))
            a_hi = min(tiles_k - 1, s)
            T = a_hi - a_lo + 1
            a = full_a[a_lo : a_hi + 1]
            c = s - a

            # Note: non-adjacent advanced indexing (a on dim 0, c on dim 2 of [tiles_k, 16, tiles_n, 16]) yields [T, 16, 16]
            t0_diag = (W4[0, a, :, c, :] + F4[0, a, :, c, :]).reshape(T, 256)
            t1_diag = (W4[1, a, :, c, :] + F4[1, a, :, c, :]).reshape(T, 256)
            tiles = torch.cat([t0_diag, t1_diag], dim=0)
            qw, qi = qmod.quantize_tiles_multigpu(tiles[:, perm].contiguous(), quant_args)
            qw = qw[:, perm_i].view(2, T, 16, 16)
            qi = qi.view(2, T, 256)
            Q4[0, a, :, c, :] = qw[0]
            Q4[1, a, :, c, :] = qw[1]
            enc_both[0, a, c] = qi[0]
            enc_both[1, a, c] = qi[1]

            if s > 0:
                dE0 = W4[0, a, :, c, :] - qw[0]
                dE1 = W4[1, a, :, c, :] - qw[1]
                rows = (a.unsqueeze(1) * 16 + ar16).flatten()
                cols = c.unsqueeze(1) * 16 + ar16
                k_hi = a_hi * 16 + 16
                n_hi = (s - a_lo) * 16 + 16

                right1 = torch.bmm(dE0, Ln1[cols][:, :, :n_hi])
                F_both[0, :k_hi, :n_hi].addmm_(Lk1[rows, :k_hi].T, right1.reshape(-1, n_hi))

                right3 = torch.bmm(dE1, Ln3[cols][:, :, :n_hi])
                F_both[1, :k_hi, :n_hi].addmm_(Lk3[rows, :k_hi].T, right3.reshape(-1, n_hi))

        for d in devices:
            torch.cuda.synchronize(d)

    return wq_both[0], enc_both[0], wq_both[1], enc_both[1]


def quantize_gate_up_2hess_pair(
    w1_kn: torch.Tensor,
    w3_kn: torch.Tensor,
    H_in_sum: torch.Tensor,
    count: float,
    H_out_1: torch.Tensor,
    H_out_3: torch.Tensor,
    k_gu: float,
    seed: int,
    work_dir: str,
    device_idx: int = 0,
    sigma_reg: float = 0.025,
) -> Tuple[dict, dict, torch.Tensor, torch.Tensor]:
    """Quantize (w1, w3) together using batched zero-sync Schur-Kronecker ldlq_2hess_pair + exact two-sided refit.
    Returns (t1_dict, t3_dict, rw1_out_in_fp16, rw3_out_in_fp16)."""
    from exllamav3.modules.quant.exl3_lib import quantize as qmod

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        dev = torch.device(f"cuda:{device_idx}")
        cnt_int = max(1, int(round(count)))
        qa_base = {
            "K": _fmt_k(k_gu),
            "devices": [device_idx],
            "device_ratios": None,
            "apply_out_scales": None,
            "debug_dir": work_dir,
            "mul1": True,
            "scaled_hessian": True,
            "sigma_reg": sigma_reg,
        }

        def prep_one(w_kn: torch.Tensor, H_out: torch.Tensor, sd: int, key: str):
            torch.manual_seed(sd)
            qa = dict(qa_base, seed=sd, out_hessian_diag=H_out.diagonal().clone(), key=key)
            hd = {
                "H": H_in_sum.clone(),
                "count": cnt_int,
                "finalized": False,
                "num_total": cnt_int * H_in_sum.size(0),
                "inf_nan": torch.zeros(2, dtype=torch.long, device=dev),
                "device": dev,
                "first_key": key,
            }
            q_fb, _, _, su, H_diag = qmod.finalize_capture_H(hd, qa, False)
            su = su.to(dev)
            H_diag = H_diag.to(dev) if H_diag is not None else None
            sv = (torch.randn(w_kn.shape[1], device=dev).sign() + 1e-5).sign().to(torch.float32).unsqueeze(0)
            w_orig = w_kn.to(dev).float().clone()
            w_r = w_orig.clone()
            _, w_r, _, su, sv = qmod.regularize(w_r, su, sv, qa, False, H_diag, None, q_fallback=q_fb)
            L_in = qmod.scaled_ldl(qmod.original_H(hd, dev), su, qa)
            L_out, _ = qmod.prepare_H_out(H_out, sv, qa, False, dev)
            return w_orig, w_r, su, sv, L_in, L_out, qa

        w1_orig, w1_r, su1, sv1, L1_in, L1_out, qa1 = prep_one(w1_kn, H_out_1, seed, "w1")
        w3_orig, w3_r, su3, sv3, L3_in, L3_out, qa3 = prep_one(w3_kn, H_out_3, seed + 1, "w3")

        wq1_r, enc1, wq3_r, enc3 = ldlq_2hess_pair_nosync(w1_r, L1_in, L1_out, w3_r, L3_in, L3_out, qa1)
        del w1_r, w3_r, L1_in, L1_out, L3_in, L3_out

        Hin_d = (H_in_sum / float(cnt_int)).to(dev)
        Hin_d.diagonal().add_(sigma_reg * Hin_d.diagonal().mean())

        def finish_one(w_orig, wq_r, enc, su, sv, H_out, qa):
            wq = qmod.preapply_had_l_(wq_r.to(dev), qmod.had_k)
            wq *= su
            wq = qmod.preapply_had_r_(wq, qmod.had_n)
            wq *= sv
            Ho_d = (H_out / H_out.diagonal().mean().clamp_min(1e-30)).to(dev)
            Ho_d.diagonal().add_(sigma_reg)
            suh0 = su.flatten().contiguous().to(torch.half)
            svh0 = sv.flatten().contiguous().to(torch.half)
            wq_refit, suh, svh = refit_two_sided(w_orig, wq, Hin_d, Ho_d, suh0, svh0)
            trellis = qmod.pack_trellis(enc.to(dev), qa)
            td = {"suh": suh, "svh": svh, "trellis": trellis}
            td.update(qmod.codebook_markers(qa))
            return td, wq_refit.to(torch.half).t().contiguous()

        t1, rw1 = finish_one(w1_orig, wq1_r, enc1, su1, sv1, H_out_1, qa1)
        t3, rw3 = finish_one(w3_orig, wq3_r, enc3, su3, sv3, H_out_3, qa3)
        return t1, t3, rw1, rw3
    finally:
        torch.set_default_dtype(prev_dtype)


@torch.inference_mode()
def encode_swiglu_expert_batch_sauce(
    W1, W3, W2, x_routed, g_routed, tok_weights, x_prior, H_all_prior_mean,
    mean_g2_layer, k_gu, k_d, limit, tau, seed, work_dir, device_idx=0,
    expert_chunk=2048, sigma_reg=0.025, activation="silu", *, k4_search=None,
):
    """Encode a resident batch of experts. Routed inputs are ragged lists, prior shared.

    Returns a list of single-expert dictionaries. Expert j uses seed + 3*j so
    changing batch size or resuming mid-layer preserves the sign choices.
    Pass a drinkme.trellis_k4.K4Search to accelerate four-bit projections
    on its own CUDA stream. Other rates still use ExLlamaV3.
    """
    from .sauce_batch import encode_batch

    return encode_batch(W1, W3, W2, x_routed, g_routed, tok_weights, x_prior,
                        H_all_prior_mean, mean_g2_layer, k_gu, k_d, limit, tau, seed,
                        work_dir, device_idx, expert_chunk, sigma_reg, activation,
                        k4_search=k4_search)


@torch.inference_mode()
def encode_swiglu_expert_sauce(
    W1: torch.Tensor,
    W3: torch.Tensor,
    W2: torch.Tensor,
    x_routed: torch.Tensor,
    g_routed: torch.Tensor,
    tok_weights: Optional[torch.Tensor],
    x_prior: torch.Tensor,
    H_all_prior_mean: torch.Tensor,
    mean_g2_layer: float,
    k_gu: float,
    k_d: float,
    limit: float,
    tau: float,
    seed: int,
    work_dir: str,
    device_idx: int = 0,
    expert_chunk: int = 32768,
    sigma_reg: float = 0.025,
    activation: str = "silu",
) -> Dict[str, dict]:
    """Full chunked, OOM-safe Secret-Sauce SwiGLU Expert Encoder for DeepSeek-V4.1 (supports 0..200K routed tokens)."""
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        dev = W1.device
        n_e = int(x_routed.size(0))
        n_pr = int(x_prior.size(0))
        mg2 = float(g_routed.square().mean().item()) if n_e > 0 else float(mean_g2_layer)
        n_eff = float(tok_weights.sum().item()) if (tok_weights is not None and n_e > 0) else float(n_e)
        pr_scale = (tau / float(max(1, n_pr))) ** 0.5
        sqrt_mg2 = mg2 ** 0.5

        G_w2 = W2.t() @ W2  # [2304, 2304]

        # 1) Accumulate H_gu (5120x5120) and exact Gauss-Newton Cov_d1, Cov_d3 (2304x2304) in chunks
        H_gu = (tau * mg2) * H_all_prior_mean.clone()
        Cov_d1 = torch.zeros((W1.size(0), W1.size(0)), dtype=torch.float32, device=dev)
        Cov_d3 = torch.zeros((W3.size(0), W3.size(0)), dtype=torch.float32, device=dev)

        W1_h, W3_h = W1.half(), W3.half()

        # Prior contribution to Cov_d1, Cov_d3
        gpr = F.linear(x_prior.half(), W1_h).float()
        upr = F.linear(x_prior.half(), W3_h).float()
        ap, d1_p, d3_p = swiglu(gpr, upr, limit, activation, jacobian=True)
        d1_p *= pr_scale * sqrt_mg2
        d3_p *= pr_scale * sqrt_mg2
        Cov_d1.addmm_(d1_p.t(), d1_p)
        Cov_d3.addmm_(d3_p.t(), d3_p)
        apr_nat_w = (pr_scale * sqrt_mg2) * ap
        del gpr, upr, ap, d1_p, d3_p

        for c in range(0, n_e, expert_chunk):
            xc = x_routed[c : c + expert_chunk]
            gc = g_routed[c : c + expert_chunk]
            wc_sqrt = tok_weights[c : c + expert_chunk].sqrt() if tok_weights is not None else torch.ones_like(gc)
            scale_c = (gc * wc_sqrt).unsqueeze(-1)

            xg = xc.float() * scale_c
            H_gu.addmm_(xg.t(), xg)
            del xg

            gfr = F.linear(xc.half(), W1_h).float()
            ufr = F.linear(xc.half(), W3_h).float()
            _, d1_c, d3_c = swiglu(gfr, ufr, limit, activation, jacobian=True)
            d1_c *= scale_c
            d3_c *= scale_c
            Cov_d1.addmm_(d1_c.t(), d1_c)
            Cov_d3.addmm_(d3_c.t(), d3_c)
            del gfr, ufr, d1_c, d3_c

        denom_tot = max(1.0, n_eff + tau)
        H_out_1 = G_w2 * (Cov_d1 / denom_tot)
        H_out_3 = G_w2 * (Cov_d3 / denom_tot)
        # Fallback guard if an expert had near-zero derivative energy
        if float(H_out_1.diagonal().mean().item()) < 1e-24:
            H_out_1.diagonal().add_(1e-6)
        if float(H_out_3.diagonal().mean().item()) < 1e-24:
            H_out_3.diagonal().add_(1e-6)
        del Cov_d1, Cov_d3, G_w2

        # 2) Quantize (w1, w3) via batched zero-sync Schur-Kronecker ldlq_2hess_pair + exact two-sided refit
        t1, t3, rw1, rw3 = quantize_gate_up_2hess_pair(
            W1.t().contiguous(),
            W3.t().contiguous(),
            H_gu,
            denom_tot,
            H_out_1,
            H_out_3,
            _fmt_k(k_gu),
            seed,
            work_dir,
            device_idx=device_idx,
            sigma_reg=sigma_reg,
        )
        del H_gu, H_out_1, H_out_3

        # 3) Accumulate H_qq = A_q^T A_q and H_q_nat = A_q^T A_nat in chunks through ACTUALLY quantized (rw1, rw3)
        gqp = F.linear(x_prior.half(), rw1).float()
        uqp = F.linear(x_prior.half(), rw3).float()
        apr_q_w = (pr_scale * sqrt_mg2) * swiglu(gqp, uqp, limit, activation)
        del gqp, uqp

        H_qq = apr_q_w.t() @ apr_q_w
        H_q_nat = apr_q_w.t() @ apr_nat_w
        del apr_q_w, apr_nat_w

        for c in range(0, n_e, expert_chunk):
            xc = x_routed[c : c + expert_chunk]
            gc = g_routed[c : c + expert_chunk]
            wc_sqrt = tok_weights[c : c + expert_chunk].sqrt() if tok_weights is not None else torch.ones_like(gc)
            scale_c = (gc * wc_sqrt).unsqueeze(-1)

            gfn = F.linear(xc.half(), W1_h).float()
            ufn = F.linear(xc.half(), W3_h).float()
            gfq = F.linear(xc.half(), rw1).float()
            ufq = F.linear(xc.half(), rw3).float()
            an_c = swiglu(gfn, ufn, limit, activation) * scale_c
            aq_c = swiglu(gfq, ufq, limit, activation) * scale_c
            H_qq.addmm_(aq_c.t(), aq_c)
            H_q_nat.addmm_(aq_c.t(), an_c)
            del gfn, ufn, gfq, ufq, an_c, aq_c

        # 4) Prior-consistent damped SwiGLU-GPTAQ target shift (beta=0.5, lam=0.25*diag_mean) + Cross-Hessian refit
        H_reg = H_qq.clone()
        H_reg.diagonal().add_(0.25 * float(H_qq.diagonal().mean().item()) + 1e-6)
        delta_w2_t = torch.linalg.solve(H_reg, (H_q_nat - H_qq) @ W2.t())
        w2_target_kn = (W2.t() + 0.5 * delta_w2_t).contiguous()
        del H_reg, delta_w2_t

        cnt_int = max(1, int(round(denom_tot)))
        hd2 = {
            "H": H_qq.clone(),
            "count": cnt_int,
            "finalized": False,
            "num_total": cnt_int * H_qq.size(0),
            "inf_nan": torch.zeros(2, dtype=torch.long, device=dev),
            "device": dev,
            "first_key": "w2",
        }
        qa2 = {
            "K": _fmt_k(k_d),
            "seed": seed + 2,
            "devices": [device_idx],
            "device_ratios": None,
            "apply_out_scales": None,
            "debug_dir": work_dir,
            "mul1": True,
            "scaled_hessian": True,
            "sigma_reg": sigma_reg,
            "no_refit": True,
        }
        wq2, _, t2 = quantize_exl3(w2_target_kn, hd2, qa2, return_weight_q=True)

        H_qq_m = H_qq / denom_tot
        d_add = sigma_reg * float(H_qq_m.diagonal().mean().item())
        H_qq_d = H_qq_m.clone(); H_qq_d.diagonal().add_(d_add)
        H_qn_d = (H_q_nat / denom_tot).clone(); H_qn_d.diagonal().add_(d_add)
        suh2, svh2 = refit_cross_w2(W2.t(), wq2, H_qq_d, H_qn_d, t2["suh"], t2["svh"])
        t2["suh"] = suh2
        t2["svh"] = svh2

        return {"w1": t1, "w3": t3, "w2": t2}
    finally:
        torch.set_default_dtype(prev_dtype)
