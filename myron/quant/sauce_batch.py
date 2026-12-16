"""Batched two-sided Gauss-Newton / GPTAQ EXL3 encoder."""

import math

import torch
from exllamav3.modules.quant.exl3_lib import quantize as q

from .sauce_encoder import _fmt_k, refit_cross_w2, refit_two_sided, swiglu
from .sauce_wavefront import wavefront


def _diag(h):
    return h.diagonal(dim1=-2, dim2=-1)


def _mean(h):
    return _diag(h).mean(-1, keepdim=True)


def _had(x, left):
    b, k, n = x.shape
    h = q.get_hadamard_dt(128, x.device, torch.float, 1 / math.sqrt(128))
    if left:
        return (h @ x.reshape(-1, 128, n)).reshape(b, k, n)
    return (x.reshape(-1, 128) @ h).reshape(b, k, n)


def _factor(h, scales, out_damping=None):
    """Block LDL in the scaled Hadamard basis; unit blocks implicit in LDLQ."""
    b, n, _ = h.shape
    a = h * scales[:, None, :]
    a *= scales[:, :, None]
    if out_damping is None:
        _diag(a).clamp_(min=q.SCALED_DIAG_FLOOR * _mean(a))
    a = _had(_had(a, False), True)
    if out_damping is not None:
        a /= _mean(a).clamp_min(1e-30).unsqueeze(-1)
        _diag(a).add_(out_damping)
    chol = torch.linalg.cholesky(a)
    del a
    m = n // 16
    blocks = chol.reshape(b, m, 16, m, 16)
    d = blocks.diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2)
    inv = torch.linalg.inv(d)
    result = (chol.view(b, n, m, 16).transpose(1, 2) @ inv).transpose(1, 2).reshape(b, n, n)
    result.view(b, m, 16, m, 16).diagonal(dim1=1, dim2=3).zero_()
    return result


def _regularize(w, h_out, seeds, args, search=None):
    # Match ExLlama's independent per-tensor sign draws without changing the
    # caller's RNG state. Only the search and matrix work are shared.
    rng = torch.Generator(device=w.device)
    signs = []
    for seed in seeds:
        rng.manual_seed(seed)
        signs.append([(torch.randn(n, device=w.device, generator=rng).sign() + 1e-5).sign()
                      for n in w.shape[1:]])
    su, sv = [torch.stack(s) for s in zip(*signs)]
    sigma = w.square().mean(1).sqrt()
    sigma /= sigma.mean(-1, keepdim=True).clamp_min(1e-30)
    if h_out is not None:
        s = _diag(h_out).double().clamp_min(0)
        s = s / s.mean(-1, keepdim=True).clamp_min(1e-30) + q.out_sensitivity_floor
        t = (sigma.double().square() / s).pow(0.25)
        sigma = (t * (t > 0).sum(-1, keepdim=True) / t.sum(-1, keepdim=True).clamp_min(1e-30)).float()
    dead = sigma < 1e-30
    sv = sv * sigma.masked_fill(dead, 0.1) + 1e-10
    r = _had(w / sv[:, None, :], False)
    sv.masked_fill_(dead, 0)
    rms = r.square().mean(-1).sqrt()
    su = su * rms.masked_fill(rms < 1e-30, 0.1) / (-q.codebook_scale) + 1e-10
    r = _had(r / su[:, :, None], True)
    samples = [q.sample_scale_tiles(a) * q.ldlq_drift(args["K"]) for a in r]
    if search is None:
        scales = [scale for scale, _ in q.g_scale_search_batch(samples, args)]
    else:
        scales = search.scales(samples, args)
    g = r.new_tensor(scales)
    r *= g[:, None, None]
    su /= g[:, None]
    return r, su, sv


def _project(w, hin, hout, seeds, args, k4_search):
    search = k4_search if args["K"] == 4 else None
    r, su, sv = _regularize(w, hout, seeds, args, search)
    lk = _factor(hin, su)
    if hout is not None:
        ln = _factor(hout, sv, args["sigma_reg"])
        z, enc = wavefront(r, lk, ln, args, quantize_tiles=search)
        del ln
    elif search is not None:
        z, enc = search.ldlq(r, lk, args)
    else:
        z, enc = q.ldlq_batched(r, lk, args)
    if search is not None:
        search.check()
    del lk, r
    z = _had(_had(z, True) * su[:, :, None], False) * sv[:, None, :]
    packed = q.pack_trellis(enc.flatten(0, 1), args).view(*enc.shape[:-1], -1)
    return z, su.half(), sv.half(), packed


def encode_batch(w1, w3, w2, xs, gs, token_weights, prior, h_prior, mean_g2,
                 k_gu, k_d, limit, tau, seed, work_dir, device_idx, chunk, damping, activation,
                 *, k4_search=None):
    b, n, k = w1.shape
    if (not w1.is_cuda or w1.device.index != device_idx or w3.shape != w1.shape
            or w2.shape != (b, k, n) or n % 128 or k % 128 or len(xs) != b or len(gs) != b):
        raise ValueError("Expected CUDA [B,I,H], [B,I,H], [B,H,I] and one routed set per expert")
    if not len(prior) or tau <= 0 or chunk <= 0:
        raise ValueError("A nonempty shared prior, positive tau and chunk size are required")
    qa = dict(K=_fmt_k(k_gu), mul1=True, devices=[device_idx], device_ratios=None,
              sigma_reg=damping, debug_dir=work_dir)
    seeds = [seed + 3 * j for j in range(b)]
    w2 = w2.float()
    w1, w3 = w1.half(), w3.half()
    weights = token_weights if token_weights is not None else [None] * b
    mg = torch.stack([g.float().square().mean() if len(g) else h_prior.new_tensor(mean_g2) for g in gs])
    denom = torch.stack([t.float().sum() if t is not None else mg.new_tensor(len(x))
                         for t, x in zip(weights, xs)]).add_(tau).clamp_min_(1)
    count = denom.round().clamp_min(1)[:, None, None]
    h = h_prior.unsqueeze(0) * (tau * mg[:, None, None])
    cov = torch.zeros((2, b, n, n), device=w1.device, dtype=torch.float)
    routed = [g.float() if t is None else g.float() * t.float().sqrt() for g, t in zip(gs, weights)]

    def pieces():
        for x in prior.split(chunk):
            yield x.half().expand(b, -1, -1), (mg * (tau / len(prior))).sqrt()[:, None, None], True
        for start in range(0, max(map(len, xs)), chunk):
            sl = slice(start, start + chunk)
            pad = torch.nn.utils.rnn.pad_sequence
            yield (pad([x[sl].half() for x in xs], batch_first=True),
                   pad([g[sl] for g in routed], batch_first=True).unsqueeze(-1), False)

    def act(x, a, c, jac=False):
        return swiglu((x @ a.mT).float(), (x @ c.mT).float(), limit, activation, jac)

    for x, scale, is_prior in pieces():
        if not is_prior:
            xg = x.float() * scale
            h.baddbmm_(xg.mT, xg)
            del xg
        _, d1, d3 = act(x, w1, w3, True)
        d1 *= scale
        d3 *= scale
        cov[0].baddbmm_(d1.mT, d1)
        cov[1].baddbmm_(d3.mT, d3)
        del d1, d3
    h /= count
    _diag(h).add_(damping * _mean(h))
    cov /= denom[:, None, None]
    cov *= w2.mT @ w2
    ho = cov.flatten(0, 1)
    _diag(ho).add_((_mean(ho) < 1e-24).float() * 1e-6)
    hi = torch.cat((h, h))
    del h, cov
    w = torch.cat((w1.mT, w3.mT)).float().contiguous()
    z, su, sv, packed = _project(w, hi, ho, seeds + [s + 1 for s in seeds], qa, k4_search)
    ho /= _mean(ho).clamp_min(1e-30).unsqueeze(-1)
    _diag(ho).add_(damping)
    z, su, sv = refit_two_sided(w, z, hi, ho, su, sv)
    del w, hi, ho
    a, c = z.half().mT.contiguous().chunk(2)
    del z

    def tensors(su, sv, packed):
        return [dict(suh=r, svh=t, trellis=p, **q.codebook_markers(qa))
                for r, t, p in zip(su, sv, packed)]

    gu = tensors(su, sv, packed)
    hqq = w2.new_zeros((b, n, n))
    hqn = torch.zeros_like(hqq)
    for x, scale, _ in pieces():
        aq = act(x, a, c) * scale
        an = act(x, w1, w3) * scale
        hqq.baddbmm_(aq.mT, aq)
        hqn.baddbmm_(aq.mT, an)
        del aq, an
    del a, c
    reg = hqq.clone()
    _diag(reg).add_(0.25 * _mean(hqq) + 1e-6)
    delta = torch.cholesky_solve((hqn - hqq) @ w2.mT, torch.linalg.cholesky(reg))
    target = (w2.mT + 0.5 * delta).contiguous()
    del delta, reg
    hd = hqq / count
    _diag(hd).add_(damping * _mean(hd))
    qa["K"] = _fmt_k(k_d)
    z, su, sv, packed = _project(target, hd, None, [s + 2 for s in seeds], qa, k4_search)
    hqq /= denom[:, None, None]
    hqn /= denom[:, None, None]
    d = damping * _mean(hqq)
    _diag(hqq).add_(d)
    _diag(hqn).add_(d)
    su, sv = refit_cross_w2(w2.mT, z, hqq, hqn, su, sv)
    down = tensors(su, sv, packed)
    return [dict(w1=gu[j], w3=gu[j+b], w2=down[j]) for j in range(b)]
