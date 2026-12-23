"""LK hybrid loss (lam * KL + (1 - lam) * TV on the teacher's top-k): value and analytic gradient."""

import torch
import torch.nn.functional as F

from myron.tether.model import _FusedShortlistAndBaseKL, compute_dpace_tether_loss


def _inputs(seed=0, n=6, k=4, d=16, v=50, topk=8):
    g = torch.Generator().manual_seed(seed)
    b = torch.randn(n, k, d, generator=g, dtype=torch.float32).requires_grad_(True)
    head = torch.randn(v, d, generator=g, dtype=torch.float32) * 0.5
    t_logits = torch.randn(n, k, v, generator=g, dtype=torch.float32) * 2
    vals, ids = t_logits.topk(topk, dim=-1)
    tlp = F.log_softmax(vals, dim=-1)
    mask = torch.rand(n, k, generator=g) > 0.2
    return b, head, ids, tlp, mask


def _fused(b, head, ids, tlp, mask, lam):
    out = _FusedShortlistAndBaseKL.apply(b, head, ids, tlp, tlp.exp(), mask, 5, 1, False, False, 0.25, 1.8, 4,
                                         True, lam)
    return out[0], out[4], out[9]


def _reference(b, head, ids, tlp, mask, lam, weights):
    logq = F.log_softmax(b @ head.T, dim=-1)
    lq = logq.gather(-1, ids)
    p = tlp.exp()
    kl = (p * (tlp - lq)).sum(-1)
    tv = 1 - torch.minimum(p, lq.exp()).sum(-1)
    rows = kl if lam is None else lam.view(1, -1) * kl + (1 - lam.view(1, -1)) * tv
    return (rows * weights).sum() / weights.sum().clamp_min(1.0)


def test_lk_gradient_matches_autograd():
    for lam in (None, torch.tensor([0.9, 0.5, 0.2, 0.0], dtype=torch.float32)):
        b, head, ids, tlp, mask = _inputs()
        loss, weights, alpha = _fused(b, head, ids, tlp, mask, lam)
        loss.backward()
        g_fused = b.grad.clone()
        b2 = b.detach().clone().requires_grad_(True)
        ref = _reference(b2, head, ids, tlp, mask, lam, weights.detach())
        ref.backward()
        assert torch.allclose(loss, ref, atol=1e-5), (float(loss), float(ref))
        assert torch.allclose(g_fused, b2.grad, atol=1e-5), (g_fused - b2.grad).abs().max()
        assert alpha.shape == (4,) and bool((alpha >= 0).all())


def test_lk_off_by_default_and_alpha_reported():
    torch.manual_seed(0)
    b, head, ids, tlp, mask = _inputs()
    n, k, d = b.shape
    th = torch.randn(n, k, d, dtype=torch.float32)
    common = {"base_hidden": b.view(1, n, k, d).float(), "deltas": torch.zeros(1, n, k - 1, d),
              "teacher_mixed_h": th.view(1, n, k, d).float(), "target_top_ids": ids.view(1, n, k, -1),
              "target_top_logprobs": tlp.view(1, n, k, -1).float(), "lm_head_weight": head.float(),
              "valid_slot_mask": mask.view(1, n, k), "shortlist_k": 5}
    l0, m0 = compute_dpace_tether_loss(**common)
    l1, _ = compute_dpace_tether_loss(**common, lk_eta=3.0, lk_alpha=torch.tensor(m0["alpha_slots"]))
    assert len(m0["alpha_slots"]) == k and not torch.allclose(l0, l1)


def test_served_logit_map_gradient_matches_autograd():
    """Student logits through the target's map softcap*tanh(mult*z/softcap): value and gradient."""
    from myron.tether.model import served_logits

    for lam in (None, torch.tensor([0.9, 0.5, 0.2, 0.0])):
        b, head, ids, tlp, mask = _inputs(seed=3)
        out = _FusedShortlistAndBaseKL.apply(b, head, ids, tlp, tlp.exp(), mask, 5, 1, False, False, 0.25, 1.8, 4,
                                             True, lam, 0.196, 20.0)
        out[0].backward()
        b2 = b.detach().clone().requires_grad_(True)
        logq = F.log_softmax(served_logits(b2 @ head.T, 0.196, 20.0), dim=-1)
        lq = logq.gather(-1, ids)
        p = tlp.exp()
        kl = (p * (tlp - lq)).sum(-1)
        tv = 1 - torch.minimum(p, lq.exp()).sum(-1)
        rows = kl if lam is None else lam.view(1, -1) * kl + (1 - lam.view(1, -1)) * tv
        w = out[4].detach()
        ref = (rows * w).sum() / w.sum().clamp_min(1.0)
        ref.backward()
        assert torch.allclose(out[0], ref, atol=1e-5)
        assert torch.allclose(b.grad, b2.grad, atol=1e-5), (b.grad - b2.grad).abs().max()
