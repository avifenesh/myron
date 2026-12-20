"""DFlash2 training model: batched anchors must equal one-anchor forwards (the serving shape)."""

import torch

from myron.dflash2.model import D2Config, DFlash2
from myron.dflash2.train import nucleus, serve_dist


def tiny():
    torch.manual_seed(0)
    cfg = D2Config(hidden=64, layers=2, heads=4, kv_heads=2, head_dim=16, inter=96, vocab=50,
                   rank=8, top_k=4, conv_group=16, window=6)
    m = DFlash2(cfg).double().eval()
    for p in m.parameters():
        p.data.normal_(0, 0.2)
    return cfg, m


def test_batched_anchors_match_single_anchor_forwards():
    cfg, m = tiny()
    ctx = m.context(torch.randn(20, 5 * 64, dtype=torch.double))
    emb = torch.randn(3, cfg.block, 64, dtype=torch.double)
    anchors = torch.tensor([4, 10, 15])
    batched = m(ctx, emb, anchors)
    for i, a in enumerate(anchors.tolist()):
        # serving sees only the context rows before the anchor
        one = m(ctx[:a], emb[i:i + 1], torch.tensor([a]))
        assert torch.allclose(batched[i], one[0], atol=1e-10)


def test_window_limits_old_context():
    cfg, m = tiny()
    ctx = m.context(torch.randn(20, 5 * 64, dtype=torch.double))
    emb = torch.randn(1, cfg.block, 64, dtype=torch.double)
    a = torch.tensor([15])
    full = m(ctx, emb, a)
    # rows older than the window from every block query are invisible
    lo = 15 + cfg.block - 1 - cfg.window + 1
    ctx2 = ctx.clone()
    ctx2[: max(lo - cfg.block, 0)] = 0.0
    assert torch.allclose(full, m(ctx2, emb, a), atol=1e-10)


def test_serve_dist_is_topk_topp():
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0, 0.0]])
    ids, p = serve_dist(logits, 1.0, 0.8, 3)
    assert ids.tolist() == [[0, 1, 2]]
    assert abs(float(p.sum()) - 1.0) < 1e-6 and float(p[0, 2]) == 0.0
    q = nucleus(torch.tensor([[0.5, 0.3, 0.2]]), 0.7)
    assert torch.allclose(q, torch.tensor([[0.625, 0.375, 0.0]]))


def test_cropped_context_matches_full():
    cfg, m = tiny()
    ctx = m.context(torch.randn(30, 5 * 64, dtype=torch.double))
    emb = torch.randn(2, cfg.block, 64, dtype=torch.double)
    a = torch.tensor([20, 26])
    c0 = 20 - cfg.window
    assert torch.allclose(m(ctx, emb, a), m(ctx[c0:], emb, a, c0), atol=1e-10)
