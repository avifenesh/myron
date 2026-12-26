"""Tether trainer: exact resume state round trip and token-weighted gradient accumulation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from myron.tether import train as tt


class _Cfg:
    def save_pretrained(self, out_dir):
        (Path(out_dir) / "config.json").write_text("{}")


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 3)
        self.config = _Cfg()

    def forward(self, x):
        return self.lin(x)

    def export_inference_state_dict(self):
        return {k: v.detach().to(torch.bfloat16).contiguous() for k, v in self.state_dict().items()}


def _make(seed: int = 0):
    torch.manual_seed(seed)
    m = _Tiny()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2, betas=(0.9, 0.95))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0 / (1 + s))
    return m, opt, sch


def _step(m, opt, sch, i):
    g = torch.Generator().manual_seed(100 + i)
    x = torch.randn(5, 4, generator=g)
    y = torch.randn(5, 3, generator=g)
    opt.zero_grad(set_to_none=True)
    F.mse_loss(m(x), y).backward()
    opt.step()
    sch.step()


SIG = {"dp_world_size": 1, "batch_size": 2, "grad_accum": 3}


def test_train_state_round_trip_continues_bit_exact(tmp_path):
    ref, ref_opt, ref_sch = _make()
    for i in range(3):
        _step(ref, ref_opt, ref_sch, i)
    st = tt.build_tether_train_state(
        ref, ref_opt, ref_sch, global_step=3, epoch=1, next_batch=7, signature=SIG, extra={"best_exp_tok": 2.5}
    )
    tt.save_tether_checkpoint(ref, tmp_path / "latest", 3, {"x": 1}, train_state=st)
    for i in range(3, 6):
        _step(ref, ref_opt, ref_sch, i)

    m, opt, sch = _make(seed=123)  # different init: everything must come from the checkpoint
    got = tt.load_tether_train_state(tmp_path / "latest", m, opt, sch, signature=SIG)
    assert got == {"global_step": 3, "epoch": 1, "next_batch": 7, "extra": {"best_exp_tok": 2.5}}
    assert sch.last_epoch == 3
    for i in range(3, 6):
        _step(m, opt, sch, i)
    for (k, a), (_, b) in zip(ref.state_dict().items(), m.state_dict().items()):
        torch.testing.assert_close(a, b, rtol=0, atol=0, msg=k)


def test_train_state_refuses_changed_settings_and_mismatched_step(tmp_path):
    m, opt, sch = _make()
    _step(m, opt, sch, 0)
    st = tt.build_tether_train_state(m, opt, sch, global_step=1, epoch=0, next_batch=1, signature=SIG)
    tt.save_tether_checkpoint(m, tmp_path / "c", 1, None, train_state=st)
    with pytest.raises(ValueError, match="settings changed"):
        tt.load_tether_train_state(tmp_path / "c", m, opt, sch, signature={**SIG, "grad_accum": 4})
    meta = tmp_path / "c" / "training_meta.json"
    meta.write_text(json.dumps({"step": 2}))
    with pytest.raises(ValueError, match="step"):
        tt.load_tether_train_state(tmp_path / "c", m, opt, sch, signature=SIG)
    with pytest.raises(ValueError):
        tt.save_tether_checkpoint(m, tmp_path / "d", 5, None, train_state=st)


def test_weights_only_checkpoint_reports_no_train_state(tmp_path):
    m, opt, sch = _make()
    tt.save_tether_checkpoint(m, tmp_path / "w", 0)
    assert tt.load_tether_train_state(tmp_path / "w", m, opt, sch, signature=SIG) is None


def _micro_batches():
    g = torch.Generator().manual_seed(7)
    return [(torch.randn(n, 4, generator=g), torch.randint(0, 3, (n,), generator=g)) for n in (2, 5, 13)]


def test_token_weighted_accumulation_equals_one_big_batch():
    torch.manual_seed(0)
    model = nn.Linear(4, 3)
    mbs = _micro_batches()

    model.zero_grad()
    xs = torch.cat([x for x, _ in mbs])
    ys = torch.cat([y for _, y in mbs])
    F.cross_entropy(model(xs), ys).backward()
    ref = [p.grad.clone() for p in model.parameters()]

    model.zero_grad()
    n_tot = 0.0
    for x, y in mbs:
        n = float(y.numel())
        n_tot += n
        (F.cross_entropy(model(x), y) * n).backward()  # per-micro-batch MEAN loss, weighted by its count
    assert tt.scale_accumulated_grads(model.parameters(), n_tot, world_size=1)
    for a, b in zip(model.parameters(), ref):
        torch.testing.assert_close(a.grad, b, rtol=1e-6, atol=1e-7)

    # The previous rule (mean_i / G) weights the 2-token micro-batch like the 13-token one.
    model.zero_grad()
    for x, y in mbs:
        (F.cross_entropy(model(x), y) / len(mbs)).backward()
    assert not all(torch.allclose(p.grad, r, atol=1e-6) for p, r in zip(model.parameters(), ref))


def test_token_weighted_accumulation_across_ranks():
    torch.manual_seed(0)
    world = 2
    base = nn.Linear(4, 3)
    mbs = _micro_batches()
    shards = [mbs[:1], mbs[1:]]  # rank 0: 2 tokens, rank 1: 18 tokens
    n_global = float(sum(y.numel() for _, y in mbs))

    ref_m = nn.Linear(4, 3)
    ref_m.load_state_dict(base.state_dict())
    F.cross_entropy(ref_m(torch.cat([x for x, _ in mbs])), torch.cat([y for _, y in mbs])).backward()

    rank_grads = []
    for shard in shards:
        m = nn.Linear(4, 3)
        m.load_state_dict(base.state_dict())
        for x, y in shard:
            (F.cross_entropy(m(x), y) * float(y.numel())).backward()
        assert tt.scale_accumulated_grads(m.parameters(), n_global, world_size=world)
        rank_grads.append([p.grad for p in m.parameters()])
    # DP sync: all-reduce sum then 1/world.
    synced = [sum(gs) / world for gs in zip(*rank_grads)]
    for g, p in zip(synced, ref_m.parameters()):
        torch.testing.assert_close(g, p.grad, rtol=1e-6, atol=1e-7)


def test_zero_items_window_skips_update():
    m = nn.Linear(2, 2)
    m(torch.ones(1, 2)).sum().backward()
    before = [p.grad.clone() for p in m.parameters()]
    assert tt.scale_accumulated_grads(m.parameters(), 0.0, world_size=1) is False
    for p, b in zip(m.parameters(), before):
        assert torch.equal(p.grad, b)
