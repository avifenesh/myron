"""Parallel per-tensor digests must give exactly the serial identity."""

import pytest
import torch
from torch import nn

from myron.backends.torch_cuda import partial_resume as pr


def _model() -> nn.Module:
    torch.manual_seed(0)
    m = nn.Module()
    m.a = nn.Linear(256, 512)
    m.b = nn.Linear(512, 256, bias=False)
    m.b.weight = nn.Parameter(torch.randn(256, 512).t().contiguous().t().t())  # non-contiguous view
    m.c = nn.Embedding(4096, 128).to(torch.bfloat16)
    m.tied = nn.Linear(128, 4096, bias=False).to(torch.bfloat16)
    m.tied.weight = m.c.weight
    m.big = nn.Parameter(torch.randn(3, 1 << 20), requires_grad=False)  # spans several 16 MiB blocks
    m.register_buffer("steps", torch.arange(7))
    m.head = nn.Linear(128, 18)
    for p in (m.a.weight, m.a.bias, m.b.weight, m.c.weight):
        p.requires_grad_(False)
    return m


@pytest.mark.parametrize("trainable_only", [True, False])
def test_parallel_identity_matches_serial(monkeypatch, trainable_only):
    model = _model()
    monkeypatch.setenv("MYRON_HASH_WORKERS", "1")
    serial = pr.PartialResume.capture(model, trainable_only)
    monkeypatch.setenv("MYRON_HASH_WORKERS", "6")
    parallel = pr.PartialResume.capture(model, trainable_only)
    assert parallel.identity == serial.identity
    parallel.check_live(model)


def test_parallel_detects_a_changed_frozen_tensor(monkeypatch):
    model = _model()
    monkeypatch.setenv("MYRON_HASH_WORKERS", "4")
    before = pr.PartialResume.capture(model, True)
    with torch.no_grad():
        model.big[2, -1] += 1.0
    with pytest.raises(ValueError, match="Frozen parameters"):
        before.check_live(model)


def test_parallel_reports_nonfinite_frozen_tensor(monkeypatch):
    model = _model()
    with torch.no_grad():
        model.big[1, 5] = float("nan")
    monkeypatch.setenv("MYRON_HASH_WORKERS", "4")
    with pytest.raises(ValueError, match="Nonfinite checkpoint tensor: big"):
        pr.PartialResume.capture(model, True)


def test_hash_workers_rejects_zero(monkeypatch):
    monkeypatch.setenv("MYRON_HASH_WORKERS", "0")
    with pytest.raises(ValueError):
        pr._hash_workers()
