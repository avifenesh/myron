"""The fused LoRA path (delta accumulated into the base output inside the GEMM) against the unfused formula."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from myron.adapters.lora import LoRALinear


def _module(d_in=24, d_out=40, rank=4, bias=True, dtype=torch.float32, device="cpu", seed=0):
    torch.manual_seed(seed)
    m = LoRALinear(nn.Linear(d_in, d_out, bias=bias), rank=rank, alpha=8.0).to(device)
    m.base.to(dtype)
    with torch.no_grad():
        m.lora_b.normal_(0.0, 0.2)
    return m


def _unfused(m: LoRALinear, x: torch.Tensor) -> torch.Tensor:
    base_out = m.base(x)
    x_d = m.drop(x)
    delta = F.linear(F.linear(x_d, m.lora_a.to(x_d.dtype)), m.lora_b.to(x_d.dtype)) * m.scaling
    return base_out + delta.to(base_out.dtype)


def _grads(fn, m, x):
    x = x.detach().clone().requires_grad_(True)
    out = fn(m, x)
    g = torch.randn_like(out, generator=torch.Generator(device=out.device).manual_seed(7))
    (out * g).sum().backward()
    res = (out.detach().clone(), x.grad.clone(), m.lora_a.grad.clone(), m.lora_b.grad.clone())
    m.lora_a.grad = None
    m.lora_b.grad = None
    return res


@pytest.mark.parametrize("bias", [True, False])
def test_fused_matches_unfused_fp32(bias):
    m = _module(bias=bias)
    x = torch.randn(3, 5, 24)
    fused = _grads(lambda mod, inp: mod(inp), m, x)
    ref = _grads(_unfused, m, x)
    for a, b in zip(fused, ref):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    assert fused[2].dtype == torch.float32 and fused[3].dtype == torch.float32


def test_fused_no_grad_and_checkpoint_match():
    m = _module()
    x = torch.randn(2, 7, 24)
    with torch.no_grad():
        torch.testing.assert_close(m(x), _unfused(m, x), rtol=1e-5, atol=1e-6)
    fused = _grads(lambda mod, inp: checkpoint(mod, inp, use_reentrant=False), m, x)
    ref = _grads(_unfused, m, x)
    for a, b in zip(fused, ref):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_fused_with_dropout_uses_the_same_dropped_input():
    m = _module()
    m.drop = nn.Dropout(0.3)
    m.train()
    x = torch.randn(4, 24)
    torch.manual_seed(5)
    fused = _grads(lambda mod, inp: mod(inp), m, x)
    torch.manual_seed(5)
    ref = _grads(_unfused, m, x)
    for a, b in zip(fused, ref):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bf16 GEMM path needs CUDA")
def test_fused_bf16_is_at_least_as_accurate_as_unfused():
    m = _module(d_in=512, d_out=1024, rank=16, dtype=torch.bfloat16, device="cuda")
    x = torch.randn(8, 64, 512, device="cuda", dtype=torch.bfloat16)
    fused = _grads(lambda mod, inp: mod(inp), m, x)
    ref = _grads(_unfused, m, x)
    m64 = _module(d_in=512, d_out=1024, rank=16, dtype=torch.float64, device="cuda")
    m64.load_state_dict({k: v.double() for k, v in m.state_dict().items()})
    m64.lora_a.data = m64.lora_a.data.double()
    m64.lora_b.data = m64.lora_b.data.double()
    exact = _grads(_unfused, m64, x.double())

    def err(a, b):
        return float((a.double() - b).norm() / b.norm())

    for f, r, e in zip(fused, ref, exact):
        assert err(f, e) <= err(r, e) * 1.05 + 1e-4, (err(f, e), err(r, e))
