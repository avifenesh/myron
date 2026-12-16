"""Selected log probabilities, cancellation, tied maxima and MTP opt-in."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from myron.backends.torch_cuda.kernels.selected_logprobs import selected_logprobs
from myron.recipes.routed_mtp import RoutedAuthorMTP


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_portable_extreme_ties_strided_and_empty(dtype):
    z = torch.zeros(3, 4103 * 2, dtype=dtype)[:, ::2]
    z[1, 2047] = z[1, 2048] = z[1, -1] = 1000
    z[2, 4096] = 15.0
    t = torch.tensor([0, 22, 2048, 19, 4096, 817])[::2]
    for backend in ("auto", "torch"):
        lp, first = selected_logprobs(z, t, backend=backend)
        ref = F.log_softmax(z.double(), 1)[torch.arange(3), t]
        torch.testing.assert_close(lp.double(), ref, atol=1e-6, rtol=1e-6)
        assert lp.dtype == torch.float32 and first.tolist() == [0, 2047, 4096]
    assert all(r.shape == (0,) for r in selected_logprobs(z[:0], t[:0]))


def test_reject_invalid_and_grad_inputs():
    z = torch.randn(4, 32)
    t = torch.arange(4)
    for scores, targets in [(z[:, :0], t), (z, t.float()), (z.requires_grad_(), t), (z.detach(), t[:-1])]:
        with pytest.raises(ValueError, match="inference"):
            selected_logprobs(scores, targets)
    with pytest.raises(ValueError, match="backend"):
        selected_logprobs(z.detach(), t, backend="unknown")
    with pytest.raises(RuntimeError, match="CUDA"):
        selected_logprobs(z.detach(), t, backend="triton")
    with pytest.raises(RuntimeError):
        selected_logprobs(z.detach(), t + 32)


def test_recipe_preserves_gradient_path(monkeypatch):
    torch.manual_seed(42)
    obj = SimpleNamespace(lm_head=nn.Linear(16, 257, bias=True), vocab_tile_tokens=7, fused_accept_stats=False)
    hidden = torch.randn(4, 13, 16, requires_grad=True)
    targets = torch.randint(0, 257, (4, 13))
    fn = RoutedAuthorMTP._tiled_token_stats
    with torch.no_grad():
        baseline = fn(obj, hidden, targets, need_accept_stats=True)
        obj.fused_accept_stats = True
        actual = fn(obj, hidden, targets, need_accept_stats=True)
    for x, y in zip(baseline, actual, strict=True):
        torch.testing.assert_close(x, y, atol=2e-6, rtol=1e-6)

    def forbidden(*args):
        raise AssertionError("inference-only")

    monkeypatch.setattr("myron.backends.torch_cuda.kernels.selected_logprobs.selected_logprobs", forbidden)
    loss = fn(obj, hidden, targets, need_accept_stats=True)[0].mean()
    loss.backward()
    assert hidden.grad is not None and hidden.grad.isfinite().all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernel")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_triton_tail_ties_and_auto(dtype):
    pytest.importorskip("triton")
    if torch.version.cuda is None or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Requires supported CUDA device")
    torch.manual_seed(76)
    a = torch.randn(65, 32769, device="cuda", dtype=dtype)
    a[0].zero_()
    a[1, 2047] = a[1, 2048] = a[1, -1] = 1000
    a[2, 0] = a[2, -1] = 17.0
    t = torch.randint(0, 32769, (130,), device="cuda")[::2]
    t[1] = 2048
    ref, ix = selected_logprobs(a, t, backend="torch")
    for backend in ("auto", "triton"):
        for block in (1024, 2048, 4096):
            p, i = selected_logprobs(a, t, block, backend=backend)
            assert torch.equal(ix, i)
            torch.testing.assert_close(p, ref, atol=4e-6, rtol=1e-6)
