"""Numerical tests for the optional CUDA autograd path."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
    pytest.skip("BF16 CUDA device required", allow_module_level=True)

from drinkme.affine.weights import Packed, Routed


def reference(module):
    # Independent row-major unpack and coefficient order, including odd nibbles.
    weight = module.codes
    if module.bits == 4:
        weight = torch.stack((weight & 15, weight >> 4), -1).flatten(-2)
    scale, bias = module.grid.float().unbind(-1)
    groups = weight.unflatten(-1, (-1, module.group)).float()
    return (groups * scale.unsqueeze(-1) + bias.unsqueeze(-1)).flatten(-2).bfloat16()


@pytest.mark.parametrize("bits,group", [(4, 64), (8, 16), (8, 64)])
def test_frozen_dense_gradient_and_grid(bits, group):
    torch.manual_seed(27)
    w = torch.randn(1024, 512, dtype=torch.bfloat16, device="cuda") * .02
    w[:2] = 0
    w[2] = -.003
    layer = Packed.pack(w, bits, group)
    ref = reference(layer)
    def error(decoded):
        return (decoded.float() - w.float()).unflatten(-1, (-1, group)).square().sum(-1)
    assert torch.all(error(ref) <= error(reference(Packed.pack(w, bits, group, refit=0))) + 1.e-12)
    x = torch.randn(2, 33, 512, dtype=w.dtype, device=w.device, requires_grad=True)
    y = layer(x)
    dy = torch.randn_like(y)
    y.backward(dy)
    assert torch.equal(y, torch.nn.functional.linear(x, ref))
    assert torch.equal(x.grad, dy @ ref)
    assert not any(t.requires_grad for t in layer.parameters())


@pytest.mark.parametrize("bits,group", [(4, 128), (8, 64)])
@pytest.mark.parametrize("tokens", [1, 513, 1031])
def test_expert_forward_backward_and_score_gradient(bits, group, tokens):
    torch.manual_seed(35)
    # One empty expert at each end, one in the middle. The busiest
    # expert spans many tiles. Every input contributes on eight routes.
    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")
    up = Packed.pack(rand(12, 256, 256) * .05, bits, group)
    down = Packed.pack(rand(12, 256, 128) * .05, bits, group)
    z = rand(tokens, 12)
    z[:, [0, 4, 11]] = -torch.inf
    scores, ids = z.float().softmax(-1).topk(8)
    scores = scores.bfloat16().requires_grad_()
    x = rand(tokens, 256)
    if tokens == 513:
        x = x.float() + .0001
    x.requires_grad_()
    y = Routed(up, down)(x, ids, scores)
    dy = rand(*y.shape)
    dx, ds = torch.autograd.grad(y, (x, scores), dy)
    gu, d = reference(up), reference(down)
    outs = torch.empty((tokens, 8, 256), device=x.device, dtype=torch.bfloat16)
    inputs = x.bfloat16()
    for i in range(12):
        rows, choices = torch.where(ids == i)
        gate, value = torch.nn.functional.linear(inputs[rows], gu[i]).chunk(2, -1)
        outs[rows, choices] = torch.nn.functional.linear(torch.nn.functional.silu(gate) * value, d[i])
    expected = (outs * scores.unsqueeze(-1)).sum(1).to(x.dtype)
    assert y.dtype == expected.dtype
    ex, es = torch.autograd.grad(expected, (x, scores), dy)
    for actual, want in [(y, expected), (dx, ex), (ds, es)]:
        assert actual.isfinite().all() and want.norm() > 0
        # cuBLAS and grouped MMA differ in reduction order. In particular dX
        # sums BF16 contributions from multiple experts in an atomic gather.
        assert (actual.float() - want.float()).norm() / want.float().norm() < .012
