import pytest

from drinkme.doors import DOORS, MODELS
from drinkme.solver import RecursiveQuantSolver


def test_small_door_solve():
    model = MODELS["inkling2-small"]
    assert model.total_routed_params == 587_068_342_272
    assert model.total_routed_experts == 18_432
    from dataclasses import replace

    door = replace(DOORS["4x-pro6000-tp4"], expert_granularity="per_layer_2d", verify_tokens=1,
                   kv_pool_gib_per_rank=1., context_tokens=1024)
    solved = RecursiveQuantSolver(door, model).solve(max_rounds=1)
    assert solved.recommended and solved.recommended[1].feasible
    assert all(len(set(ks)) == 1 for ks in solved.recommended[0].per_layer_k.values())


@pytest.mark.parametrize("activation,limit", [("inkling2", 0.), ("silu", 2.), ("silu", 0.)])
def test_swiglu_jacobian(activation, limit):
    torch = pytest.importorskip("torch")
    from drinkme.sauce_encoder import swiglu

    g = torch.linspace(-15, 15, 81, dtype=torch.double, requires_grad=True)
    u = torch.linspace(-90, 90, 81, dtype=torch.double, requires_grad=True)
    if activation == "inkling2":
        ref = (4 * (g/4).tanh()) * g.sigmoid() * (25 * (u/25).tanh())
    elif limit:
        ref = torch.nn.functional.silu(g.clamp(max=limit)) * u.clamp(-limit, limit)
    else:
        ref = torch.nn.functional.silu(g) * u
    a, dg, du = swiglu(g, u, limit, activation, jacobian=True)
    torch.testing.assert_close(a, ref)
    torch.testing.assert_close((dg, du), torch.autograd.grad(ref.sum(), (g, u)))


def test_batched_refit_matches_independent_systems():
    torch = pytest.importorskip("torch")
    from drinkme.sauce_encoder import refit_cross_w2, refit_two_sided

    rng = torch.Generator().manual_seed(219)
    w = torch.randn(3, 24, 9, generator=rng)
    q = w + torch.randn(w.shape, generator=rng) * .05
    eye = torch.eye(24)
    h = w @ w.mT + eye
    out = w.mT @ w + torch.eye(9)
    for fn, other in [(refit_two_sided, out), (refit_cross_w2, h + .05 * eye)]:
        args = (w, q, h, other, torch.ones(3, 24), torch.ones(3, 9))
        expected = [fn(*(a[i] for a in args)) for i in range(len(w))]
        for actual, ref in zip(fn(*args), zip(*expected, strict=True), strict=True):
            torch.testing.assert_close(actual, torch.stack(ref), rtol=.001, atol=.0001)


def test_separable_wavefront_against_two_sided_reference():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    pytest.importorskip("exllamav3")
    from drinkme.sauce_encoder import ldlq_2hess_pair_nosync
    from drinkme.sauce_wavefront import wavefront

    rng = torch.Generator(device="cuda").manual_seed(15)
    w = torch.randn(2, 256, 128, device="cuda", generator=rng)
    lk, ln = [(torch.randn(2, d, d, device="cuda", generator=rng) * .005).tril(-16)
              for d in (256, 128)]
    qa = dict(K=4, devices=[0], device_ratios=None, mul1=True)
    a, ia, b, ib = ldlq_2hess_pair_nosync(w[0], lk[0], ln[0], w[1], lk[1], ln[1], qa)
    z, enc = wavefront(w, lk, ln, qa)
    torch.testing.assert_close(z, torch.stack([a, b]))
    assert torch.equal(enc, torch.stack([ia, ib]))
