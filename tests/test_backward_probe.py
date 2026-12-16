"""Single-batch parity, gradient ownership and isolation checks."""

import copy
import random
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn

from myron.backends.torch_cuda.backward_probe import probe_backward
from myron.backends.torch_cuda.runner import TorchTrainState


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(4, 4)
        self.norm = nn.BatchNorm1d(4)
        self.last = nn.Linear(4, 4)
        self.last.weight = self.first.weight
        self.mask = nn.Dropout(0.25)
        self.frozen = nn.Linear(4, 4).requires_grad_(False).eval()
        self.spare = nn.Parameter(torch.ones(1))
        self.register_buffer("visits", torch.zeros(1), persistent=False)
        self.register_buffer("alias", self.visits)

    def forward(self, x):
        assert self.alias is self.visits
        self.visits.add_(1)
        return self.last(self.mask(self.norm(self.first(self.frozen(x)))))


class Step:
    def forward_and_loss(self, state, batch):
        assert state.optimizer is None
        y = state.model(batch)
        return y.square().mean(), {"count": len(y)}


def recipe(fn):
    return SimpleNamespace(forward_and_loss=fn)


@pytest.mark.parametrize("accum", [1, 3])
def test_matches_backward_without_setup_or_persistence(accum, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    def forbidden(*a, **kw):
        raise AssertionError("storage or optimizer invoked")

    monkeypatch.setattr(torch, "save", forbidden)
    monkeypatch.setattr(torch.optim.Optimizer, "__init__", forbidden)
    torch.manual_seed(821)
    state = TorchTrainState(Net())
    other = TorchTrainState(copy.deepcopy(state.model))
    x = torch.randn(5, 4, requires_grad=True)
    state.model.first.weight.grad = torch.full_like(state.model.first.weight, 17.0)
    grad = state.model.first.weight.grad
    modes = [m.training for m in state.model.modules()]
    buffers = dict(state.model.named_buffers())
    originals = {k: b.clone() for k, b in buffers.items()}
    start = torch.get_rng_state()
    raw, _ = Step().forward_and_loss(other, x.detach())
    (raw / float(accum)).backward()
    torch.set_rng_state(start)
    with torch.no_grad():
        got = probe_backward(Step(), state, x, grad_accum=accum)
    assert got.loss == raw.item() and got.metrics == {"count": 5.0}
    assert got.grad_accum == accum and got.unused == ("spare",)
    assert got.cuda_peak_bytes is None and got.cuda_baseline_bytes is None
    ref = {k: p.grad for k, p in other.model.named_parameters() if p.grad is not None}
    assert ref.keys() == got.gradients.keys()
    for key, expected in ref.items():
        assert torch.equal(got.gradients[key], expected)
        assert not got.gradients[key].requires_grad
    assert torch.equal(start, torch.get_rng_state())
    assert x.grad is None
    assert state.model.first.weight.grad is grad and torch.all(grad == 17)
    assert all(
        p.grad is None
        for p in state.model.parameters()
        if p is not state.model.first.weight
    )
    assert [m.training for m in state.model.modules()] == modes
    for k, buf in state.model.named_buffers():
        assert buf is buffers[k] and torch.equal(buf, originals[k])
    assert state.model.visits is state.model.alias
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure", ["forward", "backward", "early", "late"])
def test_restores_gradients_modes_rng_and_buffers_on_error(failure):
    state = TorchTrainState(Net())
    weight = state.model.first.weight
    grad = weight.grad = torch.ones_like(weight)
    original = state.model.visits
    x = torch.randn(6, 4)
    random_state = random.getstate()
    np_state = np.random.get_state()
    rng = torch.get_rng_state()

    class Fail(torch.autograd.Function):
        @staticmethod
        def forward(ctx, t):
            return t

        @staticmethod
        def backward(ctx, g):
            raise RuntimeError("bad backward")

    def part(s, b):
        random.random()
        np.random.random()
        out = s.model(b).sum()
        s.model.eval()
        if failure == "forward":
            raise RuntimeError("bad forward")
        if failure == "backward":
            return Fail.apply(out), {}
        if failure == "early":
            out.backward()
            return out, {}
        return out, {"risk": float("inf")}

    with pytest.raises(
        (ValueError, RuntimeError),
        match={
            "forward": "bad forward",
            "backward": "bad backward",
            "early": "gradient",
            "late": "metric",
        }[failure],
    ):
        probe_backward(recipe(part), state, x)
    assert (
        state.model.training
        and state.model.norm.training
        and not state.model.frozen.training
    )
    assert (
        state.model.visits is original
        and original.item() == 0
        and state.model.alias is original
    )
    assert state.model.norm.num_batches_tracked == 0
    assert weight.grad is grad and torch.all(grad == 1)
    assert all(p.grad is None for p in state.model.parameters() if p is not weight)
    assert torch.equal(rng, torch.get_rng_state()) and random_state == random.getstate()
    assert np_state[0] == np.random.get_state()[0] and np.array_equal(
        np_state[1], np.random.get_state()[1]
    )
    assert np_state[2:] == np.random.get_state()[2:]


def test_explicit_rng_consumption_and_supplied_state():
    state = TorchTrainState(nn.Linear(2, 1).eval(), extra={"factor": 2.0})
    x = torch.randn(4, 2)

    def forward(s, b):
        assert s is state and not s.model.training
        return (s.model(b) * s.extra["factor"]).sum() * torch.rand(()), {}

    before = torch.get_rng_state()
    got = probe_backward(recipe(forward), state, x, preserve_rng=False)
    assert not torch.equal(before, torch.get_rng_state())
    assert got.unused == () and all(p.grad is None for p in state.model.parameters())


@pytest.mark.parametrize("bad", [0, -1, True, 1.0, "1", None])
def test_rejects_bad_accum_before_call(bad):
    with pytest.raises(ValueError, match="grad_accum"):
        probe_backward(None, TorchTrainState(nn.Linear(2, 1)), None, grad_accum=bad)


@pytest.mark.parametrize("key", ["preserve_rng", "measure_cuda_peak"])
def test_flags_are_strict(key):
    with pytest.raises(ValueError, match=key):
        probe_backward(None, TorchTrainState(nn.Linear(2, 1)), None, **{key: 1})


def test_requires_isolated_model_only_state():
    m = nn.Linear(2, 1)
    with pytest.raises(ValueError, match="optimizer"):
        probe_backward(None, TorchTrainState(m, object()), None)
    with pytest.raises(ValueError, match="trainable"):
        probe_backward(None, TorchTrainState(m.requires_grad_(False)), None)
    with pytest.raises(ValueError, match="device"):
        probe_backward(None, TorchTrainState(nn.Linear(2, 1, device="meta")), None)
    with torch.inference_mode(), pytest.raises(ValueError, match="inference"):
        probe_backward(None, TorchTrainState(m), None)


@pytest.mark.parametrize(
    "bad",
    [
        "vector",
        "detached",
        "python",
        "nan",
        "inf",
        "complex",
        "unused",
        "gradient",
        "metric",
        "metrics",
    ],
)
def test_validates_outputs_and_derivatives(bad):
    state = TorchTrainState(nn.Linear(2, 1, bias=False))

    def broken(s, x):
        out = s.model(x).sum()
        if bad == "vector":
            return out.reshape(1), {}
        if bad == "detached":
            return out.detach(), {}
        if bad == "python":
            return 1.0, {}
        if bad == "complex":
            return out.to(torch.complex64), {}
        if bad in ("nan", "inf"):
            return out + float(bad), {}
        if bad == "unused":
            return torch.tensor(0.0, requires_grad=True), {}
        if bad == "gradient":
            return (out * 0).sqrt(), {}
        if bad == "metric":
            return out, {0: 0.0}
        return out, None

    error = TypeError if bad in ("metric", "metrics") else ValueError
    with pytest.raises(error):
        probe_backward(recipe(broken), state, torch.ones(1, 2))
    assert state.model.weight.grad is None


def test_sparse_embedding_and_mixed_frozen_parameters():
    m = nn.Embedding(9, 4, sparse=True)
    x = torch.tensor([3, 4, 3])
    r = probe_backward(
        recipe(lambda s, b: (s.model(b).sum(), {})), TorchTrainState(m), x
    )
    assert r.gradients["weight"].is_sparse
    expected = torch.zeros_like(m.weight)
    expected[3] = 2
    expected[4] = 1
    assert torch.equal(r.gradients["weight"].to_dense(), expected)
    assert m.weight.grad is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA probe")
@pytest.mark.parametrize("peak", [True, False])
def test_cuda_peak_rng_and_values(peak):
    # Moving an already tied buffer with Module.cuda() can allocate once per name.
    with torch.device("cuda"):
        state = TorchTrainState(Net())
    visits = state.model.visits
    weight = state.model.first.weight
    assert state.model.alias is visits and state.model.last.weight is weight
    x = torch.randn(5, 4, device="cuda")
    rng = torch.cuda.get_rng_state()
    cpu = torch.get_rng_state()
    got = probe_backward(Step(), state, x, measure_cuda_peak=peak)
    assert state.model.visits is state.model.alias is visits
    assert state.model.last.weight is state.model.first.weight is weight
    assert torch.equal(torch.cuda.get_rng_state(), rng) and torch.equal(
        torch.get_rng_state(), cpu
    )
    if peak:
        assert got.cuda_peak_bytes > got.cuda_baseline_bytes > 0
    else:
        assert got.cuda_peak_bytes is got.cuda_baseline_bytes is None
    loss, _ = Step().forward_and_loss(state, x)
    loss.backward()
    assert got.loss == float(loss.detach())
    for k, p in state.model.named_parameters():
        if p.grad is not None:
            assert torch.equal(got.gradients[k], p.grad)


def test_success_restores_mixed_modes_and_buffer_versions():
    model = Net()
    model.mask.eval()
    flags = tuple(m.training for m in model.modules())
    previous = [(v, v._version) for v in model.buffers()]

    def forward(state, x):
        state.model.train()
        out = state.model(x)
        state.model.eval()
        return out.sum(), {"mean": out.mean()}

    result = probe_backward(recipe(forward), TorchTrainState(model), torch.ones(5, 4))
    assert isinstance(result.metrics["mean"], float)
    assert tuple(m.training for m in model.modules()) == flags
    for (buf, version), actual in zip(previous, model.buffers(), strict=True):
        assert actual is buf and actual._version == version


def test_detects_parameter_writes():
    state = TorchTrainState(nn.Linear(2, 1))

    def bad(s, x):
        with torch.no_grad():
            s.model.weight.mul_(1)
        return s.model(x).sum(), {}

    with pytest.raises(ValueError, match="changed model parameters"):
        probe_backward(recipe(bad), state, torch.ones(1, 2))
    assert all(p.grad is None for p in state.model.parameters())


def test_two_calls_are_independent_and_preserve_accumulation():
    state = TorchTrainState(nn.Linear(3, 1))
    g = state.model.weight.grad = torch.zeros_like(state.model.weight)
    forward = recipe(lambda s, x: (s.model(x).sum(), {}))
    one = probe_backward(forward, state, torch.ones(2, 3))
    two = probe_backward(forward, state, torch.full((2, 3), 2.0))
    assert torch.equal(one.gradients["weight"] * 2, two.gradients["weight"])
    one.gradients["weight"].zero_()
    assert torch.all(two.gradients["weight"] == 4)
    assert state.model.weight.grad is g and not g.count_nonzero()


def test_distributed_guard_fires_before_recipe(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    with pytest.raises(ValueError, match="Distributed"):
        probe_backward(None, TorchTrainState(nn.Linear(1, 1)), None)


def test_no_allocator_reset_without_consent(monkeypatch):
    def forbidden(*a, **kw):
        raise AssertionError("unexpected reset")

    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", forbidden)
    out = probe_backward(
        Step(), TorchTrainState(Net()), torch.randn(3, 4), measure_cuda_peak=True
    )
    assert out.cuda_peak_bytes is out.cuda_baseline_bytes is None


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA probe"
            ),
        ),
    ],
)
def test_gradient_extremes_and_empty_parameters(device, monkeypatch):
    model = nn.Module()
    model.empty = nn.Parameter(torch.empty(0, device=device))
    model.x = nn.Parameter(torch.zeros(65543, device=device))
    state = TorchTrainState(model)
    empty_only = recipe(lambda s, _: (s.model.empty.sum(), {}))
    out = probe_backward(empty_only, state, None)
    assert out.unused == ("x",) and out.gradients["empty"].numel() == 0

    def loss(s, v):
        # The forward value stays finite even for invalid derivatives.
        y = s.model.x + 0

        def replace(g):
            result = g.clone()
            result[65536] = v
            return result

        y.register_hook(replace)
        return y.sum() + s.model.empty.sum(), {}

    for fallback in (False, True):
        if fallback:
            monkeypatch.delattr(nn.utils, "get_total_norm", raising=False)
        limit = torch.finfo(model.x.dtype).max
        out = probe_backward(recipe(loss), state, -limit)
        assert out.gradients["x"][65536].item() == -limit
        for invalid in (float("nan"), float("inf"), -float("inf")):
            with pytest.raises(ValueError, match="Nonfinite gradient"):
                probe_backward(recipe(loss), state, invalid)
            assert model.x.grad is model.empty.grad is None
