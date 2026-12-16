"""FP32 updates with the same BF16 forward, accumulated derivative and export."""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest
import torch
from torch import nn

from myron.backends.torch_cuda.master_weights import Fp32Master
from myron.backends.torch_cuda.runner import CudaEngineRunner, TorchTrainState
from myron.protocol import ParityReport, RunConfig, SliceMetric


class TwoViews(nn.Module):
    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.shared = nn.Linear(8, 8)
        self.norm = nn.LayerNorm(8)
        self.other = nn.Linear(8, 8, bias=False)
        self.other.weight = self.shared.weight
        self.drop = nn.Dropout(dropout)
        self.readout = nn.Linear(8, 5, bias=False).requires_grad_(False)
        self.register_buffer("control", torch.arange(8))
        self.register_buffer("offset", torch.zeros(5))

    def forward(self, x, *, other):
        assert self.shared.weight is self.other.weight
        assert self.shared.weight.dtype == self.norm.bias.dtype == torch.bfloat16
        left = self.norm(self.drop(self.shared(x)))
        right = self.norm(self.drop(self.other(other)))
        return self.readout(left + right).float() + self.offset


def inputs():
    g = torch.Generator().manual_seed(1357)
    return tuple(torch.randn(5, 8, generator=g, dtype=torch.bfloat16) for _ in range(2))


def training(module):
    return [p for p in module.parameters() if p.requires_grad]


def same(a, b):
    torch.testing.assert_close(a, b, atol=0, rtol=0, check_dtype=True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_preserves_ties_frozen_buffers_names_and_export(dtype):
    torch.manual_seed(82)
    model = TwoViews().bfloat16().eval()
    # Keep frozen state and buffers as supplied, even with FP32 trainables.
    nn.ParameterList(training(model)).to(dtype)
    before = {name: p for name, p in model.named_parameters()}
    frozen = model.readout.weight.clone()
    buf = model.offset
    wrapped = Fp32Master(model)
    assert not wrapped.training and not wrapped.module.training
    assert all(p is before[k] for k, p in model.named_parameters())
    assert all(p.dtype == torch.float32 for p in training(wrapped))
    assert model.offset is buf and model.offset.dtype == torch.bfloat16
    x, y = inputs()
    out = wrapped(x, other=y)
    out.sum().backward()
    assert all(
        p.grad is not None and p.grad.dtype == torch.float32 for p in training(wrapped)
    )
    assert model.readout.weight.grad is None
    same(model.readout.weight, frozen)
    assert model.shared.weight is model.other.weight
    assert model.shared.weight is before["shared.weight"]
    checkpoint = wrapped.state_dict()
    assert checkpoint["module.norm.weight"].dtype == torch.float32
    deploy = wrapped.compute_state_dict()
    assert set(deploy) == set(model.state_dict())
    assert all(t.device.type == "cpu" and not t.requires_grad for t in deploy.values())
    assert deploy["shared.weight"].dtype == deploy["norm.bias"].dtype == torch.bfloat16
    assert deploy["control"].dtype == torch.long
    target = TwoViews().bfloat16().eval()
    target.load_state_dict(deploy, strict=True)
    same(out, target(x, other=y))
    partial = wrapped.compute_state_dict(trainable_only=True)
    assert set(partial) == {
        "shared.weight",
        "shared.bias",
        "other.weight",
        "norm.weight",
        "norm.bias",
    }
    for tensor in deploy.values():
        tensor.zero_()
    same(frozen, model.readout.weight)
    same(model.control, torch.arange(8))
    same(out, wrapped(x, other=y))


@pytest.mark.parametrize("rate,clip", [(1.1e-6, 1.0), (2.0e-2, 0.03)])
def test_exact_manual_update_and_moments(rate, clip):
    torch.manual_seed(547)
    ref = TwoViews().bfloat16()
    wrapped = Fp32Master(copy.deepcopy(ref))
    p = training(ref)
    main = [nn.Parameter(q.detach().float()) for q in p]
    masters = training(wrapped)
    opt = torch.optim.AdamW(main, lr=rate, betas=(0.9, 0.98))
    new = torch.optim.AdamW(masters, lr=rate, betas=(0.9, 0.98))
    x, y = inputs()
    for j in range(16):
        ref.zero_grad(set_to_none=True)
        opt.zero_grad(set_to_none=True)
        new.zero_grad(set_to_none=True)
        a, b = ref(x, other=y), wrapped(x, other=y)
        same(a, b)
        scale = 0.0 if j in (0, 7) else 5.0
        for t in (a, b):
            (scale * t.square().sum()).backward()
        for q, f, m in zip(p, main, masters, strict=True):
            f.grad = q.grad.float()
            same(f.grad, m.grad)
        for group in (main, masters):
            nn.utils.clip_grad_norm_(group, clip, error_if_nonfinite=True)
        opt.step()
        new.step()
        same(opt.state_dict(), new.state_dict())
        with torch.no_grad():
            for q, f, m in zip(p, main, masters, strict=True):
                q.copy_(f)
                same(f, m)
    assert any(not torch.equal(f, f.bfloat16().float()) for f in masters)


def test_unused_trainable_and_failed_forward_restore_identity():
    class MayFail(nn.Linear):
        def forward(self, x, fail=False):
            out = nn.functional.linear(x, self.weight)
            if fail:
                raise LookupError
            return out

    layer = MayFail(8, 8).bfloat16()
    master = Fp32Master(layer)
    params = list(master.parameters())
    x, _ = inputs()
    with pytest.raises(LookupError):
        master(x, fail=True)
    assert all(
        p is q and p.dtype == torch.float32
        for p, q in zip(params, master.parameters(), strict=True)
    )
    master(x).sum().backward()
    assert layer.bias.grad is None and layer.weight.grad is not None


def test_foreign_storage_rejected_without_promotion():
    m = nn.Linear(8, 8).bfloat16()
    m.shadow = nn.Parameter(m.weight.view(8, 8), requires_grad=False)
    with pytest.raises(ValueError, match="storage"):
        Fp32Master(m)
    assert m.weight.dtype == torch.bfloat16


def test_rejects_invalid_models_and_post_wrap_changes():
    with pytest.raises(ValueError, match="trainable"):
        Fp32Master(nn.Linear(2, 2).requires_grad_(False))
    with pytest.raises(TypeError):
        Fp32Master(nn.Linear(2, 2).double())
    m = nn.Linear(2, 2).bfloat16()
    m.bias.grad = torch.zeros_like(m.bias)
    with pytest.raises(ValueError, match="grad"):
        Fp32Master(m)
    m.bias.grad = None
    m.is_gradient_checkpointing = True
    with pytest.raises(ValueError, match="checkpoint"):
        Fp32Master(m)
    del m.is_gradient_checkpointing
    nn.utils.parametrize.register_parametrization(m, "weight", nn.Identity())
    with pytest.raises(ValueError, match="parametr"):
        Fp32Master(m)
    model = Fp32Master(TwoViews().bfloat16())
    x, y = inputs()
    model.module.readout.requires_grad_(True)
    with pytest.raises(ValueError, match="trainable"):
        model(x, other=y)
    model.module.readout.requires_grad_(False)
    model.bfloat16()
    with pytest.raises(ValueError, match="FP32"):
        model(x, other=y)


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), torch.finfo(torch.float32).max]
)
def test_rejects_bad_master_or_unrepresentable_export(value):
    model = nn.Linear(3, 3)
    with torch.no_grad():
        model.bias[0] = value
    with pytest.raises(ValueError, match="finite"):
        Fp32Master(model)
    good = Fp32Master(nn.Linear(3, 3))
    with torch.no_grad():
        good.module.bias[-1] = value
    with pytest.raises(ValueError, match="finite"):
        good.compute_state_dict()


def test_rejects_incomplete_or_reduced_checkpoint_before_load():
    model = Fp32Master(TwoViews().bfloat16())
    initial = copy.deepcopy(model.state_dict())
    for change in ("missing", "bf16", "tie", "shape", "nonfinite"):
        bad = copy.deepcopy(initial)
        bad["module.shared.bias"].fill_(1)
        k = "module.norm.bias"
        if change == "missing":
            del bad[k]
        elif change == "bf16":
            bad[k] = bad[k].bfloat16()
        elif change == "shape":
            bad[k] = bad[k][:3]
        elif change == "nonfinite":
            bad[k][1] = float("nan")
        else:
            bad["module.other.weight"] = torch.zeros_like(bad["module.shared.weight"])
        with pytest.raises(ValueError):
            model.load_state_dict(bad, strict=False)
        same(initial, model.state_dict())


class SmallRecipe:
    def build_state(self, cfg):
        self.model = Fp32Master(TwoViews(0.25).bfloat16())
        return TorchTrainState(self.model)

    def build_data(self, cfg):
        pair = inputs()
        return [pair, pair[::-1]], {"primary": [pair]}

    def resume_identity(self):
        return "two-views-bf16-master-547"

    def parity_gate(self, state):
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

    def forward_and_loss(self, state, batch):
        assert state.model.training and state.model.module.drop.training
        return state.model(batch[0], other=batch[1]).square().mean(), {}

    def evaluate_slice(self, state, name, batches):
        assert not state.model.training and not state.model.module.drop.training
        x, y = next(iter(batches))
        return SliceMetric(float(-state.model(x, other=y).square().mean()), 5)


@pytest.mark.parametrize("partial", [True, False])
def test_runner_exact_resume_with_dropout_ema_and_tied_weights(tmp_path, partial):
    cfg = RunConfig(
        tmp_path / "whole",
        total_steps=10,
        lr=1.1e-6,
        warmup_steps=1,
        grad_accum=2,
        ckpt_every=5,
        eval_every=5,
        ema_decay=0.98,
        save_trainable_only=partial,
    )
    cut = replace(cfg, run_dir=tmp_path / "parts")
    whole, resumed = SmallRecipe(), SmallRecipe()
    a = CudaEngineRunner(cfg).run(whole)
    CudaEngineRunner(replace(cut, stop_at_step=3)).run(SmallRecipe())
    b = CudaEngineRunner(cut).run(resumed)
    assert a.final_loss == b.final_loss and a.best_step == b.best_step
    same(whole.model.compute_state_dict(), resumed.model.compute_state_dict())
    assert (cfg.run_dir / "log.jsonl").read_bytes() == (
        cut.run_dir / "log.jsonl"
    ).read_bytes()

    def saved(root):
        return torch.load(
            root / "ckpt/latest/trainer_state.pt",
            map_location="cpu",
            weights_only=False,
        )

    left, right = saved(cfg.run_dir), saved(cut.run_dir)
    assert left["is_partial"] == right["is_partial"] == partial
    for k in (
        "model",
        "optimizer",
        "ema",
        "step",
        "batches_consumed",
        "gate",
        "torch_rng",
    ):
        same(left[k], right[k])
    assert left["step"] == left["ema"]["num_updates"] == 10
    assert left["model"]["module.norm.weight"].dtype == torch.float32
    assert all(
        t["exp_avg_sq"].dtype == t["exp_avg"].dtype == torch.float32
        for t in left["optimizer"]["state"].values()
    )


@pytest.mark.parametrize("fails", [False, True])
def test_repeated_module_paths_bind_each_physical_slot_once(fails):
    class SharedGraph(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = self.b = nn.Sequential(nn.Linear(8, 8), nn.Tanh())
            self.third = nn.Linear(8, 8, bias=False)
            self.third.weight = self.b[0].weight

        def forward(self, x, *, fail=False):
            assert self.a[0].weight is self.b[0].weight is self.third.weight
            y = self.third(self.b(self.a(x)))
            if fail:
                raise LookupError
            return y

    m = SharedGraph().bfloat16()
    ref = copy.deepcopy(m)
    wrapped = Fp32Master(m)
    x, _ = inputs()
    params = training(wrapped)
    for _ in range(2):
        if fails:
            with pytest.raises(LookupError):
                wrapped(x, fail=True)
        wrapped.zero_grad(set_to_none=True)
        ref.zero_grad(set_to_none=True)
        y = wrapped(x)
        u = ref(x)
        same(y, u)
        y.float().sum().backward()
        u.float().sum().backward()
        assert all(a is b for a, b in zip(params, training(wrapped), strict=True))
        for p, t in zip(params, training(ref), strict=True):
            same(p.grad, t.grad.float())
        assert m.a[0].weight is m.b[0].weight is m.third.weight is params[0]
    assert set(wrapped.compute_state_dict()) == set(ref.state_dict())


def test_outer_activation_checkpoint():
    from torch.utils.checkpoint import checkpoint

    model = Fp32Master(TwoViews().bfloat16())
    x, y = inputs()
    manual = model(x, other=y)
    manual.square().sum().backward()
    reference = [p.grad.clone() for p in training(model)]
    model.zero_grad(set_to_none=True)
    output = checkpoint(model, x, other=y, use_reentrant=False)
    same(output, manual)
    output.square().sum().backward()
    same([p.grad for p in training(model)], reference)


def test_changed_alias_is_detected():
    model = Fp32Master(TwoViews().bfloat16())
    model.module.other.weight = nn.Parameter(
        model.module.shared.weight.detach().clone(), requires_grad=False
    )
    x, y = inputs()
    with pytest.raises(ValueError, match="alias"):
        model(x, other=y)
