"""Compare every legal RNN-T alignment with the bounded joint computation."""

from __future__ import annotations

from itertools import combinations

import pytest
import torch
from torch import nn

from myron.recipes.asr_transducer import asr_transducer_loss


class Joint(nn.Module):
    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.left = nn.Linear(4, 8)
        self.right = nn.Linear(3, 8)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(8, 7)
        self.calls: list[int] = []

    def forward(self, x, y):
        assert x.ndim == y.ndim == 2 and x.shape[0] == y.shape[0]
        self.calls.append(len(x))
        return self.head(self.dropout((self.left(x) + self.right(y)).tanh()))


def fixture(sizes, blank=3, dropout=0.0):
    torch.manual_seed(212)
    joint = Joint(dropout).double()
    frames, lengths = (
        torch.tensor(v, dtype=torch.int32) for v in zip(*sizes, strict=True)
    )
    x = torch.randn(len(sizes), 4, max(frames) + 1, dtype=torch.double).transpose(1, 2)
    y = torch.randn(len(sizes), 3, max(lengths) + 2, dtype=torch.double).transpose(1, 2)
    target = torch.full((len(sizes), int(lengths.max())), -100, dtype=torch.long)
    for i, (t, u) in enumerate(sizes):
        x[i, t:] = torch.nan
        y[i, u + 1 :] = torch.nan
        if u:
            target[i, :u] = (blank + 1 + (torch.arange(u) // 2) % 6) % 7
    return joint, x.requires_grad_(), y.requires_grad_(), target, frames, lengths


def paths(logp, ids, blank):
    # Choose target emissions among all transitions except the last, which must be blank.
    steps = len(logp) + len(ids)
    totals = []
    for where in combinations(range(steps - 1), len(ids)):
        t = u = 0
        value = 0
        for i in range(steps):
            if i in where:
                value = value + logp[t, u, ids[u]]
                u += 1
            else:
                value = value + logp[t, u, blank]
                t += 1
        totals.append(value)
    return -torch.logsumexp(torch.stack(totals), dim=0)


def reference(args, sizes, blank):
    joint, x, y, ids, _, _ = args
    losses = []
    for i, (t, u) in enumerate(sizes):
        logits = joint(
            x[i, :t].repeat_interleave(u + 1, 0), y[i, : u + 1].repeat(t, 1)
        ).reshape(t, u + 1, 7)
        losses.append(paths(logits.log_softmax(-1), ids[i, :u], blank))
    return torch.stack(losses)


def objective(args, **kwargs):
    options = {"vocab_size": 7, "blank_id": 3, "max_logits": 21}
    options.update(kwargs)
    return asr_transducer_loss(*args, **options)


@pytest.mark.parametrize(
    "sizes",
    [
        [(4, 2), (3, 0), (1, 3), (4, 1), (1, 0)],
        [(1, 0)],
        [(2, 0), (4, 0)],
        [(1, 4)],
        [(3, 1), (2, 3)],
    ],
)
@pytest.mark.parametrize("blank,cap", [(0, 7), (3, 17), (6, 4096)])
def test_complete_lattice_and_all_gradients(sizes, blank, cap):
    args = fixture(sizes, blank)
    joint, x, y, _, _, _ = args
    expected = reference(args, sizes, blank)
    denominator = sum(u if u else 0.04 * t for t, u in sizes)
    truth = (
        sum(a * (1.0 if u else 0.4) for a, (_, u) in zip(expected, sizes, strict=True))
        / denominator
    )
    params = (x, y, *joint.parameters())
    gradients = torch.autograd.grad(truth, params)
    joint.calls.clear()
    actual = objective(args, blank_id=blank, max_logits=cap)
    calls = list(joint.calls)
    assert sum(calls) == sum(t * (u + 1) for t, u in sizes)
    assert max(calls) * 7 <= cap
    torch.testing.assert_close(actual, truth, rtol=0, atol=1e-9)
    measured = torch.autograd.grad(actual, params)
    assert len(joint.calls) > len(calls) and max(joint.calls) * 7 <= cap
    for observed, wanted in zip(measured, gradients, strict=True):
        assert torch.isfinite(observed).all()
        torch.testing.assert_close(observed, wanted, atol=1e-9, rtol=0)
    for i, (t, u) in enumerate(sizes):
        assert (
            measured[0][i, t:].count_nonzero()
            == measured[1][i, u + 1 :].count_nonzero()
            == 0
        )
    assert all(p.grad is None for p in params)
    with torch.no_grad():
        torch.testing.assert_close(
            objective(args, blank_id=blank, reduction="none"),
            expected,
            atol=1e-9,
            rtol=0,
        )
        torch.testing.assert_close(
            objective(args, blank_id=blank, reduction="mean"),
            expected.mean(),
            atol=1e-9,
            rtol=0,
        )


def test_mixture_and_custom_reduction():
    sizes = [(3, 0), (2, 2), (4, 4)]
    args = fixture(sizes)
    raw = reference(args, sizes, 3)
    v = objective(args, nonspeech_weight=0.75, nonspeech_frames_per_token=2.0)
    torch.testing.assert_close(
        v, (0.75 * raw[0] + raw[1] + raw[2]) / (3 * 0.75 / 2 + 6)
    )
    weights = torch.tensor([0.3, 0.4, 0.5])
    values = objective(args, reduction="none")
    actual = torch.autograd.grad((values * weights).sum(), args[1])
    expected = torch.autograd.grad((raw * weights).sum(), args[1])
    torch.testing.assert_close(actual, expected)


def test_checkpoint_replays_stochastic_joint_and_keeps_rng_and_existing_grads():
    args = fixture([(4, 2), (3, 0), (2, 3)], dropout=0.3)
    params = (*args[1:3], *args[0].parameters())
    for p in params:
        p.grad = torch.ones_like(p)
    before = torch.get_rng_state()
    direct = objective(args, checkpoint=False)
    wanted = torch.autograd.grad(direct, params)
    after = torch.get_rng_state()
    torch.set_rng_state(before)
    measured = objective(args)
    torch.testing.assert_close(measured, direct, atol=0, rtol=0)
    measured.backward()
    assert torch.equal(torch.get_rng_state(), after)
    for p, g in zip(params, wanted, strict=True):
        torch.testing.assert_close(p.grad, 1 + g, atol=1e-12, rtol=0)


def test_frozen_features_and_zero_labels():
    args = list(fixture([(3, 2), (1, 0)]))
    args[1] = args[1].detach()
    args[2] = args[2].detach()
    args[3] = torch.tensor([[0, 0], [777, -100]], dtype=torch.int32)
    loss = objective(args)
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in args[0].parameters()
    )


def test_log_domain_and_terminal_blank():
    args = list(fixture([(1, 1), (4, 0)]))
    args[0] = lambda x, y: torch.zeros(len(x), 7, dtype=torch.float32)
    values = objective(args, reduction="none")
    # A single emission in one frame requires two decisions, even when scores tie.
    torch.testing.assert_close(
        values, torch.tensor([2.0, 4.0]) * torch.tensor(7.0).log()
    )
    args[0] = lambda x, y: torch.tensor([1e4] + [-1e4] * 6).expand(len(x), 7)
    assert torch.isfinite(objective(args))


@pytest.mark.parametrize(
    "setting",
    [
        {"max_logits": 6},
        {"max_logits": 2**31},
        {"blank_id": True},
        {"blank_id": -1},
        {"blank_id": 7},
        {"vocab_size": 1},
        {"vocab_size": 1.5},
        {"checkpoint": 1},
        {"reduction": "sum"},
        {"nonspeech_weight": 0},
        {"nonspeech_weight": float("inf")},
        {"nonspeech_frames_per_token": float("nan")},
        {"nonspeech_frames_per_token": -2},
        {"nonspeech_weight": True},
    ],
)
def test_config_rejected_before_forward(setting):
    args = fixture([(1, 1)])
    with pytest.raises((TypeError, ValueError)):
        objective(args, **setting)
    assert not args[0].calls


@pytest.mark.parametrize(
    "position,replace",
    [
        (1, lambda x: x[:0]),
        (1, lambda x: x[..., 0]),
        (2, lambda y: y[:, :1]),
        (2, lambda y: y.long()),
        (3, lambda x: x[:, :1]),
        (3, lambda x: x.float()),
        (3, lambda x: x.fill_(-1)),
        (3, lambda x: x.fill_(3)),
        (3, lambda x: x.fill_(7)),
        (4, lambda x: x.fill_(0)),
        (
            4,
            lambda x: x.long().fill_(2**32 + 1),
        ),
        (5, lambda x: x.float()),
        (5, lambda x: x.unsqueeze(1)),
        (5, lambda x: x.fill_(-1)),
        (5, lambda x: x.fill_(3)),
    ],
)
def test_malformed_rows_do_not_project(position, replace):
    args = list(fixture([(4, 2), (1, 0)]))
    args[position] = replace(args[position])
    with pytest.raises((ValueError, TypeError)):
        objective(args)
    assert not args[0].calls


@pytest.mark.parametrize(
    "joint",
    [
        lambda a, b: a,
        lambda a, b: torch.zeros(len(a), 7, dtype=torch.int32),
        lambda a, b: torch.full((len(a), 7), torch.nan),
    ],
)
def test_invalid_joint_output(joint):
    args = list(fixture([(2, 1)]))
    args[0] = joint
    with pytest.raises((ValueError, TypeError, FloatingPointError)):
        objective(args)


@pytest.mark.parametrize("weight", [1e-80, 1e80, 1e-308, 1e308])
def test_silence_weight_cancels_for_all_quiet(weight):
    args = list(fixture([(3, 0), (1, 0)]))
    args[0] = args[0].float()
    args[1] = args[1].float()
    args[2] = args[2].float()
    expected = objective(args)
    actual = objective(args, nonspeech_weight=weight)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, args[1]), torch.autograd.grad(expected, args[1])
    )


def test_streaming_model_matches_existing_projection():
    from myron.backends.torch_cuda.kernels.rnnt_loss import int32_safe_rnnt_loss
    from myron.recipes.audio_mm import StreamingFastConformerRNNT

    torch.manual_seed(933)
    model = StreamingFastConformerRNNT(
        vocab_size=13,
        n_mels=4,
        d_encoder=12,
        d_pred=9,
        d_joint=15,
        n_heads=2,
        n_layers=1,
        blank_id=12,
    )
    mel = torch.randn(3, 20, 4, requires_grad=True)
    y = torch.tensor([[0, 1, 1], [0, 0, 0], [2, 0, 0]])
    u = torch.tensor([3, 0, 1])
    t = model.subsampled_lengths(torch.tensor([20, 18, 10]))
    dense = model.forward_joint(mel, y, 3)
    control = int32_safe_rnnt_loss(dense, y, t, u, 12, False)
    pred, _ = model.pred_rnn(
        model.pred_emb(torch.nn.functional.pad(y, (1, 0), value=12))
    )
    actual = asr_transducer_loss(
        lambda x, p: model.joint_out((x + p).tanh()),
        model.enc_proj(model.encode(mel, 3)),
        model.pred_proj(pred),
        y,
        t,
        u,
        blank_id=12,
        vocab_size=13,
        max_logits=65,
        reduction="mean",
    )
    variables = (mel, *model.parameters())
    expected = torch.autograd.grad(control, variables)
    observed = torch.autograd.grad(actual, variables)
    torch.testing.assert_close(actual, control, rtol=1e-5, atol=2e-5)
    for x, y in zip(observed, expected, strict=True):
        torch.testing.assert_close(x, y, rtol=1e-5, atol=2e-5)
