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


@pytest.mark.parametrize("frame_side", [True, False])
@pytest.mark.parametrize("tile", [1, 1024])
@pytest.mark.parametrize("checkpoint", [True, False])
def test_repeated_bf16_feature_gradient(frame_side, tile, checkpoint):
    # Each lattice has exactly one path. At zero, the two opposite logits
    # contribute +1 for each label and -1 for each blank, with no rounding.
    t, u = (1, 513) if frame_side else (512, 0)
    left = torch.bfloat16 if frame_side else torch.float32
    right = torch.float32 if frame_side else torch.bfloat16
    z = torch.zeros((1, t, 1), requires_grad=True, dtype=left)
    p = torch.zeros((1, u + 1, 1), requires_grad=True, dtype=right)
    calls = []

    def joint(a, b):
        assert a.dtype == left and b.dtype == right
        calls.append(a.size(0))
        x = a + b
        return torch.cat((x, -x), dim=1)

    value = asr_transducer_loss(
        joint,
        z,
        p,
        torch.ones((1, u), dtype=torch.long),
        torch.tensor([t]),
        torch.tensor([u]),
        vocab_size=2,
        max_logits=tile * 2,
        reduction="mean",
        checkpoint=checkpoint,
        accumulate_feature_grads_fp32=True,
    )
    assert sum(calls) == t * (u + 1)
    value.backward()
    assert max(calls) <= tile
    assert value.item() == pytest.approx((t + u) * 0.6931471805599453, abs=1e-4)
    assert z.grad.dtype == left and p.grad.dtype == right
    assert (z if frame_side else p).grad.item() == u - t


@pytest.mark.parametrize(
    "precision", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
@pytest.mark.parametrize("checkpoint", [False, True])
def test_feature_precision_preserves_mixed_lengths_and_joint_values(
    precision, checkpoint
):
    sizes = [(5, 3), (2, 0), (1, 2)]
    joint, z, p, y, frames, lengths = fixture(sizes)
    z = z.detach().to(precision).requires_grad_()
    p = p.detach().to(precision).requires_grad_()
    seen = []

    def step(a, b):
        seen.append((a.detach().clone(), b.detach().clone()))
        return joint(a.double(), b.double())

    args = (step, z, p, y, frames, lengths)
    args_ref = (joint, z.double(), p.double(), y, frames, lengths)
    options = {
        "vocab_size": 7,
        "blank_id": 3,
        "max_logits": 28,
        "checkpoint": checkpoint,
    }
    default = asr_transducer_loss(*args, **options)
    expected = seen.copy()
    seen.clear()
    measured = asr_transducer_loss(*args, accumulate_feature_grads_fp32=True, **options)
    assert len(seen) == len(expected) and seen[-1][0].size(0) < 4
    for pair, expected_pair in zip(seen, expected, strict=True):
        torch.testing.assert_close(pair, expected_pair, atol=0, rtol=0)
    torch.testing.assert_close(default, measured, atol=0, rtol=0)
    reference_loss = asr_transducer_loss(*args_ref, **options)
    wanted = torch.autograd.grad(reference_loss, (*args_ref[1:3], *joint.parameters()))
    actual = torch.autograd.grad(measured, (z, p, *joint.parameters()))
    for i, (value, ref) in enumerate(zip(actual, wanted, strict=True)):
        if i < 2:
            # Each contribution still arrives in the original dtype.
            atol = 4 * torch.finfo(precision).eps * ref.abs().max().item()
            torch.testing.assert_close(value.double(), ref, rtol=0, atol=atol)
        else:
            torch.testing.assert_close(value, ref, atol=0, rtol=0)
    for i, (t, u) in enumerate(sizes):
        assert not actual[0][i, t:].count_nonzero()
        assert not actual[1][i, u + 1 :].count_nonzero()


@pytest.mark.parametrize("bad", [1, "fp32", None])
def test_rejects_invalid_gradient_accumulation_before_projection(bad):
    args = fixture([(2, 1)])
    with pytest.raises(ValueError, match="accumulate_feature_grads_fp32"):
        objective(args, accumulate_feature_grads_fp32=bad)
    assert not args[0].calls


@pytest.mark.parametrize("backend", [None, True, "auto", "cuda"])
def test_invalid_edge_backend(backend):
    args = fixture([(2, 1)])
    with pytest.raises(ValueError, match="edge_backend"):
        objective(args, edge_backend=backend)
    assert not args[0].calls


def test_triton_refuses_cpu_before_import_or_projection():
    args = fixture([(3, 1)])
    with pytest.raises(ValueError, match="CUDA"):
        objective(args, edge_backend="triton")
    assert not args[0].calls


@pytest.mark.parametrize("checkpoint", [False, True])
def test_explicit_portable_edges_are_the_default(checkpoint):
    args = fixture([(3, 1), (1, 0), (2, 4)])
    values = (*args[1:3], *args[0].parameters())
    default = objective(args, checkpoint=checkpoint)
    wanted = torch.autograd.grad(default, values)
    explicit = objective(args, checkpoint=checkpoint, edge_backend="torch")
    grads = torch.autograd.grad(explicit, values)
    torch.testing.assert_close(explicit, default, rtol=0, atol=0)
    torch.testing.assert_close(wanted, grads, rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="Triton transducer checks require CUDA",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_triton_edges_noncontiguous_inputs_and_coincident_labels(dtype):
    pytest.importorskip("triton")
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable on this device")
    from myron.recipes.asr_transducer_triton import transitions

    vocab, blank = 13_088, 123
    torch.manual_seed(511)
    x = torch.randn(vocab, 6, dtype=dtype).T
    x[0, 1] = 1000
    x[1, 1] = -1000
    x[2].fill_(10000)
    x[3].zero_()
    ids = torch.tensor([1, 1, 7, blank, vocab - 1, 0])
    columns = torch.stack((torch.full_like(ids, blank), ids), dim=1)
    weight = torch.randn(2, 6).T
    ref = x.double().requires_grad_()
    edges = ref.log_softmax(-1).gather(1, columns)
    (target,) = torch.autograd.grad(edges, ref, weight.double())
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        src = x.cuda().requires_grad_()
        labels = ids.repeat_interleave(2).cuda()[::2]
        assert not src.is_contiguous() and not labels.is_contiguous()
        actual = transitions(src, labels, blank)
        (grad,) = torch.autograd.grad(actual, src, weight.cuda())
    stream.synchronize()
    torch.testing.assert_close(actual.cpu().double(), edges, rtol=2e-6, atol=2e-5)
    atol = {torch.float32: 2e-5, torch.float16: 0.002, torch.bfloat16: 0.01}[dtype]
    torch.testing.assert_close(grad.cpu().double(), target, rtol=0, atol=atol)
    assert actual.dtype == torch.float32 and grad.dtype == dtype


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="Triton transducer checks require CUDA",
)
@pytest.mark.parametrize("checkpoint", [True, False])
def test_fused_path_all_gradients_and_invalid_inputs(checkpoint):
    pytest.importorskip("triton")
    cpu = fixture([(4, 3), (3, 0), (2, 1)])
    model = cpu[0].float().cuda()
    args = (
        model,
        *(x.detach().float().cuda().requires_grad_() for x in cpu[1:3]),
        *(x.cuda() for x in cpu[3:]),
    )
    params = (*args[1:3], *model.parameters())
    ref = objective(args, checkpoint=checkpoint)
    expected = torch.autograd.grad(ref, params)
    measured = objective(
        args,
        accumulate_feature_grads_fp32=True,
        edge_backend="triton",
        checkpoint=checkpoint,
    )
    actual = torch.autograd.grad(measured, params)
    torch.testing.assert_close(measured, ref, atol=2e-5, rtol=0)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    assert actual[0][1, 3:].count_nonzero() == actual[1][1, 1:].count_nonzero() == 0
    with pytest.raises(ValueError, match="16,384"):
        objective(args, edge_backend="triton", vocab_size=16_385, max_logits=16_385)
    with pytest.raises(TypeError, match="logits"):
        objective((lambda a, b: model(a, b).double(), *args[1:]), edge_backend="triton")


@pytest.mark.parametrize("invalid", [None, True, "auto", "cuda"])
def test_invalid_alignment_backend(invalid):
    args = fixture([(1, 1)])
    with pytest.raises(ValueError, match="alignment_backend"):
        objective(args, alignment_backend=invalid)
    assert not args[0].calls


def test_triton_alignment_rejects_cpu_before_projection():
    args = fixture([(1, 0)])
    with pytest.raises(ValueError, match="CUDA"):
        objective(args, alignment_backend="triton")
    assert not args[0].calls


def test_wavefront_layout_preserves_projection_order_and_raster_permutation():
    from myron.recipes.asr_transducer import _positions, _wavefront_positions

    frames = torch.tensor([4096, 3, 1, 5, 10]).numpy()
    labels = torch.tensor([0, 2, 511, 8, 17]).numpy()
    cpu = torch.device("cpu")
    positions, rank, meta = _wavefront_positions(frames, labels, cpu)
    portable, _, _ = _positions(frames, labels, cpu)
    assert torch.equal(positions, portable[:3])
    assert positions.is_contiguous() and rank.is_contiguous() and meta.is_contiguous()
    assert rank.dtype == meta.dtype == torch.long
    offset = 0
    for i, (start, t, w) in enumerate(meta.tolist()):
        assert (start, t, w) == (offset, frames[i], labels[i] + 1)
        b, frame, prefix = positions[:, rank[start : start + t * w]]
        assert (b == i).all()
        assert torch.equal(frame * w + prefix, torch.arange(t * w))
        offset += t * w
    assert offset == len(rank)


@pytest.mark.parametrize(
    "batch,frames,targets", [(1, 4097, 0), (1, 1, 512), (1024, 4096, 511)]
)
def test_wavefront_layout_rejects_limits_before_allocation(batch, frames, targets):
    from myron.recipes.asr_transducer import _wavefront_positions

    with pytest.raises(ValueError, match="4,096"):
        _wavefront_positions(
            torch.full((batch,), frames, dtype=torch.long).numpy(),
            torch.full((batch,), targets, dtype=torch.long).numpy(),
            torch.device("cpu"),
        )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="Triton transducer checks require CUDA",
)
@pytest.mark.parametrize("sizes", [[(1, 0), (4, 0)], [(2, 4), (5, 2), (3, 0), (1, 3)]])
def test_cuda_alignment_against_enumerated_paths_and_signed_gradients(sizes):
    pytest.importorskip("triton")
    blank = 2
    cpu = fixture(sizes, blank=blank)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        model = cpu[0].cuda()
        args = (
            model,
            *(x.detach().cuda().requires_grad_() for x in cpu[1:3]),
            *(x.cuda() for x in cpu[3:]),
        )
        params = (*args[1:3], *model.parameters())
        weight = torch.linspace(
            -1.25, 2.25, len(sizes) * 2, device="cuda", dtype=torch.float64
        )[::2]
        expected = reference(args, sizes, blank)
        reference_grad = torch.autograd.grad(expected, params, weight)
        model.calls.clear()
        loss = objective(
            args,
            checkpoint=False,
            blank_id=blank,
            reduction="none",
            alignment_backend="triton",
        )
        grad = torch.autograd.grad(loss, params, weight)
    stream.synchronize()
    assert sum(model.calls) == sum(t * (u + 1) for t, u in sizes)
    assert max(model.calls) <= 3
    torch.testing.assert_close(loss, expected, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(grad, reference_grad, atol=1e-10, rtol=1e-10)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="Triton transducer checks require CUDA",
)
@pytest.mark.parametrize("length", [0, 32, 64, 316, 511])
def test_cuda_alignment_packed_extremes_and_lane_boundaries(length):
    pytest.importorskip("triton")
    from myron.recipes.asr_transducer import _paths, _positions, _wavefront_positions
    from myron.recipes.asr_transducer_triton import _Wavefront

    frames = torch.tensor([1, 9, 2, 13]).numpy()
    labels = torch.tensor([length, length, 0, min(length, 2)]).numpy()
    device = torch.device("cuda")
    pos, counts, last = _positions(frames, labels, device)
    _, rank, meta = _wavefront_positions(frames, labels, device)
    torch.manual_seed(1712)
    edges = (500 * torch.randn(len(rank), 2, device=device)).requires_grad_()
    v = edges.new_tensor([1.0, -2.0, 0.0, 0.5])
    ref = _paths(edges, pos[3:], counts, last)
    actual = _Wavefront.apply(edges, rank, meta, length + 1)
    want = torch.autograd.grad(ref, edges, v)[0]
    grad = torch.autograd.grad(actual, edges, v)[0]
    torch.testing.assert_close(actual, ref, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(grad, want, rtol=2e-6, atol=2e-6)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="Triton transducer checks require CUDA",
)
@pytest.mark.parametrize("edges", ["torch", "triton"])
@pytest.mark.parametrize("checkpoint", [True, False])
def test_cuda_alignment_mixed_padding_and_checkpoint_replay(edges, checkpoint):
    pytest.importorskip("triton")
    sizes = [(9, 4), (6, 0), (1, 7), (3, 1)]
    cpu = fixture(sizes, dropout=0.2)
    model = cpu[0].float().cuda()
    args = (
        model,
        *(x.detach().float().cuda().requires_grad_() for x in cpu[1:3]),
        *(x.cuda() for x in cpu[3:]),
    )
    params = (*args[1:3], *model.parameters())
    state = torch.cuda.get_rng_state()

    def compare(backend):
        torch.cuda.set_rng_state(state)
        model.calls.clear()
        value = objective(
            args,
            checkpoint=checkpoint,
            edge_backend=edges,
            alignment_backend=backend,
            max_logits=77,
        )
        grad = torch.autograd.grad(value, params)
        for i, (t, u) in enumerate(sizes):
            assert not grad[0][i, t:].count_nonzero()
            assert not grad[1][i, u + 1 :].count_nonzero()
        return value, grad, torch.cuda.get_rng_state(), model.calls[:]

    loss, grad, rng, calls = compare("torch")
    new, actual, after, invocations = compare("triton")
    torch.testing.assert_close(new, loss, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(actual, grad, rtol=2e-6, atol=2e-6)
    assert calls == invocations and torch.equal(rng, after)
    assert sum(calls) == sum(t * (u + 1) for t, u in sizes) * (1 + int(checkpoint))


@pytest.mark.parametrize(
    "parts,weight,scale",
    [
        ([[(3, 2), (1, 0)]], 0.4, 10.0),
        ([[(4, 2)], [(1, 1), (3, 1)]], 0.4, 10.0),
        ([[(1, 1)], [(3, 3), (4, 2)], [(2, 2)]], 0.4, 10.0),
        ([[(3, 0), (1, 0)], [(2, 3), (5, 2)]], 0.4, 10.0),
        ([[(1, 0)], [(4, 0), (3, 0)], [(3, 0)]], 0.4, 10.0),
        ([[(1, 1), (2, 0), (3, 2)], [(4, 1), (2, 1)], [(1, 0)]], 0.325, 6.75),
    ],
)
def test_accumulation_scales_match_pooled_paths_and_gradients(parts, weight, scale):
    from myron.recipes.asr_transducer import (
        asr_transducer_accumulation_scales as scales,
    )

    factors = scales(parts, nonspeech_weight=weight, nonspeech_frames_per_token=scale)
    assert len(factors) == len(parts)
    assert sum(factors) == pytest.approx(len(parts))
    sizes = [pair for group in parts for pair in group]
    args = fixture(sizes)
    joint, x, y, ids, frames, lengths = args
    params = (x, y, *joint.parameters())
    losses = reference(args, sizes, 3)
    truth = sum(
        loss * (1 if u else weight) for loss, (_, u) in zip(losses, sizes, strict=True)
    )
    truth = truth / sum(u if u else weight * t / scale for t, u in sizes)
    offset = 0
    actual = 0.0
    for group, factor in zip(parts, factors, strict=True):
        s = slice(offset, offset + len(group))
        offset += len(group)
        value = objective(
            (joint, x[s], y[s], ids[s], frames[s], lengths[s]),
            nonspeech_weight=weight,
            nonspeech_frames_per_token=scale,
        )
        actual = actual + value * factor / len(parts)
    torch.testing.assert_close(actual, truth, rtol=1.0e-10, atol=1.0e-10)
    torch.testing.assert_close(
        torch.autograd.grad(actual, params),
        torch.autograd.grad(truth, params),
        rtol=1.0e-10,
        atol=1.0e-10,
    )


def test_accumulation_scales_order_and_quiet_only_extremes():
    from myron.recipes.asr_transducer import (
        asr_transducer_accumulation_scales as scales,
    )

    groups = [[(3, 0)], [(1, 1)], [(4, 0), (2, 2)]]
    assert scales(groups[::-1]) == scales(groups)[::-1]
    assert scales([[(1, 1)], [(4, 1)]]) == (1.0, 1.0)
    assert scales(
        [[(3, 0)], [(6, 0)]], nonspeech_weight=1e300, nonspeech_frames_per_token=1e-300
    ) == (2 / 3, 4 / 3)
    assert scales(
        [[(3, 0)], [(6, 0)]], nonspeech_weight=1e-300, nonspeech_frames_per_token=1e300
    ) == (2 / 3, 4 / 3)
    with pytest.raises(ValueError, match="representable"):
        scales(groups, nonspeech_weight=1e-300, nonspeech_frames_per_token=1e300)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        [[]],
        [[(1, 1)], []],
        [[True]],
        [[(0, 1)]],
        [[(-1, 2)]],
        [[(2, -1)]],
        [[(True, 1)]],
        [[(1, True)]],
        [[(1, 1.0)]],
        [[(2, 1, 3)]],
    ],
)
def test_accumulation_scales_reject_malformed_groups(bad):
    from myron.recipes.asr_transducer import (
        asr_transducer_accumulation_scales as scales,
    )

    with pytest.raises(ValueError):
        scales(bad)


@pytest.mark.parametrize("field", ["nonspeech_weight", "nonspeech_frames_per_token"])
@pytest.mark.parametrize("bad", [0, -1, True, float("inf"), float("nan"), "0.4"])
def test_accumulation_scales_reject_invalid_silence_policy(field, bad):
    from myron.recipes.asr_transducer import (
        asr_transducer_accumulation_scales as scales,
    )

    with pytest.raises(ValueError, match=field):
        scales([[(2, 1)]], **{field: bad})
