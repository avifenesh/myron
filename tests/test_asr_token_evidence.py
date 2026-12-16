"""Reference token support, conditioning, alignment, and inference boundaries."""

import itertools
import math

import pytest
import torch

from myron.recipes.asr_token_evidence import asr_token_evidence


def fields(r):
    return r.log_probs, r.gap, r.best_rank, r.worst_rank


def check_one(result, i, z, target):
    actual = tuple(a[i].item() for a in fields(result))
    if target == -100:
        assert actual == (0, 0, 0, 0)
        return
    descending = sorted(z, reverse=True)
    gold = z[target]
    gap = gold - max(z)
    prob = gap - math.log(math.fsum(math.exp(v - max(z)) for v in z))
    assert actual[:2] == pytest.approx((prob, gap), rel=2e-6, abs=1e-6)
    assert actual[2:] == (
        1 + descending.index(gold),
        len(z) - descending[::-1].index(gold),
    )


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_enumerate_all_small_tie_patterns(device, dtype):
    # Columns of an identity head make the projection exact across chunk boundaries.
    cases = list(itertools.product((-3.0, 0.0, 1.0), repeat=4))
    z = torch.tensor(cases, device=device, dtype=dtype)
    h = z[:, None].expand(-1, 6, -1)
    w = torch.eye(4, device=device, dtype=dtype)
    y = torch.tensor([0, 1, -100, 2, 3, -100], device=device).expand(len(z), -1)
    for chunk in (17, 512):
        result = asr_token_evidence(h, w, y, chunk_size=chunk)
        assert [a.dtype for a in fields(result)] == [
            torch.float32,
            torch.float32,
            torch.long,
            torch.long,
        ]
        assert all(
            a.shape == y.shape and a.device == y.device and not a.requires_grad
            for a in fields(result)
        )
        cpu = type(result)(*(a.cpu() for a in fields(result)))
        for i, row in enumerate(cases):
            for j, t in enumerate([0, 1, -100, 2, 3, -100]):
                check_one(cpu, (i, j), row, t)


def test_noncontiguous_mask_and_projection_with_ignored_nan():
    h = torch.arange(30, dtype=torch.float32).reshape(2, 3, 5).transpose(0, 1)
    h[1, 0] = float("nan")
    w = (torch.arange(35, dtype=h.dtype).reshape(5, 7) / 8).T
    y = torch.tensor([[6, -100, 0], [1, -100, 5]]).T
    assert all(not a.is_contiguous() for a in (h, w, y))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        r = asr_token_evidence(h, w, y, chunk_size=1)
    for i in itertools.product(range(3), range(2)):
        check_one(r, i, (w.double() @ h[i].double()).tolist(), y[i].item())


def test_rank_before_centering_and_stable_log_probability():
    h = torch.tensor([[1e9, 1e9, 1e9], [1e9, 1, 2], [0, 0, 0]])
    r = asr_token_evidence(h, torch.eye(3), torch.tensor([2, 1, 0]))
    assert r.log_probs[0].item() == pytest.approx(-math.log(3))
    assert r.best_rank.tolist() == [1, 3, 1]
    assert r.worst_rank.tolist() == [3, 3, 3]
    assert r.gap.tolist() == [0.0, -1e9, 0.0]


def test_precision_defines_ties_and_negatives_survive():
    z = torch.tensor(
        [
            [3.001, 3.0, 3.0, 3.0, 3.0, 3.0, -11.0],
            [3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0],
        ]
    )
    y = torch.tensor([5, 6])
    f = asr_token_evidence(z, torch.eye(7), y)
    b = asr_token_evidence(z.bfloat16(), torch.eye(7).bfloat16(), y)
    assert f.best_rank.tolist() == [2, 7]
    assert b.best_rank.tolist() == [1, 7]
    assert f.worst_rank.tolist() == b.worst_rank.tolist() == [6, 7]
    assert b.gap.tolist() == [0.0, -6.0]


@pytest.mark.parametrize("shape", [(0,), (2, 0), (0, 3), (2, 1, 3)])
def test_empty_or_fully_masked(shape):
    r = asr_token_evidence(
        torch.full((*shape, 1), float("nan")), torch.ones(1, 1), torch.full(shape, -100)
    )
    assert all(a.shape == shape and a.count_nonzero() == 0 for a in fields(r))


def test_singleton_and_partial_chunk():
    r = asr_token_evidence(
        torch.ones(3, 1), torch.ones(1, 1), torch.tensor([0, 0, 0]), chunk_size=2
    )
    assert r.log_probs.tolist() == r.gap.tolist() == [0] * 3
    assert r.best_rank.tolist() == r.worst_rank.tolist() == [1] * 3


@pytest.mark.parametrize("bad", [float("inf"), -float("inf"), float("nan")])
def test_reject_nonfinite_even_when_not_selected(bad):
    with pytest.raises(ValueError, match="non-finite"):
        asr_token_evidence(
            torch.ones(1, 1), torch.tensor([[0.0], [bad]]), torch.tensor([0])
        )


def test_reject_nonfinite_gap_from_finite_logits():
    m = torch.finfo(torch.float32).max
    with pytest.raises(ValueError, match="non-finite"):
        asr_token_evidence(
            torch.ones(1, 1), torch.tensor([[-m], [m]]), torch.tensor([0])
        )


def test_invalid_contract():
    h, w, y = torch.ones(2, 1), torch.ones(3, 1), torch.tensor([0, 2])
    for a in (True, 0, -2, 1.5):
        with pytest.raises(ValueError):
            asr_token_evidence(h, w, y, chunk_size=a)
    for args in [
        (h, w, y[0]),
        (h[0], w, y[0]),
        (h, w.T, y),
        (h, w[:0], y),
        (h[:, :0], w[:, :0], y),
        (h, w[:, 0], y),
        (h, w, y + 1),
        (h, w, y - 1),
        (h, w, y - 101),
        (h, w, y.to("meta")),
        (h.clone().requires_grad_(), w, y),
        (h, w.clone().requires_grad_(), y),
    ]:
        with pytest.raises(ValueError):
            asr_token_evidence(*args)
    for args in [
        (h, w, y.int()),
        (h, w.half(), y),
        (h.double(), w.double(), y),
        (h.long(), w.long(), y),
        (h, w, y.tolist()),
        (h.to_sparse(), w, y),
    ]:
        with pytest.raises(TypeError):
            asr_token_evidence(*args)
