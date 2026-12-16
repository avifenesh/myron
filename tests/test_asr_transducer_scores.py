"""Independent path enumeration, ordinary RNN-T parity and CPU-only imports."""

from __future__ import annotations

import math
import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from myron.asr_transducer_scores import asr_transducer_logprob as score


def enumerated(b, y, cap):
    """Multiply in probability space by enumerating labels emitted per frame."""
    t, n = y.shape
    count = n if cap is None else min(cap, n)
    terms = []
    for path in product(range(count + 1), repeat=t):
        if sum(path) != n:
            continue
        u = 0
        weight = 1.0
        for i, length in enumerate(path):
            for j in range(length):
                weight *= y[i, u + j]
            u += length
            if length != cap:
                weight *= b[i, u]
        terms.append(weight)
    total = math.fsum(terms)
    return math.log(total) if total else -math.inf


@pytest.mark.parametrize("cap", [None, 1, 2, 3, 4, 13])
def test_all_tiny_frame_allocations(cap):
    rng = np.random.default_rng(303)
    for t, u in product(range(1, 5), range(5)):
        b = rng.uniform(0.01, 0.8, size=(t, u + 1))
        y = rng.uniform(0.01, 0.99, size=(t, u)) * (1 - b[:, :-1])
        ref = enumerated(b, y, cap)
        actual = score(np.log(b), np.log(y), max_symbols_per_frame=cap)
        assert type(actual) is float
        assert actual == pytest.approx(ref, abs=2e-12)


@pytest.mark.parametrize("cap", [1, 2, 4])
def test_total_mass_for_single_nonblank_symbol(cap):
    t = 3
    # All reachable transcripts of a two-symbol transducer, including empty.
    mass = []
    for u in range(t * cap + 1):
        b = np.full((t, u + 1), math.log(0.25))
        y = np.full((t, u), math.log(0.75))
        mass.append(math.exp(score(b, y, max_symbols_per_frame=cap)))
    assert math.fsum(mass) == pytest.approx(1.0, abs=2e-14)


@pytest.mark.parametrize("cap", [1, 3, 10])
def test_forced_advance_can_reverse_ranking(cap):
    b = [[math.log(0.25)] + [-math.inf] * (cap - 1) + [math.log(0.1)]]
    y = [[math.log(0.75)] + [0.0] * (cap - 1)]
    empty = score([[b[0][0]]], [[]], max_symbols_per_frame=cap)
    normal = score(b, y)
    capped = score(b, y, max_symbols_per_frame=cap)
    assert normal < empty < capped
    assert normal == pytest.approx(math.log(0.075), abs=2e-12)
    assert capped == pytest.approx(math.log(0.75), abs=2e-12)
    assert score(b, y, max_symbols_per_frame=cap + 1) == normal


def test_only_one_legal_alignment_and_no_legal_alignment():
    z = -math.inf
    b = [[z, 0.0, z], [z, z, 0.0]]
    y = [[0.0, z], [z, 0.0]]
    for cap in (None, 1, 2):
        assert score(b, y, max_symbols_per_frame=cap) == 0.0
        assert score(b, [[0.0, z], [z, z]], max_symbols_per_frame=cap) == z
    assert score([[z]], [[]]) == z
    assert score([[0, 0, 0]], [[z, z]], max_symbols_per_frame=1) == z


def test_extreme_penalties_and_underflow():
    b = [[-1234.0], [-2345.0]]
    assert score(b, [[], []]) == -3579.0
    # Avoid subtraction of adjacent prefix sums which erases the cheap path.
    b = [[-math.inf, -0.25], [0.0, -0.125]]
    y = [[-0.125], [-1e25]]
    assert score(b, y) == -0.5
    assert score(b, y, max_symbols_per_frame=1) == -0.25
    with pytest.raises(ValueError, match="float64"):
        score([[-1e308], [-1e308]], [[], []])


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_noncontiguous_read_only_and_rounded_logs(dtype):
    b = np.full((3, 8), math.log(0.3), dtype=dtype)[:, ::2]
    y = np.full((3, 6), math.log(0.7), dtype=dtype)[::-1, ::2]
    b.flags.writeable = y.flags.writeable = False
    value = score(b, y, max_symbols_per_frame=2)
    ref = enumerated(np.exp(b.astype(float)), np.exp(y.astype(float)), 2)
    assert value == pytest.approx(ref, abs=2e-12)


@pytest.mark.parametrize("cap", [0, -1, False, True, 2.0, "3", np.int64(1)])
def test_bad_limit(cap):
    with pytest.raises(ValueError):
        score([[0.0]], [[]], max_symbols_per_frame=cap)


@pytest.mark.parametrize(
    "b,y",
    [
        (np.empty((0, 1)), np.empty((0, 0))),
        ([[]], [[]]),
        ([], []),
        ([[0]], [[0, 0]]),
        ([[0, 0]], [[0], [0]]),
        ([[[0]]], [[]]),
        ([[True]], [[]]),
        ([[1j]], [[]]),
        ([["-1"]], [[]]),
        (np.ma.array([[-1]], mask=True), [[]]),
        ([[math.nan]], [[]]),
        ([[math.inf]], [[]]),
        ([[0.1]], [[]]),
        ([[-1, -1]], [[math.nan]]),
        ([[-1, -1]], [[math.inf]]),
        ([[-1, -1]], [[0.01]]),
        ([[-0.01, 0]], [[-0.01]]),
    ],
)
def test_invalid_transitions(b, y):
    with pytest.raises(ValueError):
        score(b, y)


def test_existing_token_loss_on_repeated_labels_and_padding():
    torch = pytest.importorskip("torch")
    from myron.recipes.asr_transducer import asr_transducer_loss

    gen = torch.Generator().manual_seed(79)
    x = torch.randn((2, 5, 4), dtype=torch.float64, generator=gen)
    y = torch.randn((2, 4, 4), dtype=torch.float64, generator=gen)
    ids = torch.tensor([[2, 2, 1], [-1, -1, -1]])
    frames = torch.tensor([5, 3])
    lengths = torch.tensor([3, 0])

    def joint(a, b):
        return torch.tanh(a + b)

    with torch.inference_mode():
        losses = asr_transducer_loss(
            joint,
            x,
            y,
            ids,
            frames,
            lengths,
            vocab_size=4,
            blank_id=3,
            max_logits=20,
            reduction="none",
        )
        for i in range(2):
            t, u = int(frames[i]), int(lengths[i])
            logits = joint(x[i, :t, None], y[i, None, : u + 1])
            p = logits.log_softmax(-1).numpy()
            selected = p[:, np.arange(u), ids[i, :u].numpy()]
            actual = score(p[:, :, 3], selected)
            assert -actual == pytest.approx(float(losses[i]), abs=2e-12)


def test_clean_import_without_torch():
    root = Path(__file__).resolve().parents[1]
    program = """
import sys
from pathlib import Path
class NoTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition('.')[0]=='torch':
            raise ModuleNotFoundError('torch blocked',name='torch')
sys.path.insert(0,sys.argv[1])
sys.meta_path.insert(0,NoTorch())
import myron.asr_transducer_scores as scores
assert Path(scores.__file__).resolve()==Path(sys.argv[1])/'myron/asr_transducer_scores.py'
assert scores.asr_transducer_logprob([[-1.0]],[[]])==-1.0
assert 'torch' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-IB", "-c", program, str(root)], check=True, timeout=30
    )
