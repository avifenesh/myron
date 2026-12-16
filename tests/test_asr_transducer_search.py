"""Independent probability-space controls for capped transducer search."""

import dataclasses
import itertools
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from myron.asr_transducer_scores import asr_transducer_logprob
from myron.asr_transducer_search import (
    TransducerBeam,
    TransducerHypothesis,
)
from myron.asr_transducer_search import (
    asr_transducer_beam_search as search,
)


def _table(vocab):
    def probs(t, p):
        seed = [312, t, len(p), *p]
        x = np.random.default_rng(seed).uniform(0.03, 1.0, vocab)
        return x / x.sum()

    return probs


def _batch(probs):
    def generate(t, prefixes):
        assert type(t) is int and isinstance(prefixes, tuple)
        assert len(prefixes) == len(set(prefixes)) > 0
        assert all(
            type(x) is tuple and all(type(tok) is int for tok in x) for x in prefixes
        )
        with np.errstate(divide="ignore"):
            return np.log(np.stack([probs(t, p) for p in prefixes]))

    return generate


def _all_paths(probs, frames, cap, blank):
    result = defaultdict(float)

    def visit(t, p, depth, prob):
        if t == frames:
            result[p] += prob
            return
        for y, v in enumerate(probs(t, p)):
            if v == 0:
                continue
            if y == blank:
                visit(t + 1, p, 0, prob * v)
            elif depth + 1 == cap:
                visit(t + 1, (*p, y), 0, prob * v)
            else:
                visit(t, (*p, y), depth + 1, prob * v)

    visit(0, (), 0, 1.0)
    return result


def _all_children(probs, frames, cap, blank, width):
    lost = []
    calls = rows = 0

    def top(d):
        order = sorted(d, key=lambda p: (-d[p], p))
        lost.extend(d[p] for p in order[width:])
        return {p: d[p] for p in order[:width]}

    active = {(): 1.0}
    for t in range(frames):
        end = defaultdict(float)
        for k in range(cap):
            if not active:
                break
            calls += 1
            rows += len(active)
            more = defaultdict(float)
            for p, a in active.items():
                for y, b in enumerate(probs(t, p)):
                    if b == 0:
                        continue
                    if y == blank:
                        end[p] += a * b
                    elif k + 1 == cap:
                        end[(*p, y)] += a * b
                    else:
                        more[(*p, y)] += a * b
            active = top(more)
        active = top(end)
    return active, math.fsum(lost), calls, rows


def _exact(probs, n, p, b, k):
    b_lp = np.zeros((n, len(p) + 1))
    y_lp = np.zeros((n, len(p)))
    for t, u in itertools.product(range(n), range(len(p) + 1)):
        r = probs(t, p[:u])
        b_lp[t, u] = math.log(r[b])
        if u < len(p):
            y_lp[t, u] = math.log(r[p[u]])
    return asr_transducer_logprob(b_lp, y_lp, max_symbols_per_frame=k)


def _verify(beam, targets, lost):
    assert isinstance(beam, TransducerBeam)
    assert tuple(q.tokens for q in beam.hypotheses) == tuple(targets)
    for h in beam.hypotheses:
        assert h.pruned_logprob == pytest.approx(math.log(targets[h.tokens]), abs=2e-11)
    if not lost:
        assert beam.omitted_logprob == -math.inf
    else:
        assert beam.omitted_logprob == pytest.approx(math.log(lost), abs=2e-11)
    total = math.fsum(math.exp(h.pruned_logprob) for h in beam.hypotheses)
    assert total + math.exp(beam.omitted_logprob) == pytest.approx(1.0, abs=2e-11)


@pytest.mark.parametrize(
    "n,k,v,b", [(1, 1, 1, 0), (3, 2, 3, 0), (2, 3, 3, 1), (1, 10, 2, 1), (3, 1, 5, 4)]
)
def test_exhaustive(n, k, v, b):
    probs = _table(v)
    paths = _all_paths(probs, n, k, b)
    expected = dict(sorted(paths.items(), key=lambda x: (-x[1], x[0])))
    result = search(
        n, _batch(probs), blank_id=b, beam_size=len(paths), max_symbols_per_frame=k
    )
    _verify(result, expected, 0.0)
    for h in result.hypotheses:
        assert h.pruned_logprob == pytest.approx(
            _exact(probs, n, h.tokens, b, k), abs=2e-11
        )


@pytest.mark.parametrize("k", [1, 2, 4, 10])
@pytest.mark.parametrize("width", [1, 2, 5, 9])
def test_bounded_matches_all_children(k, width):
    p = _table(6)
    targets, lost, calls, rows = _all_children(p, 6, k, 3, width)
    result = search(6, _batch(p), blank_id=3, beam_size=width, max_symbols_per_frame=k)
    _verify(result, targets, lost)
    assert result.calls == calls and result.joint_rows == rows <= 6 * k * width
    for h in result.hypotheses:
        assert h.pruned_logprob <= _exact(p, 6, h.tokens, 3, k) + 2e-11


def test_merge_before_frame_cut():
    def p(t, seq):
        if not t:
            return [0.56, 0.44, 0.0, 0.0]
        return [0.55, 0.15, 0.15, 0.15] if seq else [0.01, 0.24, 0.37, 0.38]

    result = search(2, _batch(p), blank_id=0, beam_size=2, max_symbols_per_frame=1)
    # Arc to (1,) is outside the local top two. Merging the blank makes it first.
    assert result.merges == 1
    _verify(
        result,
        {(1,): 0.56 * 0.24 + 0.44 * 0.55, (3,): 0.56 * 0.38},
        1 - (0.56 * 0.24 + 0.44 * 0.55 + 0.56 * 0.38),
    )


def test_discarded_alignment_can_lead_to_retained_sequence():
    def p(t, s):
        return [0.6, 0.4] if not t else [0.2, 0.8] if not s else [1.0, 0.0]

    beam = search(2, _batch(p), blank_id=0, beam_size=1, max_symbols_per_frame=1)
    _verify(beam, {(1,): 0.48}, 0.52)
    assert _all_paths(p, 2, 1, 0)[(1,)] == pytest.approx(0.88)


def test_width_one_is_not_greedy():
    def p(t, seq):
        return [0.4, 0.6] if not seq else [0.5, 0.5]

    answer = search(1, _batch(p), blank_id=0, beam_size=1, max_symbols_per_frame=2)
    # Greedy emits a label with probability .6 but no completion keeps that much.
    _verify(answer, {(): 0.4}, 0.6)


def test_explicit_ties_repair_row_then_token_order():
    def p(t, s):
        if not t:
            return [0.0, 0.5, 0.0, 0.5]
        return [0.5, 0.0, 0.5, 0.0]

    beam = search(2, _batch(p), blank_id=1, beam_size=2, max_symbols_per_frame=1)
    # Child (2,) precedes (3,0), check ordinary ties first.
    _verify(beam, {(0,): 0.25, (2,): 0.25}, 0.5)

    def overlap(t, s):
        if not t:
            return [0.5, 0.5, 0.0, 0.0]
        return [0.0, 0.0, 0.5, 0.5]

    tied = search(2, _batch(overlap), blank_id=1, beam_size=2, max_symbols_per_frame=1)
    # Parent () is first, yet (0,2) and (0,3) are the two smallest children.
    _verify(tied, {(0, 2): 0.25, (0, 3): 0.25}, 0.5)
    assert tied == search(
        2, _batch(overlap), blank_id=1, beam_size=2, max_symbols_per_frame=1
    )


def test_no_retained_prefix_aliasing():
    with pytest.raises(dataclasses.FrozenInstanceError):
        TransducerHypothesis((), 0.0).tokens = (1,)
    z = np.zeros((1, 13088), np.float32)
    z.flags.writeable = False
    out = search(1, lambda t, p: z, blank_id=13, beam_size=4, max_symbols_per_frame=1)
    assert [h.tokens for h in out.hypotheses] == [(), (0,), (1,), (2,)]
    assert not z.flags.writeable and not z.any()
    with pytest.raises(dataclasses.FrozenInstanceError):
        out.hypotheses = ()


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_noncontiguous_and_blank_only(dtype):
    x = np.array([[-np.inf, 0.0, -np.inf]], dtype=dtype)[:, ::-1]
    before = x.copy()
    out = search(5, lambda t, p: x, blank_id=1, beam_size=7, max_symbols_per_frame=10)
    _verify(out, {(): 1.0}, 0.0)
    assert out.joint_rows == out.calls == 5
    np.testing.assert_array_equal(x, before)


def test_omission_underflow_and_offset():
    def predict(t, p):
        return np.broadcast_to([20001.0, 19001.0, 19001.0], (len(p), 3))

    previous = np.geterr()
    with np.errstate(all="raise"):
        out = search(1, predict, blank_id=0, beam_size=1, max_symbols_per_frame=1)
    assert previous == np.geterr()
    assert out.hypotheses == (TransducerHypothesis((), 0.0),)
    assert out.omitted_logprob == pytest.approx(math.log(2) - 1000, abs=2e-11)
    x = search(
        1, lambda t, p: [[0.0, -45.0]], blank_id=0, beam_size=1, max_symbols_per_frame=1
    )
    assert x.hypotheses[0].pruned_logprob < 0.0
    assert x.omitted_logprob == -45.0


@pytest.mark.parametrize(
    "field,value",
    [
        ("frames", 0),
        ("frames", True),
        ("frames", 1.0),
        ("beam_size", 0),
        ("beam_size", True),
        ("beam_size", -1),
        ("max_symbols_per_frame", None),
        ("max_symbols_per_frame", 0),
        ("max_symbols_per_frame", 1.0),
        ("blank_id", False),
        ("blank_id", -1),
        ("blank_id", 2),
    ],
)
def test_options(field, value):
    args = {"frames": 2, "blank_id": 1, "beam_size": 2, "max_symbols_per_frame": 2}
    args[field] = value
    with pytest.raises(ValueError):
        search(logits=lambda t, p: np.zeros((len(p), 2)), **args)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((0, 1)),
        np.zeros((1, 0)),
        np.zeros(1),
        np.zeros((2, 2)),
        np.zeros((1, 1, 2)),
        [["a"]],
        [[True]],
        [[1]],
        [[complex(1)]],
        [[np.inf, 1.0]],
        [[np.nan, 1.0]],
        [[-np.inf, -np.inf]],
        np.ma.array([[1.0]], mask=False),
        [[np.finfo(float).max, -np.finfo(float).max]],
    ],
)
def test_reject_invalid(bad):
    with pytest.raises(ValueError):
        search(1, lambda t, p: bad, blank_id=0, beam_size=1, max_symbols_per_frame=1)


def test_vocab_drift_and_exception():
    with pytest.raises(ValueError):
        search(
            2,
            lambda t, p: np.zeros((len(p), 2 + t)),
            blank_id=0,
            beam_size=2,
            max_symbols_per_frame=1,
        )
    with pytest.raises(TypeError):
        search(1, None, blank_id=0, beam_size=2, max_symbols_per_frame=1)

    def worker(t, p):
        raise RuntimeError("stopped")

    with pytest.raises(RuntimeError, match="stopped"):
        search(1, worker, blank_id=0, beam_size=2, max_symbols_per_frame=1)


def test_prepare_nbest_without_supervision():
    from myron.recipes.asr_nbest import NBestHypothesis, prepare_nbest_inputs

    p = [[3.0, 2.0, 1.0, 0.0, -np.inf]]
    beam = search(1, lambda t, seq: p, blank_id=4, beam_size=4, max_symbols_per_frame=1)
    vocab = ["אחד", "שניים", "אחד", "three"]
    candidates = [
        NBestHypothesis(vocab[h.tokens[0]], h.pruned_logprob, (float(len(h.tokens)),))
        for h in beam.hypotheses
    ]
    batch = prepare_nbest_inputs([candidates])
    assert batch.valid.tolist() == [[True, True, False, False]]
    assert batch.scores[0, 0].item() == pytest.approx(beam.hypotheses[0].pruned_logprob)


def test_no_torch_dependency():
    program = """
import sys
from pathlib import Path
class NoTorch:
    def find_spec(self,fullname,path=None,target=None):
        if fullname.partition('.')[0]=='torch':
            raise ModuleNotFoundError('blocked',name='torch')
sys.path.insert(0,sys.argv[1])
sys.meta_path.insert(0,NoTorch())
import myron.asr_transducer_search as s
assert Path(s.__file__).resolve()==Path(sys.argv[1])/'myron/asr_transducer_search.py'
beam=s.asr_transducer_beam_search(1,lambda t,p:[[1.]],blank_id=0,beam_size=1,max_symbols_per_frame=1)
assert beam.hypotheses[0].tokens==()and 'torch'not in sys.modules
"""
    subprocess.run(
        [
            sys.executable,
            "-IB",
            "-c",
            program,
            str(Path(__file__).resolve().parents[1]),
        ],
        check=True,
        timeout=30,
    )
