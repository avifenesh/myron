"""Check tiny traces by walking the recorded edges backwards from every slot."""

from collections import Counter
from dataclasses import FrozenInstanceError
from itertools import permutations, product

import pytest

from myron.recipes.asr_beam_trace import BeamStep, PrefixResult, trace_reference

ROOT = BeamStep(((2, 3),), ((0, 1), (0, 0)))
END = BeamStep(((0, 5), (0, 5)), ((1, 0), (0, 1)))
DROP = BeamStep(((0,), (4, 6)), ((1, 0), (1, 1)))
HOLD = BeamStep(((0,), (4, 6)), ((1, 0), (0, 0)))


def test_order_end_loops_and_loss_after_completion():
    gold = (2, 0)
    assert trace_reference((), gold, eot=0) == PrefixResult("horizon", 0, None, 0)
    assert trace_reference((ROOT,), gold, eot=0) == PrefixResult("horizon", 1, None, 1)
    assert trace_reference((ROOT, END, DROP), gold, eot=0) == PrefixResult(
        "post_eot", 2, 2, None
    )
    assert trace_reference((ROOT, END, HOLD), gold, eot=0) == PrefixResult(
        "survived", 2, None, 1
    )
    assert trace_reference((ROOT, END, DROP), (3, 0), eot=0) == PrefixResult(
        "pruned", 1, 1, None
    )
    assert trace_reference((ROOT, END), (2, 5, 0), eot=0) == PrefixResult(
        "pruned", 1, 1, None
    )


def test_identical_winners_can_hide_different_losses():
    gold = (3, 7, 0)
    hidden = BeamStep(((7, 5), (0, 5)), END.retained)
    assert histories((ROOT, hidden)) == histories((ROOT, END))
    assert trace_reference((ROOT, hidden), gold, eot=0) == PrefixResult(
        "pruned", 1, 1, None
    )
    assert trace_reference((ROOT, END), gold, eot=0) == PrefixResult(
        "not_shortlisted", 1, 1, None
    )


def histories(steps):
    def backward(slot):
        reverse = []
        for s in reversed(steps):
            slot, j = s.retained[slot]
            reverse.append(s.shortlists[slot][j])
        assert slot == 0
        return tuple(reversed(reverse))

    return [backward(i) for i in range(len(steps[-1].retained) if steps else 1)]


def oracle(steps, gold):
    # Reconstruct every prefix independently, including the physical EOT padding.
    for t in range(len(steps)):
        expected = (gold + (0,) * len(steps))[: t + 1]
        if expected in histories(steps[: t + 1]):
            continue
        if t >= len(gold):
            return PrefixResult("post_eot", len(gold), t, None)
        offered = {
            before + (token,)
            for before, row in zip(
                histories(steps[:t]), steps[t].shortlists, strict=True
            )
            for token in row
        }
        loss = "pruned" if expected in offered else "not_shortlisted"
        return PrefixResult(loss, t, t, None)
    state = "horizon" if len(steps) < len(gold) else "survived"
    return PrefixResult(
        state, min(len(gold), len(steps)), None, histories(steps).index(expected)
    )


def extensions(steps, width, alphabet):
    choices = [
        ((0,),) if seq and seq[-1] == 0 else tuple(permutations(alphabet, width))
        for seq in histories(steps)
    ]
    for rows in product(*choices):
        edges = [(p, j) for p, row in enumerate(rows) for j in range(len(row))]
        for order in permutations(edges, width):
            yield (*steps, BeamStep(rows, order))


def test_exhaustive_tiny_beams():
    counts = Counter()
    for width, alphabet, depth in [
        (1, range(3), 4),
        (2, range(3), 2),
        (2, range(2), 3),
    ]:
        traces = [()]
        for _ in range(depth):
            traces = [
                after
                for steps in traces
                for after in extensions(steps, width, alphabet)
            ]
            for steps in traces:
                for n in range(4):
                    for prefix in product((1, 2), repeat=n):
                        gold = prefix + (0,)
                        result = trace_reference(steps, gold, eot=0)
                        assert result == oracle(steps, gold)
                        counts[result.outcome] += 1
    assert set(counts) == {
        "horizon",
        "post_eot",
        "survived",
        "pruned",
        "not_shortlisted",
    }
    assert sum(counts.values()) > 30000


@pytest.mark.parametrize(
    "ids,edges",
    [
        ((), ()),
        ([], ((0, 0),)),
        (([3],), ((0, 0),)),
        (((2,),), [(0, 0)]),
        (((2,),), ([0, 0],)),
        (((2,),), ((0,),)),
        (((2,),), ((False, 0),)),
        (((2,),), ((-1, 0),)),
        (((2,),), ((1, 0),)),
        (((2,),), ((0, 1),)),
        (((2,),), ((0, -1),)),
        (((2,),), ((0, 0.0),)),
        (((1, 1),), ROOT.retained),
        (((2, 3),), ((0, 0), (0, 0))),
        (((0, 2, 1),), ROOT.retained),
        (((0,), (2,), (1,)), ROOT.retained),
        (((-1,),), ((0, 0),)),
        (((True,),), ((0, 0),)),
        (((),), ((0, 0),)),
    ],
)
def test_bad_record(ids, edges):
    with pytest.raises(ValueError):
        BeamStep(ids, edges)


@pytest.mark.parametrize(
    "steps",
    [
        [ROOT],
        (None,),
        (END,),
        (ROOT, ROOT),
        (ROOT, BeamStep(((1,),), ((0, 0),))),
        (ROOT, HOLD),
        (ROOT, END, END),
        (ROOT, END, BeamStep(((7,), (3, 4)), DROP.retained)),
        (BeamStep(((0,),), ((0, 0),)), BeamStep(((1,),), ((0, 0),))),
    ],
)
def test_bad_trace_even_after_early_miss(steps):
    with pytest.raises(ValueError):
        trace_reference(steps, (9, 0), eot=0)


@pytest.mark.parametrize(
    "target,end",
    [
        ((1, 0), False),
        ((1, 0), 0.0),
        ((1, -1), -1),
        ((), 0),
        ([1, 0], 0),
        ((0, 1, 0), 0),
        ((False, 0), 0),
        ((2.0, 0), 0),
        ((1,), 0),
        ((-1, 0), 0),
    ],
)
def test_bad_target(target, end):
    with pytest.raises(ValueError):
        trace_reference((ROOT,), target, eot=end)


def test_nonzero_eot_and_immutable_payload():
    step = BeamStep(((3,),), ((0, 0),))
    result = trace_reference((step, step), (3,), eot=3)
    assert result == PrefixResult("survived", 1, None, 0)
    with pytest.raises(FrozenInstanceError):
        step.shortlists = ()
    with pytest.raises(FrozenInstanceError):
        result.matched = 9
