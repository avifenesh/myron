"""Ordered coverage, padding, resumption, and per-utterance bounds."""

from __future__ import annotations

from itertools import product
from types import SimpleNamespace

import pytest

from myron.recipes.asr_transducer_batches import plan_asr_transducer_batches

MAX = 2**31 - 1


def plan(rows, target=48, cap=None, vocab=4):
    return plan_asr_transducer_batches(
        rows, vocab_size=vocab, max_padded_logits=target, max_singleton_logits=cap
    )


def test_stable_indices_and_immutable_input_copy():
    rows = [[3, 1], [1, 0], [2, 2], [1, 1], [3, 1], [1, 0]]
    got = plan(rows)
    assert [g.indices for g in got.groups] == [(3, 0), (4,), (2,), (1, 5)]
    assert got.lengths == (((1, 1), (3, 1)), ((3, 1),), ((2, 2),), ((1, 0), (1, 0)))
    assert [g.padded_logits for g in got.groups] == [48, 24, 24, 8]
    assert got.groups[0].max_frames == 3 and got.groups[0].max_targets == 1
    assert not any(g.singleton_exception for g in got.groups)
    before = got.resume_identity("first")
    rows[0][0] = 1
    assert got.groups[0].lengths[1] == (3, 1)
    assert before == got.resume_identity("first")
    with pytest.raises(AttributeError):
        got.groups[0].indices = ()
    with pytest.raises(TypeError):
        got.lengths[0][0] = (2, 0)


def test_cross_axis_padding_prevents_false_fit():
    # The individual costs total 48, but the padded pair needs 128 elements.
    got = plan([(4, 1), (1, 3)])
    assert got.lengths == (((4, 1),), ((1, 3),))
    assert sum(g.padded_logits for g in got.groups) == 48


def test_exception_only_admits_single_rows():
    rows = [(1, 1), (1, 1), (5, 2), (1, 0), (6, 0), (1, 0)]
    with pytest.raises(ValueError, match="Utterance 2"):
        plan(rows, 16)
    with pytest.raises(ValueError, match="Utterance 2"):
        plan(rows, 16, 59)
    got = plan(rows, 16, 60)
    assert [g.indices for g in got.groups] == [(0, 1), (2,), (3,), (4,), (5,)]
    assert [g.singleton_exception for g in got.groups] == [
        False,
        True,
        False,
        True,
        False,
    ]
    assert got == plan(rows, 16, 60)
    assert got.groups == plan(rows, 16, 500).groups
    assert got.groups != plan(rows, 500).groups


def test_quiet_only_is_bounded_and_keeps_input_order():
    got = plan([(3, 0), (2, 0), (1, 0), (4, 0)], target=24)
    assert [g.indices for g in got.groups] == [(0, 1), (2,), (3,)]
    assert [g.padded_logits for g in got.groups] == [24, 4, 16]


def test_index_limit_before_tensor_allocation():
    edge = plan([(1, 0)], MAX, vocab=MAX)
    assert edge.groups[0].padded_logits == MAX
    for rows in ([(2**29, 0)], [(1, 2**29 - 1)]):
        with pytest.raises(ValueError, match="int32"):
            plan(rows, MAX)
    split = plan([(2**28, 0)] * 2, MAX)
    assert len(split.groups) == 2 and all(
        g.padded_logits == 2**30 for g in split.groups
    )
    assert not plan([(2, 1)], 16, 16).groups[0].singleton_exception


@pytest.mark.parametrize(
    "rows",
    [
        None,
        [],
        1,
        "",
        ["ab"],
        [(1,)],
        [(1, 1, 1)],
        [[1, None]],
        [(False, 1)],
        [(1, True)],
        [(1, 1.0)],
        [(1.0, 0)],
        [(0, 1)],
        [(1, -1)],
        [(MAX + 1, 0)],
        [(1, MAX)],
    ],
)
def test_invalid_lengths(rows):
    with pytest.raises(ValueError):
        plan(rows)


@pytest.mark.parametrize(
    "opts",
    [
        {"vocab": 1},
        {"vocab": True},
        {"vocab": 2.5},
        {"vocab": MAX + 1},
        {"target": 0},
        {"target": True},
        {"target": 48.0},
        {"target": MAX + 1},
        {"cap": False},
        {"cap": 60.0},
        {"cap": 47},
        {"cap": MAX + 1},
    ],
)
def test_invalid_budgets(opts):
    with pytest.raises(ValueError):
        plan([(1, 1)], **opts)


def test_identity_includes_data_policy_and_order():
    rows = [(1, 1), (2, 1)]
    a = plan(rows)
    key = a.resume_identity("a")
    assert len(bytes.fromhex(key)) == 32
    assert key == plan(tuple(rows)).resume_identity("a")
    assert key != a.resume_identity("b")
    for b in (
        plan(rows[::-1]),
        plan(rows, 49),
        plan(rows, 48, 48),
        plan(rows, 48, 50),
        plan(rows, vocab=5),
    ):
        assert b.resume_identity("a") != key
    for invalid in ("", " \n", None, 5):
        with pytest.raises(ValueError):
            a.resume_identity(invalid)


def test_coverage_and_longest_legal_prefixes():
    def cost(ids):
        return (
            len(ids)
            * 4
            * max(rows[i][0] for i in ids)
            * (1 + max(rows[i][1] for i in ids))
        )

    for rows in product(((2, 1), (4, 1), (1, 3), (3, 0), (5, 2)), repeat=4):
        result = plan(rows, 32, 60)
        order = sorted(
            range(4),
            key=lambda i: (rows[i][1], rows[i][0], i) if rows[i][1] else (4, 0, i),
        )
        assert [i for g in result.groups for i in g.indices] == order
        for j, g in enumerate(result.groups):
            assert g.padded_logits == cost(g.indices)
            assert g.lengths == tuple(rows[i] for i in g.indices)
            assert all(bool(u) == bool(g.max_targets) for _, u in g.lengths)
            assert g.singleton_exception == (g.padded_logits > 32)
            if g.singleton_exception:
                assert len(g.indices) == 1 and g.padded_logits <= 60
            if j + 1 < len(result.groups):
                nxt = result.groups[j + 1]
                if bool(nxt.max_targets) == bool(g.max_targets):
                    assert cost((*g.indices, nxt.indices[0])) > 32


def test_accumulation_and_checked_restart(tmp_path):
    torch = pytest.importorskip("torch")
    from myron.backends.torch_cuda import runner
    from myron.protocol import RunConfig
    from myron.recipes.asr_transducer import asr_transducer_accumulation_scales

    rows = [(1, 1), (1, 1), (5, 2), (2, 0)]
    a = plan(rows, 16, 60)
    b = plan(rows, 16, 61)
    assert a.groups == b.groups
    factors = asr_transducer_accumulation_scales(a.lengths)
    assert factors == pytest.approx([6 / 4.08, 6 / 4.08, 0.24 / 4.08])
    cfg = RunConfig(tmp_path, grad_accum=len(a.groups))
    engine = runner.CudaEngineRunner(cfg)

    def signature(batch_plan, source):
        recipe = SimpleNamespace(
            resume_identity=lambda: batch_plan.resume_identity(source)
        )
        return runner._resume_signature(recipe, cfg, engine.gate, 1)

    rng_before = torch.get_rng_state()
    with torch.random.fork_rng(devices=[]):
        model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    engine._resume_identity = signature(a, "ordered-stream")
    engine._atomic_save_ckpt(tmp_path, 1, len(a.groups), model, optimizer, None)
    before = model.weight.detach().clone()
    with torch.no_grad():
        model.weight.add_(1)
    for other, source in ((b, "ordered-stream"), (a, "new-stream")):
        engine._resume_identity = signature(other, source)
        with pytest.raises(ValueError, match="input stream"):
            engine._try_resume(tmp_path, model, optimizer, None)
        assert torch.equal(model.weight, before + 1)
    engine._resume_identity = signature(plan(rows, 16, 60), "ordered-stream")
    assert engine._try_resume(tmp_path, model, optimizer, None) == (1, 3)
    assert torch.equal(model.weight, before)
    assert torch.equal(torch.get_rng_state(), rng_before)
