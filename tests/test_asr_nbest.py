"""Numerics, serving boundaries and real runner resume on tiny fabricated lists."""

import json
from dataclasses import replace

import pytest
import torch

from myron.backends.torch_cuda.runner import CudaEngineRunner
from myron.contracts.val_delta import ValDeltaGate
from myron.protocol import RunConfig
from myron.recipes import (
    AsrNBestRecipe,
    NBestHypothesis,
    NBestRescorer,
    expected_word_edit_loss,
    prepare_nbest_batch,
    prepare_nbest_inputs,
    word_edit_count,
    word_error_rate_tokens,
)


def hyp(text, score=0.0, x=0.0, complete=True):
    return NBestHypothesis(text, score, (x,), complete)


def row_reference(scores, edits, valid, temperature):
    terms = []
    for row, costs, mask in zip(scores, edits, valid):
        if mask.any():
            posterior = (row[mask].double() / temperature).softmax(0)
            terms.append(posterior @ (costs[mask].double() - costs[mask].min()))
    return torch.stack(terms).mean()


def test_against_row_reference_and_gradcheck():
    scores = torch.randn(6, 5, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    scores.requires_grad_()
    edits = torch.arange(30).view(6, 5) % 7
    valid = torch.arange(5)[None, :] < torch.arange(6)[:, None]
    valid[3, 0], valid[3, 4] = False, True
    loss = expected_word_edit_loss(scores, edits, valid, temperature=1.3)
    target = row_reference(scores, edits, valid, 1.3)
    (actual_grad,) = torch.autograd.grad(loss, scores)
    (target_grad,) = torch.autograd.grad(target, scores)
    torch.testing.assert_close(loss, target, rtol=0, atol=1e-12)
    torch.testing.assert_close(actual_grad, target_grad, rtol=0, atol=1e-12)
    assert torch.autograd.gradcheck(
        lambda x: expected_word_edit_loss(x, edits, valid, temperature=1.3), scores
    )
    assert not actual_grad[~valid].count_nonzero()
    assert not actual_grad[:2].count_nonzero()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_bad_padding_and_extreme_scores(dtype):
    low = -60_000 if dtype == torch.float16 else -(10**10)
    scores = torch.tensor(
        [[low, low, float("nan")], [float("-inf"), float("nan"), float("inf")]],
        dtype=dtype,
        requires_grad=True,
    )
    edits = torch.tensor([[4.0, 8.0, float("nan")], [-1.0, float("inf"), 3.0]])
    mask = torch.tensor([[True, True, False], [False] * 3])
    loss = expected_word_edit_loss(scores, edits, mask)
    assert loss.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    assert loss.item() == pytest.approx(2.0)
    loss.backward()
    assert scores.grad.tolist() == [[-1.0, 1.0, 0.0], [0.0, 0.0, 0.0]]


@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (3, 5)])
def test_entirely_masked_is_differentiable_zero(shape):
    scores = torch.full(shape, float("nan"), requires_grad=True)
    loss = expected_word_edit_loss(
        scores, torch.full_like(scores, -1), torch.zeros(shape, dtype=torch.bool)
    )
    assert loss.item() == 0
    loss.backward()
    assert scores.grad is not None and not scores.grad.count_nonzero()


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("inf"), float("nan"), 1e-100])
def test_bad_temperature(temperature):
    x = torch.ones(1, 2)
    with pytest.raises(ValueError, match="temperature"):
        expected_word_edit_loss(x, x, x.bool(), temperature=temperature)


def test_bad_metadata_and_valid_cells():
    x = torch.ones(1, 2)
    valid = x.bool()
    with pytest.raises(ValueError):
        expected_word_edit_loss(x[0], x[0], valid[0])
    with pytest.raises(ValueError):
        expected_word_edit_loss(x, x[:, :1], valid)
    with pytest.raises(TypeError):
        expected_word_edit_loss(x, x, x)
    with pytest.raises(TypeError):
        expected_word_edit_loss(x.long(), x, valid)
    with pytest.raises(TypeError):
        expected_word_edit_loss(x, x.clone().requires_grad_(), valid)
    for scores, edits in ((x, -x), (x, x * float("nan")), (x * float("inf"), x)):
        with pytest.raises(ValueError):
            expected_word_edit_loss(scores, edits, valid)


@pytest.mark.parametrize(
    ("first", "unsafe"),
    [
        ("בAPI", "לAPI"),
        ("API", "Api"),
        ("C++", "C"),
        ("API", "АPI"),
        ("aa bb", "bb aa"),
        ("3.10", "3.1"),
        ("-3", "3"),
        ("− 12", "12"),
        ("5%", "5"),
        ("13 ₪", "13"),
        ("8", "٨"),
        ("22 22", "22"),
        ("", "API"),
        ("", "2"),
        ("API", ""),
    ],
)
def test_protected_choices_are_unselectable(first, unsafe):
    row = [hyp("סעיף " + first), hyp("חיוב " + unsafe, x=1e4), hyp("חיוב " + first, x=1)]
    batch = prepare_nbest_batch([row], [row[1].text])
    assert batch.inputs.valid.tolist() == [[True, False, True]]
    model = NBestRescorer(1)
    assert model.select(batch.inputs).item() == 0
    with torch.no_grad():
        model.residual.weight.fill_(1)
    assert model.select(batch.inputs).item() == 2
    with torch.no_grad():
        model.residual.weight.fill_(float("nan"))
    assert model.select(batch.inputs).item() == 0


def test_reference_free_padding_completion_and_tie():
    row = [
        hyp("מחר בבוקר"),
        hyp("מחר  בבוקר"),
        hyp(" "),
        hyp("היום", complete=False),
        hyp("היום"),
    ]
    rows = [row, [hyp("הוא", complete=False), hyp("לא")], [hyp(""), hyp("היום")], [hyp("כן")]]
    inputs = prepare_nbest_inputs(rows)
    assert inputs.valid.tolist() == [[True, False, False, False, True]] + [[True] + [False] * 4] * 3
    assert NBestRescorer(1).select(inputs).tolist() == [0, 0, 0, 0]
    for refs in ([""] * 4, ["כן", "היום", "לא", "עוד"]):
        batch = prepare_nbest_batch(rows, refs)
        for field in ("features", "scores", "valid"):
            torch.testing.assert_close(getattr(batch.inputs, field), getattr(inputs, field), rtol=0, atol=0)


def test_invalid_lists_and_labels():
    for rows in (
        [],
        [[]],
        [[hyp("a", float("nan"))]],
        [[hyp("כן"), hyp("לא", 1.0)]],
        [[hyp("כן"), hyp("לא", x=float("inf"))]],
        [[NBestHypothesis("כן", 0.0, ())]],
        [[hyp("כן"), NBestHypothesis("לא", 0.0, (1.0, 2.0))]],
    ):
        with pytest.raises(ValueError):
            prepare_nbest_inputs(rows)
    with pytest.raises(ValueError):
        prepare_nbest_batch([[hyp("a")]], [])


def test_word_edit_and_slice_aggregation(tmp_path):
    assert word_edit_count([], ["א", "ב", "ג"]) == 3
    assert word_error_rate_tokens([], ["a"]) == 1.5
    assert word_error_rate_tokens([], []) == 0.0
    assert word_error_rate_tokens(["a"], list("bbb")) == 3.0
    clean = prepare_nbest_batch([[hyp("AA BB CC")]], ["aa bb cc"], tokenize=lambda s: s.lower().split())
    bad = prepare_nbest_batch([[hyp("א ב ג")]], ["ד"])
    silent = prepare_nbest_batch([[hyp("")], [hyp("א ב")]], ["", ""])
    recipe = AsrNBestRecipe([bad], {"primary": [clean, bad, silent]})
    state = recipe.build_state(RunConfig(tmp_path))
    metric = recipe.evaluate_slice(state, "primary", [clean, bad, silent])
    assert metric.count == 4 and metric.score == 1 - 5 / 4
    assert metric.aux == {
        "edits": 5,
        "words": 4,
        "silent": 2,
        "false_speech": 1,
        "changed": 0,
        "added": 0,
        "saved": 0,
        "exact": 2,
    }
    assert recipe.evaluate_slice(state, "silent", [silent]).score == 0.5
    with pytest.raises(ValueError):
        recipe.evaluate_slice(state, "empty", [])


def stream():
    return [prepare_nbest_batch([[hyp("כן"), hyp("לא", -0.05, v)]], ["לא"]) for v in (1.0, 0.35, 0.7)]


def test_parity_checks_real_state_and_rejects_missing_fallback(tmp_path):
    train = stream()
    cfg = RunConfig(tmp_path)
    recipe = AsrNBestRecipe(train, {"primary": train}, temperature=1.3)
    state = recipe.build_state(cfg)
    assert recipe.parity_gate(state).passed
    with torch.no_grad():
        state.model.residual.weight.fill_(1.0)
    report = recipe.parity_gate(state)
    assert not report.passed and report.greedy_match_rate == 0.0
    assert report.max_mismatch_tie_margin == pytest.approx(0.05)
    with pytest.raises(ValueError):
        AsrNBestRecipe([], {})
    with pytest.raises(ValueError):
        AsrNBestRecipe(train, {"missing": []})
    with pytest.raises(ValueError):
        recipe.build_data(replace(cfg, primary_metric="absent"))
    with pytest.raises(ValueError):
        recipe.build_state(replace(cfg, higher_is_better=False))
    train[1].inputs.valid[0, 0] = False
    with pytest.raises(ValueError):
        AsrNBestRecipe(train, {})


def test_real_runner_restart_and_non_regression(tmp_path):
    train = stream()
    contrary = prepare_nbest_batch([[hyp("כן"), hyp("לא", -0.05, 1.0)]], ["כן"])
    recipe = AsrNBestRecipe(train, {"primary": train, "guard": [contrary]}, temperature=1.3)
    cfg = RunConfig(
        tmp_path / "full",
        total_steps=7,
        lr=0.2,
        grad_accum=2,
        warmup_steps=1,
        ckpt_every=3,
        eval_every=2,
        ema_decay=0.5,
    )
    resumed = replace(cfg, run_dir=tmp_path / "restart")
    full = CudaEngineRunner(cfg).run(recipe)
    part = CudaEngineRunner(replace(resumed, stop_at_step=2)).run(recipe)
    final = CudaEngineRunner(resumed, gate=ValDeltaGate()).run(recipe)
    assert part.completed_steps == 2 and final.completed_steps == full.completed_steps == 7
    assert full.final_loss == final.final_loss < part.final_loss
    assert full.best_step == final.best_step == 0
    assert final.best_primary == 0.0 and final.best_raw_primary == 1.0

    def load(run):
        return torch.load(
            run.run_dir / "ckpt/latest/trainer_state.pt", map_location="cpu", weights_only=False
        )

    a, b = load(cfg), load(resumed)
    assert a["batches_consumed"] == b["batches_consumed"] == 14
    assert a["gate"] == b["gate"]
    for name in ("model", "optimizer", "ema", "torch_rng"):
        torch.testing.assert_close(a[name], b[name], atol=0, rtol=0)
    events = [json.loads(line) for line in (resumed.run_dir / "log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in events if r["event"] == "step"] == list(range(1, 8))
    assert "HOLD:guard" in events[-1]["log"]


def test_padded_features_and_invalid_text_cannot_contaminate_gradients(tmp_path):
    row = [hyp("הפגישה"), hyp("הפניה", -0.1, 1.0), hyp("א\ufffd"), hyp("...")]
    batch = prepare_nbest_batch([row], ["הפניה"])
    assert batch.inputs.valid.tolist() == [[True, True, False, False]]
    batch.inputs.features[~batch.inputs.valid] = torch.nan
    recipe = AsrNBestRecipe([batch], {})
    state = recipe.build_state(RunConfig(tmp_path))
    assert recipe.parity_gate(state).passed
    loss, _ = recipe.forward_and_loss(state, batch)
    loss.backward()
    assert state.model.residual.weight.grad.item() < 0
    with pytest.raises(ValueError):
        AsrNBestRecipe([replace(batch, words=-batch.words)], {})
    batch.inputs.features[0, 0] = torch.nan
    with pytest.raises(ValueError):
        AsrNBestRecipe([batch], {})
