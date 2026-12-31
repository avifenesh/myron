"""Audit 2026-12-29, group "runners": MLX and CUDA runners, WiSE-FT.

The MLX tests drive the real MlxEngineRunner on the MLX CPU device. They need no torch and skip where mlx is missing.
The torch tests run on CPU.
"""

from __future__ import annotations

import io
import json
import multiprocessing
import os
import random
import signal
import warnings
from pathlib import Path

import numpy as np
import pytest

from myron.backends.mlx_metal.runner import MlxEngineRunner, MlxTrainState
from myron.contracts.val_delta import ValDeltaGate
from myron.protocol import ParityReport, RunConfig, SliceMetric, SliceScores

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
except ImportError:  # the MLX tests run on a Mac env without torch
    torch = F = nn = None

needs_torch = pytest.mark.skipif(torch is None, reason="torch not installed")


class _RecordingGate(ValDeltaGate):
    def __init__(self) -> None:
        super().__init__()
        self.decisions = []

    def evaluate(self, current):
        self.decisions.append(super().evaluate(current))
        return self.decisions[-1]


# ---------------------------------------------------------------------------------------------
# MLX runner
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def mx():
    """mlx.core on its CPU device: a test must not use a GPU that other work shares."""
    core = pytest.importorskip("mlx.core")
    device = core.default_device()
    core.set_default_device(core.cpu)
    yield core
    core.set_default_device(device)


def _mlx_cfg(run_dir: Path, **kw) -> RunConfig:
    base = dict(
        total_steps=9, lr=0.05, warmup_steps=0, min_lr_ratio=1.0, weight_decay=0.0, max_grad_norm=0.0,
        eval_every=0, ckpt_every=3,
    )
    return RunConfig(run_dir=run_dir, **{**base, **kw})


def _arrays(tree) -> dict[str, np.ndarray]:
    from mlx.utils import tree_flatten

    return {k: np.array(v) for k, v in tree_flatten(tree)}


def _best(run_dir: Path) -> dict[str, np.ndarray]:
    import mlx.core as mx

    return {k: np.array(v) for k, v in mx.load(str(run_dir / "best" / "weights.safetensors")).items()}


def _assert_same(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> None:
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


class _MlxRecipe:
    def parity_gate(self, state):
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)


# Scores of slices a and b by optimizer step: step 1 is the best, steps 2 and 3 regress b against step 0.
_SCORES = {0: (0.60, 0.60), 1: (0.70, 0.62), 2: (0.66, 0.50), 3: (0.65, 0.49)}


class _StepCounter(_MlxRecipe):
    """One weight that counts optimizer steps (gradient -1, AdamW, lr 1), so scores can be scripted by step."""

    def __init__(self, evals: bool = True) -> None:
        self.evals = evals

    def build_state(self, cfg):
        import mlx.core as mx
        import mlx.nn as mnn

        self.model = mnn.Linear(1, 1, bias=False)
        self.model.weight = mx.zeros((1, 1))
        return MlxTrainState(model=self.model)

    def build_data(self, cfg):
        import mlx.core as mx

        one = mx.ones((1, 1))
        return [one], ({"a": [one], "b": [one]} if self.evals else {})

    def forward_and_loss(self, state, batch):
        return -state.model(batch).sum(), {}

    def evaluate_slice(self, state, name, batches):
        a, b = _SCORES[round(state.model.weight.item())]
        return SliceMetric(a if name == "a" else b, 200, {"aux": a - b})


def _counter_cfg(run_dir: Path, **kw) -> RunConfig:
    return _mlx_cfg(run_dir, **{**dict(total_steps=3, lr=1.0, eval_every=1, ckpt_every=1), **kw})


def test_mlx_resume_keeps_the_gate_and_the_best_checkpoint(mx, tmp_path):
    """R4-2, R2-8, L5-6: the first eval after a resume became "step 0" and overwrote best/."""
    whole, first, second = _RecordingGate(), _RecordingGate(), _RecordingGate()
    a = MlxEngineRunner(_counter_cfg(tmp_path / "whole"), gate=whole).run(_StepCounter())
    MlxEngineRunner(_counter_cfg(tmp_path / "split", stop_at_step=1), gate=first).run(_StepCounter())
    b = MlxEngineRunner(_counter_cfg(tmp_path / "split"), gate=second).run(_StepCounter())

    assert a.best_step == b.best_step == 1
    assert a.best_primary == b.best_primary == pytest.approx(0.66)
    assert a.best_raw_primary == b.best_raw_primary
    assert second.step0 == whole.step0 and second.step0.step == 0
    assert first.decisions + second.decisions == whole.decisions
    held = second.decisions[0]
    assert held.step == 2 and not held.promote_best and [name for name, _, _ in held.breaches] == ["b"]
    assert _best(tmp_path / "split")["weight"].item() == pytest.approx(1.0)
    _assert_same(_best(tmp_path / "split"), _best(tmp_path / "whole"))


def test_mlx_stops_before_it_trains_when_a_slice_is_empty(mx, tmp_path):
    """The gate would hold every checkpoint of such a run, and best/ would never be written."""

    class Recipe(_StepCounter):
        def evaluate_slice(self, state, name, batches):
            return SliceMetric(float("nan"), 0) if name == "b" else super().evaluate_slice(state, name, batches)

    recipe = Recipe()
    with pytest.raises(ValueError, match="nothing to score in b,"):
        MlxEngineRunner(_counter_cfg(tmp_path)).run(recipe)
    assert recipe.model.weight.item() == 0.0 and not (tmp_path / "best").exists()


def test_mlx_names_a_slice_that_is_empty_later(mx, tmp_path):
    class Recipe(_StepCounter):
        def evaluate_slice(self, state, name, batches):
            metric = super().evaluate_slice(state, name, batches)
            return SliceMetric(float("nan"), 0) if name == "b" and state.model.weight.item() > 1.5 else metric

    with pytest.warns(UserWarning, match="score of b is NaN at step 2, .* holds this checkpoint: there is nothing"):
        assert MlxEngineRunner(_counter_cfg(tmp_path)).run(Recipe()).best_step == 1


def test_mlx_says_after_a_resume_that_step_0_holds_every_checkpoint(mx, tmp_path):
    class Recipe(_StepCounter):
        def evaluate_slice(self, state, name, batches):
            metric = super().evaluate_slice(state, name, batches)
            return SliceMetric(float("nan"), 200) if name == "b" and not state.model.weight.item() else metric

    with pytest.warns(UserWarning, match="score of b is NaN at step 0, .* holds every checkpoint"):
        MlxEngineRunner(_counter_cfg(tmp_path, stop_at_step=1)).run(Recipe())
    with pytest.warns(UserWarning, match="score of b was NaN at step 0, .* holds every checkpoint of this run"):
        MlxEngineRunner(_counter_cfg(tmp_path)).run(Recipe())
    assert not (tmp_path / "best").exists()


def test_mlx_checkpoint_holds_the_scores_a_recipe_reports(mx, tmp_path):
    """R4-2: a score may be a NumPy or MLX scalar, and an aux value that is no number stopped the first checkpoint."""

    class Recipe(_StepCounter):
        def evaluate_slice(self, state, name, batches):
            metric = super().evaluate_slice(state, name, batches)
            aux = {"np": np.float32(0.5), "mx": mx.array(0.25), "note": "greedy", "none": None, "rows": [1, 2]}
            return SliceMetric(np.float32(metric.score), np.int64(metric.count), aux)

    whole, second = _RecordingGate(), _RecordingGate()
    MlxEngineRunner(_counter_cfg(tmp_path / "whole"), gate=whole).run(Recipe())
    MlxEngineRunner(_counter_cfg(tmp_path / "split", stop_at_step=1)).run(Recipe())
    MlxEngineRunner(_counter_cfg(tmp_path / "split"), gate=second).run(Recipe())
    aux = {"np": 0.5, "mx": 0.25, "note": "greedy", "none": None, "rows": [1, 2]}
    assert second.step0.slices["a"] == SliceMetric(float(np.float32(0.60)), 200, aux)
    assert second.decisions == whole.decisions[-2:]


def test_mlx_gate_state_survives_the_checkpoint_json():
    """R4-2, without MLX: the gate comes back from the JSON in the checkpoint with every decision field intact."""
    from myron.backends.mlx_metal.runner import _gate_state, _restore_gate

    gate = ValDeltaGate()
    for step, primary in ((None, None), (0, 0.1 + 0.2), (1, float("-inf")), (2, 0.7)):
        if step is not None:
            gate.evaluate(SliceScores(step, primary, {"a": SliceMetric(primary, 80, {"hits": 3.0})}))
        restored = ValDeltaGate()
        _restore_gate(restored, json.loads(json.dumps(_gate_state(gate))))
        assert vars(restored) == vars(gate)


class _Noisy(_MlxRecipe):
    """The stream and the loss draw from one global generator; the MLX source is Dropout."""

    def __init__(self, source: str) -> None:
        self.source = source

    def draw(self) -> float:
        if self.source == "python":
            return random.random()
        if self.source == "numpy":
            return float(np.random.random())
        import mlx.core as mx

        return mx.random.uniform().item()

    def build_state(self, cfg):
        import mlx.core as mx
        import mlx.nn as mnn

        self.model = mnn.Sequential(mnn.Linear(4, 3), mnn.Dropout(0.5 if self.source == "mlx" else 0.0))
        self.model.layers[0].weight = mx.array(np.arange(12, dtype=np.float32).reshape(3, 4) / 10.0)
        return MlxTrainState(model=self.model)

    def build_data(self, cfg):
        import mlx.core as mx

        recipe = self

        class Stream:
            def __iter__(self):
                for _ in range(2):
                    yield mx.full((2, 4), 1.0 + recipe.draw())

        return Stream(), {}

    def forward_and_loss(self, state, batch):
        return (state.model(batch) - self.draw()).square().mean(), {}


@pytest.mark.parametrize("source", ["python", "numpy", "mlx"])
def test_mlx_resume_continues_the_random_generators(mx, tmp_path, source):
    """R4-2: a resumed run started its generators again from cfg.seed."""
    whole, split = _Noisy(source), _Noisy(source)
    MlxEngineRunner(_mlx_cfg(tmp_path / "whole", total_steps=7)).run(whole)
    MlxEngineRunner(_mlx_cfg(tmp_path / "split", total_steps=7, stop_at_step=3)).run(_Noisy(source))
    MlxEngineRunner(_mlx_cfg(tmp_path / "split", total_steps=7)).run(split)
    _assert_same(_arrays(whole.model.parameters()), _arrays(split.model.parameters()))


class _Drift(_MlxRecipe):
    def build_state(self, cfg):
        import mlx.core as mx
        import mlx.nn as mnn

        self.model = mnn.Linear(4, 3, bias=False)
        self.model.weight = mx.array(np.arange(12, dtype=np.float32).reshape(3, 4) / 10.0)
        return MlxTrainState(model=self.model)

    def build_data(self, cfg):
        import mlx.core as mx

        return [mx.full((2, 4), 1.0 + i) for i in range(5)], {}

    def forward_and_loss(self, state, batch):
        return state.model(batch).square().mean(), {}


def _drift_cfg(run_dir: Path) -> RunConfig:
    return _mlx_cfg(run_dir, weight_decay=0.01, max_grad_norm=1.0, warmup_steps=2, min_lr_ratio=0.1)


def _cut_save(mx, nth: int, how: str, die, folder: str = ""):
    """An mx.save_safetensors whose nth call under a folder dies before, halfway through or after the write."""
    real, seen = mx.save_safetensors, []

    def save(target, arrays, *args, **kwargs):
        name = target if isinstance(target, str) else target.name
        if f"/{folder}" in name:
            seen.append(name)
            if len(seen) == nth:
                if how == "half":
                    whole = io.BytesIO()
                    real(whole, arrays, *args, **kwargs)
                    half = whole.getvalue()[: len(whole.getvalue()) // 2]
                    if isinstance(target, str):
                        Path(target).write_bytes(half)
                    else:
                        target.write(half)
                        target.flush()
                elif how == "after":
                    real(target, arrays, *args, **kwargs)
                die()
        return real(target, arrays, *args, **kwargs)

    return save


def _killed_mlx_run(run_dir: Path, nth: int, how: str) -> None:
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    mx.save_safetensors = _cut_save(mx, nth, how, die=lambda: os._exit(137))
    MlxEngineRunner(_drift_cfg(run_dir)).run(_Drift())


@pytest.mark.parametrize("how", ["before", "half", "after"])
@pytest.mark.parametrize("nth", [1, 2, 3])
def test_mlx_resume_after_a_kill_inside_a_checkpoint_write(mx, tmp_path, nth, how):
    """R4-1, L5-6: weights, optimizer and state.json were three in-place writes, so a kill mixed two steps."""
    whole, resumed = _Drift(), _Drift()
    MlxEngineRunner(_drift_cfg(tmp_path / "whole")).run(whole)
    child = multiprocessing.get_context("spawn").Process(target=_killed_mlx_run, args=(tmp_path / "cut", nth, how))
    child.start()
    child.join(120)
    assert child.exitcode == 137
    assert MlxEngineRunner(_drift_cfg(tmp_path / "cut")).run(resumed).completed_steps == 9
    _assert_same(_arrays(whole.model.parameters()), _arrays(resumed.model.parameters()))


@pytest.mark.parametrize("folder", ["ckpt", "best"])
def test_mlx_write_error_keeps_the_previous_file(mx, tmp_path, monkeypatch, folder):
    """R4-1: a full disk truncated the only copy of the weights, and best/ was written in place too."""

    def full():
        raise OSError(28, "No space left on device")

    # best/: the step-0 weights are there, and the step-1 weights are cut. ckpt/: the same one step later.
    MlxEngineRunner(_counter_cfg(tmp_path, stop_at_step=0 if folder == "best" else 1)).run(_StepCounter())
    before = {p: p.read_bytes() for p in (tmp_path / folder).rglob("*.safetensors")}
    with monkeypatch.context() as disk:
        disk.setattr(mx, "save_safetensors", _cut_save(mx, 2 if folder == "best" else 1, "half", full, folder))
        with pytest.raises(OSError, match="No space left"):
            MlxEngineRunner(_counter_cfg(tmp_path)).run(_StepCounter())
    assert before and {p: p.read_bytes() for p in (tmp_path / folder).rglob("*") if p.is_file()} == before
    assert MlxEngineRunner(_counter_cfg(tmp_path)).run(_StepCounter()).best_step == 1


class _Lora(_MlxRecipe):
    def __init__(self, rank: int = 4, gate: bool = False, optimizer=None) -> None:
        self.rank, self.gate, self.optimizer = rank, gate, optimizer

    def build_state(self, cfg):
        import mlx.core as mx
        import mlx.nn as mnn

        rank, gate = self.rank, self.gate

        class Net(mnn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.base = mnn.Linear(8, 8, bias=False)
                self.base.freeze()
                self.lora_a = mx.random.normal((rank, 8)) * 0.1
                self.lora_b = mx.zeros((8, rank))
                if gate:
                    self.gate = mx.full((8,), 0.5)

            def __call__(self, x):
                y = self.base(x) + (x @ self.lora_a.T) @ self.lora_b.T
                return y * self.gate if "gate" in self else y

        self.model = Net()
        return MlxTrainState(model=self.model, optimizer=_optimizer(self.optimizer))

    def build_data(self, cfg):
        import mlx.core as mx

        return [mx.ones((2, 8))], {}

    def forward_and_loss(self, state, batch):
        return (state.model(batch) - 1.0).square().mean(), {}


def _optimizer(name: str | None):
    import mlx.optimizers as optim

    def lora_b(path, _):
        return "lora_b" in path

    return {
        None: lambda: None,
        "adamw": lambda: optim.AdamW(0.05),
        "momentum": lambda: optim.SGD(0.05, momentum=0.9),
        "rmsprop": lambda: optim.RMSprop(0.05),
        "adafactor": lambda: optim.Adafactor(),
        "adafactor_beta_1": lambda: optim.Adafactor(beta_1=0.9),
        "sgd_and_lion": lambda: optim.MultiOptimizer([optim.SGD(0.05), optim.Lion(0.05)], [lora_b]),
        "sgd_and_muon": lambda: optim.MultiOptimizer([optim.SGD(0.05), optim.Muon(0.05)], [lora_b]),
    }[name]()


@pytest.mark.parametrize(
    ("first", "second", "name"),
    [
        ({"rank": 16}, {"rank": 4}, "lora_a"),
        ({}, {"gate": True}, "gate"),
        ({"gate": True}, {}, "gate"),
        ({}, {"grad_accum": 2}, "grad_accum"),
        ({"weight_decay": 0.01}, {}, r"MultiOptimizer\(AdamW.* this run has AdamW"),
        ({"optimizer": "adamw"}, {"optimizer": "momentum"}, r"AdamW\(.* this run has SGD\("),
        ({"optimizer": "momentum"}, {"optimizer": "rmsprop"}, r"SGD\(.* this run has RMSprop\("),
        ({"optimizer": "sgd_and_lion"}, {"optimizer": "sgd_and_muon"}, r"Lion\(.* this run has .*Muon\("),
        ({"optimizer": "adafactor_beta_1"}, {"optimizer": "adafactor"}, r"\bexp_avg\b.* this run has Adafactor\("),
    ],
    ids=[
        "shape", "missing", "extra", "grad_accum", "weight_decay",
        "adamw_to_sgd", "sgd_to_rmsprop", "multi_member", "adafactor_beta_1",
    ],
)
def test_mlx_resume_refuses_another_configuration(mx, tmp_path, first, second, name):
    """R4-5: load_weights(strict=False) took any shape, skipped unknown keys and kept missing ones at their start."""

    def launch(change: dict, **kw):
        model = {k: v for k, v in change.items() if k in ("rank", "gate", "optimizer")}
        cfg = {k: v for k, v in change.items() if k not in model}
        return MlxEngineRunner(_mlx_cfg(tmp_path, total_steps=6, **cfg, **kw)).run(_Lora(**model))

    launch(first, stop_at_step=3)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match=rf"Cannot resume.*{name}"):
        launch(second)
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    assert launch(first).completed_steps == 6


def test_mlx_checkpoint_refuses_optimizer_state_it_cannot_hold(mx, tmp_path):
    """R4-1: state that is not an array was left out of the checkpoint without a word."""
    import mlx.optimizers as optim

    class Recipe(_Drift):
        def build_state(self, cfg):
            state = super().build_state(cfg)
            state.optimizer = optim.AdamW(learning_rate=cfg.lr)
            state.optimizer.state["calls"] = 0
            return state

    with pytest.raises(TypeError, match="optimizer state 'calls'"):
        MlxEngineRunner(_mlx_cfg(tmp_path)).run(Recipe())


def test_mlx_resume_refuses_the_old_checkpoint_layout(mx, tmp_path):
    """R4-2: three files without gate or generator state cannot continue the run they came from."""
    (tmp_path / "ckpt").mkdir()
    mx.save_safetensors(str(tmp_path / "ckpt" / "weights.safetensors"), {"weight": mx.ones((1, 1))})
    (tmp_path / "ckpt" / "state.json").write_text(json.dumps({"step": 1, "batches_consumed": 1}))
    with pytest.raises(ValueError, match="Cannot resume.*run_dir"):
        MlxEngineRunner(_counter_cfg(tmp_path)).run(_StepCounter())


def test_mlx_resume_refuses_an_eval_without_step0_scores(mx, tmp_path):
    """R4-2: with no step-0 scores in the checkpoint, the next eval would become the baseline."""
    MlxEngineRunner(_counter_cfg(tmp_path, stop_at_step=1)).run(_StepCounter(evals=False))
    with pytest.raises(ValueError, match="Cannot resume.*step-0"):
        MlxEngineRunner(_counter_cfg(tmp_path)).run(_StepCounter())
    assert MlxEngineRunner(_counter_cfg(tmp_path)).run(_StepCounter(evals=False)).completed_steps == 3


def test_mlx_training_forward_gets_the_state_of_build_state(mx, tmp_path):
    """R4-6: the training forward got a rebuilt state with extra=None."""

    class Recipe(_Drift):
        seen = 0

        def build_state(self, cfg):
            self.state = super().build_state(cfg)
            self.state.extra = {"temperature": 2.0}
            return self.state

        def forward_and_loss(self, state, batch):
            assert state is self.state and state.optimizer is not None
            self.seen += 1
            return (state.model(batch) / state.extra["temperature"]).square().mean(), {}

    recipe = Recipe()
    MlxEngineRunner(_mlx_cfg(tmp_path, total_steps=2, grad_accum=2)).run(recipe)
    assert recipe.seen == 4


class _Modes(_MlxRecipe):
    """Dropout and BatchNorm: both behave differently in training mode, and BatchNorm keeps running statistics."""

    def __init__(self, built_in_eval_mode: bool = False) -> None:
        self.built_in_eval_mode = built_in_eval_mode
        self.scores = []

    def build_state(self, cfg):
        import mlx.nn as mnn

        self.model = mnn.Sequential(mnn.Linear(4, 3), mnn.BatchNorm(3), mnn.Dropout(0.5))
        self.model.train(not self.built_in_eval_mode)
        return MlxTrainState(model=self.model)

    def build_data(self, cfg):
        import mlx.core as mx

        x = mx.array(np.random.default_rng(0).normal(size=(8, 4)).astype(np.float32))
        return [x, 2.0 * x + 1.0], {"val": [3.0 * x]}

    def forward_and_loss(self, state, batch):
        assert all(m.training for m in state.model.modules())
        return (state.model(batch) - 1.0).square().mean(), {}

    def evaluate_slice(self, state, name, batches):
        assert not any(m.training for m in state.model.modules())
        before = _arrays(state.model.parameters())
        first, again = (np.array(state.model(batches[0])) for _ in range(2))
        np.testing.assert_array_equal(first, again)
        _assert_same(before, _arrays(state.model.parameters()))
        self.scores.append(-float(np.square(first - 1.0).mean()))
        return SliceMetric(self.scores[-1], 8)


@pytest.mark.parametrize("built_in_eval_mode", [False, True])
def test_mlx_evaluates_in_eval_mode_and_trains_in_training_mode(mx, tmp_path, built_in_eval_mode):
    """R4-8: slices were scored with dropout on, and with BatchNorm the validation batch moved the statistics.

    A model from mlx_lm.load arrives in eval mode: without train() its dropout would stay off in training.
    """
    recipe = _Modes(built_in_eval_mode)
    MlxEngineRunner(_mlx_cfg(tmp_path, total_steps=4, eval_every=2)).run(recipe)
    assert len(recipe.scores) == 3


def test_mlx_keeps_the_modules_that_a_recipe_put_in_eval_mode(mx, tmp_path):
    """Review of 30 December: train() on the whole model moved the BatchNorm statistics of a frozen encoder."""
    import mlx.nn as mnn

    class Recipe(_Modes):
        def build_state(self, cfg):
            self.encoder = mnn.Sequential(mnn.Linear(4, 4), mnn.BatchNorm(4))
            self.encoder.freeze()
            self.encoder.eval()
            self.model = mnn.Sequential(self.encoder, mnn.Linear(4, 3), mnn.Dropout(0.5))
            return MlxTrainState(model=self.model)

        def forward_and_loss(self, state, batch):
            assert [m.training for m in (state.model, *state.model.layers)] == [True, False, True, True]
            return (state.model(batch) - 1.0).square().mean(), {}

    recipe = Recipe()
    MlxEngineRunner(_mlx_cfg(tmp_path, total_steps=4, eval_every=2)).run(recipe)
    assert not any(m.training for m in recipe.encoder.modules())
    assert recipe.encoder.layers[1].running_mean.tolist() == [0.0] * 4


def test_mlx_resume_and_best_keep_batchnorm_statistics(mx, tmp_path):
    """R4-8: eval mode reads the running statistics, so a resume and best/ must hold them."""
    whole, first, second = _Modes(), _Modes(), _Modes()
    cfg = dict(total_steps=6, eval_every=1)
    a = MlxEngineRunner(_mlx_cfg(tmp_path / "whole", **cfg)).run(whole)
    MlxEngineRunner(_mlx_cfg(tmp_path / "split", stop_at_step=3, **cfg)).run(first)
    b = MlxEngineRunner(_mlx_cfg(tmp_path / "split", **cfg)).run(second)
    assert first.scores + second.scores == whole.scores
    assert (a.best_step, a.best_primary) == (b.best_step, b.best_primary) and a.best_step > 0
    _assert_same(_arrays(whole.model.parameters()), _arrays(second.model.parameters()))
    best = _best(tmp_path / "split")
    assert {"layers.1.running_mean", "layers.1.running_var"} <= best.keys()
    fresh = _Modes()
    model = fresh.build_state(None).model
    model.load_weights([(k, mx.array(v)) for k, v in best.items()], strict=False)
    model.eval()
    fresh_score = fresh.evaluate_slice(MlxTrainState(model=model), "val", fresh.build_data(None)[1]["val"]).score
    assert fresh_score == b.best_primary


@pytest.mark.parametrize("stop", [{"deadline_minutes": 1e-9}, {"stop_at_step": 3}], ids=["step0", "step3"])
@pytest.mark.parametrize(
    ("optimizer", "weight_decay"),
    [(None, 0.0), (None, 0.01), ("adafactor", 0.0)],
    ids=["adamw", "adamw_decay", "adafactor"],
)
def test_mlx_resume_with_random_evals_and_any_optimizer_state(mx, tmp_path, optimizer, weight_decay, stop):
    """R4-5, R4-2: a checkpoint from before the first update had no optimizer moments, so its resume was refused.

    The step-0 eval must not run again either: it draws from the generator that training goes on with. Adafactor has no
    learning_rate until the runner sets one, so its later checkpoints hold more state than a new optimizer.
    """

    class Recipe(_Modes):
        def build_state(self, cfg):
            state = super().build_state(cfg)
            state.optimizer = _optimizer(optimizer)
            return state

        def evaluate_slice(self, state, name, batches):
            super().evaluate_slice(state, name, batches)
            self.scores[-1] += mx.random.uniform().item()
            return SliceMetric(self.scores[-1], 8)

    whole, first, second = Recipe(), Recipe(), Recipe()
    cfg = dict(total_steps=6, eval_every=2, weight_decay=weight_decay)
    a = MlxEngineRunner(_mlx_cfg(tmp_path / "whole", **cfg)).run(whole)
    cut = MlxEngineRunner(_mlx_cfg(tmp_path / "split", **cfg, **stop)).run(first)
    assert (cut.completed_steps, cut.stopped_by_deadline) == ((0, True) if "deadline_minutes" in stop else (3, False))
    b = MlxEngineRunner(_mlx_cfg(tmp_path / "split", **cfg)).run(second)
    assert first.scores + second.scores == whole.scores and len(whole.scores) == 4
    assert (a.best_step, a.best_primary, a.best_raw_primary) == (b.best_step, b.best_primary, b.best_raw_primary)
    assert a.final_loss == b.final_loss
    _assert_same(_arrays(whole.model.parameters()), _arrays(second.model.parameters()))
    _assert_same(_best(tmp_path / "whole"), _best(tmp_path / "split"))


# ---------------------------------------------------------------------------------------------
# CUDA runner (on CPU)
# ---------------------------------------------------------------------------------------------


class _GuardedRegression:
    """Slice val improves with training; slice guard scores the distance from the step-0 function, so it regresses."""

    def __init__(self) -> None:
        g = torch.Generator().manual_seed(0)
        self.x = torch.randn(16, 4, generator=g)
        self.y = self.x @ torch.tensor([[1.0], [-2.0], [0.5], [3.0]])
        self.evaluated = []

    def build_state(self, cfg):
        from myron.backends.torch_cuda.runner import TorchTrainState

        torch.manual_seed(1)
        self.model = nn.Linear(4, 1, bias=False)
        self.w0 = self.model.weight.detach().clone()
        return TorchTrainState(self.model)

    def parity_gate(self, state):
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

    def build_data(self, cfg):
        return [self.x], {"val": [self.x], "guard": [self.x]}

    def forward_and_loss(self, state, x):
        return (state.model(x) - self.y).square().mean(), {}

    def score(self, weight) -> float:
        return -float((self.x @ weight.t() - self.y).square().mean())

    def evaluate_slice(self, state, name, batches):
        weight = state.model.weight.detach().clone()
        if name == "val":
            self.evaluated.append(weight)
            return SliceMetric(self.score(weight), 100)
        return SliceMetric(-float((self.x @ (weight - self.w0).t()).square().mean()), 100)


@needs_torch
@pytest.mark.parametrize(
    "ema", [{"ema_decay": 0.9}, {"torch_device_ema_floor": 0.05}, {}], ids=["cpu_ema", "device_ema", "no_ema"]
)
def test_best_raw_holds_the_weights_that_were_scored(tmp_path, ema):
    """R4-3: with EMA on, best_raw/ got the live weights while best_raw_primary was the score of the average."""
    from myron.backends.torch_cuda.runner import CudaEngineRunner

    recipe = _GuardedRegression()
    cfg = RunConfig(
        run_dir=tmp_path, total_steps=8, lr=0.05, warmup_steps=1, eval_every=4, ckpt_every=8, weight_decay=0.0,
        primary_metric="val", **ema,
    )
    receipt = CudaEngineRunner(cfg).run(recipe)
    best, raw = (torch.load(tmp_path / d / "weights.pt", weights_only=True)["weight"] for d in ("best", "best_raw"))
    assert receipt.best_step == 0 and torch.equal(best, recipe.w0)  # the guard slice held every later step
    assert receipt.best_raw_primary > receipt.best_primary
    assert torch.equal(raw, recipe.evaluated[-1])
    assert recipe.score(raw) == receipt.best_raw_primary
    assert torch.equal(raw, recipe.model.weight) == (not ema)  # training goes on from the live weights


@needs_torch
def test_a_resumed_run_says_that_step_0_holds_every_checkpoint(tmp_path):
    """Its scores are in the checkpoint. Nothing said why such a run never wrote best/."""
    from myron.backends.torch_cuda.runner import CudaEngineRunner

    class Recipe(_GuardedRegression):
        def evaluate_slice(self, state, name, batches):
            metric = super().evaluate_slice(state, name, batches)
            started = name == "val" or not torch.equal(state.model.weight, self.w0)
            return metric if started else SliceMetric(float("nan"), 100)

    cfg = dict(run_dir=tmp_path, total_steps=8, warmup_steps=1, eval_every=4, ckpt_every=4, primary_metric="val")
    with pytest.warns(UserWarning, match="score of guard is NaN at step 0, .* holds every checkpoint"):
        CudaEngineRunner(RunConfig(**cfg, stop_at_step=4)).run(Recipe())
    with pytest.warns(UserWarning, match="score of guard was NaN at step 0, .* holds every checkpoint of this run"):
        CudaEngineRunner(RunConfig(**cfg)).run(Recipe())
    assert not (tmp_path / "best").exists()


class _Line:
    def __init__(self, die_at: int = 0) -> None:
        self.die_at, self.calls = die_at, 0

    def build_state(self, cfg):
        from myron.backends.torch_cuda.runner import TorchTrainState

        torch.manual_seed(1)
        return TorchTrainState(nn.Linear(4, 1, bias=False))

    def parity_gate(self, state):
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

    def build_data(self, cfg):
        return [torch.ones(2, 4)], {}

    def forward_and_loss(self, state, batch):
        self.calls += 1
        if self.calls == self.die_at:
            os.kill(os.getpid(), signal.SIGKILL)
        return state.model(batch).square().mean(), {}


def _line_run(run_dir: Path, die_at: int = 0) -> None:
    from myron.backends.torch_cuda.runner import CudaEngineRunner

    cfg = RunConfig(run_dir=run_dir, total_steps=40, lr=0.01, warmup_steps=1, eval_every=0, ckpt_every=20)
    CudaEngineRunner(cfg).run(_Line(die_at))


@needs_torch
def test_a_killed_run_has_logged_every_committed_step(tmp_path):
    """R4-9: step records stayed in the write buffer when their checkpoint was published, so a kill lost them."""
    from myron.backends.torch_cuda.recovery_audit import audit_recovery

    child = multiprocessing.get_context("spawn").Process(target=_line_run, args=(tmp_path, 26))
    child.start()
    child.join(120)
    assert child.exitcode == -signal.SIGKILL
    saved = torch.load(tmp_path / "ckpt" / "latest" / "trainer_state.pt", weights_only=False)
    assert saved["step"] == 20
    assert audit_recovery(tmp_path, committed_step=20).missing_steps == 0
    _line_run(tmp_path)
    after = audit_recovery(tmp_path, committed_step=40)
    assert after.missing_steps == 0 and after.issues == ()


# ---------------------------------------------------------------------------------------------
# WiSE-FT and SWA soups of LoRA checkpoints
# ---------------------------------------------------------------------------------------------


def _closest(m, rank: int):
    """Best rank-r approximation of m by a dense SVD (Eckart-Young)."""
    u, s, vh = torch.linalg.svd(m.double(), full_matrices=False)
    return (u[..., :rank] * s[..., None, :rank]) @ vh[..., :rank, :]


def _adapted(seed: int, train: float = 0.0):
    """A LoRALinear and a LayerNorm; train moves lora_a and lora_b away from their init, as training does."""
    from myron.adapters.lora import LoRALinear

    torch.manual_seed(7)
    model = nn.ModuleDict({"q_proj": nn.Linear(12, 10, bias=False), "norm": nn.LayerNorm(12)})
    torch.manual_seed(seed)
    model["q_proj"] = LoRALinear(model["q_proj"], rank=3, alpha=6.0)
    model.register_buffer("steps", torch.tensor(int(train * 100)))
    with torch.no_grad():
        for name in ("lora_a", "lora_b"):
            p = getattr(model["q_proj"], name)
            p.add_(train * torch.randn_like(p))
        model["norm"].weight.add_(train)
    return model


def _state(model) -> dict:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _with_warnings(call):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        result = call()
    return result, [str(w.message) for w in seen]


def _effective(sd):
    """The weight the adapted layer applies: the identity pushed through the real LoRALinear."""
    model = _adapted(seed=0)
    model.load_state_dict(sd)
    return model["q_proj"](torch.eye(12)).detach().t().double()


@needs_torch
@pytest.mark.parametrize("alpha", [0.0, 0.25, 0.5, 0.75, 1.0])
@pytest.mark.parametrize("base_seed", [1, 2], ids=["same_init", "rebuilt_init"])
def test_layerwise_wise_ft_interpolates_the_effective_lora_weight(alpha, base_seed):
    """R4-4: interpolating lora_a and lora_b key by key scales the update along a curve, not by alpha."""
    from myron.weight_ops.wise_ft import layerwise_wise_ft

    base, tuned = _state(_adapted(base_seed)), _state(_adapted(1, train=0.5))
    out = layerwise_wise_ft(base, tuned, {"g": alpha}, lambda k: "g")
    want = (1 - alpha) * _effective(base) + alpha * _effective(tuned)
    torch.testing.assert_close(_effective(out), want, rtol=0, atol=2e-6)
    torch.testing.assert_close(out["norm.weight"], (1 - alpha) * base["norm.weight"] + alpha * tuned["norm.weight"])
    assert torch.equal(out["steps"], tuned["steps"])
    assert list(out) == list(tuned) and all(out[k].dtype == tuned[k].dtype for k in tuned)
    bf16 = layerwise_wise_ft(base, tuned, {"g": alpha}, lambda k: "g", out_dtype=torch.bfloat16)
    assert bf16["q_proj.lora_a"].dtype == bf16["norm.weight"].dtype == torch.bfloat16


@needs_torch
def test_layerwise_wise_ft_between_two_trained_adapters():
    """R4-4: from a trained adapter the mixture is exact while lora_a is shared, else the closest one of its rank."""
    from myron.weight_ops.wise_ft import layerwise_wise_ft

    base, tuned = _state(_adapted(3, train=0.4)), _state(_adapted(4, train=0.6))
    w0 = _effective(_state(_adapted(0)))
    for alpha, end in ((0.0, base), (1.0, tuned)):
        out = layerwise_wise_ft(base, tuned, {"g": alpha}, lambda k: "g")
        assert all(torch.equal(out[k], end[k]) for k in ("q_proj.lora_a", "q_proj.lora_b"))
    out, notes = _with_warnings(lambda: layerwise_wise_ft(base, tuned, {"g": 0.3}, lambda k: "g"))
    update = 0.7 * (_effective(base) - w0) + 0.3 * (_effective(tuned) - w0)
    torch.testing.assert_close(_effective(out) - w0, _closest(update, 3), rtol=0, atol=2e-6)
    assert len(notes) == 1 and "energy" in notes[0] and "q_proj.lora_b" in notes[0]

    tuned["q_proj.lora_a"] = base["q_proj.lora_a"].clone()
    out, notes = _with_warnings(lambda: layerwise_wise_ft(base, tuned, {"g": 0.3}, lambda k: "g"))
    torch.testing.assert_close(_effective(out), 0.7 * _effective(base) + 0.3 * _effective(tuned), rtol=0, atol=2e-6)
    assert notes == []


@needs_torch
def test_uniform_swa_soup_averages_the_lora_updates():
    """R4-4: the mean of lora_b times the mean of lora_a is not the mean of the updates."""
    from myron.weight_ops.ema_swa import uniform_swa_soup

    sds = [_state(_adapted(seed, train=0.5)) for seed in (1, 2, 3)]
    w0 = _effective(_state(_adapted(0)))
    mean = sum(_effective(sd) - w0 for sd in sds) / 3
    soup, notes = _with_warnings(lambda: uniform_swa_soup(sds))
    got = _effective(soup) - w0
    torch.testing.assert_close(got, _closest(mean, 3), rtol=0, atol=2e-6)
    assert len(notes) == 1 and "energy" in notes[0]
    by_key = {**sds[0], **{k: sum(sd[k] for sd in sds) / 3 for k in ("q_proj.lora_a", "q_proj.lora_b")}}
    assert (got - mean).norm() < (_effective(by_key) - w0 - mean).norm()
    torch.testing.assert_close(soup["norm.weight"], sum(sd["norm.weight"] for sd in sds) / 3)
    assert list(soup) == list(sds[0]) and all(soup[k].dtype == sds[0][k].dtype for k in soup)

    # An untrained checkpoint adds nothing to the sum, whatever its lora_a.
    exact, notes = _with_warnings(lambda: uniform_swa_soup([sds[0], _state(_adapted(9))]))
    torch.testing.assert_close(_effective(exact) - w0, (_effective(sds[0]) - w0) / 2, rtol=0, atol=2e-6)
    assert notes == []
    assert all(torch.equal(v, sds[0][k]) for k, v in uniform_swa_soup(sds[:1]).items())


@needs_torch
def test_uniform_swa_soup_keeps_expert_banks_and_routes_apart():
    """R4-4: MoE banks hold one pair per expert; routed adapters hold one lora_b per route against a shared lora_a."""
    from myron.weight_ops.ema_swa import uniform_swa_soup

    g = torch.Generator().manual_seed(0)
    key_b, key_a = "experts.down_lora_b", "experts.down_lora_a"
    banks = [
        {key_b: torch.randn(4, 9, 2, generator=g), key_a: torch.randn(4, 2, 7, generator=g)} for _ in range(2)
    ]
    banks[1][key_a][0] = banks[0][key_a][0]
    soup, notes = _with_warnings(lambda: uniform_swa_soup(banks))
    updates = [bank[key_b].double() @ bank[key_a].double() for bank in banks]
    got = soup[key_b].double() @ soup[key_a].double()
    torch.testing.assert_close(got, _closest((updates[0] + updates[1]) / 2, 2), rtol=0, atol=2e-6)
    torch.testing.assert_close(got[0], (updates[0][0] + updates[1][0]) / 2, rtol=0, atol=2e-6)
    assert len(notes) == 1

    routed = [
        {"q.lora_b": torch.randn(5, 2, 9, generator=g), "q.lora_a.weight": torch.randn(2, 7, generator=g)}
        for _ in range(2)
    ]
    soup, notes = _with_warnings(lambda: uniform_swa_soup(routed))
    assert len(notes) == 1 and {k: v.shape for k, v in soup.items()} == {k: v.shape for k, v in routed[0].items()}

    def updates_of(sd):  # one [out, in] update per route, stacked along out
        return (sd["q.lora_b"].double().mT @ sd["q.lora_a.weight"].double()).flatten(0, 1)

    want = _closest((updates_of(routed[0]) + updates_of(routed[1])) / 2, 2)
    torch.testing.assert_close(updates_of(soup), want, rtol=0, atol=2e-6)


@needs_torch
@pytest.mark.filterwarnings("ignore:The merged LoRA update")
@pytest.mark.parametrize("n_stages", [1, 2])
def test_chainer_seals_the_alpha_it_reports(tmp_path, n_stages):
    """R4-4: the chainer sealed weights that were not (1 - alpha) W_0 + alpha W_soup at the alpha it wrote down."""
    from myron.backends.torch_cuda.runner import TorchTrainState
    from myron.fleet import AutonomousStageChainer, PipelineStageSpec

    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 12, generator=g)
    targets = [torch.randn(10, 3, generator=g) @ torch.randn(3, 12, generator=g) for _ in range(2)]
    base = _state(_adapted(1))
    w0 = _effective(base)

    class Recipe:
        def __init__(self, prev) -> None:
            self.prev, self.goal = prev, (w0 + targets[prev is not None]).float()

        def build_state(self, cfg):
            model = _adapted(1)
            model["norm"].requires_grad_(False)
            if self.prev is not None:
                model.load_state_dict(torch.load(self.prev, weights_only=True))
            return TorchTrainState(model)

        def parity_gate(self, state):
            return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

        def build_data(self, cfg):
            return [x], {"val": [x]}

        def forward_and_loss(self, state, batch):
            return (state.model["q_proj"](batch) - batch @ self.goal.t()).square().mean(), {}

        def evaluate_slice(self, state, name, batches):
            return SliceMetric(-float(self.forward_and_loss(state, x)[0]), 64)

    cfg = dict(total_steps=60, lr=0.02, warmup_steps=1, eval_every=60, ckpt_every=60)
    dirs = [tmp_path / f"s{i}" for i in range(n_stages)]
    stages = [PipelineStageSpec(d.name, RunConfig(run_dir=d, **cfg), Recipe) for d in dirs]

    def soup():
        updates = [_effective(torch.load(d / "best" / "weights.pt", weights_only=True)) - w0 for d in dirs]
        assert n_stages == 1 or (updates[0] - updates[1]).norm() > 0.5 * updates[0].norm()
        return _closest(sum(updates) / n_stages, 3)

    def held_out(sd):  # its optimum lies halfway to the soup, the case WiSE-FT is for
        score = -float((_effective(sd) - w0 - 0.5 * soup()).square().mean())
        return SliceScores(1, score, {"val": SliceMetric(score, 64)})

    receipt = AutonomousStageChainer("p", tmp_path / "out").execute(
        stages, lambda: base, [{"g": a} for a in (0.25, 0.5, 0.75, 1.0)], lambda k: "g", held_out
    )
    assert receipt.wise_ft_winner_alphas == {"g": 0.5}
    sealed = torch.load(tmp_path / "out" / "sealed_checkpoint" / "v1" / "data" / "weights.pt", weights_only=True)
    torch.testing.assert_close(_effective(sealed), w0 + 0.5 * soup(), rtol=0, atol=1e-5)


class _MixedAdapters(nn.Module if nn is not None else object):
    """Every lora_B naming of Myron's own adapters in one model."""

    def __init__(self) -> None:
        super().__init__()
        from myron.adapters.lora import LoRALinear
        from myron.adapters.moe_qlora import MoeExpertsLoRA
        from myron.recipes.healed_drafter import Quant4BitLinear

        torch.manual_seed(0)
        self.q_proj = LoRALinear(nn.Linear(64, 64, bias=False), rank=2, alpha=4.0)
        self.experts = MoeExpertsLoRA(2, 64, 4, F.silu, load_in_4bit=False, compute_dtype=torch.float32, rank=2)
        self.healed = Quant4BitLinear(64, 8, lora_rank=2)
        self.healed.pack_from_float(torch.randn(8, 64))
        with torch.no_grad():
            for p in (self.experts.gate_up_proj, self.experts.down_proj):
                p.normal_(0, 0.3)

    def forward(self, x):
        rows = x.shape[0]
        idx, w = torch.tensor([[0, 1]] * rows), torch.full((rows, 2), 0.5)
        return self.healed(self.experts(self.q_proj(x), idx, w))


@needs_torch
def test_lora_wise_ft_scales_every_lora_b_of_myron():
    """R4-7: the lora_B of MoE expert banks and of the healed drafter came back unscaled, with no error."""
    from myron.adapters import extract_trainable_state_dict
    from myron.weight_ops.wise_ft import lora_wise_ft

    model, x = _MixedAdapters(), torch.randn(6, 64, generator=torch.Generator().manual_seed(1))
    base_out = model(x).detach()
    b_keys = {"q_proj.lora_b", "experts.gate_up_lora_b", "experts.down_lora_b", "healed.lora_B"}
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in b_keys:
                p.normal_(0, 0.3)
    tuned_out, sd = model(x).detach(), extract_trainable_state_dict(model)
    assert b_keys < sd.keys() and (tuned_out - base_out).abs().max() > 0.1

    half = lora_wise_ft(sd, {"g": 0.5}, lambda k: "g")
    for k in sd:
        assert torch.equal(half[k], sd[k] * (0.5 if k in b_keys else 1.0)), k
    model.load_state_dict(lora_wise_ft(sd, {"g": 0.0}, lambda k: "g"), strict=False)
    assert torch.equal(model(x), base_out)
    for k in b_keys:
        with pytest.raises(KeyError, match="No WiSE-FT alpha"):
            lora_wise_ft({k: sd[k]}, {}, lambda k: "g")


@needs_torch
def test_lora_wise_ft_scales_peft_embedding_adapters():
    """R4-7: PEFT keeps the factors of an adapted embedding under lora_embedding_A and lora_embedding_B."""
    peft = pytest.importorskip("peft")
    from myron.weight_ops.wise_ft import lora_wise_ft

    torch.manual_seed(0)
    net = nn.Sequential(nn.Embedding(11, 6), nn.Linear(6, 5))
    ids = torch.arange(11)
    base_out = net(ids).detach().clone()
    model = peft.get_peft_model(net, peft.LoraConfig(r=2, target_modules=["0", "1"], init_lora_weights=False)).eval()
    assert not torch.allclose(model(ids), base_out, atol=1e-3)
    in_memory = {k: v for k, v in model.state_dict().items() if "lora_" in k}
    for sd in (in_memory, peft.get_peft_model_state_dict(model)):
        assert sum("lora_embedding_B" in k for k in sd) == 1
        zero = lora_wise_ft(sd, {"g": 0.0}, lambda k: "g")
        assert all((zero[k].count_nonzero() == 0) == ("lora_B" in k or "embedding_B" in k) for k in sd)
    model.load_state_dict(lora_wise_ft(in_memory, {"g": 0.0}, lambda k: "g"), strict=False)
    torch.testing.assert_close(model(ids), base_out, rtol=0, atol=1e-6)


@needs_torch
def test_wise_ft_refuses_lora_tensors_it_cannot_merge():
    """R4-7, R4-4: an unknown LoRA name passed through at full strength, and DoRA was mixed key by key."""
    from myron.weight_ops.ema_swa import uniform_swa_soup
    from myron.weight_ops.wise_ft import layerwise_wise_ft, lora_wise_ft

    t = torch.ones(2, 2)

    def group(key):
        return "g"

    for name in (
        "q.foo_lora_Bx", "q.lora_up.weight", "q.lora_E.default", "loraB.weight", "q.to_q_lora.up.weight",
        "q.lora.0.weight", "lora_head.lora_mid.default.weight",
    ):
        for call in (
            lambda sd: lora_wise_ft(sd, {"g": 0.5}, group),
            lambda sd: layerwise_wise_ft(sd, sd, {"g": 0.5}, group),
            lambda sd: uniform_swa_soup([sd, sd]),
        ):
            with pytest.raises(ValueError, match="LoRA"):
                call({name: t})
    dora = {"q.lora_a": t, "q.lora_b": t, "q.dora_m": torch.ones(2)}
    with pytest.raises(ValueError, match="DoRA"):
        layerwise_wise_ft(dora, dora, {"g": 0.5}, group)
    with pytest.raises(ValueError, match="DoRA"):
        uniform_swa_soup([dora, dora])
    assert uniform_swa_soup([dora]).keys() == dora.keys()

    # A module on the path may be named like LoRA: only the tensor's own name counts.
    plain = {"exploration_head.weight": t, "flora.weight": t, "lora_head.base.weight": t, "lora_net.0.fc.bias": t}
    assert all(torch.equal(v, t) for v in lora_wise_ft(plain, {}, group).values())
    assert all(torch.equal(v, t) for v in uniform_swa_soup([plain, plain]).values())
    with pytest.raises(ValueError, match="shape"):
        layerwise_wise_ft({"w": torch.ones(1, 2)}, {"w": t}, {"g": 0.5}, group)


@needs_torch
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("key", ["q.lora_a", "q.lora_b"])
def test_lora_merge_names_the_tensor_that_is_not_finite(key, bad):
    """R4-4: a NaN factor gave a NaN soup or a bare torch.linalg.svd error, with no word about the tensor."""
    from myron.weight_ops.ema_swa import uniform_swa_soup
    from myron.weight_ops.wise_ft import layerwise_wise_ft

    pair = {"q.lora_a": torch.ones(2, 2), "q.lora_b": torch.ones(2, 2)}
    broken = {**pair, "q.lora_a": torch.eye(2), key: torch.full((2, 2), bad)}
    with pytest.raises(ValueError, match=f"{key}.*NaN"):
        uniform_swa_soup([pair, broken])
    with pytest.raises(ValueError, match=f"{key}.*NaN"):
        layerwise_wise_ft(pair, broken, {"g": 0.5}, lambda k: "g")


@needs_torch
@pytest.mark.parametrize("name", ["SFT", "GRPO", "offline distillation", "online distillation"])
def test_a_slice_in_which_no_token_counts_has_nothing_to_score(name):
    """Its rows were counted, so the run went on, and the gate held every checkpoint of it."""
    from types import SimpleNamespace

    from myron.contracts.val_delta import check_slices_measured
    from myron.recipes.distill_offline import OfflineTopKDistillRecipe
    from myron.recipes.distill_online import OnlineOnPolicyDistillRecipe
    from myron.recipes.rl_grpo import OnlineGrpoRecipe
    from myron.recipes.sft_pref import SftBatch, SftPreferenceRecipe

    recipe = {"SFT": SftPreferenceRecipe, "GRPO": OnlineGrpoRecipe, "offline distillation": OfflineTopKDistillRecipe,
              "online distillation": OnlineOnPolicyDistillRecipe}[name]
    embed, head = nn.Embedding(8, 4), torch.ones(8, 4)
    state = SimpleNamespace(model=None, extra={"backbone_fn": embed, "lm_head_weight": head})
    ids = torch.arange(8).view(2, 4)
    batch = lambda supervised: SftBatch(input_ids=ids, labels=ids if supervised else torch.full_like(ids, -100))
    score = lambda *batches: recipe.evaluate_slice(SimpleNamespace(slice_evaluator=None, chunk_size=8), state, "a", batches)
    whole = score(batch(True), batch(False))
    assert whole.count == 4 and whole.score == score(batch(True)).score
    check_slices_measured({"whole": whole}, 0)
    with pytest.raises(ValueError, match="nothing to score in prompts,"):
        check_slices_measured({"whole": whole, "prompts": score(batch(False), batch(False))}, 0)
