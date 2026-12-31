"""Apple Silicon MLX fp32-master outer runner with lockf GPU mutex, atomic resume, and ValDeltaGate."""

from __future__ import annotations

import contextlib
import fcntl
import itertools
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import numpy as np

from myron.backends.decay import name_excluded_from_decay
from myron.contracts.val_delta import ValDeltaGate, check_primary_metric, check_slices_measured, primary_score
from myron.protocol import RunConfig, SliceMetric, SliceScores, StageReceipt, TaskRecipe


def mlx_available() -> bool:
    try:
        import mlx.core  # noqa: F401

        return True
    except Exception:
        return False


@contextlib.contextmanager
def gpu_file_lock(lock_path: Path | None) -> Iterator[None]:
    if lock_path is None:
        yield
        return
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as fd:
        fcntl.flock(fd.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd.fileno(), fcntl.LOCK_UN)


@dataclass
class MlxTrainState:
    model: Any
    optimizer: Any = None
    extra: dict[str, Any] | None = None


def _mlx_adamw(model: Any, cfg: RunConfig, nn: Any, optim: Any) -> Any:
    """AdamW as the CUDA runner builds it: no weight decay on biases and normalization weights, betas from cfg.

    MLX defaults to no bias correction; torch.optim.AdamW (the CUDA runner) corrects.
    """
    from mlx.utils import tree_flatten

    norm_types = tuple(
        t for t in (getattr(nn, n, None) for n in ("LayerNorm", "RMSNorm", "GroupNorm", "BatchNorm", "InstanceNorm"))
        if isinstance(t, type)
    )
    norm_owned: set[str] = set()
    for mod_name, mod in model.named_modules():
        if isinstance(mod, norm_types):
            for p_name, _ in tree_flatten(mod.parameters()):
                norm_owned.add(f"{mod_name}.{p_name}" if mod_name else p_name)

    def make(wd: float) -> Any:
        return optim.AdamW(
            learning_rate=cfg.lr, weight_decay=wd, betas=list(cfg.adam_betas), bias_correction=True
        )

    if cfg.weight_decay == 0.0:
        return make(0.0)
    return optim.MultiOptimizer(
        [make(0.0), make(cfg.weight_decay)],
        [lambda path, _p: path in norm_owned or name_excluded_from_decay(path)],
    )


def _atomic_save_safetensors(path: Path, arrays: Mapping[str, Any], metadata: dict[str, str] | None = None) -> None:
    """Publish one complete file. A kill or a write error leaves the previous one in place."""
    import mlx.core as mx

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("wb") as stream:
            mx.save_safetensors(stream, dict(arrays), metadata)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _model_arrays(model: Any) -> dict[str, Any]:
    """What training changes in a model: its trainable weights and the running statistics of BatchNorm."""
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    arrays = dict(tree_flatten(model.trainable_parameters()))
    for name, mod in model.named_modules():
        if isinstance(mod, nn.BatchNorm):
            for stat in ("running_mean", "running_var"):
                if stat in mod:
                    arrays[f"{name}.{stat}" if name else stat] = mod[stat]
    return arrays


def _checkpoint_arrays(model: Any, opt: Any) -> dict[str, Any]:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    arrays = {f"model.{k}": v for k, v in _model_arrays(model).items()}
    for k, v in tree_flatten(opt.state):
        if not isinstance(v, mx.array):
            raise TypeError(f"Cannot checkpoint optimizer state {k!r}: expected an mlx array, got {type(v).__name__}")
        arrays[f"optimizer.{k}"] = v
    return arrays


def _optimizer_identity(opt: Any) -> str:
    """The class of an optimizer and the names of its state, such as AdamW(learning_rate, m, step, v).

    Neither is enough alone: SGD and RMSprop both keep one "v", and Adafactor keeps exp_avg only with beta_1.
    """
    from mlx.optimizers import MultiOptimizer
    from mlx.utils import tree_flatten

    if isinstance(opt, MultiOptimizer):
        parts = [_optimizer_identity(member) for member in opt.optimizers]
    else:
        parts = sorted({name.rsplit(".", 1)[-1] for name, _ in tree_flatten(opt.state)})
    return f"{type(opt).__name__}({', '.join(parts)})"


def _check_same_run(saved_optimizer: str, optimizer: str, saved: Mapping[str, Any], live: Mapping[str, Any]) -> None:
    """Module.load_weights(strict=False) takes any shape and skips unknown names, so compare first."""
    problems = []
    if saved_optimizer != optimizer:
        problems.append(f"it was written with {saved_optimizer} and this run has {optimizer}")
    problems += [f"{k} is not in the checkpoint" for k in sorted(live.keys() - saved.keys())]
    # Optimizer state may grow after init: Adafactor() has no learning_rate until the runner sets one. So only a model
    # array can be one too many; the identity above tells another optimizer.
    problems += [f"{k} is only in the checkpoint" for k in sorted(saved.keys() - live.keys()) if k.startswith("model.")]
    problems += [
        f"{k} has shape {saved[k].shape} in the checkpoint and {live[k].shape} in this run"
        for k in sorted(saved.keys() & live.keys())
        if saved[k].shape != live[k].shape
    ]
    if problems:
        more = f"; and {len(problems) - 8} more" if len(problems) > 8 else ""
        raise ValueError(
            f"Cannot resume: the checkpoint is from another model or optimizer: {'; '.join(problems[:8])}{more}"
        )


def _gate_state(gate: ValDeltaGate) -> dict[str, Any]:
    state = {name: getattr(gate, name) for name in ("best_step", "best_primary", "best_raw_primary")}
    if (step0 := gate.step0) is not None:
        slices = {k: {"score": m.score, "count": m.count, "aux": dict(m.aux)} for k, m in step0.slices.items()}
        step0 = {"step": step0.step, "primary": step0.primary, "slices": slices}
    return {**state, "step0": step0}


def _restore_gate(gate: ValDeltaGate, saved: Mapping[str, Any]) -> None:
    for name in ("best_step", "best_primary", "best_raw_primary"):
        setattr(gate, name, saved[name])
    step0 = saved["step0"]
    if step0 is not None:
        slices = {k: SliceMetric(**m) for k, m in step0["slices"].items()}
        step0 = SliceScores(step=step0["step"], primary=step0["primary"], slices=slices)
    gate.step0 = step0


def _json_value(value: Any) -> Any:
    """json.dumps asks here for a type it does not know: a recipe may score with NumPy or MLX scalars."""
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Cannot checkpoint {value!r}, a {type(value).__name__}, in the trainer state")


def _rng_state() -> dict[str, Any]:
    import mlx.core as mx

    kind, keys, *rest = np.random.get_state()
    return {"python": random.getstate(), "numpy": [kind, keys.tolist(), *rest], "mlx": mx.random.state[0].tolist()}


def _restore_rng(saved: Mapping[str, Any]) -> None:
    import mlx.core as mx

    version, internal, gauss_next = saved["python"]
    random.setstate((version, tuple(internal), gauss_next))
    np.random.set_state(tuple(saved["numpy"]))
    # MLX has no setter for its generator, but its key is the high and low half of the seed.
    high, low = saved["mlx"]
    mx.random.seed(high << 32 | low)


class MlxEngineRunner:
    """Native MLX twin sharing RunConfig, ParityGate, and ValDeltaGate contracts.

    ckpt/latest/trainer_state.safetensors is one file, published atomically: trainable weights, BatchNorm statistics,
    optimizer state, step, data cursor, gate, and the global Python, NumPy and MLX generators. A resume continues that
    run, or refuses when the model, the optimizer or grad_accum differs. New settings of the same optimizer, such as its
    learning rate, apply from there on. Other frozen arrays are not saved: a recipe that changes one while training has
    to restore it itself.
    """

    def __init__(
        self,
        cfg: RunConfig,
        gate: ValDeltaGate | None = None,
        lock_path: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.gate = gate or ValDeltaGate(higher_is_better=cfg.higher_is_better)
        self.lock_path = lock_path
        self._optimizer_key: str | None = None

    def _lr_at(self, step: int) -> float:
        if self.cfg.warmup_steps > 0 and step < self.cfg.warmup_steps:
            return self.cfg.lr * float(step + 1) / float(self.cfg.warmup_steps)
        denom = max(1, self.cfg.total_steps - self.cfg.warmup_steps)
        p = min(1.0, max(0.0, float(step - self.cfg.warmup_steps) / float(denom)))
        return self.cfg.lr * (
            self.cfg.min_lr_ratio + (1.0 - self.cfg.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))
        )

    def _save_ckpt(self, path: Path, step: int, batches_consumed: int, model: Any, opt: Any) -> None:
        trainer_state = {
            "step": step,
            "batches_consumed": batches_consumed,
            "grad_accum": self.cfg.grad_accum,
            "optimizer": self._optimizer_key,
            "gate": _gate_state(self.gate),
            "rng": _rng_state(),
        }
        metadata = {"trainer_state": json.dumps(trainer_state, default=_json_value)}
        _atomic_save_safetensors(path, _checkpoint_arrays(model, opt), metadata)

    def _try_resume(self, path: Path, model: Any, opt: Any, will_eval: bool) -> dict[str, Any] | None:
        """Load the checkpoint into model, optimizer and gate, and return its trainer state."""
        import mlx.core as mx
        from mlx.utils import tree_unflatten

        if not path.exists():
            if (old := self.cfg.run_dir / "ckpt" / "state.json").exists():
                raise ValueError(
                    f"Cannot resume: {old.parent} holds a checkpoint in the old three-file layout. It has no gate or "
                    "generator state, and nothing ties its files to one step. Start a new run_dir; build_state can "
                    "load ckpt/weights.safetensors as the starting weights."
                )
            return None
        arrays, metadata = mx.load(str(path), return_metadata=True)
        saved = json.loads(metadata["trainer_state"])
        if saved["grad_accum"] != self.cfg.grad_accum:
            raise ValueError(
                f"Cannot resume: checkpoint was written with grad_accum={saved['grad_accum']}, this run has "
                f"grad_accum={self.cfg.grad_accum}. The step count and the batch cursor assume it; resume with the "
                "original setting or start a new run_dir."
            )
        if will_eval and saved["step"] > 0 and saved["gate"]["step0"] is None:
            raise ValueError(
                f"Cannot resume: the checkpoint at step {saved['step']} has no step-0 scores to compare an eval with. "
                "Resume without eval slices or start a new run_dir."
            )
        _check_same_run(saved["optimizer"], self._optimizer_key, arrays, _checkpoint_arrays(model, opt))

        def part(prefix: str) -> list[tuple[str, Any]]:
            return [(k[len(prefix) :], v) for k, v in arrays.items() if k.startswith(prefix)]

        model.load_weights(part("model."), strict=False)  # the frozen weights are not in the file
        if opt_state := part("optimizer."):
            opt.state = tree_unflatten(opt_state)
        mx.eval(arrays)  # mx.load is lazy: read the file now, once the arrays it replaces are free
        _restore_gate(self.gate, saved["gate"])
        return saved

    def run(self, recipe: TaskRecipe[MlxTrainState, Any]) -> StageReceipt:
        if not mlx_available():
            raise RuntimeError("MLX is not installed on this machine")
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_map

        with gpu_file_lock(self.lock_path):
            t0 = time.perf_counter()
            self.cfg.run_dir.mkdir(parents=True, exist_ok=True)
            random.seed(self.cfg.seed)
            np.random.seed(self.cfg.seed)
            mx.random.seed(self.cfg.seed)

            state = recipe.build_state(self.cfg)
            parity = recipe.parity_gate(state)
            if not parity.passed:
                raise RuntimeError(f"Pre-step-1 MLX serving ParityGate failed: {parity.detail}")

            opt = state.optimizer or _mlx_adamw(state.model, self.cfg, nn, optim)
            state.optimizer = opt

            train_stream, eval_streams = recipe.build_data(self.cfg)
            if eval_streams:
                check_primary_metric(self.cfg.primary_metric, eval_streams.keys())
            # MLX would create the moments in the first update, and a deadline can write a checkpoint before that.
            opt.init(state.model.trainable_parameters())
            self._optimizer_key = _optimizer_identity(opt)
            latest = self.cfg.run_dir / "ckpt" / "latest" / "trainer_state.safetensors"
            will_eval = bool(eval_streams) and self.cfg.eval_every > 0
            saved = self._try_resume(latest, state.model, opt, will_eval)
            step = saved["step"] if saved is not None else 0
            batches_consumed = saved["batches_consumed"] if saved is not None else 0

            def infinite_batches() -> Iterable[Any]:
                while True:
                    yield from train_stream

            batch_iter = iter(infinite_batches())
            if batches_consumed > 0:
                for _ in itertools.islice(batch_iter, batches_consumed):
                    pass
            if saved is not None:
                # After the cursor seek: replaying the stream can draw from these generators.
                _restore_rng(saved["rng"])

            def loss_only(batch):
                loss, _ = recipe.forward_and_loss(state, batch)
                return loss

            vg_fn = nn.value_and_grad(state.model, loss_only)
            stopped_by_deadline = False
            last_loss = 0.0

            def run_eval() -> None:
                if not eval_streams:
                    return
                modes = [(module, module.training) for module in state.model.modules()]
                state.model.eval()
                res: dict[str, SliceMetric] = {}
                for s_name, s_batches in eval_streams.items():
                    res[s_name] = recipe.evaluate_slice(state, s_name, s_batches)
                if step == 0:
                    check_slices_measured(res)
                pri = primary_score(res, self.cfg.primary_metric)
                dec = self.gate.evaluate(SliceScores(step=step, primary=pri, slices=res))
                if dec.promote_best:
                    _atomic_save_safetensors(
                        self.cfg.run_dir / "best" / "weights.safetensors", _model_arrays(state.model)
                    )
                for module, training in modes:  # A parent comes before its children, and train() sets those too.
                    if module.training != training:
                        module.train(training)

            has_step0_scores = saved is not None and saved["gate"]["step0"] is not None
            if step == 0 and eval_streams and not has_step0_scores:
                run_eval()
            if not state.model.training:  # As mlx_lm.load returns it. Otherwise each module keeps the recipe's mode.
                state.model.train()

            target_step = (
                min(self.cfg.total_steps, self.cfg.stop_at_step)
                if self.cfg.stop_at_step is not None
                else self.cfg.total_steps
            )

            while step < target_step:
                if (
                    self.cfg.deadline_minutes > 0.0
                    and (time.perf_counter() - t0) >= self.cfg.deadline_minutes * 60.0
                ):
                    stopped_by_deadline = True
                    self._save_ckpt(latest, step, batches_consumed, state.model, opt)
                    break

                opt.learning_rate = self._lr_at(step)
                grads = None
                acc_loss = 0.0
                for _ in range(self.cfg.grad_accum):
                    b = next(batch_iter)
                    batches_consumed += 1
                    loss_val, g = vg_fn(b)
                    grads = g if grads is None else tree_map(lambda x, y: x + y, grads, g)
                    mx.eval(loss_val, grads)
                    acc_loss += float(loss_val.item()) / float(self.cfg.grad_accum)

                if self.cfg.grad_accum > 1:
                    inv = 1.0 / float(self.cfg.grad_accum)
                    grads = tree_map(lambda x: x * inv, grads)
                if self.cfg.max_grad_norm > 0.0:
                    grads, _ = optim.clip_grad_norm(grads, max_norm=self.cfg.max_grad_norm)

                opt.update(state.model, grads)
                mx.eval(state.model.parameters(), opt.state)
                step += 1
                last_loss = acc_loss

                if self.cfg.eval_every > 0 and (
                    step % self.cfg.eval_every == 0 or step == self.cfg.total_steps
                ):
                    run_eval()
                if self.cfg.ckpt_every > 0 and (
                    step % self.cfg.ckpt_every == 0 or step == target_step
                ):
                    self._save_ckpt(latest, step, batches_consumed, state.model, opt)

            return StageReceipt(
                completed_steps=step,
                stopped_by_deadline=stopped_by_deadline,
                elapsed_seconds=time.perf_counter() - t0,
                best_primary=self.gate.best_primary,
                best_raw_primary=self.gate.best_raw_primary,
                final_loss=last_loss,
                best_step=self.gate.best_step,
            )
