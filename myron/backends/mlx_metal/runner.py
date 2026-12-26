"""Apple Silicon MLX fp32-master outer runner with lockf GPU mutex, atomic resume, and ValDeltaGate."""

from __future__ import annotations

import contextlib
import fcntl
import itertools
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from myron.backends.decay import name_excluded_from_decay
from myron.contracts.val_delta import ValDeltaGate, check_primary_metric, primary_score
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


class MlxEngineRunner:
    """Native MLX twin sharing RunConfig, ParityGate, and ValDeltaGate contracts."""

    def __init__(
        self,
        cfg: RunConfig,
        gate: ValDeltaGate | None = None,
        lock_path: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.gate = gate or ValDeltaGate(higher_is_better=cfg.higher_is_better)
        self.lock_path = lock_path

    def _lr_at(self, step: int) -> float:
        if self.cfg.warmup_steps > 0 and step < self.cfg.warmup_steps:
            return self.cfg.lr * float(step + 1) / float(self.cfg.warmup_steps)
        denom = max(1, self.cfg.total_steps - self.cfg.warmup_steps)
        p = min(1.0, max(0.0, float(step - self.cfg.warmup_steps) / float(denom)))
        return self.cfg.lr * (
            self.cfg.min_lr_ratio + (1.0 - self.cfg.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))
        )

    def run(self, recipe: TaskRecipe[MlxTrainState, Any]) -> StageReceipt:
        if not mlx_available():
            raise RuntimeError("MLX is not installed on this machine")
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_flatten, tree_map, tree_unflatten

        with gpu_file_lock(self.lock_path):
            t0 = time.perf_counter()
            self.cfg.run_dir.mkdir(parents=True, exist_ok=True)
            random.seed(self.cfg.seed)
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
            ckpt_dir = self.cfg.run_dir / "ckpt"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            state_json = ckpt_dir / "state.json"

            step = 0
            batches_consumed = 0
            if state_json.exists():
                meta = json.loads(state_json.read_text(encoding="utf-8"))
                state.model.load_weights(str(ckpt_dir / "weights.safetensors"), strict=False)
                if (ckpt_dir / "opt.safetensors").exists():
                    flat_opt = mx.load(str(ckpt_dir / "opt.safetensors"))
                    opt.state = tree_unflatten(list(flat_opt.items()))
                step = int(meta["step"])
                batches_consumed = int(meta["batches_consumed"])

            def infinite_batches() -> Iterable[Any]:
                while True:
                    yield from train_stream

            batch_iter = iter(infinite_batches())
            if batches_consumed > 0:
                for _ in itertools.islice(batch_iter, batches_consumed):
                    pass

            def loss_only(model, batch):
                loss, _ = recipe.forward_and_loss(MlxTrainState(model=model, optimizer=opt), batch)
                return loss

            vg_fn = nn.value_and_grad(state.model, loss_only)
            stopped_by_deadline = False
            last_loss = 0.0

            def save_mlx_ckpt() -> None:
                flat_w = dict(tree_flatten(state.model.trainable_parameters()))
                mx.save_safetensors(str(ckpt_dir / "weights.safetensors"), flat_w)
                flat_o = {k: v for k, v in tree_flatten(opt.state) if isinstance(v, mx.array)}
                if flat_o:
                    mx.save_safetensors(str(ckpt_dir / "opt.safetensors"), flat_o)
                state_json.write_text(
                    json.dumps({"step": step, "batches_consumed": batches_consumed}, indent=2),
                    encoding="utf-8",
                )

            def run_eval() -> None:
                if not eval_streams:
                    return
                res: dict[str, SliceMetric] = {}
                for s_name, s_batches in eval_streams.items():
                    res[s_name] = recipe.evaluate_slice(state, s_name, s_batches)
                pri = primary_score(res, self.cfg.primary_metric)
                dec = self.gate.evaluate(SliceScores(step=step, primary=pri, slices=res))
                if dec.promote_best:
                    best_d = self.cfg.run_dir / "best"
                    best_d.mkdir(parents=True, exist_ok=True)
                    mx.save_safetensors(
                        str(best_d / "weights.safetensors"),
                        dict(tree_flatten(state.model.trainable_parameters())),
                    )

            if step == 0 and eval_streams:
                run_eval()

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
                    save_mlx_ckpt()
                    break

                opt.learning_rate = self._lr_at(step)
                grads = None
                acc_loss = 0.0
                for _ in range(self.cfg.grad_accum):
                    b = next(batch_iter)
                    batches_consumed += 1
                    loss_val, g = vg_fn(state.model, b)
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
                    save_mlx_ckpt()

            return StageReceipt(
                completed_steps=step,
                stopped_by_deadline=stopped_by_deadline,
                elapsed_seconds=time.perf_counter() - t0,
                best_primary=self.gate.best_primary,
                best_raw_primary=self.gate.best_raw_primary,
                final_loss=last_loss,
                best_step=self.gate.best_step,
            )
