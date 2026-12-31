"""PyTorch/CUDA outer loop runner driving any 5-hook TaskRecipe with atomic resume & ValDeltaGate."""

from __future__ import annotations

import contextlib
import gc
import hashlib
import itertools
import json
import math
import os
import random
import tempfile
import time
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from myron.adapters.subspace import find_subspace_guard
from myron.backends.decay import name_excluded_from_decay
from myron.backends.torch_cuda.dist import DistContext
from myron.backends.torch_cuda.finite_update import check_and_clip
from myron.backends.torch_cuda.memory import is_out_of_memory
from myron.backends.torch_cuda.module_modes import ModuleModes
from myron.backends.torch_cuda.optimizer_identity import (
    optimizer_identity,
    verify_optimizer_state,
)
from myron.backends.torch_cuda.partial_resume import PartialResume
from myron.backends.torch_cuda.rank_rng import RankRng
from myron.contracts.val_delta import ValDeltaGate, check_primary_metric, check_slices_measured, primary_score
from myron.protocol import RunConfig, SliceMetric, SliceScores, StageReceipt, TaskRecipe
from myron.weight_ops.ema_swa import CpuEmaTracker, DeviceEmaTracker


class _StreamExhaustedError(RuntimeError):
    """Raised internally when a pass over train_stream yields zero batches."""


_RESERVED_STEP_LOG_KEYS = frozenset(
    {"event", "step", "loss", "lr", "world_size", "recipe_metrics"}
)


def _build_step_log_record(
    *,
    step: int,
    loss: float,
    lr: float,
    world_size: int,
    agg_metrics: dict[str, float],
) -> dict[str, Any]:
    """Build a step telemetry record without letting recipe keys clobber core fields."""
    record: dict[str, Any] = {
        "event": "step",
        "step": step,
        "loss": loss,
        "lr": lr,
        "world_size": world_size,
    }
    collided: dict[str, float] = {}
    for key, val in agg_metrics.items():
        if key in _RESERVED_STEP_LOG_KEYS:
            collided[key] = val
        else:
            record[key] = val
    if collided:
        record["recipe_metrics"] = collided
    return record


def _atomic_torch_save(value: Any, path: Path) -> None:
    """Publish one complete file without removing the previous checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as cleanup:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f"{path.name}.tmp.{os.getpid()}.", delete=False
        ) as stream:
            cleanup.callback(Path(stream.name).unlink, missing_ok=True)
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stream.name, path)
        cleanup.pop_all()


def _drop_replayed_steps(path: Path, step: int) -> None:
    """Take the step records after `step` out of a log. A run that resumes there logs those steps again."""

    def replayed(line: str) -> bool:
        try:
            record = json.loads(line)
        except ValueError:
            return False
        return isinstance(record, dict) and record.get("event") == "step" and record.get("step", 0) > step

    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    kept = [line for line in lines if not replayed(line)]
    if len(kept) == len(lines):
        return
    part = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with part.open("w", encoding="utf-8") as stream:
        stream.writelines(line + "\n" for line in kept)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(part, path)


def _resume_signature(
    recipe: TaskRecipe[Any, Any],
    cfg: RunConfig,
    gate: ValDeltaGate,
    world_size: int,
    optimizer_key: str | None = None,
    mode_key: str | None = None,
    partial_key: str | None = None,
) -> str | None:
    """Opt-in recipe.resume_identity() binds the exact stream to a training trajectory."""
    if type(cfg.torch_rank_rng) is not bool:
        raise ValueError("torch_rank_rng must be a bool")
    if type(cfg.torch_require_finite_update) is not bool:
        raise ValueError("torch_require_finite_update must be a bool")
    if cfg.torch_require_finite_update and (
        type(cfg.max_grad_norm) not in (int, float) or not math.isfinite(cfg.max_grad_norm)
    ):
        raise ValueError("A finite update requires a finite max_grad_norm")
    if type(cfg.torch_preserve_module_modes) is not bool:
        raise ValueError("torch_preserve_module_modes must be a bool")
    if cfg.torch_preserve_module_modes and not mode_key:
        raise ValueError("Preserving module modes requires a mode identity")
    if type(cfg.torch_strict_partial_resume) is not bool:
        raise ValueError("torch_strict_partial_resume must be a bool")
    if cfg.torch_strict_partial_resume and not partial_key:
        raise ValueError("Strict partial resume needs a model identity")
    if type(cfg.torch_strict_optimizer_resume) is not bool:
        raise ValueError("torch_strict_optimizer_resume must be a bool")
    if cfg.torch_strict_optimizer_resume and not optimizer_key:
        raise ValueError("Strict optimizer resume needs a live optimizer identity")
    if any(type(s) is not int or not 0 < s <= cfg.total_steps for s in cfg.torch_save_steps):
        raise ValueError("torch_save_steps must be steps of the run, 1 to total_steps")
    if type(cfg.torch_cosine_at_step_end) is not bool:
        raise ValueError("torch_cosine_at_step_end must be a bool")
    DeviceEmaTracker.validate_warmup(cfg.torch_device_ema_warmup)
    if cfg.torch_device_ema_warmup != "linear" and cfg.torch_device_ema_floor is None:
        raise ValueError("Uniform device EMA warmup requires torch_device_ema_floor")
    if cfg.torch_device_ema_floor is not None:
        DeviceEmaTracker.validate_floor(cfg.torch_device_ema_floor)
        if cfg.ema_decay != 0:
            raise ValueError("CPU and device EMA are mutually exclusive")
    if type(cfg.ema_start_step) is not int or cfg.ema_start_step < 0:
        raise ValueError("ema_start_step must be a non-negative int")
    if cfg.ema_start_step > 0 and cfg.ema_decay == 0.0 and cfg.torch_device_ema_floor is None:
        raise ValueError("ema_start_step requires CPU or device EMA")
    hook = getattr(recipe, "resume_identity", None)
    if hook is None:
        if (
            not cfg.torch_cosine_at_step_end
            and cfg.torch_device_ema_floor is None
            and not cfg.torch_strict_partial_resume
            and not cfg.torch_strict_optimizer_resume
            and not cfg.torch_preserve_module_modes
            and not cfg.torch_require_finite_update
            and not cfg.torch_rank_rng
            and cfg.ema_start_step == 0
        ):
            return None
        # Bind an explicit update policy even for recipes without a stream fingerprint.
        stream = None
    else:
        stream = hook() if callable(hook) else None
        if not isinstance(stream, str) or not stream.strip():
            raise ValueError("resume_identity() must return a nonempty string")
    # Moving a run or changing when it checkpoints or pauses must remain possible.
    settings = asdict(cfg)
    # Keep existing signed checkpoints readable without re-signing or migrating them.
    if cfg.torch_strict_partial_resume:
        settings["partial_identity"] = partial_key
    else:
        settings.pop("torch_strict_partial_resume")
    if cfg.ema_start_step == 0:
        settings.pop("ema_start_step")
    if not cfg.torch_rank_rng:
        settings.pop("torch_rank_rng")
    if not cfg.torch_require_finite_update:
        settings.pop("torch_require_finite_update")
    if cfg.torch_device_ema_warmup == "linear":
        settings.pop("torch_device_ema_warmup")
    if cfg.torch_preserve_module_modes:
        settings["module_modes"] = mode_key
    else:
        settings.pop("torch_preserve_module_modes")
    if not cfg.torch_strict_optimizer_resume:
        settings.pop("torch_strict_optimizer_resume")
    else:
        settings["optimizer_identity"] = optimizer_key
    if not cfg.torch_cosine_at_step_end:
        settings.pop("torch_cosine_at_step_end")
    if tuple(cfg.adam_betas) == (0.9, 0.95):
        settings.pop("adam_betas")
    else:
        settings["adam_betas"] = [float(b) for b in cfg.adam_betas]
    if cfg.torch_device_ema_floor is None:
        settings.pop("torch_device_ema_floor")
    else:
        settings["torch_device_ema_floor"] = float(cfg.torch_device_ema_floor) or 0.0
    for key in ("run_dir", "stop_at_step", "deadline_minutes", "ckpt_every", "torch_save_steps"):
        settings.pop(key)
    contract = {
        "version": 1,
        "recipe": f"{type(recipe).__module__}.{type(recipe).__qualname__}",
        "stream": stream,
        "world_size": world_size,
        "settings": settings,
        "gate": {
            "higher_is_better": gate.higher_is_better,
            "large_slice_tol": gate.large_slice_tol,
            "small_slice_tol": gate.small_slice_tol,
            "small_slice_cutoff": gate.small_slice_cutoff,
            "slice_overrides": gate.slice_overrides,
        },
    }
    raw = json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


_NORM_LAYER_TYPES = (nn.LayerNorm, nn.RMSNorm, nn.GroupNorm, nn.modules.batchnorm._NormBase)


def decay_parameter_names(model: nn.Module) -> set[str]:
    """Names of the parameters that get weight decay, matching HF Trainer.get_decay_parameter_names.

    A parameter is excluded when it is owned by a normalization layer (HF checks nn.LayerNorm; torch's
    RMSNorm, GroupNorm and batch/instance norms are excluded too) or when its full lower-cased name
    matches a bias or norm pattern (catches custom RMSNorm classes such as `input_layernorm`, `q_norm`).
    """
    no_decay: set[str] = set()
    for mod_name, mod in model.named_modules():
        if isinstance(mod, _NORM_LAYER_TYPES):
            for p_name, _ in mod.named_parameters(recurse=False):
                no_decay.add(f"{mod_name}.{p_name}" if mod_name else p_name)
    return {
        name
        for name, _ in model.named_parameters()
        if name not in no_decay and not name_excluded_from_decay(name)
    }


def adamw_param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """Trainable parameters split into a decayed group and a weight_decay=0 group (empty groups dropped)."""
    decay = decay_parameter_names(model)
    with_wd: list[nn.Parameter] = []
    without_wd: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (with_wd if name in decay else without_wd).append(p)
    groups = [{"params": with_wd, "weight_decay": weight_decay}, {"params": without_wd, "weight_decay": 0.0}]
    return [g for g in groups if g["params"]]


def _export_cpu_state_dict(model: nn.Module, trainable_only: bool) -> tuple[dict[str, torch.Tensor], bool]:
    """Export full state_dict or only trainable parameters + buffers when trainable_only=True."""
    if not trainable_only:
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, False
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    all_param_names = {n for n, _ in model.named_parameters()}
    is_partial = len(trainable_names) < len(all_param_names)
    if not is_partial:
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, False
    buffer_names = {n for n, _ in model.named_buffers()}
    keep = trainable_names | buffer_names
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in keep}, True


def cosine_lr(step: int, cfg: RunConfig) -> float:
    """Return the LR for the next update after completing step optimizer steps."""
    if cfg.torch_cosine_at_step_end:
        update = step + 1
        warm = cfg.warmup_steps
        if update <= warm:
            return cfg.lr * (update / warm)
        horizon = max(1, cfg.total_steps - warm)
        phase = math.pi * min(update - warm, horizon) / horizon
        return cfg.lr * (cfg.min_lr_ratio + 0.5 * (1.0 - cfg.min_lr_ratio) * (1.0 + math.cos(phase)))
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return cfg.lr * float(step + 1) / float(cfg.warmup_steps)
    denom = max(1, cfg.total_steps - cfg.warmup_steps)
    progress = min(1.0, max(0.0, float(step - cfg.warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.lr * (cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine)


@dataclass
class TorchTrainState:
    model: nn.Module
    optimizer: torch.optim.Optimizer | None = None
    extra: dict[str, Any] | None = None


class CudaEngineRunner:
    """Model-agnostic outer training runner (tokens, cached shards, drafter anchors, or audio)."""

    def __init__(self, cfg: RunConfig, gate: ValDeltaGate | None = None) -> None:
        self.cfg = cfg
        self.gate = gate or ValDeltaGate(higher_is_better=cfg.higher_is_better)
        self._resume_identity: str | None = None
        self._optimizer_key: str | None = None
        self._partial: PartialResume | None = None
        self._world_size = 1
        self._legacy_rng: dict[str, Any] | None = None
        self.needs_eval = False  # For a caller that goes on from best/, which only an evaluation writes.

    def _export(self, model: nn.Module) -> tuple[dict[str, torch.Tensor], bool]:
        if self._partial is not None:
            return self._partial.export(model)
        return _export_cpu_state_dict(model, self.cfg.save_trainable_only)

    def _seed_all(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _atomic_save_ckpt(
        self,
        ckpt_dir: Path,
        step: int,
        batches_consumed: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        ema: CpuEmaTracker | DeviceEmaTracker | None,
        rank_rng: dict | None = None,
    ) -> None:
        mut_sd, is_partial = self._export(model)
        opt_state = optimizer.state_dict()
        if self._optimizer_key is not None:
            verify_optimizer_state(self._optimizer_key, model, optimizer, opt_state)
        payload: dict[str, Any] = {
            "step": step,
            "batches_consumed": batches_consumed,
            "model": mut_sd,
            "is_partial": is_partial,
            "optimizer": opt_state,
            # The batch cursor is per rank and counts micro-batches: bind the layout it assumes.
            "world_size": self._world_size,
            "grad_accum": self.cfg.grad_accum,
            "gate": {
                "step0": self.gate.step0,
                "best_primary": self.gate.best_primary,
                "best_raw_primary": self.gate.best_raw_primary,
                "best_step": self.gate.best_step,
            },
            "ema": ema.state_dict() if ema is not None else None,
        }
        if rank_rng is None:
            payload.update(
                py_rng=random.getstate(),
                np_rng=np.random.get_state(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            )
        else:
            payload["rank_rng"] = rank_rng
        if (guard := find_subspace_guard(model)) is not None:
            payload["subspace_guard"] = guard.identity
        if self._resume_identity is not None:
            payload["resume_identity"] = self._resume_identity
        _atomic_torch_save(payload, ckpt_dir / "trainer_state.pt")

    def _preflight_resume(
        self,
        payload: dict,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        compare_ranks: bool,
    ) -> str | None:
        if not isinstance(payload, dict):
            raise ValueError("Invalid checkpoint payload")
        if payload.get("resume_identity") != self._resume_identity:
            raise ValueError("Cannot resume: input stream or training settings differ from the checkpoint")
        guard = find_subspace_guard(model)
        if payload.get("subspace_guard") != (guard.identity if guard is not None else None):
            raise ValueError("Cannot resume: the subspace guard (its text or energy) differs from the checkpoint")
        # Checkpoints written before these keys existed cannot be checked here.
        for key, live in (("world_size", self._world_size), ("grad_accum", self.cfg.grad_accum)):
            saved = payload.get(key)
            if saved is not None and saved != live:
                raise ValueError(
                    f"Cannot resume: checkpoint was written with {key}={saved}, this run has "
                    f"{key}={live}. The per-rank batch cursor would skip or repeat batches; "
                    "resume with the original setting or start a new run directory."
                )
        if self._resume_identity is not None:
            step, cursor = payload.get("step"), payload.get("batches_consumed")
            if (
                type(step) is not int
                or not 0 <= step <= self.cfg.total_steps
                or type(cursor) is not int
                or cursor != step * self.cfg.grad_accum
            ):
                raise ValueError("Cannot resume: invalid checkpoint step or batch cursor")
        if self._optimizer_key is not None:
            verify_optimizer_state(self._optimizer_key, model, optimizer, payload.get("optimizer"))
        if self._partial is not None:
            return self._partial.validate(
                payload.get("model"), payload.get("is_partial"), fingerprint=compare_ranks
            )
        return None

    def _read_resume(
        self,
        path: Path,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        rng: RankRng | None,
        context: DistContext | None,
    ) -> dict | None:
        distributed = self._partial is not None and context is not None and context.is_distributed
        payload = key = error = None
        try:
            if rng is not None:
                payload = rng.read(path)
            elif path.exists():
                payload = torch.load(path, map_location="cpu", weights_only=False)
                if payload is None:
                    raise ValueError("Invalid checkpoint payload")
            if payload is not None:
                digest = self._preflight_resume(payload, model, optimizer, distributed)
                if distributed:
                    key = (payload["step"], payload["batches_consumed"], digest)
        except Exception as exc:
            if rng is not None:
                rng.pending = None
            if not distributed:
                raise
            error = exc
        if distributed:
            # A failed or stale reader must not leave its peers waiting at the next broadcast.
            assert context is not None
            expected = context.broadcast_object(key)
            if context.all_reduce_scalar(float(error is not None or key != expected), context.device):
                if rng is not None:
                    rng.pending = None
                raise ValueError("Ranks disagree or cannot validate checkpoint model") from error
        return payload

    def _try_resume(
        self,
        ckpt_dir: Path,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        ema: CpuEmaTracker | DeviceEmaTracker | None,
        rng: RankRng | None = None,
        context: DistContext | None = None,
    ) -> tuple[int, int]:
        payload = self._read_resume(ckpt_dir / "trainer_state.pt", model, optimizer, rng, context)
        if payload is None:
            return 0, 0
        resumed_step = payload.get("step")
        expected_ema_updates = (
            max(0, resumed_step - self.cfg.ema_start_step) if type(resumed_step) is int else None
        )
        if isinstance(ema, DeviceEmaTracker):
            ema.load_state_dict(payload.get("ema"), expected_updates=expected_ema_updates)
        elif self.cfg.torch_device_ema_floor is not None:
            # Only the main rank retains the shadow. Every rank must detect corruption.
            params = {name: p for name, p in model.named_parameters() if p.requires_grad}
            DeviceEmaTracker.validated(
                payload.get("ema"),
                params,
                self.cfg.torch_device_ema_floor,
                expected_ema_updates,
                warmup=self.cfg.torch_device_ema_warmup,
            )
        if isinstance(ema, CpuEmaTracker) and payload.get("ema") is not None:
            ema.load_state_dict(payload["ema"])
            if (
                self._resume_identity is not None
                and expected_ema_updates is not None
                and ema.num_updates != expected_ema_updates
            ):
                raise ValueError("CPU EMA count must match completed post-start optimizer steps")
        model.load_state_dict(payload["model"], strict=not bool(payload.get("is_partial", False)))
        optimizer.load_state_dict(payload["optimizer"])
        if rng is None:
            # Applied after the data cursor seek: iterating the stream can draw from these generators.
            self._legacy_rng = {k: payload.get(k) for k in ("py_rng", "np_rng", "torch_rng", "cuda_rng")}

        g = payload["gate"]
        self.gate.step0 = g["step0"]
        self.gate.best_primary = g["best_primary"]
        self.gate.best_raw_primary = g["best_raw_primary"]
        self.gate.best_step = int(g.get("best_step", 0))
        return int(payload["step"]), int(payload["batches_consumed"])

    def _run_validation(
        self,
        step: int,
        recipe: TaskRecipe[Any, Any],
        state: TorchTrainState,
        eval_streams: Mapping[str, Iterable[Any]],
        log_f,
        ema: CpuEmaTracker | DeviceEmaTracker | None = None,
    ) -> None:
        if not eval_streams:
            return
        was_training = state.model.training
        state.model.eval()
        if self.cfg.torch_preserve_module_modes and any(
            m.training is not False for m in state.model.modules()
        ):
            raise ValueError("A module did not enter evaluation mode")
        slice_results: dict[str, SliceMetric] = {}
        ema_ctx = (
            ema.swapped_into(state.model)
            if (ema is not None and step > 0 and ema.num_updates > 0)
            else contextlib.nullcontext()
        )
        with ema_ctx:
            with torch.no_grad():
                for s_name, s_batches in eval_streams.items():
                    slice_results[s_name] = recipe.evaluate_slice(state, s_name, s_batches)

            check_slices_measured(slice_results, step, self.gate.step0)
            primary = primary_score(slice_results, self.cfg.primary_metric)
            scores = SliceScores(step=step, primary=primary, slices=slice_results)
            decision = self.gate.evaluate(scores)

            # Inside the swap: with EMA on, both files hold the averaged weights that were scored.
            if decision.promote_best or decision.save_best_raw:
                scored_sd, _ = self._export(state.model)
                if decision.promote_best:
                    _atomic_torch_save(scored_sd, self.cfg.run_dir / "best" / "weights.pt")
                if decision.save_best_raw:
                    _atomic_torch_save(scored_sd, self.cfg.run_dir / "best_raw" / "weights.pt")

        if was_training and not self.cfg.torch_preserve_module_modes:
            state.model.train()

        rec = {
            "event": "eval",
            "step": step,
            "primary": decision.primary,
            "primary_delta_vs_step0": decision.primary_delta_vs_step0,
            "slices": {
                k: {"score": v.score, "count": v.count, "aux": dict(v.aux)}
                for k, v in slice_results.items()
            },
            "slice_deltas": dict(decision.slice_deltas),
            "promote_best": decision.promote_best,
            "save_best_raw": decision.save_best_raw,
            "evaluated_with_ema": bool(ema is not None and step > 0 and ema.num_updates > 0),
            "log": decision.format_log_line(),
        }
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()

    def _micro_weights(
        self,
        recipe: TaskRecipe[Any, Any],
        state: TorchTrainState,
        micro: list[Any],
        dctx: DistContext,
        device: torch.device,
    ) -> list[tuple[float | dict[str, float], float | None]] | None:
        """Loss scale per micro-batch so one optimizer step equals one global batch.

        With recipe.loss_item_count, micro-batch i on a rank is scaled by n_i * world_size /
        N_global (the gradient all-reduce divides by world_size), so the step is the mean over
        every loss item of every micro-batch and rank; its second entry n_i / n_local weights
        logged recipe metrics. Without the hook each entry is (grad_accum, None): divide by
        grad_accum. Returns None when no rank has any loss item.

        A loss made of terms with different normalisers returns a mapping {term: count} from
        loss_item_count; then each term gets its own n_{i,t} * world_size / N_{t,global} (a dict
        entry) and the runner calls forward_and_loss_terms. Metrics of such a recipe are averaged
        over the local micro-batches that run.
        """
        count_fn = getattr(recipe, "loss_item_count", None)
        if count_fn is None:
            return [(float(len(micro)), None)] * len(micro)
        raw = [count_fn(state, batch) for batch in micro]
        multi = isinstance(raw[0], Mapping) if raw else False
        keys = sorted(raw[0]) if multi else [""]
        counts: list[dict[str, float]] = []
        for i, c in enumerate(raw):
            if isinstance(c, Mapping) != multi or (multi and sorted(c) != keys):
                raise ValueError(
                    f"loss_item_count returned {c!r} for micro-batch {i}; every micro-batch must return a "
                    f"number, or a mapping with the same terms {keys}"
                )
            row = {k: float(c[k]) for k in keys} if multi else {"": float(c)}
            for k, n in row.items():
                if not math.isfinite(n) or n < 0.0:
                    raise ValueError(
                        f"loss_item_count returned {n} for micro-batch {i}"
                        + (f" term {k!r}" if multi else "")
                        + "; need a finite count >= 0"
                    )
            counts.append(row)
        local = {k: sum(row[k] for row in counts) for k in keys}
        total = {k: dctx.all_reduce_sum(local[k], device) for k in keys}
        if all(t <= 0.0 for t in total.values()):
            return None
        scale = {k: float(dctx.world_size) / t if t > 0.0 else 0.0 for k, t in total.items()}
        if not multi:
            return [(row[""] * scale[""], row[""] / local[""] if local[""] > 0.0 else 0.0) for row in counts]
        weights = [{k: row[k] * scale[k] for k in keys} for row in counts]
        n_run = sum(1 for w in weights if any(v > 0.0 for v in w.values()))
        return [(w, 1.0 / n_run if n_run else 0.0) for w in weights]

    @staticmethod
    def _backward_step(
        recipe: TaskRecipe[TorchTrainState, Any], state: TorchTrainState, micro: list[Any], weights: list[Any]
    ) -> tuple[float, dict[str, float]]:
        """Accumulate the gradients of one step's micro-batches. Returns the step's loss and metrics."""
        step_loss = 0.0
        agg_metrics: dict[str, float] = {}
        for batch, (w, mw) in zip(micro, weights):
            if isinstance(w, dict):
                live = {k: v for k, v in w.items() if v > 0.0}
                if not live:
                    continue
                terms, met = recipe.forward_and_loss_terms(state, batch)  # type: ignore[attr-defined]
                if sorted(terms) != sorted(w):
                    raise ValueError(
                        f"forward_and_loss_terms returned terms {sorted(terms)}, "
                        f"loss_item_count counted {sorted(w)}"
                    )
                # A term with no items here is left out: its mean may be undefined.
                scaled = sum(terms[k] * v for k, v in live.items())
                scaled.backward()
                step_loss += float(scaled.detach().item())
                for k, v in met.items():
                    agg_metrics[k] = agg_metrics.get(k, 0.0) + float(v) * float(mw)
                continue
            if w == 0.0:
                continue
            loss, met = recipe.forward_and_loss(state, batch)
            if mw is None:
                (loss / w).backward()
                step_loss += float(loss.detach().item()) / w
            else:
                (loss * w).backward()
                step_loss += float(loss.detach().item()) * w
            for k, v in met.items():
                m = float(v) / w if mw is None else float(v) * mw
                agg_metrics[k] = agg_metrics.get(k, 0.0) + m
        return step_loss, agg_metrics

    def run(self, recipe: TaskRecipe[TorchTrainState, Any]) -> StageReceipt:
        t0 = time.perf_counter()
        dctx = DistContext.detect_and_init()
        try:
            if dctx.is_main:
                self.cfg.run_dir.mkdir(parents=True, exist_ok=True)
            dctx.barrier()
            self._seed_all(self.cfg.seed)
            self._world_size = dctx.world_size
            self._legacy_rng = None

            state = recipe.build_state(self.cfg)
            # All ranks enter the same collectives, even if only one hook is missing or fails.
            identity_error = None
            try:
                modes = ModuleModes(state.model) if self.cfg.torch_preserve_module_modes is True else None
                with modes.preserved(state.model) if modes is not None else contextlib.nullcontext():
                    parity = recipe.parity_gate(state)
                if not parity.passed:
                    raise RuntimeError(f"Pre-step-1 serving ParityGate failed: {parity.detail}")

                trainable = [p for p in state.model.parameters() if p.requires_grad]
                if not trainable:
                    raise ValueError("Model has 0 trainable parameters")

                if self.cfg.torch_rank_rng is True and any(
                    p.device != dctx.device for p in state.model.parameters()
                ):
                    raise ValueError("Rank RNG requires a single local model device per rank")

                optimizer = state.optimizer or torch.optim.AdamW(
                    adamw_param_groups(state.model, self.cfg.weight_decay),
                    lr=self.cfg.lr,
                    betas=tuple(self.cfg.adam_betas),
                )
                state.optimizer = optimizer
                guard = find_subspace_guard(state.model)
                if guard is not None:
                    guard.check(state.model, optimizer)
                    optimizer.register_step_post_hook(lambda *_: guard.project_())

                ema: CpuEmaTracker | DeviceEmaTracker | None = None
                if self.cfg.ema_decay > 0.0 and self.cfg.torch_device_ema_floor is None and dctx.is_main:
                    ema = CpuEmaTracker(state.model, decay=self.cfg.ema_decay)

                train_stream, eval_streams = recipe.build_data(self.cfg)
                if eval_streams:
                    check_primary_metric(self.cfg.primary_metric, eval_streams.keys())
                elif self.needs_eval:
                    raise ValueError("The recipe has no eval slices, so none of its weights could pass the validation gate")
                self._optimizer_key = (
                    optimizer_identity(state.model, optimizer)
                    if self.cfg.torch_strict_optimizer_resume is True
                    else None
                )
                self._partial = (
                    PartialResume.capture(state.model, self.cfg.save_trainable_only)
                    if self.cfg.torch_strict_partial_resume is True
                    else None
                )
                self._resume_identity = _resume_signature(
                    recipe,
                    self.cfg,
                    self.gate,
                    dctx.world_size,
                    self._optimizer_key,
                    mode_key=modes.identity if modes is not None else None,
                    partial_key=self._partial.identity if self._partial is not None else None,
                )
                if modes is not None:
                    modes.verify(state.model)
            except Exception as exc:
                if not dctx.is_distributed:
                    raise
                self._resume_identity = None
                identity_error = exc
            if dctx.is_distributed:
                expected = dctx.broadcast_object(self._resume_identity)
                mismatch = float(identity_error is not None or expected != self._resume_identity)
                if dctx.all_reduce_scalar(mismatch, dctx.device):
                    raise ValueError(
                        "Cannot resume: ranks failed to verify the same unsharded input stream"
                    ) from identity_error
            # Keep the checked policy fixed, including across recipe callbacks.
            rng = None
            if self.cfg.torch_rank_rng:
                assert self._resume_identity is not None
                rng = RankRng(dctx, self._resume_identity)
            finite_limit = self.cfg.max_grad_norm if self.cfg.torch_require_finite_update else None
            if self.cfg.torch_device_ema_floor is not None and dctx.is_main:
                ema = DeviceEmaTracker(
                    state.model,
                    update_floor=self.cfg.torch_device_ema_floor,
                    warmup=self.cfg.torch_device_ema_warmup,
                )
            latest_ckpt = self.cfg.run_dir / "ckpt" / "latest"
            step, batches_consumed = self._try_resume(
                latest_ckpt, state.model, optimizer, ema, rng, dctx
            )
            dctx.broadcast_trainable_params(trainable)

            def infinite_batches() -> Iterable[Any]:
                while True:
                    yielded = False
                    for item in train_stream:
                        yielded = True
                        yield item
                    if not yielded:
                        raise _StreamExhaustedError(
                            "Training stream yielded no batches (empty iterable or exhausted one-shot iterator)"
                        )

            global_iter = iter(infinite_batches())
            batch_iter = (
                itertools.islice(global_iter, dctx.rank, None, dctx.world_size)
                if dctx.is_distributed
                else global_iter
            )
            if batches_consumed > 0:
                # Fast-forward deterministic data stream cursor to exact pre-kill batch index
                seek_error: Exception | None = None
                try:
                    for _ in itertools.islice(batch_iter, batches_consumed):
                        pass
                except _StreamExhaustedError as exc:
                    if not dctx.is_distributed:
                        raise ValueError(str(exc)) from None
                    seek_error = exc
                if dctx.is_distributed and dctx.all_reduce_scalar(
                    float(seek_error is not None), dctx.device
                ):
                    raise ValueError(
                        "Training stream yielded no batches (empty iterable or exhausted one-shot iterator)"
                    ) from seek_error

            # Seeking a deterministic stream can consume default generator draws.
            if rng is not None:
                rng.restore()
            elif self._legacy_rng is not None:
                saved, self._legacy_rng = self._legacy_rng, None
                random.setstate(saved["py_rng"])
                np.random.set_state(saved["np_rng"])
                torch.set_rng_state(saved["torch_rng"])
                if torch.cuda.is_available() and saved["cuda_rng"] is not None:
                    torch.cuda.set_rng_state_all(saved["cuda_rng"])

            log_path = self.cfg.run_dir / "log.jsonl"
            stopped_by_deadline = False
            last_loss = 0.0
            eval_seconds_total = 0.0
            train_peak_bytes = 0
            target_step = (
                min(self.cfg.total_steps, self.cfg.stop_at_step)
                if self.cfg.stop_at_step is not None
                else self.cfg.total_steps
            )

            def _save_latest(log_handle) -> None:
                # Check for rank-local drift before the main rank publishes a checkpoint.
                guarded = any(x is not None for x in (self._optimizer_key, modes, rng, self._partial))
                strict_dist = guarded and dctx.is_distributed
                error = None
                if strict_dist or modes is not None:
                    try:
                        if modes is not None:
                            modes.verify(state.model)
                        if self._partial is not None and not dctx.is_main:
                            self._partial.check_live(state.model)
                        if (
                            strict_dist
                            and self._optimizer_key is not None
                            and optimizer_identity(state.model, optimizer) != self._optimizer_key
                        ):
                            raise ValueError("Optimizer identity changed during training")
                    except Exception as exc:
                        if not strict_dist:
                            raise
                        error = exc
                    if strict_dist and dctx.all_reduce_scalar(float(error is not None), trainable[0].device):
                        if self._partial is not None:
                            raise ValueError("Checkpoint identity changed on a rank") from error
                        raise ValueError("Strict optimizer identity or module modes changed on a rank") from error
                snapshot = rng.collect(step, batches_consumed) if rng is not None else None
                if dctx.is_main:
                    try:
                        # A resume appends from this step, so every record up to it must be on disk first.
                        log_handle.flush()
                        os.fsync(log_handle.fileno())
                        self._atomic_save_ckpt(
                            latest_ckpt, step, batches_consumed, state.model, optimizer, ema, snapshot
                        )
                    except Exception as exc:
                        if not strict_dist:
                            raise
                        error = exc
                if strict_dist and dctx.broadcast_object(error is not None):
                    if rng is not None:
                        raise ValueError("Rank RNG checkpoint save failed") from error
                    if self._partial is not None:
                        raise ValueError("Strict partial checkpoint save failed") from error
                    raise ValueError("Strict optimizer checkpoint save failed") from error
                dctx.barrier()

            def _run_isolated_eval(cur_step: int, log_handle) -> None:
                nonlocal eval_seconds_total, train_peak_bytes
                if torch.cuda.is_available() and cur_step > 0:
                    torch.cuda.synchronize()
                    train_peak_bytes = max(train_peak_bytes, int(torch.cuda.max_memory_allocated()))
                t_ev0 = time.perf_counter()
                failure = None
                if self._partial is not None and dctx.is_distributed and cur_step > 0:
                    # Best and best_raw are published inside the main rank's validation.
                    # All peers must still agree with the signed base before either write.
                    if not dctx.is_main:
                        try:
                            self._partial.check_live(state.model)
                        except Exception as exc:
                            failure = exc
                    if dctx.all_reduce_scalar(float(failure is not None), dctx.device):
                        raise ValueError("Checkpoint identity changed on a rank") from failure
                if dctx.is_main:
                    try:
                        with modes.preserved(state.model) if modes is not None else contextlib.nullcontext():
                            self._run_validation(cur_step, recipe, state, eval_streams, log_handle, ema=ema)
                    except Exception as exc:
                        if not dctx.is_distributed or (modes is None and self._partial is None):
                            raise
                        failure = exc
                if dctx.is_distributed:
                    metrics = (self.gate.best_primary, self.gate.best_raw_primary, self.gate.best_step)
                    synced = dctx.broadcast_object(metrics if failure is None else None)
                    if synced is None:
                        if self._partial is not None:
                            raise RuntimeError("Strict partial validation failed on the main rank") from failure
                        raise RuntimeError("Module mode validation failed on the main rank") from failure
                    self.gate.best_primary, self.gate.best_raw_primary, self.gate.best_step = synced
                    dctx.barrier()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                eval_seconds_total += time.perf_counter() - t_ev0

            if dctx.is_main and step > 0:
                _drop_replayed_steps(log_path, step)
            # Line by line on disk, so that a healthy run does not look hung.
            log_ctx = log_path.open("a", encoding="utf-8", buffering=1) if dctx.is_main else contextlib.nullcontext(None)
            with log_ctx as log_f:
                if step == 0 and eval_streams:
                    _run_isolated_eval(0, log_f)
                on_step = getattr(recipe, "on_step", None)
                if step == 0 and on_step is not None:
                    on_step(state, 0)

                if modes is None:
                    state.model.train()
                while step < target_step:
                    hit_deadline = (
                        self.cfg.deadline_minutes > 0.0
                        and (time.perf_counter() - t0) >= self.cfg.deadline_minutes * 60.0
                    )
                    if dctx.is_distributed:
                        hit_deadline = bool(dctx.broadcast_object(hit_deadline))
                    if hit_deadline:
                        stopped_by_deadline = True
                        _save_latest(log_f)
                        break

                    lr_now = cosine_lr(step, self.cfg)
                    for pg in optimizer.param_groups:
                        scale = float(pg.get("lr_mult", 1.0))
                        pg["lr"] = lr_now * scale

                    optimizer.zero_grad(set_to_none=True)
                    step_loss = 0.0
                    agg_metrics: dict[str, float] = {}

                    # Fetch the whole step first so item counts are known before any backward.
                    micro: list[Any] = []
                    stream_error: Exception | None = None
                    try:
                        for _ in range(self.cfg.grad_accum):
                            micro.append(next(batch_iter))
                            batches_consumed += 1
                    except _StreamExhaustedError as exc:
                        if not dctx.is_distributed:
                            raise ValueError(str(exc)) from None
                        stream_error = exc

                    if dctx.is_distributed and dctx.all_reduce_scalar(
                        float(stream_error is not None), trainable[0].device
                    ):
                        raise ValueError(
                            "Training stream yielded no batches (empty iterable or exhausted one-shot iterator)"
                        ) from stream_error

                    weights = self._micro_weights(recipe, state, micro, dctx, trainable[0].device)
                    if weights is not None:
                        again = False
                        try:
                            step_loss, agg_metrics = self._backward_step(recipe, state, micro, weights)
                        except RuntimeError as exc:
                            relieve = getattr(recipe, "on_out_of_memory", None)
                            again = relieve is not None and is_out_of_memory(exc) and relieve()
                            if not again:
                                raise
                        if again:
                            # Not in the handler: there the exception still holds the activations of the failed pass.
                            optimizer.zero_grad(set_to_none=True)
                            gc.collect()
                            torch.cuda.empty_cache()
                            step_loss, agg_metrics = self._backward_step(recipe, state, micro, weights)

                        dctx.all_reduce_trainable_grads(trainable)
                        if dctx.is_distributed:
                            # Rank terms are pre-scaled by world_size, so the rank mean is the global mean.
                            step_loss = dctx.all_reduce_scalar(step_loss, trainable[0].device)

                        if finite_limit is not None:
                            check_and_clip(trainable, step_loss, finite_limit, dctx)
                        elif self.cfg.max_grad_norm > 0.0:
                            torch.nn.utils.clip_grad_norm_(trainable, self.cfg.max_grad_norm)

                        optimizer.step()
                    else:
                        # No loss items on any rank: nothing to learn from. Keep the schedule moving.
                        agg_metrics["no_signal"] = 1.0
                    if torch.cuda.is_available():
                        train_peak_bytes = max(train_peak_bytes, int(torch.cuda.max_memory_allocated()))
                    step += 1
                    if ema is not None:
                        if step > self.cfg.ema_start_step:
                            ema.update(state.model)
                        elif step == self.cfg.ema_start_step and isinstance(ema, CpuEmaTracker):
                            ema.reset_shadow(state.model)

                    last_loss = step_loss
                    if dctx.is_main and log_f is not None:
                        log_f.write(
                            json.dumps(
                                _build_step_log_record(
                                    step=step,
                                    loss=step_loss,
                                    lr=lr_now,
                                    world_size=dctx.world_size,
                                    agg_metrics=agg_metrics,
                                )
                            )
                            + "\n"
                        )

                    if on_step is not None:
                        on_step(state, step)

                    if self.cfg.eval_every > 0 and (
                        step % self.cfg.eval_every == 0 or step == self.cfg.total_steps
                    ):
                        _run_isolated_eval(step, log_f)

                    listed = step in self.cfg.torch_save_steps
                    if listed and dctx.is_main:
                        saved_sd, _ = self._export(state.model)
                        _atomic_torch_save(saved_sd, self.cfg.run_dir / "saves" / f"step_{step}" / "weights.pt")
                    if listed or self.cfg.ckpt_every > 0 and (
                        step % self.cfg.ckpt_every == 0 or step == target_step
                    ):
                        _save_latest(log_f)

            return StageReceipt(
                completed_steps=step,
                stopped_by_deadline=stopped_by_deadline,
                elapsed_seconds=time.perf_counter() - t0,
                best_primary=self.gate.best_primary,
                best_raw_primary=self.gate.best_raw_primary,
                final_loss=last_loss,
                eval_elapsed_seconds=eval_seconds_total,
                train_peak_vram_bytes=train_peak_bytes,
                best_step=self.gate.best_step,
            )
        finally:
            dctx.cleanup()
