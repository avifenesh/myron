"""Core 5-hook TaskRecipe protocol decoupling the outer runner from CausalLM assumptions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, TypeVar

StateT = TypeVar("StateT")
BatchT = TypeVar("BatchT")


@dataclass
class RunConfig:
    run_dir: Path
    total_steps: int = 1000
    stop_at_step: int | None = None  # Preempt/slot-exit step without altering cosine LR horizon
    lr: float = 3e-5
    warmup_steps: int = 50
    min_lr_ratio: float = 0.10
    weight_decay: float = 0.01  # Not applied to biases or normalization weights (HF Trainer rule).
    adam_betas: tuple[float, float] = (0.9, 0.95)
    grad_accum: int = 1
    max_grad_norm: float = 1.0
    eval_every: int = 100
    ckpt_every: int = 200
    deadline_minutes: float = 0.0  # <= 0 means no wall-clock cutoff
    ema_decay: float = 0.0  # > 0 enables async CPU EMA tracking
    save_trainable_only: bool = False  # Save only trainable params + buffers (50x leaner PEFT checkpoints)
    seed: int = 42
    # An eval slice name, or "primary" for the uniform mean over slices. Any other name raises.
    primary_metric: str = "primary"
    higher_is_better: bool = True
    # PyTorch only. End timing evaluates cosine at the update being applied (1..total_steps).
    torch_cosine_at_step_end: bool = False
    # Keep FP32 EMA on the training device. Use max(floor, 2 / (1 + update)) as the new weight.
    # None preserves the host EMA path controlled by ema_decay.
    torch_device_ema_floor: float | None = None
    # Bind positional optimizer state to model parameter names and static group options.
    # Requires ordinary unsharded PyTorch state dicts and scalar/container options.
    torch_strict_optimizer_resume: bool = False
    # Early device EMA weights on iterates are linear (2/(t+1)) or uniform (1/t).
    # Both schedules stop decreasing at torch_device_ema_floor.
    torch_device_ema_warmup: str = "linear"
    # Honor the static train/eval flags returned by build_state, even for nested modules.
    # Never infer these from requires_grad. Changing the policy invalidates a restart.
    torch_preserve_module_modes: bool = False
    # Require finite accumulated loss and gradient norm after reduction, even without clipping.
    # Every worker must pass before any optimizer, EMA or checkpoint update.
    torch_require_finite_update: bool = False
    # Save each rank's default Python, NumPy, Torch CPU and local CUDA generators.
    # Requires a deterministic data cursor. Private and loader-worker generators are external.
    torch_rank_rng: bool = False
    # Delay EMA shadow accumulation until completed optimizer step > ema_start_step (0 = step 1).
    # Setting ema_start_step=warmup_steps avoids averaging early LR-warmup iterates into EMA.
    ema_start_step: int = 0
    # Bind omitted frozen weights and validate the exact model state before loading.
    # For ordinary unsharded tensor states. Includes a base scan on startup and save.
    torch_strict_partial_resume: bool = False
    # PyTorch only. Keep the weights of these completed steps under saves/step_N/weights.pt, each with a checkpoint.
    torch_save_steps: tuple[int, ...] = ()


@dataclass(frozen=True)
class SliceMetric:
    score: float
    count: int
    aux: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class SliceScores:
    step: int
    primary: float
    slices: Mapping[str, SliceMetric]


@dataclass(frozen=True)
class GateDecision:
    step: int
    primary: float
    primary_delta_vs_step0: float
    slice_deltas: Mapping[str, float]
    breaches: tuple[tuple[str, float, float], ...]  # (slice_name, delta, tolerance)
    promote_best: bool
    save_best_raw: bool

    def format_log_line(self) -> str:
        status = (
            "PASS"
            if not self.breaches
            else "HOLD:" + ",".join(f"{n}({d:+.3f}<{t:+.3f})" for n, d, t in self.breaches)
        )
        deltas_str = "{" + ", ".join(f'"{k}": {v:+.4f}' for k, v in self.slice_deltas.items()) + "}"
        return (
            f"[VAL-DELTA step {self.step}] primary_delta={self.primary_delta_vs_step0:+.4f} "
            f"per_slice={deltas_str} non_regression={status}"
        )


@dataclass(frozen=True)
class ParityReport:
    passed: bool
    max_state_abs_err: float
    max_top5_logprob_err: float
    greedy_match_rate: float
    max_mismatch_tie_margin: float
    detail: str = ""


@dataclass(frozen=True)
class StageReceipt:
    completed_steps: int
    stopped_by_deadline: bool
    elapsed_seconds: float
    best_primary: float | None
    best_raw_primary: float | None
    final_loss: float
    eval_elapsed_seconds: float = 0.0
    train_peak_vram_bytes: int = 0
    best_step: int = 0


class TaskRecipe(Protocol[StateT, BatchT]):
    """Five-hook seam: tokens, cached hidden shards, anchored blocks, or streaming audio.

    Optional sixth hook, `loss_item_count(state, batch) -> float`: the number of items (valid
    tokens, token-weight sum, sequences, pairs) that forward_and_loss's mean loss divides by.
    When present, the torch runner calls it for every micro-batch of a step before any
    backward, sums it across micro-batches and ranks, and weights each micro-batch's loss by
    its share, so the step equals one global batch. Without it micro-batches weigh 1/grad_accum.

    A loss made of terms with different normalisers (an RL term over tokens plus a replay CE over
    replay tokens) returns a mapping {term: count} from loss_item_count, with the same terms for
    every micro-batch and rank, and defines `forward_and_loss_terms(state, batch) ->
    (Mapping[str, Tensor], metrics)` with each term's mean loss (weights folded in). The runner
    normalises each term by its own global count and skips a term with no items in a micro-batch.

    Optional hook `on_out_of_memory() -> bool`: the torch runner calls it when the backward passes of a step run out
    of GPU memory. True means that the recipe has reduced what it needs, and the runner repeats the step.
    """

    def build_state(self, cfg: RunConfig) -> StateT: ...

    def build_data(
        self, cfg: RunConfig
    ) -> tuple[Iterable[BatchT], Mapping[str, Iterable[BatchT]]]: ...

    def parity_gate(self, state: StateT) -> ParityReport: ...

    def forward_and_loss(
        self, state: StateT, batch: BatchT
    ) -> tuple[Any, Mapping[str, float]]: ...

    def evaluate_slice(
        self, state: StateT, slice_name: str, batches: Iterable[BatchT]
    ) -> SliceMetric: ...
