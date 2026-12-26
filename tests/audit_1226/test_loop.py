"""Audit 2026-12-26, area `loop`: gradient accumulation, DDP reduction, clipping, schedule, optimizer.

References:
- transformers Trainer after the 2024 gradient-accumulation fix: the loss of one optimizer step is
  sum of token losses / total valid tokens over all micro-batches and all ranks (num_items_in_batch).
- torch DistributedDataParallel: a parameter unused on every rank keeps grad None, so AdamW skips it.
- transformers get_cosine_with_min_lr_schedule_with_warmup.
- MLX vs torch.optim.AdamW (bias-corrected).

Torch tests run on CPU (gloo for two ranks). The MLX test is skipped where mlx is not installed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

try:
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp
    import torch.nn.functional as F
    from torch import nn
except ImportError:  # the MLX test runs on a Mac env without torch
    torch = nn = None

needs_torch = pytest.mark.skipif(torch is None, reason="torch not installed")

VOCAB, DIM, SEQ = 11, 6, 12


# ---------------------------------------------------------------------------------------------
# Shared tiny SFT setup: the real SftPreferenceRecipe (the CLI `myron train --mode sft` recipe)
# with a tiny embedding trunk and an untied LM head. CPU, fp32.
# ---------------------------------------------------------------------------------------------


class _TinyLM(nn.Module if nn is not None else object):
    def __init__(self) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.emb = nn.Parameter(torch.randn(VOCAB, DIM, generator=g) * 0.5)
        self.proj = nn.Parameter(torch.randn(DIM, DIM, generator=g) * 0.5)
        self.head = nn.Parameter(torch.randn(VOCAB, DIM, generator=g) * 0.5)
        # Never used by the loss: must not move under AdamW (grad stays None in torch and DDP).
        self.unused = nn.Parameter(torch.ones(3))

    def backbone(self, ids):
        return torch.tanh(self.emb[ids] @ self.proj)


def _builder():
    m = _TinyLM()
    return m, m.backbone, m.head


def _sft_batch(n_valid_per_row: list[int], seed: int):
    from myron.recipes.sft_pref import SftBatch

    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, VOCAB, (len(n_valid_per_row), SEQ), generator=g)
    labels = torch.full_like(ids, -100)
    for r, n in enumerate(n_valid_per_row):
        labels[r, SEQ - n :] = ids[r, SEQ - n :]
    return SftBatch(input_ids=ids, labels=labels)


def _cat(a, b):
    from myron.recipes.sft_pref import SftBatch

    return SftBatch(
        input_ids=torch.cat([a.input_ids, b.input_ids]), labels=torch.cat([a.labels, b.labels])
    )


def _reference_token_mean_grad(batches) -> dict[str, torch.Tensor]:
    """HF post-2024 semantics: sum of token CE over every micro-batch / total valid tokens."""
    m = _TinyLM()
    total_loss = 0.0
    n_items = sum(int((b.labels[:, 1:] != -100).sum()) for b in batches)
    for b in batches:
        h = m.backbone(b.input_ids[:, :-1])
        logits = h @ m.head.T
        s = F.cross_entropy(
            logits.reshape(-1, VOCAB), b.labels[:, 1:].reshape(-1), ignore_index=-100, reduction="sum"
        )
        total_loss = total_loss + s
    (total_loss / n_items).backward()
    return {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}


class _SgdSft:
    """SftPreferenceRecipe with a plain SGD(lr=1) so the param delta equals -grad."""

    def __new__(cls, batches, optimizer: str = "sgd"):
        from myron.recipes.sft_pref import SftPreferenceRecipe

        class _R(SftPreferenceRecipe):
            def build_state(self, cfg):
                st = super().build_state(cfg)
                if optimizer == "sgd":
                    st.optimizer = torch.optim.SGD(
                        [p for p in st.model.parameters() if p.requires_grad], lr=cfg.lr
                    )
                return st

        return _R(model_builder=_builder, train_batches=batches, eval_slices={}, chunk_size=64)


def _cfg(tmp: Path, **kw):
    from myron.protocol import RunConfig

    base = dict(
        run_dir=tmp,
        total_steps=1,
        lr=1.0,
        warmup_steps=0,
        min_lr_ratio=1.0,
        weight_decay=0.0,
        grad_accum=1,
        max_grad_norm=0.0,
        eval_every=0,
        ckpt_every=0,
    )
    base.update(kw)
    return RunConfig(**base)


def _run_and_delta(tmp: Path, batches, **kw) -> dict[str, torch.Tensor]:
    from myron.backends.torch_cuda.runner import CudaEngineRunner

    init = {n: p.detach().clone() for n, p in _TinyLM().named_parameters()}
    recipe = _SgdSft(batches)
    holder = {}
    orig = recipe.build_state

    def capture(cfg):
        st = orig(cfg)
        holder["model"] = st.model
        return st

    recipe.build_state = capture
    CudaEngineRunner(_cfg(tmp, **kw)).run(recipe)
    return {n: init[n] - p.detach() for n, p in holder["model"].named_parameters()}


# Two micro-batches of the same shape: 2 vs 22 valid target tokens.
def _uneven_pair():
    small = _sft_batch([1, 1], seed=1)
    large = _sft_batch([11, 11], seed=2)
    return small, large


# ---------------------------------------------------------------------------------------------
# loop1: gradient accumulation weights micro-batches equally, not by tokens
# ---------------------------------------------------------------------------------------------


@needs_torch
def test_loop1_accum_token_weighted_equals_one_big_batch(tmp_path: Path) -> None:
    small, large = _uneven_pair()
    ref = _reference_token_mean_grad([small, large])

    # coverage: correct -- one micro-batch holding both halves reproduces the token-mean reference,
    # so the recipe's chunked CE is a token mean and SGD(lr=1) delta == grad.
    big = _run_and_delta(tmp_path / "g1", [_cat(small, large)], grad_accum=1)
    for n, g in ref.items():
        torch.testing.assert_close(big[n], g, rtol=1e-5, atol=1e-6)

    # Finding: G=2 micro-batches of the same data must give the same step.
    acc = _run_and_delta(tmp_path / "g2", [small, large], grad_accum=2)
    worst = max(float((acc[n] - g).abs().max() / g.abs().max()) for n, g in ref.items())
    assert worst < 1e-4, f"grad_accum=2 step differs from the 1x(2B) step: max rel err {worst:.3f}"


# ---------------------------------------------------------------------------------------------
# loop2/loop3: two gloo ranks on CPU
# ---------------------------------------------------------------------------------------------


def _ddp_worker(rank: int, world: int, init_file: str, out_dir: str, mode: str) -> None:
    import os

    os.environ["MYRON_DIST_BACKEND"] = "gloo"
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        from myron.backends.torch_cuda.runner import CudaEngineRunner

        small, large = _uneven_pair()
        holder = {}
        if mode == "tokens":
            recipe = _SgdSft([small, large])
            kw = dict(grad_accum=1)
        else:  # adamw with weight decay: the runner's default optimizer
            recipe = _SgdSft([small, large], optimizer="default")
            kw = dict(grad_accum=1, lr=0.1, weight_decay=0.1)
        orig = recipe.build_state

        def capture(cfg):
            st = orig(cfg)
            holder["model"] = st.model
            return st

        recipe.build_state = capture
        CudaEngineRunner(_cfg(Path(out_dir) / "run", **kw)).run(recipe)
        if rank == 0:
            torch.save(
                {n: p.detach().clone() for n, p in holder["model"].named_parameters()},
                Path(out_dir) / f"{mode}.pt",
            )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@needs_torch
def test_loop2_ddp_reduction_weights_ranks_by_tokens(tmp_path: Path) -> None:
    # Rank 0 gets the 2-token batch, rank 1 the 22-token batch (stream is strided by rank).
    mp.spawn(_ddp_worker, args=(2, str(tmp_path / "pg"), str(tmp_path), "tokens"), nprocs=2, join=True)
    after = torch.load(tmp_path / "tokens.pt", weights_only=True)
    init = {n: p.detach() for n, p in _TinyLM().named_parameters()}
    small, large = _uneven_pair()
    ref = _reference_token_mean_grad([small, large])
    worst = max(float(((init[n] - after[n]) - g).abs().max() / g.abs().max()) for n, g in ref.items())
    assert worst < 1e-4, f"2-rank step differs from the global token-mean step: max rel err {worst:.3f}"


@needs_torch
def test_loop3_ddp_globally_unused_param_is_not_updated(tmp_path: Path) -> None:
    from myron.backends.torch_cuda.runner import CudaEngineRunner

    # coverage: correct -- single process: torch AdamW skips a parameter whose grad is None.
    recipe = _SgdSft(list(_uneven_pair()), optimizer="default")
    holder = {}
    orig = recipe.build_state

    def capture(cfg):
        st = orig(cfg)
        holder["model"] = st.model
        return st

    recipe.build_state = capture
    CudaEngineRunner(_cfg(tmp_path / "single", lr=0.1, weight_decay=0.1)).run(recipe)
    torch.testing.assert_close(holder["model"].unused.detach(), torch.ones(3))

    # Finding: under two ranks the coalesced all_reduce writes a zero grad, so AdamW applies
    # decoupled weight decay (and later momentum) to a parameter no rank used.
    mp.spawn(_ddp_worker, args=(2, str(tmp_path / "pg"), str(tmp_path), "adamw"), nprocs=2, join=True)
    after = torch.load(tmp_path / "adamw.pt", weights_only=True)
    assert torch.equal(after["unused"], torch.ones(3)), (
        f"globally unused parameter moved under DDP: {after['unused'].tolist()}"
    )


# ---------------------------------------------------------------------------------------------
# coverage: correct -- clipping, schedule, per-optimizer-step LR, resume position
# ---------------------------------------------------------------------------------------------


@needs_torch
def test_loop_cov_clip_is_global_norm_after_accumulation(tmp_path: Path) -> None:
    # coverage: correct
    small, large = _uneven_pair()
    # Expected: the accumulated grad clipped as one vector over all trainable params.
    # The accumulated grad is the token mean over both micro-batches: the loop1 fix replaced the
    # old mean of per-micro token means, which this coverage test had encoded.
    g = _reference_token_mean_grad([small, large])
    norm = float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(v) for v in g.values()])))
    limit = norm / 4.0
    acc = _run_and_delta(tmp_path / "c", [small, large], grad_accum=2, max_grad_norm=limit)
    coef = limit / (norm + 1e-6)
    for n, v in g.items():
        torch.testing.assert_close(acc[n], v * coef, rtol=1e-4, atol=2e-7)


@needs_torch
def test_loop_cov_cosine_matches_hf_after_warmup_and_shifts_warmup_by_one() -> None:
    # coverage: correct (with one documented convention difference)
    from transformers.optimization import get_cosine_with_min_lr_schedule_with_warmup

    from myron.backends.torch_cuda.runner import cosine_lr
    from myron.protocol import RunConfig

    cfg = RunConfig(run_dir=Path("."), total_steps=40, lr=2.0, warmup_steps=5, min_lr_ratio=0.1)
    p = nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=cfg.lr)
    sched = get_cosine_with_min_lr_schedule_with_warmup(
        opt, cfg.warmup_steps, cfg.total_steps, min_lr_rate=cfg.min_lr_ratio
    )
    hf = []
    for _ in range(cfg.total_steps):
        hf.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    ours = [cosine_lr(s, cfg) for s in range(cfg.total_steps)]
    # Post-warmup steps are identical to HF.
    for s in range(cfg.warmup_steps, cfg.total_steps):
        assert math.isclose(ours[s], hf[s], rel_tol=1e-12), s
    # Warmup is HF shifted by one update: Myron uses lr/warm at update 1 (HF uses 0), and the
    # peak LR is applied at both update warm and warm+1.
    for s in range(cfg.warmup_steps):
        assert math.isclose(ours[s], cfg.lr * (s + 1) / cfg.warmup_steps)
    assert hf[0] == 0.0
    # End-timed variant reaches exactly min_lr on the last update.
    end = RunConfig(**{**cfg.__dict__, "torch_cosine_at_step_end": True})
    assert math.isclose(cosine_lr(end.total_steps - 1, end), cfg.lr * cfg.min_lr_ratio)


@needs_torch
def test_loop_cov_lr_stepped_per_optimizer_step_and_resume_keeps_position(tmp_path: Path) -> None:
    # coverage: correct
    from myron.backends.torch_cuda.runner import CudaEngineRunner, cosine_lr

    small, large = _uneven_pair()
    kw = dict(total_steps=4, warmup_steps=2, min_lr_ratio=0.1, lr=1e-3, grad_accum=3, ckpt_every=1)
    CudaEngineRunner(_cfg(tmp_path, stop_at_step=2, **kw)).run(_SgdSft([small, large]))
    CudaEngineRunner(_cfg(tmp_path, **kw)).run(_SgdSft([small, large]))
    recs = [json.loads(x) for x in (tmp_path / "log.jsonl").read_text().splitlines()]
    steps = [(r["step"], r["lr"]) for r in recs if "lr" in r]
    cfg = _cfg(tmp_path, **kw)
    assert [s for s, _ in steps] == [1, 2, 3, 4]
    for s, lr in steps:
        assert math.isclose(lr, cosine_lr(s - 1, cfg))


# ---------------------------------------------------------------------------------------------
# loop4: MLX runner uses MLX AdamW without bias correction (torch runner: bias-corrected AdamW)
# ---------------------------------------------------------------------------------------------


def test_loop4_mlx_adamw_first_step_matches_torch_adamw(tmp_path: Path) -> None:
    mx = pytest.importorskip("mlx.core")
    import mlx.nn as mnn
    import numpy as np

    from myron.backends.mlx_metal.runner import MlxEngineRunner, MlxTrainState
    from myron.protocol import ParityReport, RunConfig

    w0 = np.array([[0.5, -1.0, 2.0, 0.25]], dtype=np.float32)
    x = mx.array(np.array([[1.0, -2.0, 0.5, 3.0]], dtype=np.float32))
    holder = {}

    class _Recipe:
        def build_state(self, cfg):
            m = mnn.Linear(4, 1, bias=False)
            m.weight = mx.array(w0)
            holder["m"] = m
            return MlxTrainState(model=m)

        def parity_gate(self, state):
            return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

        def build_data(self, cfg):
            return [x], {}

        def forward_and_loss(self, state, batch):
            return state.model(batch).sum(), {}

    lr = 1e-2
    cfg = RunConfig(
        run_dir=tmp_path, total_steps=1, lr=lr, warmup_steps=0, min_lr_ratio=1.0,
        weight_decay=0.0, max_grad_norm=0.0, eval_every=0, ckpt_every=0,
    )
    MlxEngineRunner(cfg).run(_Recipe())
    got = np.array(holder["m"].weight)
    # torch.optim.AdamW, betas (0.9, 0.95), step 1, bias-corrected: update = lr * g / (|g| + eps).
    g = np.array([[1.0, -2.0, 0.5, 3.0]], dtype=np.float32)
    m_hat = (0.1 * g) / (1 - 0.9)
    v_hat = (0.05 * g * g) / (1 - 0.95)
    want = w0 - lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-7)
