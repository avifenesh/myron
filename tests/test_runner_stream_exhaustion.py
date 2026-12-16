"""Regression tests for empty and one-shot finite training iterators across single and multi-rank Gloo runs."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from myron.backends.torch_cuda.runner import CudaEngineRunner, TorchTrainState
from myron.protocol import ParityReport, RunConfig


class _StreamRecipe:
    def __init__(self, stream_factory) -> None:
        self._stream_factory = stream_factory

    def build_state(self, _cfg: RunConfig) -> TorchTrainState:
        return TorchTrainState(model=nn.Linear(2, 1))

    def parity_gate(self, _state: TorchTrainState) -> ParityReport:
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

    def build_data(self, _cfg: RunConfig):
        return self._stream_factory(), {}

    def forward_and_loss(self, state: TorchTrainState, batch: torch.Tensor):
        loss = state.model(batch).square().mean()
        return loss, {}

    def evaluate_slice(self, *_args):
        raise AssertionError("No validation configured")


def _sample_batch(val: float) -> torch.Tensor:
    return torch.full((2, 2), val, dtype=torch.float32)


def test_single_rank_rejects_empty_and_exhausted_oneshot_streams(tmp_path: Path) -> None:
    empty_cfg = RunConfig(run_dir=tmp_path / "empty", total_steps=2, eval_every=0, ckpt_every=0)
    with pytest.raises(ValueError, match="Training stream yielded no batches"):
        CudaEngineRunner(empty_cfg).run(_StreamRecipe(lambda: []))

    oneshot_cfg = RunConfig(run_dir=tmp_path / "oneshot", total_steps=3, eval_every=0, ckpt_every=0)
    with pytest.raises(ValueError, match="Training stream yielded no batches"):
        CudaEngineRunner(oneshot_cfg).run(
            _StreamRecipe(lambda: (_sample_batch(float(i)) for i in range(2)))
        )


def _gloo_worker(rank: int, world_size: int, store_uri: str, run_root: str, mode: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=store_uri,
        world_size=world_size,
        rank=rank,
        timeout=timedelta(seconds=20),
    )
    try:
        root = Path(run_root)
        if mode == "oneshot_3_on_4_ranks":
            cfg = RunConfig(run_dir=root / mode, total_steps=2, grad_accum=1, eval_every=0, ckpt_every=0)
            with pytest.raises(ValueError, match="Training stream yielded no batches"):
                CudaEngineRunner(cfg).run(
                    _StreamRecipe(lambda: (_sample_batch(float(i)) for i in range(3)))
                )
        elif mode == "oneshot_5_grad_accum_2_on_4_ranks":
            cfg = RunConfig(run_dir=root / mode, total_steps=2, grad_accum=2, eval_every=0, ckpt_every=0)
            with pytest.raises(ValueError, match="Training stream yielded no batches"):
                CudaEngineRunner(cfg).run(
                    _StreamRecipe(lambda: (_sample_batch(float(i)) for i in range(5)))
                )
        elif mode == "reiterable_3_on_4_ranks_succeeds":
            cfg = RunConfig(run_dir=root / mode, total_steps=3, grad_accum=1, eval_every=0, ckpt_every=0)
            receipt = CudaEngineRunner(cfg).run(
                _StreamRecipe(lambda: [_sample_batch(float(i)) for i in range(3)])
            )
            assert receipt.completed_steps == 3
        elif mode == "infinite_generator_on_4_ranks_succeeds":
            def _inf():
                i = 0
                while True:
                    yield _sample_batch(float(i % 5))
                    i += 1

            cfg = RunConfig(run_dir=root / mode, total_steps=3, grad_accum=1, eval_every=0, ckpt_every=0)
            receipt = CudaEngineRunner(cfg).run(_StreamRecipe(_inf))
            assert receipt.completed_steps == 3
        else:
            raise AssertionError(mode)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize(
    "mode",
    [
        "oneshot_3_on_4_ranks",
        "oneshot_5_grad_accum_2_on_4_ranks",
        "reiterable_3_on_4_ranks_succeeds",
        "infinite_generator_on_4_ranks_succeeds",
    ],
)
def test_four_rank_gloo_stream_exhaustion_fails_cleanly_before_collectives(
    tmp_path: Path, mode: str
) -> None:
    store_uri = (tmp_path / f"store_{mode}").as_uri()
    mp.spawn(
        _gloo_worker,
        args=(4, store_uri, str(tmp_path), mode),
        nprocs=4,
        join=True,
    )
