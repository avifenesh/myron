"""Synthetic listwise ASR parity and restart benchmark. No model or data downloads.

Run from the project root via python -m benchmarks.asr_nbest_check --device cpu
or pass --device cuda. The receipt describes tensor arithmetic and the small
runner workload only. It does not measure speech quality or decoder throughput.
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import torch

from myron.backends.torch_cuda import CudaEngineRunner
from myron.protocol import RunConfig
from myron.recipes import (
    AsrNBestRecipe,
    NBestHypothesis,
    expected_word_edit_loss,
    prepare_nbest_batch,
)


def synchronize(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def check_loss(device: str) -> dict:
    rng = torch.Generator().manual_seed(42)
    x = (-6 * torch.rand(128, 5, generator=rng)).to(device).requires_grad_()
    edits = torch.randint(0, 5, x.shape, generator=rng).to(device)
    valid = (torch.arange(5)[None, :] <= torch.arange(len(x))[:, None] % 5).to(device)
    temperature = 1.3
    ref = x.detach().cpu().double().requires_grad_()
    rows = []
    for row, mask, e in zip(ref, valid.cpu(), edits.cpu()):
        cost = e[mask].double()
        rows.append((row[mask] / temperature).softmax(0) @ (cost - cost.min()))
    independent = torch.stack(rows).mean()
    actual = expected_word_edit_loss(x, edits, valid, temperature=temperature)
    grad = torch.autograd.grad(actual, x)[0]
    target = torch.autograd.grad(independent, ref)[0]
    loss_error = abs(actual.item() - independent.item())
    grad_error = (grad.cpu() - target).abs().max().item()
    if max(loss_error, grad_error) > 1e-6 or grad[~valid].count_nonzero():
        raise RuntimeError("independent float64 loss or gradient mismatch")

    # Matched nonempty lists. This control assumes valid finite FP32 inputs.
    def control():
        shift = edits.masked_fill(~valid, 10**6).amin(1, keepdim=True)
        prob = (x / temperature).masked_fill(~valid, -torch.inf).softmax(1)
        return (prob * (edits - shift)).sum(1).mean()

    def objective():
        return expected_word_edit_loss(x, edits, valid, temperature=temperature)

    timings = {}
    for name, fn in (("finite_fp32_control", control), ("expected_word_edit_loss", objective)):
        torch.testing.assert_close(fn(), actual, rtol=0, atol=1e-6)
        for _ in range(12):
            torch.autograd.grad(fn(), x)
        synchronize(device)
        start = time.perf_counter()
        for _ in range(100):
            torch.autograd.grad(fn(), x)
        synchronize(device)
        timings[name] = (time.perf_counter() - start) / 100
    return {
        "rows": len(x),
        "beam": 5,
        "max_gradient_error": grad_error,
        "loss_error": loss_error,
        "forbidden_gradient_nonzero": int(grad[~valid].count_nonzero()),
        "seconds_per_forward_backward": timings,
    }


def exercise_runner(device: str, root: Path) -> dict:
    train = []
    for i in range(3):
        choices = [
            NBestHypothesis("מחר בAPI", 0, (0.0, 0.0)),
            NBestHypothesis("היום בAPI", -0.25, (1.0, 0.5 * i)),
            NBestHypothesis("היום בAPX", -0.5, (5.0, 9.0)),
            NBestHypothesis("אתמול בAPI", -0.75, (-1.0, 0.0)),
            NBestHypothesis("עכשיו בAPI", -1.0, (-1.0, -1.0)),
        ]
        lists = [choices[: 2 + j % 4] for j in range(128)]
        train.append(prepare_nbest_batch(lists, ["היום בAPI"] * len(lists), device=device))
    recipe = AsrNBestRecipe(train, {"primary": train[:1]}, temperature=1.3)
    cfg = RunConfig(
        root / "continuous",
        total_steps=64,
        lr=0.05,
        warmup_steps=2,
        ckpt_every=16,
        eval_every=16,
        ema_decay=0.9,
    )
    interrupted = replace(cfg, run_dir=root / "split")
    parity = recipe.parity_gate(recipe.build_state(cfg))
    if not parity.passed:
        raise RuntimeError(parity.detail)
    # Initialize the optimizer, libraries and kernels before timing.
    CudaEngineRunner(replace(cfg, run_dir=root / "warm", stop_at_step=2)).run(recipe)
    synchronize(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    full = CudaEngineRunner(cfg).run(recipe)
    synchronize(device)
    elapsed = time.perf_counter() - start
    partial = CudaEngineRunner(replace(interrupted, stop_at_step=19)).run(recipe)
    shuffled = AsrNBestRecipe(train[::-1], {"primary": train[:1]}, temperature=1.3)
    try:
        CudaEngineRunner(interrupted).run(shuffled)
    except ValueError as exc:
        if "Cannot resume" not in str(exc):
            raise
    else:
        raise RuntimeError("accepted an incompatible training cursor")
    resumed = CudaEngineRunner(interrupted).run(recipe)

    def load(run):
        return torch.load(
            run.run_dir / "ckpt/latest/trainer_state.pt", map_location="cpu", weights_only=False
        )

    a, b = load(cfg), load(interrupted)
    for field in ("model", "optimizer", "ema", "torch_rng", "cuda_rng"):
        torch.testing.assert_close(a[field], b[field], atol=0, rtol=0)
    if (
        a["gate"] != b["gate"]
        or a["resume_identity"] != b["resume_identity"]
        or a["batches_consumed"] != b["batches_consumed"]
        or a["batches_consumed"] != cfg.total_steps
        or full.final_loss != resumed.final_loss
        or not full.final_loss < partial.final_loss
        or full.best_primary != 1.0
    ):
        raise RuntimeError("runner accuracy, gate or cursor mismatch")
    synchronize(device)
    start = time.perf_counter()
    for _ in range(20):
        recipe.resume_identity()
    synchronize(device)
    fingerprint_seconds = (time.perf_counter() - start) / 20
    return {
        "steps": full.completed_steps,
        "split_step": partial.completed_steps,
        "bitwise_resume": True,
        "changed_order_rejected": True,
        "fingerprint_seconds_per_four_batches": fingerprint_seconds,
        "baseline_match": parity.greedy_match_rate,
        "logprob_error": parity.max_top5_logprob_err,
        "final_loss": full.final_loss,
        "partial_loss": partial.final_loss,
        "elapsed_s": elapsed,
        "updates_s": full.completed_steps / elapsed,
        "rows_s_including_eval_and_saves": 128 * full.completed_steps / elapsed,
        "train_peak_allocated_bytes": full.train_peak_vram_bytes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    if args.device == "cpu" and torch.cuda.is_available():
        parser.error("Run the CPU control with CUDA_VISIBLE_DEVICES=''")
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        receipt = {
            "workload": "synthetic ASR N-best",
            "device": args.device,
            "hardware": torch.cuda.get_device_name() if args.device == "cuda" else platform.machine(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "python": platform.python_version(),
            "objective": check_loss(args.device),
            "runner": exercise_runner(args.device, Path(tmp)),
            "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
        }
    print(json.dumps(receipt, indent=2, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
