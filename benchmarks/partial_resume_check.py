"""Synthetic trainable-only restart and host cost of protecting omitted weights."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from myron.adapters.lora import inject_lora
from myron.backends.torch_cuda import runner
from myron.backends.torch_cuda.partial_resume import PartialResume
from myron.protocol import ParityReport, RunConfig


def network(width, rank):
    net = nn.Sequential(nn.Linear(width, width, bias=False), nn.Linear(width, width, bias=False))
    net.register_buffer("count", torch.tensor(0))
    if inject_lora(net, ("0", "1"), rank=rank, alpha=2 * rank) != 2:
        raise AssertionError("Expected two adapters")
    return net


class Synthetic:
    def __init__(self, changed=False):
        self.changed = changed

    def resume_identity(self):
        return "synthetic-partial-restart-v1"

    def build_state(self, cfg):
        self.net = network(16, 2)
        if self.changed:
            self.net[1].base.weight[0, 0].add_(1)
        return runner.TorchTrainState(self.net)

    def parity_gate(self, state):
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

    def build_data(self, cfg):
        return range(1, 7), {}

    def forward_and_loss(self, state, batch):
        self.net.count.add_(1)
        return (self.net(torch.randn(3, 16)) - batch / 10).square().mean(), {}

    def evaluate_slice(self, *args):
        raise AssertionError("No validation stream")


def replay(base):
    cfg = RunConfig(
        base / "split",
        total_steps=6,
        lr=0.01,
        warmup_steps=1,
        eval_every=0,
        ckpt_every=3,
        save_trainable_only=True,
        torch_strict_optimizer_resume=True,
        torch_strict_partial_resume=True,
        torch_device_ema_floor=0.1,
    )
    single = replace(cfg, run_dir=base / "single")
    reference = Synthetic()
    runner.CudaEngineRunner(single).run(reference)
    runner.CudaEngineRunner(replace(cfg, stop_at_step=3)).run(Synthetic())
    file = cfg.run_dir / "ckpt/latest/trainer_state.pt"
    original = file.read_bytes()
    saved = torch.load(file, map_location="cpu", weights_only=False)
    if saved["step"] != 3 or saved["is_partial"] is not True:
        raise AssertionError("Expected a partial checkpoint after three updates")
    for altered in ("base", "missing"):
        if altered == "missing":
            del saved["model"]["1.lora_b"]
            torch.save(saved, file)
        try:
            with (
                patch.object(nn.Module, "load_state_dict", side_effect=AssertionError),
                patch.object(runner.DeviceEmaTracker, "load_state_dict", side_effect=AssertionError),
                patch.object(torch.optim.AdamW, "load_state_dict", side_effect=AssertionError),
            ):
                runner.CudaEngineRunner(cfg).run(Synthetic(changed=altered == "base"))
        except ValueError as exc:
            expected = "Cannot resume" if altered == "base" else "checkpoint model keys"
            if expected not in str(exc):
                raise
        else:
            raise AssertionError("Invalid model was accepted")
    file.write_bytes(original)
    resumed = Synthetic()
    runner.CudaEngineRunner(cfg).run(resumed)
    torch.testing.assert_close(reference.net.state_dict(), resumed.net.state_dict(), rtol=0, atol=0)
    if (single.run_dir / "log.jsonl").read_bytes() != (cfg.run_dir / "log.jsonl").read_bytes():
        raise AssertionError("Trajectory changed")
    return {
        "interruption": 3,
        "steps": 6,
        "checkpoint_bytes_at_interruption": len(original),
        "model_and_log_exact": True,
        "changed_base_and_missing_weight_rejected_before_load": True,
    }


def costs(base):
    torch.manual_seed(2180)
    net = network(2048, 16)
    strict = PartialResume.capture(net, True)
    saved, partial = strict.export(net)
    baseline, legacy_partial = runner._export_cpu_state_dict(net, True)
    full, _ = runner._export_cpu_state_dict(net, False)
    if not (partial and legacy_partial and len(full) == len(saved) + 2):
        raise AssertionError("Expected to omit exactly two frozen matrices")
    torch.testing.assert_close(baseline, saved, rtol=0, atol=0)
    sizes = {}
    for name, state in (("full", full), ("partial", baseline), ("strict_partial", saved)):
        dest = base / (name + ".pt")
        runner._atomic_torch_save(state, dest)
        sizes[name] = dest.stat().st_size
        torch.testing.assert_close(
            torch.load(dest, map_location="cpu", weights_only=True), state, rtol=0, atol=0
        )
    del full
    actions = {
        "capture": lambda: PartialResume.capture(net, True),
        "partial_export": lambda: runner._export_cpu_state_dict(net, True),
        "strict_partial_export": lambda: strict.export(net),
        "strict_model_preflight": lambda: strict.validate(saved, partial),
        "full_export": lambda: runner._export_cpu_state_dict(net, False),
        "atomic_partial_write_only": lambda: runner._atomic_torch_save(saved, base / "strict_partial.pt"),
    }
    samples = {key: [] for key in actions}
    for i in range(9):
        for key in list(actions) if i % 2 == 0 else list(reversed(actions)):
            start = time.perf_counter_ns()
            result = actions[key]()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            del result
            if i >= 2:
                samples[key].append(elapsed)
    strict.check_live(net)
    return {
        "frozen_bytes": sum(p.numel() * p.element_size() for p in net.parameters() if not p.requires_grad),
        "trainable_parameters": sum(p.numel() for p in net.parameters() if p.requires_grad),
        "model_only_file_bytes": sizes,
        "warmup_rounds": 2,
        "samples_ms": samples,
        "median_ms": {k: statistics.median(v) for k, v in samples.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES='' for this host-only benchmark")
    with tempfile.TemporaryDirectory(prefix="partial-resume-") as folder:
        result = {
            "workload": "Two rank-16 adapters on a 32 MiB FP32 base. Timings exclude I/O except the separate atomic write.",
            "device": args.device,
            "hardware": platform.machine(),
            "os": platform.system(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "threads": torch.get_num_threads(),
            "calibration": replay(Path(folder)),
            "measurement": costs(Path(folder)),
        }
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
