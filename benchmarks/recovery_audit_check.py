"""CPU fault injection for read-only recovery evidence. No real training data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from myron.backends.torch_cuda import runner
from myron.backends.torch_cuda.recovery_audit import (
    FileSizes,
    audit_recovery,
    estimate_space,
)
from myron.protocol import ParityReport, RunConfig, SliceMetric

FILES = {
    "latest": "ckpt/latest/trainer_state.pt",
    "best": "best/weights.pt",
    "best_raw": "best_raw/weights.pt",
}


class Example:
    def resume_identity(self):
        return "fixed-storage-v1"

    def build_state(self, cfg):
        model = nn.Sequential(nn.Linear(64, 128), nn.Dropout(0.18), nn.Linear(128, 16))
        assert sum(p.numel() for p in model.parameters()) == 65 * 128 + 129 * 16
        return runner.TorchTrainState(model)

    def parity_gate(self, state):
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

    def build_data(self, cfg):
        return [1, 2, 3], {"primary": [0]}

    def forward_and_loss(self, state, batch):
        x = torch.randn(8, 64, generator=torch.Generator().manual_seed(1000 + batch))
        return (state.model(x) - batch / 3).square().mean(), {}

    def evaluate_slice(self, state, name, batches):
        # A tie exercises the existing gate's two publication paths.
        assert not state.model.training and name == "primary" and batches == [0]
        return SliceMetric(1.0, 100)


def execute(folder, stop, *, fail=None):
    cfg = RunConfig(
        folder,
        total_steps=3,
        warmup_steps=1,
        lr=0.003,
        seed=181148,
        stop_at_step=stop,
        ckpt_every=1,
        eval_every=1,
        torch_device_ema_floor=0.012,
        torch_device_ema_warmup="uniform",
        torch_rank_rng=True,
        torch_require_finite_update=True,
        torch_preserve_module_modes=True,
        torch_strict_optimizer_resume=True,
    )
    original = os.replace
    files = {folder / rel: k for k, rel in FILES.items()}
    high = 0
    sizes = {k: 0 for k in FILES}
    hits = []

    def publish(src, dst):
        nonlocal high
        if Path(dst) in files:
            name = files[Path(dst)]
            incoming = Path(src).stat().st_size
            sizes[name] = max(sizes[name], incoming)
            current = sum(path.stat().st_size for path in files if path.exists())
            high = max(high, current + incoming)
            if fail == name:
                hits.append(name)
                raise OSError(28, "synthetic ENOSPC")
        return original(src, dst)

    with patch.object(runner.os, "replace", publish):
        try:
            result = runner.CudaEngineRunner(cfg).run(Example())
        except OSError as err:
            assert err.errno == 28 and hits == [fail] and fail
        else:
            assert not fail and result.completed_steps == stop
    assert not list(folder.rglob("*.tmp.*"))
    return FileSizes(**sizes), high


def state(folder, artifact):
    # Trusted files created by this test only. The audit itself never calls torch.load.
    return torch.load(folder / FILES[artifact], map_location="cpu", weights_only=False)


def equal(a, b):
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def inventory(root):
    return {
        p.relative_to(root): (
            hashlib.sha256(p.read_bytes()).hexdigest(),
            p.stat().st_mtime_ns,
        )
        for p in root.rglob("*")
        if p.is_file()
    }


def inspect(folder, known=None):
    before = inventory(folder)
    cursor = state(folder, "latest")["step"]
    with patch.object(
        torch, "load", side_effect=AssertionError("audit deserialized the model")
    ):
        result = audit_recovery(folder, committed_step=cursor, reference=known)
    assert inventory(folder) == before
    return result


def verify(root):
    control = root / "uninterrupted"
    sizes, high = execute(control, 3)
    assert not inspect(control).issues
    extra = 4096
    predicted = estimate_space(
        sizes, free_bytes=2**20, reserve_bytes=extra, extra_bytes=extra
    )
    assert predicted.first_peak == sum(asdict(sizes).values())
    assert predicted.repeated_peak == predicted.first_peak + max(asdict(sizes).values())
    assert predicted.repeated_peak >= high > predicted.first_peak
    seed = root / "seed"
    execute(seed, 1)
    before = inspect(seed)
    assert not before.issues
    faults = {}
    for target, exports in (
        ("best", []),
        ("best_raw", ["best"]),
        ("latest", ["best", "best_raw"]),
    ):
        folder = root / target
        shutil.copytree(seed, folder)
        execute(folder, 2, fail=target)
        current = inspect(folder, before.snapshot)
        assert current.snapshot.step == 1
        assert current.changed == (*exports, "log") and "log_ahead" in current.issues
        assert current.ahead_events == (2 if target == "latest" else 1)
        assert (
            current.logged_best_step
            == current.logged_raw_step
            == (2 if target == "latest" else 1)
        )
        if target == "best_raw":
            # Only a fingerprint can reveal the unlogged partial export.
            unknown = inspect(folder)
            assert unknown.changed is None and unknown.logged_best_step == 1
        execute(folder, 1)
        assert inspect(folder, before.snapshot) == current
        execute(folder, 3)
        after = inspect(folder)
        assert all(equal(state(folder, k), state(control, k)) for k in FILES)
        assert after.duplicate_steps == 1 and after.duplicate_evals == int(
            target == "latest"
        )
        faults[target] = {
            "changed_files": current.changed,
            "old_cursor": current.snapshot.step,
            "logged_best_step": current.logged_best_step,
            "ahead": current.ahead_events,
            "final_states_equal": True,
            "duplicate_steps": after.duplicate_steps,
            "duplicate_evals": after.duplicate_evals,
            "after_fault": current.issues,
            "after_replay": after.issues,
        }
    # Use a separate known-good generation without changing the failed branch.
    trial = root / "clean"
    shutil.copytree(seed, trial)
    assert inspect(trial, before.snapshot).changed == ()
    execute(trial, 3)
    assert all(equal(state(trial, k), state(control, k)) for k in FILES)
    assert (trial / "log.jsonl").read_bytes() == (control / "log.jsonl").read_bytes()
    final = inspect(trial)
    assert not final.issues and inspect(seed, before.snapshot).changed == ()
    times = []
    for i in range(9):
        start = time.perf_counter()
        row = audit_recovery(trial, committed_step=3, reference=final.snapshot)
        duration = (time.perf_counter() - start) * 1000
        assert not row.issues and row.changed == ()
        if i >= 2:
            times.append(duration)
    return {
        "faults": faults,
        "fresh_generation_exact": True,
        "snapshot_unmodified": True,
        "actual_peak_three_files_bytes": high,
        "estimated_peak_three_files_bytes": predicted.repeated_peak,
        "maximum_file_bytes": asdict(sizes),
        "read_only": True,
        "warmup": 2,
        "audit_samples_ms": times,
        "audit_median_ms": statistics.median(times),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu"], default="cpu")
    args = parser.parse_args()
    if (
        not __debug__
        or torch.cuda.is_available()
        or int(os.environ.get("WORLD_SIZE", "1")) != 1
    ):
        raise RuntimeError(
            "Use one CPU process with assertions enabled and CUDA hidden"
        )
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="recovery-check-") as tmp:
        root = Path(tmp).resolve()
        result = verify(root)
    assert not root.exists()
    print(
        json.dumps(
            {
                "device": args.device,
                "hardware": platform.machine(),
                "torch": str(torch.__version__),
                "temporary_removed": True,
                "results": result,
            },
            sort_keys=True,
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
