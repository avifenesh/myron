"""Time `myron train` with its own defaults on synthetic chat rows: supervised tokens per second from step 10 on.

    python experiments/auto_checkpointing_1230/bench_train.py --tag auto --out runs.jsonl
    python experiments/auto_checkpointing_1230/bench_train.py --tag all --out runs.jsonl --grad-ckpt-fraction 1
    python experiments/auto_checkpointing_1230/bench_train.py --tag crowded --out runs.jsonl --free-gib 14 --steps 300

Other options go to `myron train`. With --free-gib a second process holds the rest of the GPU memory.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from myron import cli
from myron.backends.torch_cuda.runner import CudaEngineRunner
from myron.recipes.sft_pref import SftPreferenceRecipe

WORDS = """
time year people way day man thing woman life child world school state family student group country problem hand part
place case week company system program question work government number night point home water room mother area money
story fact month lot right study book eye job word business issue side kind head house service friend father power hour
game line end member law car city community name president team minute idea kid body information back parent face others
level office door health person art war history party result change morning reason research girl guy moment air teacher
force education
""".split()
NEIGHBOUR = """
import sys, torch
torch.zeros(1, device="cuda")
held = torch.empty(int(torch.cuda.mem_get_info()[0] - float(sys.argv[1]) * 2**30), dtype=torch.uint8, device="cuda")
print("ready", flush=True)
sys.stdin.read()
"""
FIRST_STEP = 10


def write_rows(path: Path, count: int = 400) -> Path:
    """About 250 prompt and 650 answer tokens per row, at most 2,048 together."""
    r = random.Random(1230)

    def say(n: int) -> str:
        return " ".join(r.choice(WORDS) for _ in range(n))

    with path.open("w") as out:
        for i in range(count):
            prompt = f"Task {i}. " + say(r.randint(170, 310))
            answer = say(min(1500, max(110, int(r.lognormvariate(6.38, 0.42)))))
            out.write(json.dumps({"prompt": prompt, "response": answer}) + "\n")
    return path


@contextlib.contextmanager
def neighbour(free_gib: float):
    code = [sys.executable, "-c", NEIGHBOUR, str(free_gib)]
    with subprocess.Popen(code, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
        if process.stdout.readline().strip() != "ready":
            raise RuntimeError("the second process could not take the memory")
        try:
            yield
        finally:
            process.stdin.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--free-gib", type=float)
    a, options = ap.parse_known_args()
    clock: dict[str, float] = {}
    forward, run = SftPreferenceRecipe.forward_and_loss, CudaEngineRunner.run

    def counted(self, state, batch):
        if "first" in clock:
            if clock["passes"] == clock["first"]:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                clock["start"] = time.perf_counter()
            if clock["passes"] >= clock["first"]:
                clock["tokens"] += int((batch.labels[:, 1:] != -100).sum())
            clock["passes"] += 1
        return forward(self, state, batch)

    def timed(self, recipe):
        clock.update(first=FIRST_STEP * self.cfg.grad_accum, passes=0, tokens=0)
        receipt = run(self, recipe)
        torch.cuda.synchronize()
        clock["seconds"] = time.perf_counter() - clock["start"]
        return receipt

    SftPreferenceRecipe.forward_and_loss, CudaEngineRunner.run = counted, timed
    with tempfile.TemporaryDirectory() as tmp:
        rows, out_dir = write_rows(Path(tmp, "rows.jsonl")), Path(tmp, "run")
        with neighbour(a.free_gib) if a.free_gib else contextlib.nullcontext():
            cli.main(
                ["train", "--model", "Qwen/Qwen3-1.7B", "--out-dir", str(out_dir), "--train-jsonl", str(rows)]
                + ["--steps", str(a.steps), "--eval-every", "0", "--ckpt-every", "0", *options]
            )
        receipt = json.loads((out_dir / "stage_receipt.json").read_text())
    result = {
        "tag": a.tag,
        "options": options,
        "free_gib": a.free_gib,
        "steps": a.steps,
        "supervised_tokens_per_s": round(clock["tokens"] / clock["seconds"], 1),
        "ms_per_step": round(1000 * clock["seconds"] / (a.steps - FIRST_STEP), 1),
        "checkpointed_layers": receipt["checkpointed_layers"],
        "final_loss": round(receipt["final_loss"], 4),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
    }
    print(json.dumps(result))
    with a.out.open("a") as out:
        out.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
