"""One GPU, two jobs: vLLM serves the quantized base with a live LoRA while Myron trains on the same base.

Every phase runs the same closed-loop load (vllm bench serve) with the trainer off, greedy, polite or idle,
so the serving cost of training and the training rate under load come from one run on one card. The phases send
the same prompts, so the server runs without a prefix cache and each phase pays its own prefill. The trainer
starts before the load and ends after it; its rate under load counts only the tokens trained while requests ran.
"""

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SHAPES = {
    "chat-c1": dict(input_len=1024, output_len=256, concurrency=1, prompts=24),
    "chat-c4": dict(input_len=1024, output_len=256, concurrency=4, prompts=64),
    "long-c2": dict(input_len=8192, output_len=256, concurrency=2, prompts=16),
    "swap-c4": dict(input_len=1024, output_len=256, concurrency=4, prompts=256),
}
TRAINER_MODES = ("none", "greedy", "polite", "idle")
KEEP = ("completed", "duration", "request_throughput", "output_throughput", "total_token_throughput")


def summarize_bench(raw):
    out = {k: raw[k] for k in KEEP if k in raw}
    out.update({k: v for k, v in raw.items() if k.endswith("_ms") and isinstance(v, (int, float))})
    if raw.get("median_tpot_ms"):
        out["session_tok_s_median"] = 1000.0 / raw["median_tpot_ms"]
    if raw.get("p95_tpot_ms"):
        out["session_tok_s_p95_slowest"] = 1000.0 / raw["p95_tpot_ms"]
    return out


def load_window(raw):
    """(start, end) of the request traffic in time.perf_counter() seconds, the clock of the trainer's step log."""
    if not raw.get("start_times"):
        raise RuntimeError("vllm bench serve saved no request start_times, so the load has no place on the trainer's "
                           "clock; use a vLLM whose --save-detailed output has them (0.35 does)")
    start = min(raw["start_times"])
    return start, start + raw["duration"]


def tokens_within(steps, window):
    """Tokens trained inside the window. A micro-step across an edge counts by the share of its time inside."""
    a, b = window
    return sum(n * max(0.0, min(end, b) - max(begun, a)) / (end - begun)
               for step in steps for begun, end, n in step["micro"])


class Server:
    def __init__(self, vllm_python, base, port, log, lora=None, gpu_mem=0.55, max_model_len=16384, rank=16):
        self.url = f"http://127.0.0.1:{port}"
        vllm = str(Path(vllm_python).parent / "vllm")
        cmd = [vllm, "serve", str(base), "--served-model-name", "base", "--port", str(port),
               "--gpu-memory-utilization", str(gpu_mem), "--max-model-len", str(max_model_len), "--max-num-seqs", "16",
               "--no-enable-prefix-caching"]
        env = dict(os.environ)
        if lora:
            cmd += ["--enable-lora", "--max-lora-rank", str(rank), "--max-loras", "1", "--lora-modules", f"live={lora}"]
            env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
        self.cmd = cmd
        self.proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True)

    def wait(self, timeout=1200):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM exited with {self.proc.returncode}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if r.status == 200:
                        return time.time() - t0
            except OSError:
                pass
            time.sleep(2)
        raise TimeoutError("vLLM did not become healthy")

    def stop(self):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()


def bench(vllm_python, url, base, model, shape, out_json, seed=0):
    s = SHAPES[shape]
    vllm = str(Path(vllm_python).parent / "vllm")
    # --save-detailed keeps each request's start time, which places the load on the trainer's clock.
    cmd = [vllm, "bench", "serve", "--backend", "openai", "--base-url", url, "--endpoint", "/v1/completions",
           "--model", model, "--tokenizer", str(base), "--dataset-name", "random",
           "--random-input-len", str(s["input_len"]), "--random-output-len", str(s["output_len"]),
           "--num-prompts", str(s["prompts"]), "--max-concurrency", str(s["concurrency"]), "--request-rate", "inf",
           "--ignore-eos", "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,95,99",
           "--seed", str(seed), "--save-result", "--save-detailed", "--result-dir", str(out_json.parent),
           "--result-filename", out_json.name]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out_json.with_suffix(".log").write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"vllm bench failed:\n{(proc.stdout + proc.stderr)[-3000:]}")
    raw = json.loads(out_json.read_text())
    return dict(summarize_bench(raw), load_window=load_window(raw))


class Trainer:
    def __init__(self, args, out, mode, push_every=0, duration=0):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.stop_file, self.ready = self.out / "STOP", self.out / "READY"
        # Left by an earlier run into this directory, STOP would end this trainer before its first step and READY
        # would start the load before the trainer has loaded.
        for stale in (self.stop_file, self.ready, self.out / "trainer.json", self.out / "steps.jsonl"):
            stale.unlink(missing_ok=True)
        cmd = [sys.executable, "-m", "myron.cli", "coserve", "train", "--base", str(args.base),
               "--train", str(args.train), "--heldout", str(args.heldout), "--out", str(self.out),
               "--governor", mode, "--metrics-url", f"http://127.0.0.1:{args.port}/metrics",
               "--stop-file", str(self.stop_file), "--ready-file", str(self.ready),
               "--seq", str(args.seq), "--batch", str(args.batch), "--accum", str(args.accum),
               "--rank", str(args.rank), "--lr", str(args.lr)]
        if push_every:
            cmd += ["--push-every", str(push_every), "--endpoint", f"http://127.0.0.1:{args.port}"]
        if duration:
            cmd += ["--duration", str(duration)]
        self.proc = subprocess.Popen(cmd, stdout=open(self.out / "trainer.log", "w"), stderr=subprocess.STDOUT)

    def wait_ready(self, timeout=900):
        t0 = time.time()
        while not self.ready.exists():
            if self.proc.poll() is not None:
                raise RuntimeError(f"Trainer exited with {self.proc.returncode}; see {self.out / 'trainer.log'}")
            if time.time() - t0 > timeout:
                raise TimeoutError("Trainer never finished its first step")
            time.sleep(1)

    def summary(self):
        """The ended trainer's own record. One that failed or never made a step is an error."""
        if self.proc.returncode != 0:
            raise RuntimeError(f"Trainer exited with {self.proc.returncode}; see {self.out / 'trainer.log'}")
        rec = json.loads((self.out / "trainer.json").read_text())
        if not rec["steps"]:
            raise RuntimeError(f"Trainer ended without a step; see {self.out / 'trainer.log'}")
        return rec

    def finish(self, window, timeout=600):
        """Ask the trainer to stop; its record, with the rate it trained at inside the load window."""
        self.stop_file.write_text("stop")
        self.proc.wait(timeout)
        rec = self.summary()
        steps = [json.loads(line) for line in (self.out / "steps.jsonl").read_text().splitlines()]
        rec["tokens_per_s_under_load"] = tokens_within(steps, window) / (window[1] - window[0])
        return rec

    def stop(self):
        """End the process if it still runs: a greedy trainer has no end of its own."""
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def gpu_name():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def _unwind(signum, frame):
    """End as an exception would, so the finally blocks that stop the trainer and the server run."""
    signal.signal(signum, signal.SIG_IGN)  # a second one must not cut the cleanup short
    raise SystemExit(128 + signum)


def run(args):
    """Measure every phase. However this ends, no trainer or server is left on the GPU."""
    if args.train_only_s <= 0:
        raise ValueError("--train-only-s must be positive: rates under load are reported as a share of that phase")
    # Only where the default action would kill us: nohup ignores SIGHUP, and a caller may have its own handler.
    caught = [s for s in (signal.SIGTERM, signal.SIGHUP) if signal.getsignal(s) == signal.SIG_DFL]
    for s in caught:
        signal.signal(s, _unwind)
    try:
        return _run(args)
    finally:
        for s in caught:
            signal.signal(s, signal.SIG_DFL)


def _run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shapes = args.shapes.split(",")
    modes = args.modes.split(",")
    rec = dict(slice="14: co-serve", base=str(args.base), gpu=gpu_name(), shapes={k: SHAPES[k] for k in shapes},
               trainer=dict(seq=args.seq, batch=args.batch, accum=args.accum, rank=args.rank, lr=args.lr),
               gpu_memory_utilization=args.gpu_mem, phases={})

    def save():
        (out / "run.json").write_text(json.dumps(rec, indent=2))

    def py(*a):
        proc = subprocess.run([sys.executable, "-m", "myron.cli", "coserve", *a], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError((proc.stdout + proc.stderr)[-3000:])
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def load(trainer, shape, out_json):
        """One load run, with the trainer (None: serving alone) beside it from before the first request to the end."""
        try:
            if trainer:
                trainer.wait_ready()
            res = dict(serving=bench(args.vllm_python, server.url, args.base, "live", shape, out_json))
            if trainer:
                res["training"] = training = trainer.finish(res["serving"]["load_window"])
                alone = rec["phases"]["train-only"]["tokens_per_s_lifetime"]
                training["share_of_train_only"] = training["tokens_per_s_under_load"] / alone
            return res
        finally:
            if trainer:
                trainer.stop()

    rec["verify"] = py("verify", str(args.base))
    save()
    if not rec["verify"]["exact"]:
        raise RuntimeError(f"The imported base does not match the checkpoint: {rec['verify']}")
    # Written anew on every run: an earlier run into this directory may have used another base or rank.
    init = out / "adapters" / "v0"
    py("init-adapter", str(args.base), str(init), "--rank", str(args.rank))
    server = Server(args.vllm_python, args.base, args.port, out / "server-lora.log", lora=init, gpu_mem=args.gpu_mem,
                    rank=args.rank)
    try:
        rec["server_start_s"] = round(server.wait(), 1)
        save()
        trainer = Trainer(args, out / "train-only", "greedy", duration=args.train_only_s)
        try:
            trainer.proc.wait()
            rec["phases"]["train-only"] = trainer.summary()
        finally:
            trainer.stop()
        save()
        for shape in shapes:
            for mode in modes:
                trainer = None if mode == "none" else Trainer(args, out / "phases" / shape / mode, mode)
                rec["phases"][f"{shape}/{mode}"] = load(trainer, shape, out / "phases" / shape / f"bench-{mode}.json")
                save()
        if args.swap_every:
            trainer = Trainer(args, out / "swap", "polite", push_every=args.swap_every)
            rec["phases"]["swap"] = res = load(trainer, args.swap_shape, out / "swap" / "bench.json")
            save()
            accepted = [p for p in res["training"]["pushes"] if p.get("accepted")]
            if accepted:
                rec["parity"] = py("parity", str(args.base), accepted[-1]["path"], "--heldout", str(args.heldout),
                                   "--endpoint", server.url)
                save()
    finally:
        server.stop()
    if args.no_lora_reference:
        server = Server(args.vllm_python, args.base, args.port, out / "server-plain.log", gpu_mem=args.gpu_mem)
        try:
            server.wait()
            for shape in shapes:
                rec["phases"][f"{shape}/no-lora-server"] = dict(
                    serving=bench(args.vllm_python, server.url, args.base, "base", shape,
                                  out / "phases" / shape / "bench-no-lora.json"))
                save()
        finally:
            server.stop()
    save()
    return rec
