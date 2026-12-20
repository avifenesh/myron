"""Run an instrumented local oMLX server for a sampled Glimmer batch.

Usage: python glimmer_stage_profile.py trace.jsonl serve [normal oMLX arguments]
Run conc_bench.py or conc_depth.py against it. Only use one model per server.
The extra barriers remove overlap and affect the adaptive controller. Compare
stages within a run; measure user-facing speed on an uninstrumented process.
"""
import json
import sys
import time
from contextvars import ContextVar
from functools import wraps
from pathlib import Path


def main():
    if len(sys.argv) < 3 or sys.argv[2] != "serve":
        raise SystemExit(__doc__)
    path = Path(sys.argv.pop(1))
    import mlx.core as mx
    from omlx.cli import main as serve
    from omlx.patches.mlx_lm_mtp import batch_generator as bg
    from omlx.speculative.dflash import selection
    from omlx.speculative.dflash.drafter import DFlashDrafter

    active = ContextVar("cycle", default=None)

    def measure(owner, method, name, outputs):
        inner = getattr(owner, method)

        @wraps(inner)
        def timed(*args, **kwargs):
            row = active.get()
            if row is None:
                return inner(*args, **kwargs)
            mx.synchronize()
            start = time.perf_counter()
            result = inner(*args, **kwargs)
            mx.eval(outputs(result))
            mx.synchronize()
            row[name] = row.get(name, 0.0) + (time.perf_counter() - start) * 1000
            if name == "target_ms":
                row["forwards"].append(list(args[1].shape))
            return result

        setattr(owner, method, timed)

    measure(bg, "_call_backbone_impl", "target_ms", lambda out: out[0])
    measure(bg, "_verify_stochastic_batch", "sampling_ms", lambda out: out[0])
    measure(DFlashDrafter, "_draft_batched", "draft_ms",
            lambda out: [(ids, selection.q_arrays(q)) for ids, q in out])
    cycle = bg._run_verify_cycle_batched

    @wraps(cycle)
    def record(batch, state):
        batch_size = len(batch.uids)
        if batch_size < 2:
            return cycle(batch, state)
        row = {"batch": batch_size, "forwards": []}
        token = active.set(row)
        try:
            mx.synchronize()
            start = time.perf_counter()
            result = cycle(batch, state)
            mx.synchronize()
            row["total_ms"] = (time.perf_counter() - start) * 1000
            stream.write(json.dumps(row) + "\n")
            return result
        finally:
            active.reset(token)

    bg._run_verify_cycle_batched = record
    with path.open("x", buffering=1) as stream:
        serve()


if __name__ == "__main__":
    main()
