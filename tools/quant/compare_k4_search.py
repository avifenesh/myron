"""Compare two SM120 K4 shared libraries on the same resident tensors."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import bench_exl3_encoder as bench
import compare_trellis_k4 as original
import torch

from drinkme.gpu_lease import check_gpu_thermals
from drinkme.trellis_k4 import K4Search


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def paired(arms, stage, data, *, pinned):
    batch = stage == "batch"
    times = {name: [] for name in arms}
    signature = None
    for rep in range(-1, 5):
        for name in reversed(arms) if rep % 2 else arms:
            search = arms[name]
            if batch:
                check_gpu_thermals(max_temp_c=89)
            before = search.calls, search.rows
            start = time.time_ns()
            if batch:
                result, measured = bench.measure(
                    lambda search=search: bench.encoder.encode_swiglu_expert_batch_sauce(**data, k4_search=search)
                )
                proof = bench.stored(result)
            else:
                result, measured = bench.measure(lambda search=search: original.tiles(data, search))
                proof = bench.validate_tiles(data, *result, 4)
            del result
            elapsed = measured["wall_ms"]
            calls, tiles = search.calls - before[0], search.rows - before[1]
            bench.emit(stage, rep=rep, arm=name, signature=proof, start_ns=start, calls=calls, tiles=tiles, **measured)
            if (calls, tiles) != ((579, 594864) if batch else (1, 41472)):
                raise ValueError("unexpected work")
            if signature is None:
                signature = proof
            if signature != proof or (pinned and batch and digest(proof) != original.BASELINE_BATCH):
                raise ValueError("different packed bytes")
            if rep >= 0:
                times[name].append(elapsed)
        if rep >= 2:
            med = {name: statistics.median(t) for name, t in times.items()}
            spread = {name: (max(t) - min(t)) / med[name] for name, t in times.items()}
            ratio = med["control"] / med["candidate"]
            if rep == 2:
                extend = max(spread.values()) > 0.005 or abs(ratio - 1) <= 2 * sum(spread.values())
                bench.emit("decision", stage=stage, extend=extend, spread=spread, ratio=ratio)
                if not extend:
                    break
    bench.emit("summary", stage=stage, medians=med, repeats=rep + 1, ratio=ratio, spread=spread,
               pairs=[a / b for a, b in zip(*times.values(), strict=True)])


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("control", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--batch", action="store_true", help="also compare all 12 stored projections")
    p.add_argument("--pinned", action="store_true", help="require the archived B4 signature")
    args = p.parse_args()
    if args.pinned and not args.batch:
        p.error("--pinned needs --batch")
    if bench.digest(args.control) == bench.digest(args.candidate):
        p.error("expected two different libraries")
    torch.set_float32_matmul_precision("highest")
    arms = {"control": K4Search(args.control), "candidate": K4Search(args.candidate)}
    impl = Path(K4Search.__call__.__code__.co_filename)
    files = (Path(__file__), Path(original.__file__), Path(bench.__file__), Path(bench.q.__file__),
             Path(bench.batch.__file__), Path(bench.encoder.__file__),
             Path(bench.batch.wavefront.__code__.co_filename), impl, impl.with_suffix(".cu"))
    bench.emit("config", gpu=torch.cuda.get_device_name(), sms=arms["control"].slots,
               torch=torch.__version__, cuda=torch.version.cuda, triton=bench.triton.__version__,
               pinned=args.pinned, batch=args.batch, upstream=bench.digest(bench.q.ext.__file__),
               library={k: bench.digest(v.library) for k, v in arms.items()},
               files={p.name: bench.digest(p) for p in files})
    candidate = arms["candidate"]
    for count in (1, 16, candidate.slots - 1, candidate.slots, candidate.slots + 1, 257, 576, 4099, 41472):
        original.gate(candidate, count, 1216)
    for seed in (10, 2718, 65537):
        original.gate(candidate, 4099, seed)
    original.edge_cases(candidate)
    bench.q.clear_temp_buffers()
    torch.cuda.empty_cache()
    paired(arms, "search", bench.sample(41472, 1216), pinned=False)
    if args.batch:
        paired(arms, "batch", bench.fixture(4, 4608, 2304, 1216), pinned=args.pinned)
    bench.emit("complete")


if __name__ == "__main__":
    main()
