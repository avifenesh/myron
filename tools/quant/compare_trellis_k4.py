"""Compare the opt-in SM120 encoder with the installed ExLlamaV3 on synthetic inputs."""

import argparse
import hashlib
import json
import statistics
import time
from functools import partial
from pathlib import Path

import bench_exl3_encoder as bench
import torch

from drinkme.trellis_k4 import K4Search

# Twelve (trellis, suh, svh, MUL1) projection signatures from the independent B4 run.
BASELINE_BATCH = "d9abf6ed15c428e86b52b61749d01b300c333fe51d6226c8bd65307f2e043797"
K4 = {"K": 4, "mul1": True}


def tiles(x, search):
    if search is None:
        return bench.reference(x, 4)
    values, codes = search(x, K4)
    search.check()
    return values, codes, bench.q.pack_trellis(codes.unsqueeze(0), K4)


def gate(search, count, seed):
    x = bench.sample(max(16, count), seed)[:count]
    expected = tiles(x, None)
    got = tiles(x, search)
    proof = bench.validate_tiles(x, *got, 4)
    for name, left, right in zip(("weights", "ids", "packed"), expected, got, strict=True):
        if not torch.equal(left.view(torch.uint8), right.view(torch.uint8)):
            mismatch = (left.view(torch.uint8) != right.view(torch.uint8)).nonzero()[0].tolist()
            bench.emit(
                "mismatch",
                count=count,
                seed=seed,
                field=name,
                byte=mismatch,
                control=bench.bytes_sha(left),
                candidate=bench.bytes_sha(right),
            )
            raise ValueError(f"changed {name} bytes")
    bench.emit("exact", count=count, seed=seed, rate=4, **proof)


def edge_cases(search):
    x = bench.sample(48, 131)
    bad = [
        (x.half(), K4),
        (x[:, :-1], K4),
        (x, {"K": 3.5, "mul1": True}),
        (x, {"K": 4, "mcg": True}),
        (x, {"K": 4}),
        (x.cpu(), K4),
    ]
    for data, cfg in bad:
        try:
            search(data, cfg)
        except ValueError:
            continue
        raise ValueError("invalid input accepted")

    with torch.cuda.stream(bench.q.get_quant_stream(0)):
        try:
            search(x, K4)
        except ValueError:
            pass
        else:
            raise ValueError("workspace crossed streams")
        other = K4Search(search.library)
        if other.history.data_ptr() == search.history.data_ptr():
            raise ValueError("overlapping workspaces")
        gate(other, 1152, 1216)
        for v in (float("nan"), 1e6):
            broken = K4Search(search.library)
            broken(torch.full_like(x, v), K4)
            try:
                broken.check()
            except FloatingPointError:
                continue
            raise ValueError("silent invalid ring")

    # Exercise both mixed-rate arrangements plus an all-fractional fallback.
    for gu, down in ((3.5, 4), (4, 3.5), (3.5, 3.5)):
        data = dict(bench.fixture(2, 256, 128, 1216), k_gu=gu, k_d=down, activation="silu")
        expected = bench.stored(bench.encoder.encode_swiglu_expert_batch_sauce(**data))
        before = search.rows
        got = bench.stored(bench.encoder.encode_swiglu_expert_batch_sauce(**data, k4_search=search))
        if got != expected or (search.rows > before) != (4 in (gu, down)):
            raise ValueError("mixed rate dispatch or bytes changed")
        bench.emit("mixed", gate_up=gu, down=down, tiles=search.rows - before, signature=got)
    bench.emit("guards", invalid_inputs=len(bad), invalid_costs=2, stream_isolation=True)


def compare(search, fn, audit, stage, pinned=False):
    reference = None
    times = {"control": [], "candidate": []}
    for rep in range(-1, 5):
        for test in (True, False) if rep % 2 else (False, True):
            calls, rows = search.calls, search.rows
            start_ns = time.time_ns()
            result, timing = bench.measure(partial(fn, search if test else None))
            end_ns = time.time_ns()
            signature = audit(result)
            del result
            if reference is None:
                reference = signature
            arm = "candidate" if test else "control"
            actual = search.calls - calls, search.rows - rows
            bench.emit(
                stage,
                arm=arm,
                rep=rep,
                calls=actual[0],
                tiles=actual[1],
                signature=signature,
                start_ns=start_ns,
                end_ns=end_ns,
                **timing,
            )
            if signature != reference:
                raise ValueError(f"{stage}: packed or reconstructed bytes changed")
            if stage == "batch" and pinned:
                encoded = json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()
                if hashlib.sha256(encoded).hexdigest() != BASELINE_BATCH:
                    raise ValueError("projection digests changed from the independent B4 control")
            counts = (1, 41472) if stage == "search" else (579, 594864)
            if actual != (counts if test else (0, 0)):
                raise ValueError("unexpected candidate dispatch")
            if rep >= 0:
                times[arm].append(timing["wall_ms"])
        if rep >= 2:
            medians = {k: statistics.median(v) for k, v in times.items()}
            spreads = {k: (max(v) - min(v)) / medians[k] for k, v in times.items()}
            delta = medians["control"] / medians["candidate"] - 1
            if rep == 2:
                reasons = []
                if max(spreads.values()) > 0.005:
                    reasons.append("spread")
                if abs(delta) <= 2 * sum(spreads.values()):
                    reasons.append("gap")
                bench.emit("decision", stage=stage, spreads=spreads, delta=delta, extend=reasons)
                if not reasons:
                    break
    bench.emit(
        "summary",
        stage=stage,
        repeats=rep + 1,
        medians=medians,
        spreads=spreads,
        delta=delta,
        paired=[a / b - 1 for a, b in zip(times["control"], times["candidate"], strict=True)],
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--batch", action="store_true")
    parser.add_argument(
        "--check-baseline", action="store_true", help="also require the original SM120 B4 fixture digests"
    )
    args = parser.parse_args()
    if args.check_baseline and not args.batch:
        parser.error("--check-baseline requires --batch")
    torch.set_float32_matmul_precision("highest")
    search = K4Search(args.library)
    impl = Path(K4Search.__call__.__code__.co_filename)
    sources = (
        Path(__file__),
        Path(bench.__file__),
        Path(bench.q.__file__),
        Path(bench.batch.__file__),
        Path(bench.encoder.__file__),
        Path(bench.batch.wavefront.__code__.co_filename),
        impl,
        impl.with_suffix(".cu"),
    )
    bench.emit(
        "config",
        name=torch.cuda.get_device_name(),
        sms=search.slots,
        history_bytes=search.history.nbytes,
        pinned=args.check_baseline,
        torch=torch.__version__,
        cuda=torch.version.cuda,
        triton=bench.triton.__version__,
        library=bench.digest(args.library),
        upstream=bench.digest(bench.q.ext.__file__),
        upstream_launch=bench.q.ext.quantize_tiles_scratch(0, 4, False, True, 256),
        source={p.name: bench.digest(p) for p in sources},
    )
    for length in (1, 16, search.slots - 1, search.slots, search.slots + 1, 257, 576, 4099, 41472):
        gate(search, length, 1216)
    for seed in (10, 2718, 65537):
        gate(search, 4099, seed)
    x = bench.sample(257, 1216)
    bench.emit(
        "fractional_control", count=len(x), rate=3.5, **bench.validate_tiles(x, *bench.reference(x, 3.5), 3.5)
    )
    edge_cases(search)
    bench.q.clear_temp_buffers()
    torch.cuda.empty_cache()
    x = bench.sample(41472, 1216)
    compare(search, partial(tiles, x), lambda result: bench.validate_tiles(x, *result, 4), "search")
    if args.batch:
        del x
        data = bench.fixture(4, 4608, 2304, 1216)
        compare(
            search,
            lambda opt: bench.encoder.encode_swiglu_expert_batch_sauce(**data, k4_search=opt),
            bench.stored,
            "batch",
            args.check_baseline,
        )
    bench.emit("complete")


if __name__ == "__main__":
    main()
