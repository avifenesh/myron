#!/usr/bin/env python
"""Replay bench for the paged SSD cache pending-write pool.

Saves synthetic blocks of the measured session's size into a
PagedSSDCacheManager on a scratch directory as fast as save_block() returns,
and samples the pending-write bytes and the process footprint while the
writer drains. No model and no GPU: the arrays live on the MLX CPU device.

Run from a checkout with PYTHONPATH set to its root.
"""

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import mlx.core as mx

import omlx
from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
from omlx.utils.proc_memory import get_phys_footprint

GIB = 1024**3
MIB = 1024**2


def synthetic_block(tokens: int):
    """One block of the 988K session's shape: 39 sliding layers of bf16 window
    state (2 x 1.05 MB each) and 13 global layers at half that, about 95 MB."""
    layers = []
    for width in [64] * 39 + [32] * 13:
        keys = mx.random.normal((1, 4, tokens, width)).astype(mx.bfloat16)
        values = mx.random.normal((1, 4, tokens, width)).astype(mx.bfloat16)
        mx.eval(keys, values)
        layers.append((keys, values))
    return layers


def pending_bytes(manager) -> tuple[int, int]:
    with manager._pending_write_hashes_lock:
        entries = list(manager._pending_write_buffers.values())
    total = 0
    for entry in entries:
        total += sum(len(raw) for raw, _, _ in entry["tensors_raw"].values())
    return total, len(entries)


def dir_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.stat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--blocks", type=int, default=200)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--max-size-gb", type=float, default=10.0)
    parser.add_argument("--kv-bytes-per-token", type=int, default=13312)
    parser.add_argument(
        "--budget-gb",
        type=float,
        default=None,
        help="wrap the saves in bounded_pending_writes(max_bytes=...)",
    )
    parser.add_argument("--label", default="run")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    mx.set_default_device(mx.cpu)
    scratch = Path(args.dir)
    if scratch.exists() and any(scratch.iterdir()):
        print(f"refusing to reuse non-empty {scratch}", file=sys.stderr)
        return 2

    block = synthetic_block(args.tokens)
    block_bytes = sum(k.nbytes + v.nbytes for k, v in block)
    types = ["KVCache"] * len(block)
    metas = [(args.tokens,)] * len(block)

    manager = PagedSSDCacheManager(
        cache_dir=scratch,
        max_size_bytes=int(args.max_size_gb * GIB),
        hot_cache_max_bytes=0,
        expected_model_name="replay-bench",
        expected_num_layers=len(block),
        expected_block_size=args.tokens,
        expected_block_size_tokens=args.tokens,
        expected_kv_bytes_per_token=args.kv_bytes_per_token,
    )
    baseline = get_phys_footprint()
    samples = []
    saved = [0]
    peak_blocks = [0]
    stop = threading.Event()
    started = time.monotonic()

    def sample_loop():
        while not stop.is_set():
            pend, count = pending_bytes(manager)
            samples.append(
                {
                    "t": round(time.monotonic() - started, 2),
                    "pending_bytes": pend,
                    "pending_blocks": count,
                    "footprint": get_phys_footprint(),
                    "saved": saved[0],
                }
            )
            stop.wait(0.1)

    sampler = threading.Thread(target=sample_loop, daemon=True)
    sampler.start()

    def save_all():
        failed = 0
        for index in range(args.blocks):
            ok = manager.save_block(
                block_hash=b"replay-bench-%08d" % index + bytes(15),
                cache_data=block,
                token_count=args.tokens,
                model_name="replay-bench",
                layer_cache_types=types,
                layer_meta_states=metas,
            )
            failed += 0 if ok else 1
            saved[0] = index + 1
            # Equal-sized blocks: the count after each save gives the exact peak.
            peak_blocks[0] = max(peak_blocks[0], len(manager._pending_write_buffers))
        return failed

    bounded = getattr(manager, "bounded_pending_writes")
    if args.budget_gb is not None:
        with bounded(max_bytes=int(args.budget_gb * GIB)):
            failed = save_all()
    else:
        failed = save_all()
    saves_done = time.monotonic() - started
    drained = manager.wait_for_pending_writes(600.0)
    drain_done = time.monotonic() - started
    stop.set()
    sampler.join(timeout=5)
    peak_dir = dir_bytes(scratch)
    stats = manager.get_stats()
    manager.close()

    peak_pending = max(
        max(s["pending_bytes"] for s in samples), peak_blocks[0] * block_bytes
    )
    peak_footprint = max(s["footprint"] for s in samples)
    result = {
        "label": args.label,
        "omlx": os.path.dirname(omlx.__file__),
        "blocks": args.blocks,
        "block_mb": round(block_bytes / MIB, 1),
        "total_gb": round(args.blocks * block_bytes / GIB, 2),
        "max_pending_writes": manager._max_pending_writes,
        "default_byte_limit_gb": (
            round(manager._pending_write_byte_limit / GIB, 2)
            if hasattr(manager, "_pending_write_byte_limit")
            else None
        ),
        "budget_gb": args.budget_gb,
        "save_failures": failed,
        "inline_write_fallbacks": getattr(stats, "ssd_inline_write_fallbacks", None),
        "drained": drained,
        "baseline_footprint_gb": round(baseline / GIB, 2),
        "peak_pending_gb": round(peak_pending / GIB, 2),
        "peak_pending_blocks": max(
            max(s["pending_blocks"] for s in samples), peak_blocks[0]
        ),
        "peak_footprint_gb": round(peak_footprint / GIB, 2),
        "saves_returned_s": round(saves_done, 1),
        "drained_s": round(drain_done, 1),
        "write_gb_per_s": round(args.blocks * block_bytes / GIB / drain_done, 2),
        "dir_gb_after": round(peak_dir / GIB, 2),
        "per_second": [
            {
                "t": s["t"],
                "pending_gb": round(s["pending_bytes"] / GIB, 2),
                "footprint_gb": round(s["footprint"] / GIB, 2),
                "saved": s["saved"],
            }
            for s in samples[::10]
        ],
    }
    Path(args.out).write_text(json.dumps(result, indent=1))
    summary = {k: v for k, v in result.items() if k != "per_second"}
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
