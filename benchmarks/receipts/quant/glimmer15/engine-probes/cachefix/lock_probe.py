#!/usr/bin/env python
"""Probe: does a restore pool flush on another thread wait for a store that
holds _mx_buffer_access_lock, as the scheduler's store worker does?

No model and no GPU work: arrays live on the MLX CPU device and the pool size
read is patched so the flush takes its clear path.
"""

import argparse
import json
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx

from omlx.cache import prefix_cache
from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
from omlx.utils.metal_sync import _mx_buffer_access_lock

GIB = 1024**3


def flush_seconds() -> float:
    started = time.monotonic()
    with patch.object(prefix_cache.mx, "get_cache_memory", return_value=5 * GIB):
        cleared = prefix_cache.BlockAwarePrefixCache._flush_restore_pool_if_over(
            4 * GIB
        )
    assert cleared
    return time.monotonic() - started


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--blocks", type=int, default=100)
    parser.add_argument("--budget-gb", type=float, default=None)
    parser.add_argument("--label", default="probe")
    args = parser.parse_args()

    mx.set_default_device(mx.cpu)
    scratch = Path(args.dir)
    if scratch.exists() and any(scratch.iterdir()):
        print(f"refusing to reuse non-empty {scratch}", file=sys.stderr)
        return 2
    block = []
    for width in [64] * 39 + [32] * 13:
        keys = mx.random.normal((1, 4, 2048, width)).astype(mx.bfloat16)
        values = mx.random.normal((1, 4, 2048, width)).astype(mx.bfloat16)
        mx.eval(keys, values)
        block.append((keys, values))
    manager = PagedSSDCacheManager(
        cache_dir=scratch,
        max_size_bytes=6 * GIB,
        hot_cache_max_bytes=0,
        expected_block_size=2048,
        expected_block_size_tokens=2048,
        expected_kv_bytes_per_token=13312,
    )
    idle_flush = flush_seconds()
    in_store = threading.Event()
    store_seconds = [0.0]

    def store():
        # The store worker's shape: the lock is held across every save_block.
        with _mx_buffer_access_lock:
            started = time.monotonic()
            in_store.set()

            def save_all():
                for index in range(args.blocks):
                    manager.save_block(
                        block_hash=b"lock-probe-%08d" % index + bytes(17),
                        cache_data=block,
                        token_count=2048,
                        model_name="lock-probe",
                        layer_cache_types=["KVCache"] * len(block),
                        layer_meta_states=[(2048,)] * len(block),
                    )

            if args.budget_gb is not None:
                with manager.bounded_pending_writes(
                    max_bytes=int(args.budget_gb * GIB)
                ):
                    save_all()
            else:
                save_all()
            store_seconds[0] = time.monotonic() - started

    worker = threading.Thread(target=store)
    worker.start()
    assert in_store.wait(timeout=10)
    blocked_flush = flush_seconds()
    worker.join()
    manager.wait_for_pending_writes(600.0)
    manager.close()
    print(
        json.dumps(
            {
                "label": args.label,
                "blocks": args.blocks,
                "budget_gb": args.budget_gb,
                "store_held_lock_s": round(store_seconds[0], 2),
                "flush_idle_ms": round(idle_flush * 1000, 2),
                "flush_during_store_s": round(blocked_flush, 2),
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
