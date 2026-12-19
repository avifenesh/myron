#!/usr/bin/env python
"""Replay of the measured 398K-token store at 1/1024 scale.

A real PagedSSDCacheManager, prefix cache and boundary snapshot store share
one directory on a simulated volume: shutil.disk_usage reports free space as
the volume's free bytes minus what the directory holds. Sizes follow the
measured run in MiB instead of GiB: 29.9 free, a 22 limit, 195 blocks of about
92 KiB, each built from a staged snapshot of about 83 KiB. No model, no GPU.
"""

import json
import logging
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import MagicMock

import mlx.core as mx

import omlx
from omlx.cache.boundary_snapshot_store import BoundarySnapshotSSDStore
from omlx.cache.hybrid_cache import ModelCacheConfig
from omlx.cache.paged_cache import PagedCacheManager
from omlx.cache.paged_ssd_cache import PagedSSDCacheManager
from omlx.cache.prefix_cache import BlockAwarePrefixCache
from omlx.scheduler import _BoundarySnapshotProvider

MIB = 1024**2
BLOCK = 16
BLOCKS = 195
AUTO_SIZE = "--auto" in sys.argv
# Auto size keeps half of free plus cache, so its volume is larger.
VOLUME_FREE = int((40.0 if AUTO_SIZE else 29.9) * MIB)
SSD_LIMIT = 22 * MIB
TYPES = ["ArraysCache", "KVCache"]


class Model:
    def __init__(self):
        self.layers = [MagicMock(), MagicMock()]

    @property
    def args(self):
        args = MagicMock()
        args.num_hidden_layers = 2
        return args


def du(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.stat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def arrays_layer(seq_len):
    conv = mx.full((1, 3, 16), seq_len + 0.25, dtype=mx.float32)
    recurrent = mx.full((1, 2, 102, 102), seq_len * 0.5, dtype=mx.float32)
    mx.eval(conv, recurrent)
    return {
        "state": (conv, recurrent),
        "meta_state": (),
        "class_name": "ArraysCache",
        "cache_type": "ArraysCache",
    }


def kv_layer(seq_len):
    pos = mx.arange(seq_len, dtype=mx.float32).reshape(1, 1, seq_len, 1)
    keys = mx.contiguous(mx.broadcast_to(pos, (1, 2, seq_len, 36)))
    values = keys + 1000.0
    mx.eval(keys, values)
    return {
        "state": (keys, values),
        "meta_state": (seq_len,),
        "class_name": "KVCache",
        "cache_type": "KVCache",
    }


def main() -> int:
    logging.basicConfig(
        level=os.environ.get("PROBE_LOG", "INFO"),
        format="%(name)s - %(levelname)s - %(message)s",
    )
    mx.set_default_device(mx.cpu)
    cache_dir = Path(sys.argv[1])
    if cache_dir.exists() and any(cache_dir.iterdir()):
        print(f"refusing to reuse non-empty {cache_dir}", file=sys.stderr)
        return 2
    cache_dir.mkdir(parents=True, exist_ok=True)
    peak = [0]

    def disk_usage(_path):
        used = du(cache_dir)
        peak[0] = max(peak[0], used)
        return shutil._ntuple_diskusage(
            4 * VOLUME_FREE, 3 * VOLUME_FREE + used, max(0, VOLUME_FREE - used)
        )

    shutil.disk_usage = disk_usage

    ssd = PagedSSDCacheManager(
        cache_dir=cache_dir,
        max_size_bytes=SSD_LIMIT,
        auto_size=AUTO_SIZE,
        hot_cache_max_bytes=0,
        expected_model_name="replay",
        expected_num_layers=2,
        expected_block_size=BLOCK,
    )
    paged = PagedCacheManager(
        block_size=BLOCK, max_blocks=1000, model_name="replay", initial_blocks=1000
    )
    paged.set_paged_ssd_cache_manager(ssd)
    prefix = BlockAwarePrefixCache(
        model=Model(), paged_cache_manager=paged, paged_ssd_cache_manager=ssd
    )
    staged = BoundarySnapshotSSDStore(cache_dir)

    boundaries = [BLOCK * i for i in range(1, BLOCKS + 1)]
    small_kv = kv_layer(1)
    small_kv["meta_state"] = ()
    for boundary in boundaries:
        assert staged.save(
            "first", boundary, [arrays_layer(boundary), small_kv], lambda c: (c, None)
        )
    with staged._pending_cond:
        assert staged._pending_cond.wait_for(
            lambda: not staged._pending_writes, timeout=60
        )
    staged_bytes = du(cache_dir)
    # A long prefill outlives the 30 s disk sample taken at startup.
    ssd._disk_usage_cache = None

    total = BLOCK * BLOCKS
    tokens = list(range(total + 2))
    provider = _BoundarySnapshotProvider(staged, "first", boundaries, {})
    save_block = ssd.save_block

    def sampled_save(*args, **kwargs):
        ok = save_block(*args, **kwargs)
        peak[0] = max(peak[0], du(cache_dir))
        return ok

    ssd.save_block = sampled_save
    table = prefix.store_cache(
        "first",
        tokens,
        [arrays_layer(total + 2), kv_layer(total + 2)],
        model_cache_config=ModelCacheConfig.from_type_list(TYPES, model_name="replay"),
        boundary_snapshots=provider,
    )
    stored_blocks = len(table.block_ids) if table else 0
    ssd.wait_for_pending_writes(60.0)
    peak[0] = max(peak[0], du(cache_dir))
    blocks_on_ssd = ssd._index.count
    block_bytes = ssd._index.total_size
    staged.cleanup_request("first")

    lookup, _ = prefix.fetch_cache("follow-up", [*tokens[:total], 99])
    matched = lookup.num_tokens if lookup else 0
    restored = prefix.reconstruct_cache(lookup) if lookup else None
    reused = lookup.num_tokens if restored else 0
    stats = ssd.get_stats()
    staged.shutdown()
    ssd.close()
    print(
        json.dumps(
            {
                "omlx": os.path.dirname(omlx.__file__).split("/")[-2],
                "auto_size": AUTO_SIZE,
                "staged_mib": round(staged_bytes / MIB, 1),
                "store_reported_blocks": stored_blocks,
                "blocks_left_on_ssd": blocks_on_ssd,
                "ssd_mib": round(block_bytes / MIB, 1),
                "evictions": stats.evictions,
                "peak_dir_mib": round(peak[0] / MIB, 1),
                "volume_free_mib": round(VOLUME_FREE / MIB, 1),
                "lookup_matched_tokens": matched,
                "follow_up_reused_tokens": reused,
                "of_tokens": total,
            }
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
