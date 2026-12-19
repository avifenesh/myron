#!/usr/bin/env python
"""Tokens a store reports against tokens the next turn can restore.

Small synthetic stores through the real prefix cache, SSD cache manager and
boundary snapshot store: 4-token blocks of about 32 KiB. No model, no GPU.
Run from a checkout with PYTHONPATH set to its root.
"""

import errno
import json
import logging
import os
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock

import mlx.core as mx

from omlx.cache import paged_ssd_cache as ssd_module
from omlx.cache.boundary_snapshot_store import BoundarySnapshotSSDStore
from omlx.cache.paged_cache import PagedCacheManager
from omlx.cache.paged_ssd_cache import PagedSSDCacheManager, SharedHotCacheBudget
from omlx.cache.prefix_cache import BlockAwarePrefixCache
from omlx.scheduler import _BoundarySnapshotProvider

BLOCK = 4
KV_BLOCK_BYTES = 2 * BLOCK * 1024 * 4


class Model:
    def __init__(self, layers):
        self.layers = [MagicMock() for _ in range(layers)]

    @property
    def args(self):
        args = MagicMock()
        args.num_hidden_layers = len(self.layers)
        return args



class HybridModel:
    def __init__(self):
        self.layers = [MagicMock(), MagicMock()]

    def make_cache(self):
        from mlx_lm.models.cache import ArraysCache, KVCache

        return [KVCache(), ArraysCache(size=2)]


def kv_state(tokens):
    keys = mx.arange(tokens * 1024, dtype=mx.float32).reshape(1, 1, tokens, 1024)
    values = keys + 10
    mx.eval(keys, values)
    return {
        "state": (keys, values),
        "meta_state": (tokens,),
        "class_name": "KVCache",
        "cache_type": "KVCache",
    }


def make(cache_dir, *, layers=1, name="probe", **ssd_args):
    ssd = PagedSSDCacheManager(
        cache_dir=cache_dir,
        max_size_bytes=1 << 30,
        expected_model_name=name,
        expected_num_layers=layers,
        expected_block_size=BLOCK,
        **ssd_args,
    )
    paged = PagedCacheManager(
        block_size=BLOCK, max_blocks=200, model_name=name, initial_blocks=200
    )
    paged.set_paged_ssd_cache_manager(ssd)
    split = bool(ssd_args.get("gdn_ssd_split_enabled"))
    prefix = BlockAwarePrefixCache(
        model=HybridModel() if split else Model(layers),
        paged_cache_manager=paged,
        paged_ssd_cache_manager=ssd,
        gdn_ssd_split_enabled=split,
    )
    return prefix, ssd


def restorable(prefix, tokens):
    table, _ = prefix.fetch_cache("next-turn", [*tokens, 99])
    if table is None:
        return 0
    restored = prefix.reconstruct_cache(table)
    return table.num_tokens if restored else 0


def on_ssd(ssd, prefix, table_ids):
    return sum(
        ssd._index.contains(prefix.paged_cache.allocated_blocks[i].block_hash)
        for i in table_ids
        if i in prefix.paged_cache.allocated_blocks
    )


def plain(root, blocks=16, room=6.5):
    prefix, ssd = make(root / "plain", hot_cache_max_bytes=0)
    ssd._max_size = int(KV_BLOCK_BYTES * room)
    tokens = list(range(BLOCK * blocks))
    table = prefix.store_cache("first", tokens, [kv_state(len(tokens))])
    ssd.wait_for_pending_writes(10)
    result = {"reported": table.num_tokens, "restorable": restorable(prefix, tokens)}
    ssd.close()
    return result


def hot_cache(root, blocks=16, hot_room=3.5, ssd_room=6.5):
    budget = SharedHotCacheBudget(int(KV_BLOCK_BYTES * hot_room))
    prefix, ssd = make(
        root / "hot",
        hot_cache_max_bytes=int(KV_BLOCK_BYTES * hot_room),
        hot_cache_budget=budget,
    )
    ssd._max_size = int(KV_BLOCK_BYTES * ssd_room)
    tokens = list(range(BLOCK * blocks))
    table = prefix.store_cache("first", tokens, [kv_state(len(tokens))])
    ssd.wait_for_pending_writes(10)
    result = {
        "reported": table.num_tokens,
        "restorable": restorable(prefix, tokens),
        "ssd_blocks": ssd._index.count,
    }
    ssd.close()
    return result


def failed_write(root, *, seen_after, blocks=16, room=6.5):
    """The write of the third block fails with ENOSPC. The store sees it
    before its next save (seen_after=0) or three blocks later (seen_after=3)."""
    prefix, ssd = make(root / f"failed{seen_after}", hot_cache_max_bytes=0)
    ssd._max_size = int(KV_BLOCK_BYTES * room)
    tokens = list(range(BLOCK * blocks))
    writes = [0]
    saves = [0]
    released = threading.Event()
    write = ssd_module._write_safetensors_no_mx
    save_block = ssd.save_block

    def failing_write(*args, **kwargs):
        writes[0] += 1
        if writes[0] == 3:
            released.wait(10)
            raise OSError(errno.ENOSPC, "No space left on device")
        return write(*args, **kwargs)

    def counted_save(*args, **kwargs):
        ok = save_block(*args, **kwargs)
        saves[0] += 1
        if saves[0] >= 3 + seen_after:
            released.set()
            ssd.wait_for_pending_writes(10)
        return ok

    ssd_module._write_safetensors_no_mx = failing_write
    ssd.save_block = counted_save
    try:
        table = prefix.store_cache("first", tokens, [kv_state(len(tokens))])
        released.set()
        ssd.wait_for_pending_writes(10)
        result = {
            "reported": table.num_tokens,
            "restorable": restorable(prefix, tokens),
        }
    finally:
        ssd_module._write_safetensors_no_mx = write
        ssd.close()
    return result


def split_gdn(root, blocks=8, room=3.5):
    cache_dir = root / "gdn"
    types = ["KVCache", "ArraysCache"]
    prefix, ssd = make(
        cache_dir,
        layers=2,
        name="hybrid",
        hot_cache_max_bytes=0,
        expected_layer_cache_types=types,
        gdn_ssd_split_enabled=True,
        gdn_sidecar_state_dtype="fp32",
    )
    staged = BoundarySnapshotSSDStore(cache_dir, gdn_sidecar_state_dtype="fp32")
    prefix.set_gdn_checkpoint_loader(
        staged.load_file, dequantization_counter=lambda: staged.gdn_state_dequantizations
    )

    def extracted(tokens):
        recurrent = (
            mx.full((1, 3, 8), float(tokens)),
            mx.full((1, 2, 64, 64), float(tokens)),
        )
        mx.eval(*recurrent)
        return [
            kv_state(tokens),
            {
                "state": recurrent,
                "class_name": "ArraysCache",
                "cache_type": "ArraysCache",
                "meta_state": (),
            },
        ]

    boundaries = [BLOCK * i for i in range(1, blocks + 1)]
    for boundary in boundaries:
        # A staged snapshot carries the recurrent state, not the attention KV.
        data = extracted(boundary)
        small = mx.zeros((1, 1, boundary, 1))
        data[0] = dict(data[0], state=(small, small))
        assert staged.save(
            "first", boundary, [MagicMock()], lambda _s, data=data: (data, None)
        )
    with staged._pending_cond:
        staged._pending_cond.wait_for(lambda: not staged._pending_writes, timeout=10)
    sidecar_bytes = 2 * 64 * 64 * 4
    ssd._max_size = int((KV_BLOCK_BYTES + sidecar_bytes) * room)
    tokens = list(range(BLOCK * blocks))
    provider = _BoundarySnapshotProvider(
        staged, "first", boundaries[:-1], {}, paged_ssd_manager=ssd
    )
    table = prefix.store_cache(
        "first", tokens, extracted(len(tokens)), boundary_snapshots=provider
    )
    ssd.wait_for_pending_writes(10)
    result = {
        "reported": table.num_tokens if table else 0,
        "restorable": restorable(prefix, tokens),
        "ssd_blocks": ssd._index.count,
        "sidecars": ssd.gdn_sidecar_count,
    }
    staged.shutdown()
    ssd.close()
    return result


def main():
    logging.basicConfig(level=os.environ.get("PROBE_LOG", "ERROR"))
    mx.set_default_device(mx.cpu)
    root = Path(sys.argv[1])
    only = sys.argv[2:] or None
    scenarios = {
        "plain": lambda: plain(root),
        "hot cache on": lambda: hot_cache(root),
        "failed write, seen at once": lambda: failed_write(root, seen_after=0),
        "failed write, seen 3 blocks later": lambda: failed_write(root, seen_after=3),
        "split GDN": lambda: split_gdn(root),
    }
    for name, run in scenarios.items():
        if only and name not in only:
            continue
        try:
            print(json.dumps({"scenario": name, **run()}))
        except Exception as exc:  # report and keep going
            print(json.dumps({"scenario": name, "error": repr(exc)[:200]}))


if __name__ == "__main__":
    main()
