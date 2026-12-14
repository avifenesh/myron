"""Layer 0 backend-agnostic contracts: leak guard, bit-packed shards, parity, and ValDeltaGate."""

from kiln.contracts.leak_guard import AuditReceipt, LeakageGuard
from kiln.contracts.library_bridge import build_sha256_manifest
from kiln.contracts.parity import ParityProbe, verify_serving_parity
from kiln.contracts.shard_format import (
    TopKShard,
    load_topk_shard,
    pack_topk_logits,
    save_topk_shard,
    unpack_topk_logits,
)
from kiln.contracts.val_delta import ValDeltaGate

__all__ = [
    "AuditReceipt",
    "LeakageGuard",
    "ParityProbe",
    "TopKShard",
    "ValDeltaGate",
    "build_sha256_manifest",
    "load_topk_shard",
    "pack_topk_logits",
    "save_topk_shard",
    "unpack_topk_logits",
    "verify_serving_parity",
]
