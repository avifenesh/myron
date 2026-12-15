"""Layer 0 backend-agnostic contracts: leak guard, bit-packed shards, parity, and ValDeltaGate."""

from myron.contracts.leak_guard import AuditReceipt, LeakageGuard, TextMatch
from myron.contracts.library_bridge import build_sha256_manifest, verify_sha256_manifest
from myron.contracts.val_delta import ValDeltaGate

__all__ = [
    "AuditReceipt",
    "LeakageGuard",
    "TextMatch",
    "ValDeltaGate",
    "build_sha256_manifest",
    "verify_sha256_manifest",
]

try:
    from myron.contracts.parity import ParityProbe, verify_serving_parity
    from myron.contracts.shard_format import (
        TopKShard,
        load_topk_shard,
        pack_topk_logits,
        save_topk_shard,
        unpack_topk_logits,
    )

    __all__.extend(
        [
            "ParityProbe",
            "TopKShard",
            "load_topk_shard",
            "pack_topk_logits",
            "save_topk_shard",
            "unpack_topk_logits",
            "verify_serving_parity",
        ]
    )
except ModuleNotFoundError:
    pass
