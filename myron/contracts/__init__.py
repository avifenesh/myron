"""Layer 0 backend-agnostic contracts: leak guard, bit-packed shards, parity, and ValDeltaGate."""

from myron.contracts.data_governance import (
    AssetInspection,
    AssetVerificationReceipt,
    CleanupCandidate,
    SealReceipt,
    StorageCleanupReceipt,
    assert_trainable_input,
    clean_workspace_storage,
    inspect_asset_content,
    inspect_jsonl_thinking_and_metadata,
    mark_asset,
    mark_distill_consumed,
    restore_sealed_asset,
    scan_for_secrets,
    seal_asset,
    stamp_topk_shard_hashes,
    verify_asset,
    verify_topk_shard_dir,
)
from myron.contracts.leak_guard import AuditReceipt, LeakageGuard, TextMatch
from myron.contracts.library_bridge import build_sha256_manifest, training_blocked, verify_sha256_manifest
from myron.contracts.val_delta import ValDeltaGate

__all__ = [
    "AssetInspection",
    "AssetVerificationReceipt",
    "AuditReceipt",
    "CleanupCandidate",
    "LeakageGuard",
    "SealReceipt",
    "StorageCleanupReceipt",
    "TextMatch",
    "ValDeltaGate",
    "assert_trainable_input",
    "build_sha256_manifest",
    "clean_workspace_storage",
    "inspect_asset_content",
    "inspect_jsonl_thinking_and_metadata",
    "mark_asset",
    "mark_distill_consumed",
    "restore_sealed_asset",
    "scan_for_secrets",
    "seal_asset",
    "stamp_topk_shard_hashes",
    "training_blocked",
    "verify_asset",
    "verify_sha256_manifest",
    "verify_topk_shard_dir",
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
