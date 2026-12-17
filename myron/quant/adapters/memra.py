"""Qwen4 single-rank EXL3 layout: BF16 trunk, Q8 KV/indexer, mapped NG8.

The loader census counts live device allocations. Request workspace and
allocator reserves are different quantities; neither is part of the census.
"""

from __future__ import annotations

from dataclasses import replace

from ..contracts import CandidateRecipe, DoorSpec, ModelSpec
from ..doors import MODELS, _qwen4_rollback, qwen4_dflash2, qwen4_tether


# Matrix::read uses half-bit units. The compact plan alphabet is narrower;
# exl3_banks also checks it before a proposed allocation can be exported.
MATRIX_RATES = frozenset(i / 2 for i in (*range(6, 15), 16))
DESCRIPTOR_BYTES = 3 * 4 * 8  # three planes plus a reserved pointer per projection
CHUNK = 128
MAX_CAPACITY = 1_048_576
QSA_ROW = 2 * 2 * (256 // 32) * 34
RECURRENT = 30 * 4 * (32 * 128 * 128 + 3 * 8192) + 4 * 9 * 4 * 2048

# Tensor payloads after reconstruction, permutation and diet_at_load. The
# exit mixer and MTP keep both copies. MTP uses the target's packed head.
TRUNK = (3_536_326_840     # BF16 projections and stubs
         + 5_308_416      # duplicated HC norms
         + 25_165_824     # exit mixer twins
         + 140_847_616    # retained F32 tensors
         + 243 * 4 + 4)   # padded-vocab mask and head stub
MTP_DENSE = 196_608 + 311_820_288 + 5_294_080  # HC norms, twins, F32


def check_model(model: ModelSpec) -> None:
    """The measured trunk and sidecar allocations only apply to these layouts."""
    base = MODELS["qwen4-35b-a3b"]
    block = model.block_draft
    if block:
        prefix = bool(block.rollback_bytes_per_prefix)
        if not block.kv_bytes_per_row:
            base = qwen4_tether(prefix_rollback=prefix)
        else:
            try:
                base = qwen4_dflash2(block.precision, ring=block.kv_max_rows is not None, prefix_rollback=prefix)
            except KeyError as exc:
                raise ValueError("unknown Memra DFlash2 precision") from exc
    if replace(model, block_acceptance=None, layer_alpha_gamma=base.layer_alpha_gamma) != base:
        raise ValueError("Memra requires the pinned Qwen4 text model and a known draft layout")


def resolve(door: DoorSpec, model: ModelSpec) -> DoorSpec:
    """Bind native runtime constraints before seeding, scoring or exporting."""
    if door.executor != "memra" and not (door.executor == "auto" and model.block_draft
                                        and model.block_draft.executor == "memra"):
        return door
    check_model(model)
    if (door.arch not in {"sm_89", "sm_90", "sm_100", "sm_120", "sm_121"}
            or door.tp_ranks != 1 or "exl3" not in door.allowed_schemes
            or not door.nvme_mmap_allowed or door.resident_dense_bits == 32):
        raise ValueError("Memra requires one supported CUDA rank, EXL3, BF16 trunk and mapped NG8")
    limit = model.block_draft.block_rows if model.block_draft else 9
    if door.verify_tokens > limit or (model.block_draft and door.verify_tokens < 2):
        raise ValueError(f"invalid Memra verification width (maximum {limit})")
    if door.mtp_prefix_rollback and (model.block_draft or door.verify_tokens == 1):
        raise ValueError("MTP prefix rollback requires MTP verification")
    # qwen4exp_ids: prompt + output + depth + 4; MTP needs a two-token prompt.
    minimum = door.verify_tokens + 5 + int(door.verify_tokens > 1 and not model.block_draft)
    if not minimum <= door.context_tokens <= MAX_CAPACITY:
        raise ValueError(f"Memra state capacity must be {minimum}..{MAX_CAPACITY} rows")
    return replace(door, executor="memra", expert_granularity="per_layer_2d",
                   resident_dense_bits=16, resident_embedding_bits=32,
                   mmap_cpu_lookup=not door.unified_memory)


def check_mtp_rates(dense_k: float, expert_k: float) -> None:
    from ..allocator import k_to_char

    if dense_k not in MATRIX_RATES or expert_k not in MATRIX_RATES:
        raise ValueError("unsupported Memra MTP projection rate")
    k_to_char(expert_k)


def check_recipe(recipe: CandidateRecipe, model: ModelSpec, door: DoorSpec | None = None) -> None:
    if door is None:
        check_model(model)
    if recipe.scheme != "exl3" or not recipe.drop_vision_tower:
        raise ValueError("Memra profile requires a text-only EXL3 target")
    if recipe.head_k not in range(3, 9):
        raise ValueError("Memra requires an integer K3–K8 head")
    if recipe.dense_k not in MATRIX_RATES:
        raise ValueError("unsupported Memra dense projection rate")
    if model.block_draft and not recipe.include_drafter:
        raise ValueError("Memra block layout requires its selected drafter")
    if door and recipe.include_drafter != (door.verify_tokens > 1):
        raise ValueError("Memra drafter selection must agree with verification width")
    if recipe.include_drafter and not model.block_draft:
        check_mtp_rates(recipe.drafter_dense_k, recipe.drafter_expert_k)
    if not recipe.offload_engram_nvme or not recipe.offload_embed_host:
        raise ValueError("Memra uses mapped NG8 and F32 host embeddings")


def check_banks(gu, down):
    for layer in gu:
        for bank in (gu[layer], down[layer]):
            if len(set(bank)) != 1 or bank[0] not in MATRIX_RATES:
                raise ValueError(f"Memra requires uniform supported projection rates at layer {layer}")


def blas_workspace(door: DoorSpec) -> int:
    # cudarc 0.19.8 cuBLASLt: 4 MiB before SM90, 32 MiB thereafter.
    return (4 if door.arch == "sm_89" else 32) * 2**20


def indexer_bytes(rows: int) -> tuple[int, int]:
    """Raw Q8 and pooled F32 device mirrors per QSA layer after `rows` appends."""
    if type(rows) is not int or not 0 <= rows <= MAX_CAPACITY:
        raise ValueError("invalid indexer row count")
    if not rows:
        return 0, 0
    raw = max(64, 1 << (rows - 1).bit_length()) * 4 * 34
    complete = rows // 4
    pooled = max(1024, 1 << (complete - 1).bit_length()) * 128 * 4 if complete > 512 else 0
    return raw, pooled


def state_layout(door: DoorSpec, model: ModelSpec, include_drafter: bool) -> dict:
    """Per-sequence components, with a full-capacity projection for lazy mirrors."""
    capacity, width = door.context_tokens, door.verify_tokens
    max_tokens = capacity - (width - 1) - 4
    block = model.block_draft if include_drafter else None
    mtp = include_drafter and not block
    raw, pooled = indexer_bytes(capacity)
    target = RECURRENT + 10 * capacity * QSA_ROW
    draft = capacity * QSA_ROW if mtp else 0
    block_kv = block.kv_bytes(door) // door.max_concurrent_seqs if block else 0
    ring = rollback = taps = 0
    prefix = False
    if include_drafter:
        prefix = bool(block.rollback_bytes_per_prefix) if block else door.mtp_prefix_rollback
        # Worst legal prompt at this capacity leaves at least one output row.
        requested = 2 * min(CHUNK, max_tokens - 1) if block else 4 * CHUNK
        ring = max(width + 2, min(capacity, requested))
        r = _qwen4_rollback(prefix, ring)
        rollback = (r["rollback_fixed_bytes"] + width * r["rollback_bytes_per_row"]
                    + (width - 1) * r["rollback_bytes_per_prefix"])
        if block_kv:
            taps = CHUNK * len(model.drafter_reads_layers) * model.hidden_size * 4
    return dict(capacity=capacity, max_prompt_plus_output=max_tokens,
                initial_target_bytes=target, initial_mtp_bytes=draft, raw_indexer_bytes=10 * raw,
                pooled_indexer_bytes=10 * pooled, mtp_indexer_bytes=raw + pooled if mtp else 0,
                block_kv_bytes=block_kv, rollback_bytes=rollback, ring_rows=ring,
                tap_bytes=taps, prefix_only=prefix)
