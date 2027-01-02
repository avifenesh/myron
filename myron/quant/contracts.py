from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import isfinite
import re
from typing import Dict, List, Optional, Tuple


def pair_bpw(k_gu: float, k_d: float) -> float:
    return (2.0 * float(k_gu) + float(k_d)) / 3.0


@dataclass(frozen=True)
class DoorSpec:
    """Physical hardware + deployment SLO door the model must shrink to pass through."""

    id: str
    name: str
    arch: str
    tp_ranks: int
    usable_vram_gib_per_rank: float
    safety_headroom_gib_per_rank: float
    host_ram_offload_gib: float
    nvme_mmap_allowed: bool
    bw_gbs_per_rank: float
    measured_stream_eff: float
    allreduce_us_per_layer: float
    launch_overhead_us_per_k_bucket: float
    context_tokens: int
    max_concurrent_seqs: int
    kv_pool_gib_per_rank: Optional[float]
    verify_tokens: int
    max_kl_nats: float
    allowed_schemes: Tuple[str, ...]
    expert_granularity: str = "per_expert"  # "per_expert" (exl3_smoe) or "per_layer_2d" (stock ExLlamaV3 MultiLinear)
    notes: str = ""
    # Some executors expand packed dense weights at load time. The head and
    # routed banks remain packed; checkpoint precision still drives distortion.
    resident_dense_bits: Optional[int] = None
    resident_embedding_bits: int = 16
    mmap_cpu_lookup: bool = False
    unified_memory: bool = False
    # "auto" binds the Qwen4 block-draft factories to their native executor.
    # "generic" keeps the hardware-only layout for hypothetical placements.
    executor: str = "auto"
    mtp_prefix_rollback: bool = False
    resident_limit_gib_per_rank: Optional[float] = None

    def __post_init__(self):
        if self.executor not in ("auto", "generic", "memra"):
            raise ValueError("unknown executor")
        if self.mtp_prefix_rollback and self.executor != "memra":
            raise ValueError("MTP prefix rollback requires Memra")
        if any(type(n) is not int or n < 1 for n in
               (self.context_tokens, self.max_concurrent_seqs, self.verify_tokens, self.tp_ranks)):
            raise ValueError("invalid capacity, sequence count, verification width or rank count")
        if self.resident_dense_bits not in (None, 16, 32) or self.resident_embedding_bits not in (16, 32):
            raise ValueError("unsupported resident precision")
        if self.mmap_cpu_lookup and not self.nvme_mmap_allowed:
            raise ValueError("mapped CPU lookup requested but mmap is disabled")
        if self.unified_memory and self.host_ram_offload_gib:
            raise ValueError("unified memory cannot provide a separate host RAM budget")
        if self.resident_limit_gib_per_rank is not None and (
                isinstance(self.resident_limit_gib_per_rank, bool)
                or not isfinite(self.resident_limit_gib_per_rank) or self.resident_limit_gib_per_rank <= 0):
            raise ValueError("invalid resident memory limit")

    @property
    def max_resident_model_gib_per_rank(self) -> float:
        ceiling = self.usable_vram_gib_per_rank - self.safety_headroom_gib_per_rank
        return min(ceiling, self.resident_limit_gib_per_rank) if self.resident_limit_gib_per_rank is not None else ceiling


@dataclass(frozen=True)
class Constraints:
    """A request can tighten a hardware profile without changing the shared preset."""

    max_resident_gib: Optional[float] = None  # per rank, including cache and scratch
    max_host_gib: Optional[float] = None  # shared across ranks, excluding mapped files
    max_routed_bpw: Optional[float] = None  # code bits, before overhead
    max_decode_bpw: Optional[float] = None  # code bits weighted by expert selections
    max_kl_proxy: Optional[float] = None
    min_est_tok_s: Optional[float] = None
    objective: str = "balanced"
    min_gate_up_k: Optional[float] = None
    min_down_k: Optional[float] = None

    def __post_init__(self):
        if self.objective not in ("balanced", "quality", "speed"):
            raise ValueError("objective must be balanced, quality or speed")
        for key, value in vars(self).items():
            if key == "objective" or value is None:
                continue
            if (type(value) not in (float, int) or not isfinite(value) or value < 0
                    or (not value and key not in {"max_host_gib", "max_kl_proxy"})
                    or (key.endswith("_bpw") and value > 8)
                    or (key in ("min_gate_up_k", "min_down_k") and not 1 <= value <= 8)):
                raise ValueError(f"invalid {key}: {value!r}")

    def bind(self, door: DoorSpec) -> DoorSpec:
        changes = {}
        if self.max_resident_gib is not None:
            changes["resident_limit_gib_per_rank"] = min(self.max_resident_gib, door.max_resident_model_gib_per_rank)
        if self.max_host_gib is not None:
            changes["host_ram_offload_gib"] = min(self.max_host_gib, door.host_ram_offload_gib)
        if self.max_kl_proxy is not None:
            changes["max_kl_nats"] = min(self.max_kl_proxy, door.max_kl_nats)
        return replace(door, **changes) if changes else door


@dataclass(frozen=True)
class BlockDraft:
    """Fixed dense sidecar, one parallel proposal block per verification round."""

    source: str
    precision: str
    block_rows: int  # includes the known anchor
    device_weight_bytes: int
    host_weight_bytes: int
    kv_bytes_per_row: int
    kv_extra_rows: int = 0
    kv_max_rows: Optional[int] = None  # physical cap including scratch rows
    # Reads of state already resident in the target. Count the distinct bytes
    # touched per round, not extra allocations or device-specific rereads.
    target_state_bytes: int = 0
    target_kv_bytes_per_row: int = 0
    target_kv_window: Optional[int] = None
    # Extra rollback storage held by each target sequence during verification.
    rollback_fixed_bytes: int = 0
    rollback_bytes_per_row: int = 0
    # A runtime can keep the last state live and only copy proper prefixes.
    rollback_bytes_per_prefix: int = 0
    executor: str = "generic"

    def __post_init__(self):
        if self.executor not in ("generic", "memra"):
            raise ValueError("unknown block draft executor")
        if self.block_rows < 2 or self.device_weight_bytes <= 0:
            raise ValueError("invalid proposal block or weight size")
        if min(self.host_weight_bytes, self.kv_bytes_per_row, self.kv_extra_rows,
               self.target_state_bytes, self.target_kv_bytes_per_row,
               self.rollback_fixed_bytes, self.rollback_bytes_per_row, self.rollback_bytes_per_prefix) < 0:
            raise ValueError("invalid block draft allocation")
        if self.target_kv_window is not None and self.target_kv_window < 1:
            raise ValueError("invalid target read window")
        if self.kv_max_rows is not None and self.kv_max_rows < self.block_rows:
            raise ValueError("draft KV cap smaller than one block")

    def kv_bytes(self, door: DoorSpec) -> int:
        rows = door.context_tokens + self.kv_extra_rows
        if self.kv_max_rows is not None:
            rows = min(rows, self.kv_max_rows)
        return rows * self.kv_bytes_per_row * door.max_concurrent_seqs

    def target_read_bytes(self, door: DoorSpec) -> int:
        rows = min(door.context_tokens, self.target_kv_window or door.context_tokens)
        return self.target_state_bytes + rows * self.target_kv_bytes_per_row

    def rollback_bytes(self, door: DoorSpec) -> int:
        per_sequence = self.rollback_fixed_bytes + self.rollback_bytes_per_row * door.verify_tokens
        per_sequence += self.rollback_bytes_per_prefix * max(0, door.verify_tokens - 1)
        return per_sequence * door.max_concurrent_seqs


@dataclass(frozen=True)
class BlockAcceptance:
    """Pooled proposal counts for one target, workload and verification width."""

    model: str
    source: str
    precision: str
    target_manifest_sha256: str
    workload_sha256: str
    receipt_sha256: str
    verify_tokens: int
    rounds: int
    drafted: int
    accepted: int

    def __post_init__(self):
        for digest in (self.target_manifest_sha256, self.workload_sha256, self.receipt_sha256):
            if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
                raise ValueError("expected a lowercase SHA-256 in acceptance profile")
        if (any(type(x) is not int for x in (self.verify_tokens, self.rounds, self.drafted, self.accepted))
                or self.rounds < 1 or not 0 <= self.accepted <= self.drafted
                or not self.rounds <= self.drafted <= (self.verify_tokens - 1) * self.rounds):
            raise ValueError("invalid block acceptance counters")

    @property
    def tokens_per_round(self) -> float:
        # A truncated final round can contain fewer proposals than the configured depth.
        return 1.0 + self.accepted / self.rounds


@dataclass(frozen=True)
class ModelSpec:
    """Architecture strata of an LLM / VLM / Sparse-MoE checkpoint."""

    id: str
    name: str
    hf_repo: str
    revision: str
    num_layers: int
    hidden_size: int
    vocab_size: int
    is_moe: bool
    num_routed_experts: int
    top_k_experts: int
    moe_interm_size: int
    routed_proj_count: int  # usually 3 (gate, up, down)
    dense_params_per_layer: int
    wo_a_params_per_layer: int
    embed_params: int
    head_params: int
    norm_gate_params: int
    engram_or_ple_bytes_fp8: int
    vision_bytes_bf16: int
    drafter_layers: int
    drafter_dense_params: int
    drafter_routed_experts: int
    drafter_top_k: int
    drafter_expert_params_each: int
    drafter_reads_layers: Tuple[int, ...]
    kv_bytes_per_token_fp8: int
    lookup_table_mode: str = "nvme_mmap"  # "nvme_mmap" (DeepSeek Engram) or "cpu_ram" (Qwen4 PLE: 0 GPU VRAM on discrete PCIe, full bytes on UMA!)
    # Drafter expert count spans all draft layers. A tied head is resident
    # once, but each draft forward reads it again.
    drafter_shares_head: bool = False
    default_drafter_expert_k: float = 3.0
    # Optional fixed, mixed-precision sidecar; excludes expert banks and shared head.
    drafter_packed_dense_bytes: Optional[int] = None
    block_draft: Optional[BlockDraft] = None
    block_acceptance: Optional[BlockAcceptance] = None
    layer_alpha_gamma: float = 1.0
    moe_layer_ids: tuple[int, ...] | None = None
    use_model_kv_budget: bool = False
    recurrent_state_bytes_fp32: int = 0
    sliding_window: int | None = None
    sliding_kv_bytes_per_token_fp8: int = 0

    def __post_init__(self):
        if type(self.layer_alpha_gamma) not in (int, float) or not 0 <= self.layer_alpha_gamma <= 1:
            raise ValueError("invalid layer sensitivity exponent")
        if self.block_draft and (self.drafter_layers < 1 or self.drafter_routed_experts
                                 or self.drafter_packed_dense_bytes is not None):
            raise ValueError("a dense block drafter must replace the original drafter")
        if self.block_acceptance:
            a, d = self.block_acceptance, self.block_draft
            if (not d or a.model != self.id or a.source != d.source or a.precision != d.precision
                    or a.verify_tokens > d.block_rows):
                raise ValueError("acceptance profile does not match target model or draft configuration")

    @property
    def routed_layer_ids(self) -> tuple[int, ...]:
        if not self.is_moe or self.num_routed_experts <= 0:
            return ()
        return tuple(range(self.num_layers)) if self.moe_layer_ids is None else self.moe_layer_ids

    @property
    def single_expert_params(self) -> int:
        return self.routed_proj_count * self.hidden_size * self.moe_interm_size

    @property
    def total_routed_experts(self) -> int:
        return len(self.routed_layer_ids) * self.num_routed_experts

    @property
    def total_routed_params(self) -> int:
        return self.total_routed_experts * self.single_expert_params


@dataclass
class ExpertLayerStats:
    """Pass-0 calibration statistics for one MoE layer."""

    layer: int
    tokens: int
    counts: List[int]
    out_energy: List[float]
    tshare: List[float]
    decision_share: List[float]  # RTAQ: routing mass on </think>, parallel tool_call, and close-margin tokens


@dataclass
class CandidateRecipe:
    """A complete multi-stratum quantization + placement recipe."""

    name: str
    scheme: str  # e.g. "exl3", "nvfp4_f8f4", "nvfp4_w4a16", "oq4e"
    routed_target_bpw: float
    decode_bpw_cap: float
    allowed_k_grid: Tuple[float, ...]
    dense_k: float
    wo_a_k: float
    head_k: float  # EXL3 code bits for a packed head; 16 for a dense control
    drafter_dense_k: float
    drafter_expert_k: float
    super_expert_energy_share: float
    super_expert_min_k: float
    rtaq_top_fraction: float
    rtaq_min_k: float
    drafter_Tap_min_k: float
    k_bucket_penalty: float
    offload_engram_nvme: bool = True
    offload_embed_host: bool = False
    drop_vision_tower: bool = True
    include_drafter: bool = True
    alpha_temper_gamma: Optional[float] = None
    max_layer_bpw_drop: Optional[float] = None
    allowed_2d_pairs: Optional[Tuple[Tuple[float, float], ...]] = None
    encoder_sauce: str = "stock"  # "stock" or "swiglu_2hess_gptaq"
    per_layer_k: Optional[Dict[int, List[float]]] = None
    per_layer_k_down: Optional[Dict[int, List[float]]] = None
    min_gate_up_k: Optional[float] = None
    min_down_k: Optional[float] = None


@dataclass
class ByteAndSpeedLedger:
    """Exact Tier-0 per-rank memory and speculative-verify roofline readout."""

    recipe_name: str
    feasible: bool
    prune_reasons: List[str]
    routed_gib_per_rank: float
    dense_gib_per_rank: float
    head_embed_gib_per_rank: float
    drafter_gib_per_rank: float
    kv_gib_per_rank: float
    runtime_scratch_gib_per_rank: float
    total_resident_gib_per_rank: float
    headroom_gib_per_rank: float
    nvme_mmap_gib: float
    host_pinned_gib: float
    effective_routed_bpw: float
    usage_weighted_bpw: float
    mean_distinct_k_per_layer: float
    unique_experts_per_verify_step: float
    est_decode_m1_ms: float
    est_verify_step_ms: float
    est_tok_s_with_spec: float
    est_kl_proxy: float
    pareto_optimal: bool = False
    est_tokens_per_round: float = 1.0
    execution_layout: Optional[dict] = None
    budget_remaining_gib_per_rank: float = 0.0
    routed_code_bpw: Optional[float] = None
    decode_code_bpw: Optional[float] = None


@dataclass
class KillTestVerdict:
    test_id: str
    name: str
    passed: bool
    metric_name: str
    measured_value: float
    threshold: float
    action_on_result: str
    details: Dict[str, float] = field(default_factory=dict)
