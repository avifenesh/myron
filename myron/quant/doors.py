from __future__ import annotations

from dataclasses import replace
from typing import Dict

from .contracts import BlockDraft, DoorSpec, ModelSpec


# Memra spec_arm_ring, 128-token prefill chunks. Reserve the full 256-row
# residual ring even for short prompts. All histories and snapshots are F32.
def _qwen4_rollback(prefix_only: bool, ring_rows: int = 256) -> Dict[str, int]:
    recurrent = 4 * 30 * 32 * 128 * 128
    # Every input still needs QKV, the PLE streams and one u32 token.
    row = 4 * (30 * 8192 + 4 * 2048 + 1)
    return {
        "rollback_fixed_bytes": 4 * (30 * 3 * 8192 + (9 + ring_rows) * 4 * 2048),
        "rollback_bytes_per_row": row if prefix_only else row + recurrent,
        "rollback_bytes_per_prefix": recurrent if prefix_only else 0,
    }


def qwen4_dflash2(precision: str = "q4", *, ring: bool = True, prefix_rollback: bool = False) -> ModelSpec:
    """Qwen4 with the causal RadixArk export in Memra's single-GPU layout."""
    # Census of 81 tensors. Only the 2D projections use the draft weight codec;
    # norms and convolution bases expand to F32, both BF16 codebooks stay on host.
    proj, ffn, scalar = 79_167_488, 188_743_680, 107_776
    bits = {"q4": (4.5, 4.5), "q8": (8.5, 8.5), "mixed": (16, 8.5), "bf16": (16, 16)}
    p, f = bits[precision]
    block, window = 8, 2048
    draft = BlockDraft(
        source="RadixArk/Qwen4-35B-A3B-Dflash2@162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
        precision=precision, block_rows=block, executor="memra",
        device_weight_bytes=int((proj * p + ffn * f) / 8) + scalar * 4,
        host_weight_bytes=2 * 248_320 * 256 * 2,
        kv_bytes_per_row=5 * 2 * 2 * 128 * 4, kv_extra_rows=block,
        kv_max_rows=2 * (window + block) + block if ring else None,
        **_qwen4_rollback(prefix_rollback),
    )
    return replace(MODELS["qwen4-35b-a3b"], block_draft=draft, drafter_layers=5,
                   drafter_dense_params=proj + ffn + scalar, drafter_packed_dense_bytes=None,
                   drafter_routed_experts=0, drafter_top_k=0, drafter_expert_params_each=0,
                   drafter_reads_layers=(19, 23, 27, 31, 35))


def qwen4_tether(*, prefix_rollback: bool = False) -> ModelSpec:
    """Memra v4: BF16 projections, F32 norms/gates and target Q8_0 KV."""
    # 143 tensors: matrices, expanded scalars and two host selector tables.
    matrices, scalars = 393_019_392, 270_368
    draft = BlockDraft(
        source="Avifenesh/Qwen4-35B-A3B-Tether@c394ae253056d411d9d504c40720f21747ad2074",
        precision="bf16", block_rows=9, executor="memra",  # known bonus + all eight learned slots
        device_weight_bytes=2 * matrices + 4 * (scalars + 2048 + 128),
        host_weight_bytes=2 * 248_320 * 256 * 2, kv_bytes_per_row=0,
        # Five recurrent matrices and the anchor's four residual streams.
        target_state_bytes=(5 * 32 * 128 * 128 + 4 * 2048) * 4,
        target_kv_bytes_per_row=5 * 2 * 2 * (256 // 32) * 34,
        target_kv_window=1024,
        **_qwen4_rollback(prefix_rollback),
    )
    return replace(MODELS["qwen4-35b-a3b"], block_draft=draft, drafter_layers=5,
                   drafter_dense_params=matrices + scalars, drafter_packed_dense_bytes=None,
                   drafter_routed_experts=0, drafter_top_k=0, drafter_expert_params_each=0,
                   drafter_reads_layers=(10, 11, 18, 19, 26, 27, 34, 35, 38, 39))


DOORS: Dict[str, DoorSpec] = {
    "2x-spark-1m": DoorSpec(
        id="2x-spark-1m",
        name="2× NVIDIA DGX Spark (GB10 · 256 GB UMA · TP=2 · 1M Context)",
        arch="sm_121",
        tp_ranks=2,
        usable_vram_gib_per_rank=105.72,
        safety_headroom_gib_per_rank=2.5,
        host_ram_offload_gib=0.0,  # unified memory: host RAM == GPU RAM
        unified_memory=True,
        nvme_mmap_allowed=True,
        bw_gbs_per_rank=273.0,
        measured_stream_eff=0.82,
        allreduce_us_per_layer=24.6,
        launch_overhead_us_per_k_bucket=16.0,
        context_tokens=1_048_576,
        max_concurrent_seqs=8,
        kv_pool_gib_per_rank=2.0625,
        verify_tokens=6,
        max_kl_nats=0.032,
        allowed_schemes=("exl3", "nvfp4_f8f4"),
        notes="Primary DeepSeek-V4.1-Flash-1214 serving target with packed 46KB KV stride and DSpark k=5.",
    ),
    "4x-pro6000-tp4": DoorSpec(
        id="4x-pro6000-tp4",
        name="4× RTX PRO 6000 Blackwell Max-Q (382 GiB VRAM + 1 TB RAM · TP=4)",
        arch="sm_120",
        tp_ranks=4,
        usable_vram_gib_per_rank=94.5,
        safety_headroom_gib_per_rank=3.0,
        host_ram_offload_gib=750.0,
        nvme_mmap_allowed=True,
        bw_gbs_per_rank=1580.0,
        measured_stream_eff=0.84,
        allreduce_us_per_layer=18.0,
        launch_overhead_us_per_k_bucket=11.0,
        context_tokens=262_144,
        max_concurrent_seqs=8,
        kv_pool_gib_per_rank=None,
        verify_tokens=6,
        max_kl_nats=0.030,
        allowed_schemes=("native_mxfp4_fp8", "nvfp4_f8f4", "nvfp4_w4a16", "exl3"),
        notes="Runs native 307 GB V4.1 body in VRAM (~77 GiB/rank) with 203 GB Engram in 1 TB host RAM.",
    ),
    "2x-pro6000": DoorSpec(
        id="2x-pro6000",
        name="2× RTX PRO 6000 Blackwell (191 GiB VRAM + Host RAM · TP=2)",
        arch="sm_120",
        tp_ranks=2,
        usable_vram_gib_per_rank=94.5,
        safety_headroom_gib_per_rank=2.5,
        host_ram_offload_gib=256.0,
        nvme_mmap_allowed=True,
        bw_gbs_per_rank=1580.0,
        measured_stream_eff=0.84,
        allreduce_us_per_layer=16.0,
        launch_overhead_us_per_k_bucket=11.0,
        context_tokens=262_144,
        max_concurrent_seqs=4,
        kv_pool_gib_per_rank=2.2,
        verify_tokens=6,
        max_kl_nats=0.035,
        allowed_schemes=("exl3", "nvfp4_f8f4"),
        notes="Tighter 92 GiB/rank budget than 2× Spark; benefits from pinned-host embeddings + ~2.55 bpw EXL3.",
    ),
    "rtx4090-24g": DoorSpec(
        id="rtx4090-24g",
        name="1× NVIDIA RTX 4090 (24 GB Ada · SM89) + 64 GB Host RAM",
        arch="sm_89",
        tp_ranks=1,
        usable_vram_gib_per_rank=22.10,
        safety_headroom_gib_per_rank=1.70,
        host_ram_offload_gib=48.0,
        nvme_mmap_allowed=True,
        bw_gbs_per_rank=880.0,
        measured_stream_eff=0.84,
        allreduce_us_per_layer=0.0,
        launch_overhead_us_per_k_bucket=10.0,
        context_tokens=65_536,
        max_concurrent_seqs=2,
        kv_pool_gib_per_rank=1.25,
        verify_tokens=1,
        max_kl_nats=0.025,
        allowed_schemes=("exl3",),
        expert_granularity="per_layer_2d",
        notes="Ada SM89 has no native FP4 Tensor Cores; stock ExLlamaV3 BC_BlockSparseMLP requires uniform K_gu(l) and uniform K_down(l) within each layer (K_down(l) != K_gu(l) supported at full fused speed). CPU-resident PLE uses 0 GPU VRAM.",
    ),
    "rtx5090-32g": DoorSpec(
        id="rtx5090-32g",
        name="1× NVIDIA GeForce RTX 5090 (32 GB GDDR7 · 1,792 GB/s · SM120) + 64 GB Host RAM",
        arch="sm_120",
        tp_ranks=1,
        usable_vram_gib_per_rank=30.20,
        safety_headroom_gib_per_rank=2.20,
        host_ram_offload_gib=64.0,
        nvme_mmap_allowed=True,
        bw_gbs_per_rank=1792.0,
        measured_stream_eff=0.84,
        allreduce_us_per_layer=0.0,
        launch_overhead_us_per_k_bucket=8.0,
        context_tokens=131_072,
        max_concurrent_seqs=2,
        kv_pool_gib_per_rank=2.50,
        verify_tokens=4,
        max_kl_nats=0.020,
        allowed_schemes=("exl3", "nvfp4_w4a16", "nvfp4_f8f4"),
        expert_granularity="per_layer_2d",
        notes="Desktop target. The 32 GB Qwen4 checkpoint allocated 26.01 GiB with a 64K cache on a capped RTX PRO 6000. Validate the larger planned cache on the deployment GPU.",
    ),
    "1x-spark-128g": DoorSpec(
        id="1x-spark-128g",
        name="1× NVIDIA DGX Spark (GB10 · 128 GB UMA · 273 GB/s · SM121 · 1M Context)",
        arch="sm_121",
        tp_ranks=1,
        usable_vram_gib_per_rank=112.0,
        safety_headroom_gib_per_rank=8.0,
        host_ram_offload_gib=0.0,  # unified memory: CPU-resident PLE shares the 121 GiB UMA pool!
        unified_memory=True,
        nvme_mmap_allowed=True,
        bw_gbs_per_rank=273.0,
        measured_stream_eff=0.83,
        allreduce_us_per_layer=0.0,
        launch_overhead_us_per_k_bucket=12.0,
        context_tokens=1_048_576,
        max_concurrent_seqs=4,
        kv_pool_gib_per_rank=16.0,  # 1M tokens across Qwen4's 10 QSA KV layers in FP16 + GDN states
        verify_tokens=4,
        max_kl_nats=0.018,
        allowed_schemes=("exl3", "nvfp4_w4a16", "nvfp4_f8f4"),
        expert_granularity="per_layer_2d",
        notes="Single 128 GB DGX Spark: PLE (20.8 GB ng8), EXL3 weights (~28 GiB), MTP drafter, and 1M-token KV pool (~16 GiB) co-reside in unified LPDDR5x with >50 GiB free, streaming 35% fewer active bytes/step than FP8.",
    ),
    "rtx5090-24g": DoorSpec(
        id="rtx5090-24g",
        name="1× RTX 5090 Laptop 24 GB Blackwell + 64 GB Host RAM (SM120)",
        arch="sm_120",
        tp_ranks=1,
        usable_vram_gib_per_rank=22.4,
        safety_headroom_gib_per_rank=1.5,
        host_ram_offload_gib=48.0,
        nvme_mmap_allowed=True,
        bw_gbs_per_rank=896.0,
        measured_stream_eff=0.85,
        allreduce_us_per_layer=0.0,
        launch_overhead_us_per_k_bucket=9.0,
        context_tokens=65_536,
        max_concurrent_seqs=2,
        kv_pool_gib_per_rank=1.25,
        verify_tokens=1,
        max_kl_nats=0.025,
        allowed_schemes=("exl3", "nvfp4_w4a16", "nvfp4_f8f4"),
        expert_granularity="per_layer_2d",
        notes="24 GB mobile SM120 target for 27B–35B dense/MoE models.",
    ),
    "m5pro-64g-256k": DoorSpec(
        id="m5pro-64g-256k",
        unified_memory=True,
        name="Apple Mac mini M5 Pro (64 GB UMA · 58.5 GiB Cap · 256K)",
        arch="metal4",
        tp_ranks=1,
        usable_vram_gib_per_rank=58.5,
        safety_headroom_gib_per_rank=2.5,
        host_ram_offload_gib=0.0,
        nvme_mmap_allowed=True,
        bw_gbs_per_rank=276.0,
        measured_stream_eff=0.81,
        allreduce_us_per_layer=0.0,
        launch_overhead_us_per_k_bucket=20.0,
        context_tokens=262_144,
        max_concurrent_seqs=3,
        kv_pool_gib_per_rank=None,
        verify_tokens=8,
        max_kl_nats=0.025,
        allowed_schemes=("oq4e", "oq6e", "mlx8"),
        notes="Check existing MLX affine tensor storage. KV and scratch are estimates; no EXL3 search.",
    ),
}

MODELS: Dict[str, ModelSpec] = {
    "inkling2-small": ModelSpec(
        id="inkling2-small",
        name="Inkling-2-Small (594B MoE, 17B active)",
        hf_repo="thinkingmachines/Inkling-2-Small",
        revision="885d78bfca61a7e9a498e33cfa7ad35850533b8c",
        num_layers=48,
        hidden_size=4608,
        vocab_size=201024,
        is_moe=True,
        num_routed_experts=384,
        top_k_experts=8,
        moe_interm_size=2304,
        routed_proj_count=3,
        dense_params_per_layer=4608 * (3 * 6144 + 2 * 1024 + 768 + 48),
        wo_a_params_per_layer=0,
        embed_params=4608 * 201024,
        head_params=4608 * 201024,
        norm_gate_params=90_000_000,
        engram_or_ple_bytes_fp8=0,
        vision_bytes_bf16=2 * 327_693_312,
        # The optional MTP sidecar isn't part of the released text backbone.
        drafter_layers=0,
        drafter_dense_params=0,
        drafter_routed_experts=0,
        drafter_top_k=0,
        drafter_expert_params_each=0,
        drafter_reads_layers=(),
        kv_bytes_per_token_fp8=48 * 2 * 8 * 128,  # upper bound before sliding-window eviction
    ),
    "dsv41-flash-1214": ModelSpec(
        id="dsv41-flash-1214",
        name="DeepSeek-V4.1-Flash-1214 (552B MoE + 203 GB Engram + DSpark)",
        hf_repo="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        revision="8108c1f477ea07125394e8be834696f6f9b13cfe",
        num_layers=40,
        hidden_size=5120,
        vocab_size=129_280,
        is_moe=True,
        num_routed_experts=384,
        top_k_experts=6,
        moe_interm_size=2304,
        routed_proj_count=3,
        dense_params_per_layer=295_000_000,
        wo_a_params_per_layer=33_554_432,
        embed_params=661_913_600,
        head_params=661_913_600,
        norm_gate_params=48_000_000,
        engram_or_ple_bytes_fp8=203_080_000_000,
        vision_bytes_bf16=1_850_000_000,
        drafter_layers=3,
        drafter_dense_params=980_000_000,
        drafter_routed_experts=384,
        drafter_top_k=3,
        drafter_expert_params_each=3 * 5120 * 2304,
        drafter_reads_layers=(37, 38, 39),
        kv_bytes_per_token_fp8=4096,
    ),
    "qwen4-35b-a3b": ModelSpec(
        id="qwen4-35b-a3b",
        name="Qwen4-35B-A3B (256-Expert MoE + QSA + GDN + 20.5B PLE)",
        hf_repo="Qwen/Qwen4-35B-A3B",
        revision="c93e56b88723044caa5fb44d752795e41f7a0cc8",
        num_layers=40,
        hidden_size=2048,
        vocab_size=248_320,
        is_moe=True,
        num_routed_experts=256,
        top_k_experts=8,
        moe_interm_size=512,
        routed_proj_count=3,
        # Mean across the 30 GDN and 10 QSA layers. Only the 260 packed
        # projections scale with dense_k; routers, mixers and norms stay fixed.
        dense_params_per_layer=1_418_199_040 // 40,
        wo_a_params_per_layer=0,
        embed_params=508_559_360,
        head_params=508_559_360,
        norm_gate_params=390_034_560,
        engram_or_ple_bytes_fp8=20_800_491_544,  # ng8 ngram_embedding.safetensors
        vision_bytes_bf16=2 * 446_571_248,
        drafter_layers=1,
        # mtp4: 6/8-bit projections plus FP16/BF16 norms, mixers and router.
        # The routed weights are resident together but only eight are read per proposal.
        drafter_dense_params=53_318_400,
        drafter_routed_experts=256,
        drafter_top_k=8,
        drafter_expert_params_each=3 * 2048 * 512,
        drafter_shares_head=True,
        default_drafter_expert_k=4.0,
        drafter_packed_dense_bytes=64_511_784,
        drafter_reads_layers=(39,),
        kv_bytes_per_token_fp8=13_520,
        lookup_table_mode="cpu_ram",
        # Fixed across all candidate budgets, including speed-oriented seeds.
        layer_alpha_gamma=0.22,
    ),
}
