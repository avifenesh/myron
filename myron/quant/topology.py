"""Header-only checkpoint topology discovery and role-based quantization planning.

Reads `.safetensors` headers (8-byte length prefix + JSON metadata, zero tensor bytes),
`*.safetensors.index.json`, `config.json` / `params.json`, or live `torch.nn.Module`
instances to build a normalized `ModelTopology` across dense, Sparse-MoE, hybrid
(GDN/GDP/Mamba + attention), MLA/Sparse-DSA, MTP, and VLM checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from math import ceil, prod
from pathlib import Path
from typing import Any

from .contracts import DoorSpec, ModelSpec
from .doors import DOORS
from .ledger import GIB, SINGLE_RANK_SCRATCH_GIB

TENSOR_ROLES: tuple[str, ...] = (
    "embedding",
    "engram_or_ple",
    "lm_head",
    "full_attn",
    "sliding_attn",
    "mla_or_dsa_attn",
    "linear_recurrent",
    "moe_router",
    "moe_latent",
    "routed_expert",
    "shared_expert",
    "dense_ffn",
    "vision_tower",
    "audio_tower",
    "mtp",
    "control_or_norm",
)

_DTYPE_BYTES: dict[str, int] = {
    "F64": 8,
    "I64": 8,
    "U64": 8,
    "F32": 4,
    "I32": 4,
    "U32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}

_TORCH_DTYPE_TO_ST: dict[str, str] = {
    "torch.float64": "F64",
    "torch.int64": "I64",
    "torch.uint64": "U64",
    "torch.float32": "F32",
    "torch.int32": "I32",
    "torch.uint32": "U32",
    "torch.float16": "F16",
    "torch.bfloat16": "BF16",
    "torch.int16": "I16",
    "torch.uint16": "U16",
    "torch.float8_e4m3fn": "F8_E4M3",
    "torch.float8_e5m2": "F8_E5M2",
    "torch.int8": "I8",
    "torch.uint8": "U8",
    "torch.bool": "BOOL",
}

# Effective bits per parameter including block scales / sparse metadata for planning.
PRECISION_EFFECTIVE_BPW: dict[str, float] = {
    "fp32": 32.0,
    "bf16": 16.0,
    "fp16": 16.0,
    "bf12": 12.25,
    "mxfp8": 8.25,
    "fp8": 8.125,
    "w8": 8.125,
    "oq6e": 6.50,
    "nvfp4": 4.50,
    "int4_g64": 4.50,
    "mxfp4": 4.25,
    "int4_g128": 4.25,
    "exl3_4bpw": 4.15,
    "drop": 0.0,
}

_LAYER_KEY_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.(.+)$")
_SPLIT_EXPERT_RE = re.compile(r"(?:^|\.)experts\.(\d+)\.([^.]+)(?:\.|$)")
_FUSED_EXPERT_RE = re.compile(r"(?:^|\.)experts\.(gate_up_proj|down_proj|gate_proj|up_proj|w1|w2|w3|fc1|fc2)(?:\.|$)")

_VISION_MARKERS = (
    "visual.",
    "vision_tower.",
    "vision_model.",
    "vision_encoder.",
    "multi_modal_projector.",
    "vision_language_adapter.",
    "patch_merger.",
    "mm_projector.",
    "image_newline",
)
_AUDIO_MARKERS = (
    "audio_tower.",
    "audio_encoder.",
    "audio_projector.",
    "speech_encoder.",
)
_MTP_MARKERS = (
    "mtp.",
    "mtp_layers.",
    "drafter.",
    "nextn.",
)
_PLE_MARKERS = (
    "ple_embedding",
    "ngram_embedding",
    "engram",
    "per_layer_embeddings",
)
_RECURRENT_CONTROL_SUFFIXES = (
    "in_proj_ba",
    "in_proj_a",
    "in_proj_b",
    "w_beta",
    "w_decay",
    "A_log",
    "dt_bias",
    "conv1d",
)


@dataclass(frozen=True)
class TensorRecord:
    """Header metadata for one checkpoint tensor."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int
    role: str
    layer_idx: int | None = None

    @property
    def numel(self) -> int:
        return int(prod(self.shape)) if self.shape else 1


@dataclass(frozen=True)
class RoleQuantPolicy:
    """Target storage precision for each canonical tensor role."""

    name: str = "balanced-mxfp8"
    embedding: str = "bf12"
    engram_or_ple: str = "fp8"
    lm_head: str = "bf12"
    full_attn: str = "bf12"
    sliding_attn: str = "bf12"
    mla_or_dsa_attn: str = "bf12"
    linear_recurrent: str = "mxfp8"
    moe_router: str = "bf16"
    moe_latent: str = "bf12"
    routed_expert: str = "mxfp4"
    shared_expert: str = "mxfp8"
    dense_ffn: str = "mxfp8"
    vision_tower: str = "bf16"
    audio_tower: str = "bf16"
    mtp: str = "mxfp8"
    control_or_norm: str = "bf16"

    def __post_init__(self) -> None:
        for role in TENSOR_ROLES:
            prec = getattr(self, role)
            if prec not in PRECISION_EFFECTIVE_BPW:
                raise ValueError(f"Unsupported precision {prec!r} for role {role!r}")
        if self.control_or_norm not in ("bf16", "fp16", "fp32"):
            raise ValueError("control_or_norm must stay lossless (bf16, fp16, or fp32)")

    def precision_for_role(self, role: str) -> str:
        if role not in TENSOR_ROLES:
            raise KeyError(f"Unknown tensor role {role!r}")
        return str(getattr(self, role))

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, **{r: getattr(self, r) for r in TENSOR_ROLES}}


ROLE_POLICY_PRESETS: dict[str, RoleQuantPolicy] = {
    "balanced-mxfp8": RoleQuantPolicy(name="balanced-mxfp8"),
    "nvfp4-blackwell": RoleQuantPolicy(
        name="nvfp4-blackwell",
        embedding="bf12",
        lm_head="bf12",
        full_attn="mxfp8",
        sliding_attn="mxfp8",
        mla_or_dsa_attn="mxfp8",
        linear_recurrent="mxfp8",
        moe_latent="bf12",
        routed_expert="nvfp4",
        shared_expert="nvfp4",
        dense_ffn="nvfp4",
        mtp="mxfp8",
    ),
    "mlx-q4": RoleQuantPolicy(
        name="mlx-q4",
        embedding="int4_g64",
        lm_head="w8",
        full_attn="int4_g64",
        sliding_attn="int4_g64",
        mla_or_dsa_attn="w8",
        linear_recurrent="w8",
        moe_latent="w8",
        routed_expert="int4_g64",
        shared_expert="int4_g64",
        dense_ffn="int4_g64",
        mtp="int4_g64",
    ),
    "w8-lossless-head": RoleQuantPolicy(
        name="w8-lossless-head",
        embedding="bf16",
        lm_head="bf16",
        full_attn="mxfp8",
        sliding_attn="mxfp8",
        mla_or_dsa_attn="mxfp8",
        linear_recurrent="mxfp8",
        moe_latent="bf16",
        routed_expert="mxfp8",
        shared_expert="mxfp8",
        dense_ffn="mxfp8",
        mtp="mxfp8",
    ),
    "lossless-bf16": RoleQuantPolicy(
        name="lossless-bf16",
        embedding="bf16",
        engram_or_ple="bf16",
        lm_head="bf16",
        full_attn="bf16",
        sliding_attn="bf16",
        mla_or_dsa_attn="bf16",
        linear_recurrent="bf16",
        moe_router="bf16",
        moe_latent="bf16",
        routed_expert="bf16",
        shared_expert="bf16",
        dense_ffn="bf16",
        vision_tower="bf16",
        audio_tower="bf16",
        mtp="bf16",
        control_or_norm="bf16",
    ),
    "lossless-fp32": RoleQuantPolicy(
        name="lossless-fp32",
        embedding="fp32",
        engram_or_ple="fp32",
        lm_head="fp32",
        full_attn="fp32",
        sliding_attn="fp32",
        mla_or_dsa_attn="fp32",
        linear_recurrent="fp32",
        moe_router="fp32",
        moe_latent="fp32",
        routed_expert="fp32",
        shared_expert="fp32",
        dense_ffn="fp32",
        vision_tower="fp32",
        audio_tower="fp32",
        mtp="fp32",
        control_or_norm="fp32",
    ),
}


def resolve_role_policy(policy: str | RoleQuantPolicy) -> RoleQuantPolicy:
    if isinstance(policy, RoleQuantPolicy):
        return policy
    if policy not in ROLE_POLICY_PRESETS:
        raise ValueError(f"Unknown role policy {policy!r}; choose from {', '.join(sorted(ROLE_POLICY_PRESETS))}")
    return ROLE_POLICY_PRESETS[policy]


@dataclass(frozen=True)
class ModelTopology:
    """Normalized structural representation of any causal LM / MoE / hybrid / VLM checkpoint."""

    model_id: str
    source: str
    inspection_mode: str  # "safetensors_headers", "config_only", or "live_module"
    model_type: str
    architectures: tuple[str, ...]
    num_layers: int
    hidden_size: int
    vocab_size: int
    intermediate_size: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    rope_theta: float
    rms_norm_eps: float
    tie_word_embeddings: bool
    is_moe: bool
    expert_layout: str  # "none", "split_2d", or "fused_3d"
    num_routed_experts: int
    top_k_experts: int
    moe_interm_size: int
    routed_proj_count: int
    moe_layer_ids: tuple[int, ...]
    layer_types: tuple[str, ...]
    kv_lora_rank: int
    qk_rope_head_dim: int
    sliding_window: int | None
    kv_bytes_per_token_fp8: int
    kv_bytes_per_token_bf16: int
    recurrent_state_bytes_fp32: int
    has_vision: bool
    has_audio: bool
    has_mtp: bool
    mtp_layers: int
    tensor_count: int
    total_params: int
    total_bytes: int
    role_params: dict[str, int]
    role_bytes: dict[str, int]
    wo_a_params_per_layer: int
    dense_params_per_layer: int
    header_sha256: str = ""
    eos_token_id: int | None = None
    tensors: tuple[TensorRecord, ...] = field(default=(), repr=False)

    def to_dict(self, *, include_tensors: bool = False) -> dict[str, Any]:
        payload = asdict(self)
        if not include_tensors:
            payload.pop("tensors", None)
        return payload

    def kv_and_state_bytes_per_sequence(self, context_tokens: int, *, kv_dtype_bytes: int = 1) -> int:
        """Exact per-sequence KV + recurrent state bytes, capping `sliding_attn` layers at `sliding_window`."""
        total = self.recurrent_state_bytes_fp32
        std_elems = 2 * self.num_kv_heads * self.head_dim
        mla_elems = (self.kv_lora_rank + self.qk_rope_head_dim) if self.kv_lora_rank > 0 else std_elems
        swa_tokens = min(context_tokens, self.sliding_window) if self.sliding_window else context_tokens
        for lt in self.layer_types:
            if lt == "full_attn":
                total += context_tokens * std_elems * kv_dtype_bytes
            elif lt == "sliding_attn":
                total += swa_tokens * std_elems * kv_dtype_bytes
            elif lt == "mla_attn":
                total += context_tokens * mla_elems * kv_dtype_bytes
        return total

    def to_model_spec(
        self,
        *,
        model_id: str | None = None,
        name: str | None = None,
        hf_repo: str | None = None,
        revision: str = "local",
    ) -> ModelSpec:
        """Convert discovered topology into a `ModelSpec` for `evaluate_recipe` and `RecursiveQuantSolver`."""
        mid = model_id or self.model_id
        embed_params = self.role_params.get("embedding", 0) or (self.vocab_size * self.hidden_size)
        if self.tie_word_embeddings:
            head_params = 0
        elif self.role_params.get("lm_head", 0) > 0:
            head_params = self.role_params["lm_head"]
        else:
            head_params = self.vocab_size * self.hidden_size

        norm_gate_params = self.role_params.get("control_or_norm", 0) + self.role_params.get("moe_router", 0)
        ple_bytes_fp8 = self.role_params.get("engram_or_ple", 0)
        vision_bf16 = self.role_bytes.get("vision_tower", 0) + self.role_bytes.get("audio_tower", 0)

        mtp_params = self.role_params.get("mtp", 0)
        drafter_layers = self.mtp_layers if mtp_params > 0 else 0
        drafter_reads = (self.num_layers - 1,) if drafter_layers > 0 and self.num_layers > 0 else ()
        sliding_layers = sum(1 for lt in self.layer_types if lt == "sliding_attn")
        sliding_kv_bp_tok = sliding_layers * 2 * self.num_kv_heads * self.head_dim
        moe_lids = self.moe_layer_ids if (self.is_moe and 0 < len(self.moe_layer_ids) < self.num_layers) else None

        return ModelSpec(
            id=mid,
            name=name or f"{mid} ({'MoE' if self.is_moe else 'Dense'}, {self.num_layers}L, d={self.hidden_size})",
            hf_repo=hf_repo or self.source,
            revision=revision,
            num_layers=self.num_layers,
            hidden_size=self.hidden_size,
            vocab_size=self.vocab_size,
            is_moe=self.is_moe,
            num_routed_experts=self.num_routed_experts if self.is_moe else 0,
            top_k_experts=self.top_k_experts if self.is_moe else 0,
            moe_interm_size=self.moe_interm_size if self.is_moe else 0,
            routed_proj_count=self.routed_proj_count if self.is_moe else 0,
            dense_params_per_layer=self.dense_params_per_layer,
            wo_a_params_per_layer=self.wo_a_params_per_layer,
            embed_params=embed_params,
            head_params=head_params,
            norm_gate_params=norm_gate_params,
            engram_or_ple_bytes_fp8=ple_bytes_fp8,
            vision_bytes_bf16=vision_bf16,
            drafter_layers=drafter_layers,
            drafter_dense_params=mtp_params,
            drafter_routed_experts=0,
            drafter_top_k=0,
            drafter_expert_params_each=0,
            drafter_reads_layers=drafter_reads,
            kv_bytes_per_token_fp8=max(1, self.kv_bytes_per_token_fp8),
            moe_layer_ids=moe_lids,
            use_model_kv_budget=True,
            recurrent_state_bytes_fp32=self.recurrent_state_bytes_fp32,
            sliding_window=self.sliding_window,
            sliding_kv_bytes_per_token_fp8=sliding_kv_bp_tok,
        )


def _read_safetensors_header(path: Path) -> tuple[dict[str, dict[str, Any]], str]:
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors length prefix: {path}")
        n = int.from_bytes(prefix, "little")
        if not 0 < n <= 100_000_000:
            raise ValueError(f"Invalid safetensors header length {n} in {path}")
        raw = f.read(n)
        if len(raw) != n:
            raise ValueError(f"Truncated safetensors header in {path}")
    digest = hashlib.sha256(raw).hexdigest()
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Malformed safetensors JSON header in {path}")  # noqa: TRY004
    parsed.pop("__metadata__", None)
    out: dict[str, dict[str, Any]] = {}
    max_end = 0
    for key, meta in parsed.items():
        if not isinstance(meta, dict):
            raise ValueError(f"Malformed tensor entry {key!r} in {path}")  # noqa: TRY004
        dtype = str(meta.get("dtype", ""))
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        if dtype not in _DTYPE_BYTES or not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
            raise ValueError(f"Invalid dtype/shape for tensor {key!r} in {path}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(x) is not int for x in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
        ):
            raise ValueError(f"Invalid data_offsets for tensor {key!r} in {path}")
        nbytes = offsets[1] - offsets[0]
        expected = _DTYPE_BYTES[dtype] * (int(prod(shape)) if shape else 1)
        if nbytes != expected:
            raise ValueError(f"Byte span {nbytes} != shape bytes {expected} for {key!r} in {path}")
        max_end = max(max_end, offsets[1])
        out[key] = {"dtype": dtype, "shape": tuple(shape), "nbytes": nbytes}
    if 8 + n + max_end > path.stat().st_size:
        raise ValueError(f"Truncated safetensors payload in {path}: expected >= {8 + n + max_end} bytes")
    return out, digest


def _collect_safetensors_headers(root: Path) -> tuple[dict[str, dict[str, Any]], str]:
    if root.is_file() and root.suffix == ".safetensors":
        return _read_safetensors_header(root)

    index_candidates = [
        root / "model.safetensors.index.json",
        root / "consolidated.safetensors.index.json",
        *sorted(root.glob("*.safetensors.index.json")),
    ]
    index_path = next((p for p in index_candidates if p.is_file()), None)
    tensors: dict[str, dict[str, Any]] = {}
    digests: list[str] = []

    if index_path is not None:
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = idx.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid weight_map in {index_path}")
        shard_names = sorted({str(v) for v in weight_map.values()})
        for sname in shard_names:
            if Path(sname).name != sname or "\\" in sname or not sname.endswith(".safetensors"):
                raise ValueError(f"Unsafe shard path {sname!r} in {index_path}")
            shard_entries, digest = _read_safetensors_header(root / sname)
            digests.append(f"{sname}:{digest}")
            for k, entry in shard_entries.items():
                if weight_map.get(k) == sname:
                    tensors[k] = entry
        missing = set(weight_map) - set(tensors)
        if missing:
            raise ValueError(f"Missing {len(missing)} indexed tensors from shard headers in {root}")
    else:
        shards = sorted(root.glob("*.safetensors"))
        for spath in shards:
            shard_entries, digest = _read_safetensors_header(spath)
            digests.append(f"{spath.name}:{digest}")
            for k, entry in shard_entries.items():
                if k in tensors:
                    raise ValueError(f"Duplicate tensor key {k!r} across shards in {root}")
                tensors[k] = entry

    combined_sha = hashlib.sha256("\n".join(digests).encode("utf-8")).hexdigest() if digests else ""
    return tensors, combined_sha


def _unwrap_text_config(raw_cfg: Mapping[str, Any]) -> dict[str, Any]:
    cfg = dict(raw_cfg)
    for sub_key in ("text_config", "llm_config", "language_config", "thinker_config"):
        sub = cfg.get(sub_key)
        if isinstance(sub, Mapping) and sub:
            merged = dict(sub)
            for fallback in ("vocab_size", "tie_word_embeddings", "architectures", "eos_token_id"):
                if fallback not in merged and fallback in cfg:
                    merged[fallback] = cfg[fallback]
            cfg = merged
            if sub_key == "thinker_config" and isinstance(cfg.get("text_config"), Mapping):
                inner = dict(cfg["text_config"])
                for fallback in ("vocab_size", "tie_word_embeddings", "architectures", "eos_token_id"):
                    if fallback not in inner and fallback in cfg:
                        inner[fallback] = cfg[fallback]
                cfg = inner
            break
    return cfg


def _normalize_scale_stem(key: str) -> str:
    for suffix in ("::mxfp8_q", "::mxfp8_scale", "::packed", "::high", "::exceptions"):
        if key.endswith(suffix):
            return key[: -len(suffix)]
    for suffix in (".scales", ".biases", ".qscale_weight"):
        if key.endswith(suffix):
            return key[: -len(suffix)] + ".weight"
    if key.endswith("_scale") and not key.endswith("embed_scale"):
        return key[: -len("_scale")]
    return key


def _is_wo_a_key(rest: str) -> bool:
    return any(
        tok in rest
        for tok in (
            "self_attn.o_proj.",
            "attention.wo.",
            "attn.c_proj.",
            "self_attn.dense.",
            "linear_attn.out_proj.",
        )
    )


def classify_tensor_role(
    key: str,
    *,
    shape: Sequence[int] = (),
    layer_types: Sequence[str] = (),
) -> tuple[str, int | None]:
    """Classify any checkpoint tensor key into `(canonical_role, layer_idx_or_None)`."""
    norm_key = _normalize_scale_stem(key)
    low = norm_key.lower()

    if any(low.startswith(m) or f".{m}" in low for m in _VISION_MARKERS):
        return "vision_tower", None
    if any(low.startswith(m) or f".{m}" in low for m in _AUDIO_MARKERS):
        return "audio_tower", None
    if any(low.startswith(m) or f".{m}" in low for m in _MTP_MARKERS):
        return "mtp", None
    if any(m in low for m in _PLE_MARKERS):
        return "engram_or_ple", None

    m = _LAYER_KEY_RE.search(norm_key)
    if m is None:
        if any(
            tok in low
            for tok in (
                "embed_tokens",
                "tok_embeddings",
                "word_embeddings",
                "embed_in",
                ".wte.",
                "wte.weight",
                ".wpe.",
                "wpe.weight",
                "embed_positions",
                "position_embeddings",
            )
        ):
            if len(shape) == 1:
                return "control_or_norm", None
            return "embedding", None
        if any(tok in low for tok in ("lm_head", "output.weight", "embed_out")):
            if len(shape) == 1:
                return "control_or_norm", None
            return "lm_head", None
        return "control_or_norm", None

    layer_idx = int(m.group(1))
    rest = m.group(2)
    rest_low = rest.lower()
    ltype = layer_types[layer_idx] if 0 <= layer_idx < len(layer_types) else "full_attn"

    if any(tok in rest_low for tok in ("layernorm", "rmsnorm", "q_norm", "k_norm", "_norm.", "norm.weight", "norm.bias")):
        return "control_or_norm", layer_idx
    if rest_low.endswith(".bias") and key == norm_key:
        return "control_or_norm", layer_idx
    if len(shape) == 1 and key == norm_key:
        return "control_or_norm", layer_idx

    if (
        rest_low in ("gate.weight", "mlp.gate.weight", "block_sparse_moe.gate.weight", "moe.gate.weight", "feed_forward.gate.weight")
        or ".router." in rest_low
        or rest_low.startswith("router.")
        or "e_score_correction_bias" in rest_low
    ):
        return "moe_router", layer_idx

    if _SPLIT_EXPERT_RE.search(rest) or _FUSED_EXPERT_RE.search(rest) or ".experts." in rest_low:
        if "shared_expert" in rest_low:
            return "shared_expert", layer_idx
        return "routed_expert", layer_idx

    if "shared_expert" in rest_low:
        return "shared_expert", layer_idx

    if any(tok in rest_low for tok in ("routed_expert_down_proj", "routed_expert_up_proj", "moe_latent")):
        return "moe_latent", layer_idx

    if any(rest_low.endswith(f"{s}.weight") or f".{s}." in rest_low or rest_low == s for s in _RECURRENT_CONTROL_SUFFIXES):
        return "control_or_norm", layer_idx

    if any(tok in rest_low for tok in ("linear_attn.", "mamba.", "ssm.", "gdn.", "gdp.", "rwkv.")):
        return "linear_recurrent", layer_idx

    if any(tok in rest_low for tok in ("kv_a_proj", "kv_b_proj", "q_a_proj", "q_b_proj", "wkv_a", "wkv_b", "wq_a", "wq_b", "indexer.")):
        return "mla_or_dsa_attn", layer_idx

    if any(tok in rest_low for tok in ("self_attn.", "attention.", "attn.")):
        if ltype == "linear_recurrent":
            return "linear_recurrent", layer_idx
        if ltype == "mla_attn":
            return "mla_or_dsa_attn", layer_idx
        if ltype == "sliding_attn":
            return "sliding_attn", layer_idx
        return "full_attn", layer_idx

    if any(tok in rest_low for tok in ("mlp.", "ffn.", "feed_forward.")):
        return "dense_ffn", layer_idx

    return "control_or_norm", layer_idx


def _canonical_cfg_layer_type(raw: str) -> str:
    low = str(raw).lower()
    if any(k in low for k in ("linear", "mamba", "gdn", "gdp", "ssm", "recurrent")):
        return "linear_recurrent"
    if "mla" in low or "dsa" in low:
        return "mla_attn"
    if "sliding" in low or low == "swa":
        return "sliding_attn"
    return "full_attn"


def _infer_layer_types(
    num_layers: int,
    text_cfg: Mapping[str, Any],
    by_layer_keys: Mapping[int, list[str]],
) -> tuple[str, ...]:
    raw_types = text_cfg.get("layer_types")
    has_cfg_types = isinstance(raw_types, list) and len(raw_types) == num_layers
    kv_lora = int(text_cfg.get("kv_lora_rank") or 0)
    use_swa = text_cfg.get("use_sliding_window", True) is not False and bool(text_cfg.get("sliding_window"))
    max_win_layers = text_cfg.get("max_window_layers")

    result: list[str] = []
    for i in range(num_layers):
        if has_cfg_types:
            lt = _canonical_cfg_layer_type(raw_types[i])
        elif kv_lora > 0:
            lt = "mla_attn"
        elif use_swa and (max_win_layers is None or i >= int(max_win_layers)):
            lt = "sliding_attn"
        else:
            lt = "full_attn"

        keys_i = [k.lower() for k in by_layer_keys.get(i, ())]
        if keys_i:
            if any(any(m in k for m in ("linear_attn.", "mamba.", "ssm.", "w_decay")) for k in keys_i):
                lt = "linear_recurrent"
            elif any("kv_a_proj" in k or "wkv_a" in k for k in keys_i):
                lt = "mla_attn"
            elif lt == "mla_attn" and any(".k_proj." in k or ".wk." in k for k in keys_i):
                lt = "full_attn"
        result.append(lt)
    return tuple(result)


def _synthesize_entries_from_config(text_cfg: Mapping[str, Any], raw_cfg: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Synthesize BF16 tensor header records when inspecting a `config.json` without `.safetensors` shards."""
    hidden = int(text_cfg.get("hidden_size") or text_cfg.get("dim") or 0)
    num_layers = int(text_cfg.get("num_hidden_layers") or text_cfg.get("n_layers") or 0)
    vocab = int(text_cfg.get("vocab_size") or 32000)
    inter = int(text_cfg.get("intermediate_size") or text_cfg.get("ffn_dim") or (4 * hidden))
    heads = int(text_cfg.get("num_attention_heads") or text_cfg.get("n_heads") or max(1, hidden // 128))
    kv_heads = int(text_cfg.get("num_key_value_heads") or text_cfg.get("n_kv_heads") or heads)
    head_dim = int(text_cfg.get("head_dim") or (hidden // max(1, heads)))
    experts = int(
        text_cfg.get("num_local_experts")
        or text_cfg.get("n_routed_experts")
        or text_cfg.get("num_experts")
        or 0
    )
    moe_inter = int(text_cfg.get("moe_intermediate_size") or inter)
    tied = bool(text_cfg.get("tie_word_embeddings", False))

    def rec(shape: tuple[int, ...], dtype: str = "BF16") -> dict[str, Any]:
        return {"dtype": dtype, "shape": shape, "nbytes": _DTYPE_BYTES[dtype] * int(prod(shape))}

    entries: dict[str, dict[str, Any]] = {
        "model.embed_tokens.weight": rec((vocab, hidden)),
        "model.norm.weight": rec((hidden,)),
    }
    if not tied:
        entries["lm_head.weight"] = rec((vocab, hidden))
    if "vision_config" in raw_cfg:
        v_cfg = raw_cfg["vision_config"] if isinstance(raw_cfg["vision_config"], Mapping) else {}
        vh = int(v_cfg.get("hidden_size") or 1024)
        vl = int(v_cfg.get("num_hidden_layers") or 12)
        entries["visual.blocks.weight"] = rec((vl * 12 * vh, vh))

    ltypes = _infer_layer_types(num_layers, text_cfg, {})
    kv_lora = int(text_cfg.get("kv_lora_rank") or 0)
    qk_rope = int(text_cfg.get("qk_rope_head_dim") or 64)
    first_k_dense = int(text_cfg.get("first_k_dense_replace") or 0)
    moe_step = int(text_cfg.get("interleave_moe_layer_step") or text_cfg.get("decoder_sparse_step") or 1)
    mlp_only = {int(x) for x in (text_cfg.get("mlp_only_layers") or ()) if isinstance(x, int)}
    for i in range(num_layers):
        p = f"model.layers.{i}"
        entries[f"{p}.input_layernorm.weight"] = rec((hidden,))
        entries[f"{p}.post_attention_layernorm.weight"] = rec((hidden,))
        if ltypes[i] == "mla_attn" and kv_lora > 0:
            q_lora = int(text_cfg.get("q_lora_rank") or max(128, hidden // 2))
            entries[f"{p}.self_attn.q_a_proj.weight"] = rec((q_lora, hidden))
            entries[f"{p}.self_attn.q_b_proj.weight"] = rec((heads * head_dim, q_lora))
            entries[f"{p}.self_attn.kv_a_proj_with_mqa.weight"] = rec((kv_lora + qk_rope, hidden))
            entries[f"{p}.self_attn.kv_b_proj.weight"] = rec((heads * head_dim, kv_lora))
            entries[f"{p}.self_attn.o_proj.weight"] = rec((hidden, heads * head_dim))
        elif ltypes[i] == "linear_recurrent":
            entries[f"{p}.linear_attn.in_proj_qkvz.weight"] = rec((3 * hidden, hidden))
            entries[f"{p}.linear_attn.out_proj.weight"] = rec((hidden, hidden))
        else:
            entries[f"{p}.self_attn.q_proj.weight"] = rec((heads * head_dim, hidden))
            entries[f"{p}.self_attn.k_proj.weight"] = rec((kv_heads * head_dim, hidden))
            entries[f"{p}.self_attn.v_proj.weight"] = rec((kv_heads * head_dim, hidden))
            entries[f"{p}.self_attn.o_proj.weight"] = rec((hidden, heads * head_dim))
        layer_is_moe = (
            experts > 0
            and i >= first_k_dense
            and i not in mlp_only
            and ((i + 1) % moe_step == 0 if moe_step > 1 else True)
        )
        if layer_is_moe:
            entries[f"{p}.mlp.gate.weight"] = rec((experts, hidden))
            entries[f"{p}.mlp.experts.gate_up_proj"] = rec((experts, 2 * moe_inter, hidden))
            entries[f"{p}.mlp.experts.down_proj"] = rec((experts, hidden, moe_inter))
        else:
            entries[f"{p}.mlp.gate_proj.weight"] = rec((inter, hidden))
            entries[f"{p}.mlp.up_proj.weight"] = rec((inter, hidden))
            entries[f"{p}.mlp.down_proj.weight"] = rec((hidden, inter))
    return entries


def _load_raw_config(root: Path) -> dict[str, Any]:
    base_dir = root.parent if root.is_file() else root
    if root.is_file() and root.name in ("config.json", "params.json"):
        return json.loads(root.read_text(encoding="utf-8"))
    for cname in ("config.json", "params.json"):
        cpath = base_dir / cname
        if cpath.is_file():
            return json.loads(cpath.read_text(encoding="utf-8"))
    return {}


def _extract_module_config(module: Any) -> dict[str, Any]:
    cfg_obj = getattr(module, "config", None)
    if cfg_obj is None:
        return {}
    if hasattr(cfg_obj, "to_dict") and callable(cfg_obj.to_dict):
        return dict(cfg_obj.to_dict())
    if isinstance(cfg_obj, Mapping):
        return dict(cfg_obj)
    return {k: v for k, v in vars(cfg_obj).items() if not k.startswith("_")}


def inspect_model_topology(
    model_or_path: Any,
    *,
    model_id: str | None = None,
) -> ModelTopology:
    """Inspect a checkpoint directory, `.safetensors` file, `config.json`, or live `nn.Module`."""
    if not isinstance(model_or_path, (str, Path)):
        from torch import nn
    else:
        nn = None  # type: ignore[assignment]

    if nn is not None and isinstance(model_or_path, nn.Module):
        raw_cfg = _extract_module_config(model_or_path)
        source = type(model_or_path).__name__
        mid = model_id or str(raw_cfg.get("_name_or_path") or type(model_or_path).__name__)
        mode = "live_module"
        entries: dict[str, dict[str, Any]] = {}
        seen_ptrs: set[tuple[int, tuple[int, ...], int]] = set()
        for mod_name, mod in model_or_path.named_modules():
            non_persist = getattr(mod, "_non_persistent_buffers_set", set())
            tensors_iter = [
                *((p_name, p, False) for p_name, p in mod.named_parameters(recurse=False)),
                *((b_name, b, True) for b_name, b in mod.named_buffers(recurse=False) if b_name not in non_persist),
            ]
            for local_name, param, _is_buf in tensors_iter:
                name = f"{mod_name}.{local_name}" if mod_name else local_name
                if not param.is_meta:
                    sig = (int(param.untyped_storage().data_ptr()), tuple(param.shape), int(param.storage_offset()))
                    if sig in seen_ptrs and "lm_head" in name:
                        continue
                    seen_ptrs.add(sig)
                st_dtype = _TORCH_DTYPE_TO_ST.get(str(param.dtype), "BF16")
                shape = tuple(int(d) for d in param.shape)
                nbytes = _DTYPE_BYTES[st_dtype] * (int(prod(shape)) if shape else 1)
                entries[name] = {"dtype": st_dtype, "shape": shape, "nbytes": nbytes}
        header_sha = ""
    else:
        path = Path(model_or_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint path does not exist: {path}")
        raw_cfg = _load_raw_config(path)
        source = str(path)
        mid = model_id or (path.parent.name if path.is_file() else path.name)
        if path.is_file() and path.name in ("config.json", "params.json"):
            entries, header_sha = {}, ""
        else:
            entries, header_sha = _collect_safetensors_headers(path)
        if entries:
            mode = "safetensors_headers"
        elif raw_cfg:
            mode = "config_only"
            entries = _synthesize_entries_from_config(_unwrap_text_config(raw_cfg), raw_cfg)
        else:
            raise ValueError(f"Found neither .safetensors files nor config.json in {path}")

    text_cfg = _unwrap_text_config(raw_cfg)

    by_layer_keys: dict[int, list[str]] = {}
    split_expert_ids: set[int] = set()
    split_expert_projs: set[str] = set()
    fused_expert_shapes: list[tuple[str, tuple[int, ...]]] = []
    split_expert_shapes: list[tuple[str, tuple[int, ...]]] = []
    mtp_layer_ids: set[int] = set()

    for key, meta in entries.items():
        low = key.lower()
        if any(low.startswith(m) or f".{m}" in low for m in _MTP_MARKERS):
            mtp_m = re.search(r"(?:layers|mtp_layers|mtp)\.(\d+)\.", low)
            mtp_layer_ids.add(int(mtp_m.group(1)) if mtp_m else 0)
            continue
        if any(low.startswith(m) or f".{m}" in low for m in (*_VISION_MARKERS, *_AUDIO_MARKERS)):
            continue
        lm = _LAYER_KEY_RE.search(_normalize_scale_stem(key))
        if lm is not None:
            lidx = int(lm.group(1))
            rest = lm.group(2)
            by_layer_keys.setdefault(lidx, []).append(rest)
            sm = _SPLIT_EXPERT_RE.search(rest)
            if sm is not None and "shared_expert" not in rest.lower():
                split_expert_ids.add(int(sm.group(1)))
                split_expert_projs.add(sm.group(2))
                if len(meta["shape"]) == 2 and key == _normalize_scale_stem(key):
                    split_expert_shapes.append((sm.group(2), meta["shape"]))
            else:
                fm = _FUSED_EXPERT_RE.search(rest)
                if fm is not None and "shared_expert" not in rest.lower() and len(meta["shape"]) == 3:
                    fused_expert_shapes.append((fm.group(1), meta["shape"]))

    num_layers = int(
        text_cfg.get("num_hidden_layers")
        or text_cfg.get("n_layers")
        or (max(by_layer_keys) + 1 if by_layer_keys else 0)
    )
    if num_layers <= 0:
        raise ValueError(f"Could not determine num_layers for {source}")

    # Infer hidden_size and vocab_size from config or embedding/norm headers.
    hidden_size = int(text_cfg.get("hidden_size") or text_cfg.get("dim") or 0)
    vocab_size = int(text_cfg.get("vocab_size") or 0)
    if hidden_size <= 0 or vocab_size <= 0:
        for key, meta in entries.items():
            shape = meta["shape"]
            low = key.lower()
            if hidden_size <= 0 and len(shape) == 1 and "layernorm" in low:
                hidden_size = shape[0]
            if len(shape) == 2 and any(t in low for t in ("embed_tokens.weight", "tok_embeddings.weight", "lm_head.weight")):
                vocab_size = vocab_size or shape[0]
                hidden_size = hidden_size or shape[1]
    if hidden_size <= 0:
        raise ValueError(f"Could not determine hidden_size for {source}")
    if vocab_size <= 0:
        vocab_size = 32000

    num_attn_heads = int(text_cfg.get("num_attention_heads") or text_cfg.get("n_heads") or max(1, hidden_size // 128))
    num_kv_heads = int(text_cfg.get("num_key_value_heads") or text_cfg.get("n_kv_heads") or num_attn_heads)
    head_dim = int(text_cfg.get("head_dim") or (hidden_size // max(1, num_attn_heads)))
    interm_size = int(text_cfg.get("intermediate_size") or text_cfg.get("ffn_dim") or (4 * hidden_size))

    rope_params = text_cfg.get("rope_parameters") if isinstance(text_cfg.get("rope_parameters"), Mapping) else {}
    rope_theta = float(rope_params.get("rope_theta") or text_cfg.get("rope_theta") or 10_000.0)
    rms_norm_eps = float(text_cfg.get("rms_norm_eps") or text_cfg.get("layer_norm_epsilon") or 1e-6)
    has_lm_head_tensor = any(
        any(t in _normalize_scale_stem(k).lower() for t in ("lm_head.", "output.weight", "embed_out."))
        for k in entries
    )
    tie_word_embeddings = bool(text_cfg.get("tie_word_embeddings", not has_lm_head_tensor))

    # MoE layout and dimensions
    cfg_experts = int(
        text_cfg.get("num_local_experts")
        or text_cfg.get("n_routed_experts")
        or text_cfg.get("num_experts")
        or text_cfg.get("moe_num_experts")
        or 0
    )
    if fused_expert_shapes:
        expert_layout = "fused_3d"
        num_routed_experts = cfg_experts or fused_expert_shapes[0][1][0]
        fused_names = {n for n, _ in fused_expert_shapes}
        down_shapes = [sh for n, sh in fused_expert_shapes if n in ("down_proj", "w2", "fc2")]
        gu_shapes = [sh for n, sh in fused_expert_shapes if n in ("gate_up_proj",)]
        if "gate_up_proj" in fused_names:
            routed_proj_count = 3
            inferred_moe_inter = gu_shapes[0][1] // 2 if gu_shapes else (down_shapes[0][2] if down_shapes else 0)
        else:
            routed_proj_count = 2 if len(fused_names) == 2 else 3
            inferred_moe_inter = max(down_shapes[0][1], down_shapes[0][2]) if down_shapes and hidden_size not in down_shapes[0][1:] else (
                down_shapes[0][2] if down_shapes and down_shapes[0][1] == hidden_size else (down_shapes[0][1] if down_shapes else 0)
            )
    elif split_expert_ids:
        expert_layout = "split_2d"
        num_routed_experts = cfg_experts or (max(split_expert_ids) + 1)
        routed_proj_count = 2 if len(split_expert_projs) == 2 else 3
        inferred_moe_inter = 0
        for pname, sh in split_expert_shapes:
            if pname in ("down_proj", "w2", "fc2"):
                inferred_moe_inter = sh[1] if sh[0] == hidden_size else sh[0]
                break
    else:
        expert_layout = "fused_3d" if cfg_experts > 0 else "none"
        num_routed_experts = cfg_experts
        routed_proj_count = 3 if cfg_experts > 0 else 0
        inferred_moe_inter = 0

    moe_interm_size = int(
        text_cfg.get("moe_intermediate_size")
        or text_cfg.get("expert_ffn_dim")
        or inferred_moe_inter
        or (interm_size if num_routed_experts > 0 else 0)
    )
    top_k_experts = int(
        text_cfg.get("num_experts_per_tok")
        or text_cfg.get("top_k")
        or text_cfg.get("moe_top_k")
        or (2 if num_routed_experts > 0 else 0)
    )
    is_moe = num_routed_experts > 0 and moe_interm_size > 0

    layer_types = _infer_layer_types(num_layers, text_cfg, by_layer_keys)

    role_params: dict[str, int] = {r: 0 for r in TENSOR_ROLES}
    role_bytes: dict[str, int] = {r: 0 for r in TENSOR_ROLES}
    records: list[TensorRecord] = []
    moe_layers: set[int] = set()
    wo_a_total_params = 0

    for key in sorted(entries):
        meta = entries[key]
        shape = tuple(meta["shape"])
        nbytes = int(meta["nbytes"])
        role, lidx = classify_tensor_role(key, shape=shape, layer_types=layer_types)
        rec = TensorRecord(name=key, dtype=meta["dtype"], shape=shape, nbytes=nbytes, role=role, layer_idx=lidx)
        records.append(rec)
        # Only count logical parameters on primary weight/bias tensors, not auxiliary quant scale tensors.
        is_aux_scale = key != _normalize_scale_stem(key) and not key.endswith("::mxfp8_q") and not key.endswith("::packed")
        if not is_aux_scale:
            role_params[role] += rec.numel
            if lidx is not None and role in ("full_attn", "sliding_attn", "mla_or_dsa_attn", "linear_recurrent"):
                lm = _LAYER_KEY_RE.search(_normalize_scale_stem(key))
                if lm is not None and _is_wo_a_key(lm.group(2)):
                    wo_a_total_params += rec.numel
        role_bytes[role] += nbytes
        if role == "routed_expert" and lidx is not None:
            moe_layers.add(lidx)

    dense_layer_roles = (
        "full_attn",
        "sliding_attn",
        "mla_or_dsa_attn",
        "linear_recurrent",
        "shared_expert",
        "dense_ffn",
        "moe_latent",
    )
    total_dense_layer_params = sum(role_params[r] for r in dense_layer_roles)
    wo_a_per_layer = wo_a_total_params // num_layers
    dense_per_layer = max(0, (total_dense_layer_params - wo_a_total_params) // num_layers)

    kv_lora_rank = int(text_cfg.get("kv_lora_rank") or 0)
    qk_rope_head_dim = int(text_cfg.get("qk_rope_head_dim") or 0)
    raw_swa = text_cfg.get("sliding_window")
    sliding_window = int(raw_swa) if isinstance(raw_swa, int) and raw_swa > 0 and "sliding_attn" in layer_types else None

    kv_fp8 = 0
    kv_bf16 = 0
    recurrent_fp32 = 0
    gdn_v_heads = int(text_cfg.get("linear_num_value_heads") or text_cfg.get("gdn_num_v_heads") or 0)
    gdn_v_dim = int(text_cfg.get("linear_value_head_dim") or text_cfg.get("gdn_head_v_dim") or 0)
    gdn_k_dim = int(text_cfg.get("linear_key_head_dim") or text_cfg.get("gdn_head_k_dim") or 0)
    mamba_heads = int(text_cfg.get("mamba_n_heads") or text_cfg.get("n_heads") or num_attn_heads)
    mamba_d_head = int(text_cfg.get("mamba_d_head") or text_cfg.get("headdim") or head_dim)
    mamba_d_state = int(text_cfg.get("mamba_d_state") or text_cfg.get("ssm_state_size") or text_cfg.get("d_state") or head_dim)

    for lt in layer_types:
        if lt in ("full_attn", "sliding_attn"):
            elems = 2 * num_kv_heads * head_dim
            kv_fp8 += elems
            kv_bf16 += 2 * elems
        elif lt == "mla_attn":
            elems = (kv_lora_rank + qk_rope_head_dim) if kv_lora_rank > 0 else (2 * num_kv_heads * head_dim)
            kv_fp8 += elems
            kv_bf16 += 2 * elems
        elif lt == "linear_recurrent":
            if gdn_v_heads > 0 and gdn_v_dim > 0 and gdn_k_dim > 0:
                recurrent_fp32 += gdn_v_heads * gdn_v_dim * gdn_k_dim * 4
            else:
                recurrent_fp32 += mamba_heads * mamba_d_head * mamba_d_state * 4

    raw_eos = text_cfg.get("eos_token_id", raw_cfg.get("eos_token_id"))
    if isinstance(raw_eos, list) and raw_eos:
        eos_id: int | None = int(raw_eos[0])
    elif isinstance(raw_eos, int):
        eos_id = int(raw_eos)
    else:
        eos_id = None

    archs = raw_cfg.get("architectures") or text_cfg.get("architectures") or []
    has_vision = ("vision_config" in raw_cfg or "visual" in raw_cfg) or role_bytes["vision_tower"] > 0
    has_audio = ("audio_config" in raw_cfg or "speech_config" in raw_cfg) or role_bytes["audio_tower"] > 0
    mtp_layers = int(text_cfg.get("num_nextn_predict_layers") or text_cfg.get("mtp_num_hidden_layers") or len(mtp_layer_ids))
    has_mtp = role_bytes["mtp"] > 0 or mtp_layers > 0

    return ModelTopology(
        model_id=mid,
        source=source,
        inspection_mode=mode,
        model_type=str(text_cfg.get("model_type") or raw_cfg.get("model_type") or "unknown"),
        architectures=tuple(str(a) for a in archs),
        num_layers=num_layers,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        intermediate_size=interm_size,
        num_attention_heads=num_attn_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        rope_theta=rope_theta,
        rms_norm_eps=rms_norm_eps,
        tie_word_embeddings=tie_word_embeddings,
        is_moe=is_moe,
        expert_layout=expert_layout,
        num_routed_experts=num_routed_experts if is_moe else 0,
        top_k_experts=top_k_experts if is_moe else 0,
        moe_interm_size=moe_interm_size if is_moe else 0,
        routed_proj_count=routed_proj_count if is_moe else 0,
        moe_layer_ids=tuple(sorted(moe_layers)),
        layer_types=layer_types,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
        sliding_window=sliding_window,
        kv_bytes_per_token_fp8=kv_fp8,
        kv_bytes_per_token_bf16=kv_bf16,
        recurrent_state_bytes_fp32=recurrent_fp32,
        has_vision=has_vision,
        has_audio=has_audio,
        has_mtp=has_mtp,
        mtp_layers=mtp_layers,
        tensor_count=len(records),
        total_params=sum(role_params.values()),
        total_bytes=sum(role_bytes.values()),
        role_params=role_params,
        role_bytes=role_bytes,
        wo_a_params_per_layer=wo_a_per_layer,
        dense_params_per_layer=dense_per_layer,
        header_sha256=header_sha,
        eos_token_id=eos_id,
        tensors=tuple(records),
    )


def _planned_tensor_bytes(rec: TensorRecord, prec: str) -> int:
    if prec == "drop" or rec.numel == 0:
        return 0
    if len(rec.shape) < 2 or rec.role in ("control_or_norm", "moe_router"):
        return rec.nbytes
    bpw = PRECISION_EFFECTIVE_BPW[prec]
    if prec == "fp32":
        return ceil(rec.numel * bpw / 8.0)
    if rec.dtype in ("U8", "I8", "F8_E4M3", "F8_E5M2", "U32", "I32"):
        return min(rec.nbytes, ceil(rec.numel * bpw / 8.0))
    return ceil(rec.numel * bpw / 8.0)


def _door_fit_summary(
    topology: ModelTopology,
    planned_role_bytes: Mapping[str, int],
    door: DoorSpec,
) -> dict[str, Any]:
    tp = float(door.tp_ranks)
    ple_bytes = planned_role_bytes.get("engram_or_ple", 0)
    host_cap = door.host_ram_offload_gib * GIB
    mapped_bytes = 0
    host_bytes = 0
    device_ple_bytes = 0
    if ple_bytes > 0:
        if door.nvme_mmap_allowed and not door.unified_memory:
            mapped_bytes = ple_bytes
        elif ple_bytes <= host_cap:
            host_bytes = ple_bytes
        else:
            device_ple_bytes = ple_bytes

    skip_dup_head = (
        topology.tie_word_embeddings
        and planned_role_bytes.get("embedding", 0) > 0
        and planned_role_bytes.get("lm_head", 0) > 0
    )
    device_weight_bytes = (
        sum(
            v
            for k, v in planned_role_bytes.items()
            if k != "engram_or_ple" and not (skip_dup_head and k == "lm_head")
        )
        + device_ple_bytes
    )
    weight_gib_per_rank = (device_weight_bytes / tp) / GIB

    kv_per_seq = topology.kv_and_state_bytes_per_sequence(door.context_tokens, kv_dtype_bytes=1)
    kv_gib_per_rank = (kv_per_seq * door.max_concurrent_seqs / tp) / GIB

    scratch_gib_per_rank = 1.95 if door.tp_ranks > 1 else SINGLE_RANK_SCRATCH_GIB
    total_resident_gib = weight_gib_per_rank + kv_gib_per_rank + scratch_gib_per_rank
    ceiling_gib = door.max_resident_model_gib_per_rank
    return {
        "door": door.id,
        "tp_ranks": door.tp_ranks,
        "weight_gib_per_rank": round(weight_gib_per_rank, 4),
        "kv_and_state_gib_per_rank": round(kv_gib_per_rank, 4),
        "scratch_gib_per_rank": round(scratch_gib_per_rank, 4),
        "total_resident_gib_per_rank": round(total_resident_gib, 4),
        "ceiling_gib_per_rank": round(ceiling_gib, 4),
        "headroom_gib_per_rank": round(ceiling_gib - total_resident_gib, 4),
        "host_offload_gib": round(host_bytes / GIB, 4),
        "nvme_mmap_gib": round(mapped_bytes / GIB, 4),
        "fits": total_resident_gib <= ceiling_gib,
    }


def plan_role_quantization(
    topology: ModelTopology,
    policy: str | RoleQuantPolicy = "balanced-mxfp8",
    *,
    door: DoorSpec | str | None = None,
) -> dict[str, Any]:
    """Compute per-role byte budgets and deployment door fit for `topology` under `policy`."""
    pol = resolve_role_policy(policy)
    planned_by_role: dict[str, int] = {r: 0 for r in TENSOR_ROLES}
    if topology.tensors:
        for rec in topology.tensors:
            prec = pol.precision_for_role(rec.role)
            planned_by_role[rec.role] += _planned_tensor_bytes(rec, prec)
    else:
        for role in TENSOR_ROLES:
            prec = pol.precision_for_role(role)
            params = topology.role_params.get(role, 0)
            planned_by_role[role] = (
                topology.role_bytes.get(role, 0)
                if role in ("control_or_norm", "moe_router")
                else ceil(params * PRECISION_EFFECTIVE_BPW[prec] / 8.0)
            )

    skip_dup_head = (
        topology.tie_word_embeddings
        and planned_by_role.get("embedding", 0) > 0
        and planned_by_role.get("lm_head", 0) > 0
    )
    if skip_dup_head:
        planned_by_role["lm_head"] = 0

    role_table: dict[str, dict[str, Any]] = {}
    for role in TENSOR_ROLES:
        params = topology.role_params.get(role, 0)
        src_b = topology.role_bytes.get(role, 0)
        pln_b = planned_by_role[role]
        if params == 0 and src_b == 0:
            continue
        is_tied_dup = skip_dup_head and role == "lm_head"
        entry: dict[str, Any] = {
            "precision": "tied_to_embedding" if is_tied_dup else pol.precision_for_role(role),
            "params": params,
            "source_bytes": src_b,
            "planned_bytes": pln_b,
            "effective_bpw": round((pln_b * 8.0) / params, 3) if (params > 0 and not is_tied_dup) else 0.0,
        }
        if is_tied_dup:
            entry["tied_to_embedding"] = True
        role_table[role] = entry

    total_planned = sum(planned_by_role.values())
    logical_params = topology.total_params - (topology.role_params.get("lm_head", 0) if skip_dup_head else 0)
    door_obj = DOORS[door] if isinstance(door, str) else door
    out: dict[str, Any] = {
        "policy": pol.to_dict(),
        "source_weight_bytes": topology.total_bytes,
        "planned_weight_bytes": total_planned,
        "planned_weight_gib": round(total_planned / GIB, 4),
        "compression_ratio": round(topology.total_bytes / max(1, total_planned), 4),
        "effective_bpw": round((total_planned * 8.0) / max(1, logical_params), 4),
        "roles": role_table,
        "all_doors_fit": {did: _door_fit_summary(topology, planned_by_role, dspec) for did, dspec in DOORS.items()},
    }
    if door_obj is not None:
        out["door_fit"] = _door_fit_summary(topology, planned_by_role, door_obj)
    return out
