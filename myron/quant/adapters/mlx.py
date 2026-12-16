"""Budget an indexed MLX affine checkpoint from its headers and small PLE constants."""

from __future__ import annotations

from collections import Counter
import hashlib
from itertools import accumulate
import json
from math import prod
from pathlib import Path
import struct

from ..contracts import DoorSpec, ModelSpec
from ..ledger import GIB, runtime_scratch_gib

_PLE = "language_model.model.layers.1.ple."
_SIZES = (10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
          10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339)
_CONSTANTS = {
    "layer_multipliers": (23703573157769, 20109073645365, 8052911324071),
    "ngram_heads_vocab_sizes": _SIZES,
    "ngram_heads_offsets": tuple(accumulate(_SIZES[:-1], initial=0)),
}


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _headers(root, index):
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict) or not all(isinstance(v, str) for v in weight_map.values()):
        raise ValueError("Invalid checkpoint weight map")
    tensors = {}
    header_digests = {}
    total = 0
    for name in sorted(set(weight_map.values())):
        path = root / name
        if Path(name).name != name or "\\" in name or not name.endswith(".safetensors"):
            raise ValueError(f"Invalid shard name: {name}")
        with path.open("rb") as f:
            prefix = f.read(8)
            n = int.from_bytes(prefix, "little")
            if len(prefix) != 8 or not 0 < n <= 100_000_000:
                raise ValueError(f"Invalid header length: {name}")
            header = f.read(n)
            if len(header) != n:
                raise ValueError(f"Truncated header: {name}")
        header_digests[name] = hashlib.sha256(header).hexdigest()
        entries = json.loads(header, object_pairs_hook=_unique)
        if not isinstance(entries, dict) or not all(isinstance(v, dict) for v in entries.values()):
            raise ValueError(f"Invalid safetensors header: {name}")
        entries.pop("__metadata__", None)
        for key, entry in entries.items():
            offsets = entry.get("data_offsets")
            if (not isinstance(offsets, list) or len(offsets) != 2 or not all(type(x) is int for x in offsets)
                    or not isinstance(entry.get("dtype"), str) or not isinstance(entry.get("shape"), list)):
                raise ValueError(f"Malformed tensor header: {key}")
        end = 0
        for key, entry in sorted(entries.items(), key=lambda item: item[1]["data_offsets"]):
            if key in tensors or weight_map.get(key) != name:
                raise ValueError(f"Index/shard mismatch: {key}")
            width = {"BF16": 2, "F16": 2, "F32": 4, "U32": 4, "I64": 8}.get(entry["dtype"])
            start, stop = entry["data_offsets"]
            shape = entry["shape"]
            if (not width or any(type(x) is not int or x <= 0 for x in shape) or start != end
                    or stop - start != width * prod(shape)):
                raise ValueError(f"Invalid tensor size or offsets: {key}")
            end = stop
            tensors[key] = entry
        size = path.stat().st_size
        if end + 8 + n != size:
            raise ValueError(f"Shard size mismatch: {name}")
        total += size
    if not tensors or set(tensors) != set(weight_map):
        raise ValueError("Index names missing from checkpoint")
    payload = sum(t["data_offsets"][1] - t["data_offsets"][0] for t in tensors.values())
    metadata = index.get("metadata", {})
    # Some writers count all shard files, others count only raw tensor data.
    if (not isinstance(metadata, dict) or type(metadata.get("total_size", total)) is not int
            or metadata.get("total_size", total) not in (payload, total)):
        raise ValueError("Index size disagrees with the checkpoint")
    return tensors, total, header_digests


def _affine_groups(tensors, quant):
    """Check the physical codes, scale and bias shapes against each override."""
    if not isinstance(quant, dict):
        raise ValueError("Expected an MLX quantization map")
    def parse(config, stem):
        if not isinstance(config, dict):
            raise ValueError(f"Invalid quantization override: {stem}")
        bits, group = config.get("bits"), config.get("group_size")
        if (type(bits) is not int or type(group) is not int
                or config.get("mode", "affine") != "affine" or bits not in (2, 3, 4, 5, 6, 8)
                or group not in (32, 64, 128)):
            raise ValueError(f"Unsupported affine format: {stem}")
        return bits, group

    defaults = parse(quant, "default")
    fields = {"bits", "group_size", "mode"}
    overrides = {}
    for key in quant.keys() - fields:
        overrides[key] = parse(quant[key], key)
        if quant[key].keys() - fields:
            raise ValueError(f"Unknown affine options: {key}")
    groups = {}
    for key, entry in tensors.items():
        if entry["dtype"] != "U32":
            continue
        if not key.endswith(".weight"):
            raise ValueError(f"Unknown packed tensor: {key}")
        stem = key[:-7]
        bits, group = overrides.get(stem, defaults)
        scales, biases = (tensors.get(stem + suffix) for suffix in (".scales", ".biases"))
        if not scales or not biases:
            raise ValueError(f"Missing affine metadata: {stem}")
        shape = scales["shape"]
        if (len(shape) < 2 or scales["dtype"] not in ("F16", "BF16")
                or biases["dtype"] != scales["dtype"] or biases["shape"] != shape
                or entry["shape"] != [*shape[:-1], shape[-1] * group * bits // 32]):
            raise ValueError(f"Invalid affine group layout: {stem}")
        groups[stem] = (bits, group, tuple(shape[:-1]) + (shape[-1] * group,))
    extras = {key.rsplit(".", 1)[0] for key in tensors if key.endswith((".scales", ".biases"))}
    if extras != set(groups) or not overrides.keys() <= groups.keys():
        raise ValueError("Orphan affine metadata or quantization override")
    return groups


def _cache_layout(door, text):
    """mlx-lm Qwen4 text cache: BF16 attention, FP32 recurrent state, 256-row pages."""
    full = text["layer_types"].count("full_attention")
    linear = text["layer_types"].count("linear_attention")
    mtp = int(door.verify_tokens > 1)
    if door.context_tokens < 1 or door.max_concurrent_seqs < 1 or door.verify_tokens < 1:
        raise ValueError("Invalid cache dimensions")
    if mtp and (text.get("mtp_num_hidden_layers") != 1 or not isinstance(text.get("mtp"), dict)
                or text["mtp"].get("layer_types") != ["full_attention"]
                or text["mtp"].get("num_hidden_layers") != 1 or text.get("mtp_use_dedicated_embeddings")):
        raise ValueError("Expected one MTP attention layer")
    # In this port the indexer uses a KVCache with an allocated zero V buffer.
    row = 2 * 2 * (text["num_key_value_heads"] * text["head_dim"]
                   + text["indexer_kv_heads"] * text["indexer_head_dim"])
    steps = (door.context_tokens + 255) // 256
    attention = row * (full + mtp) * steps * 256
    vk = text["linear_num_value_heads"] * text["linear_value_head_dim"]
    qkv = 2 * text["linear_num_key_heads"] * text["linear_key_head_dim"] + vk
    recurrent = linear * (4 * vk * text["linear_key_head_dim"]
                          + 2 * qkv * (text["linear_conv_kernel_dim"] - 1))
    ple = len(text["ple_layer_ids"]) * (
        2 * text["hidden_size"] * text["hc_count"] * (text["ple_conv_kernel_size"] - 1) * text["ngram_size"]
        + 4 * (text["ngram_size"] - 1)
    )
    return {"page_rows": 256, "allocated_rows_per_seq": steps * 256,
            "attention_bytes_per_row": row * (full + mtp), "mtp_attention_layers_reserved": mtp,
            "recurrent_bytes_per_seq": recurrent, "ple_bytes_per_seq": ple,
            "total_bytes": (attention + recurrent + ple) * door.max_concurrent_seqs}


def _check_constants(root, weight_map, tensors):
    """Read 35 int64 hash parameters and one BF16 multiplier, never a weight matrix."""
    expected = {key: ("I64", [len(x)], struct.pack(f"<{len(x)}q", *x)) for key, x in _CONSTANTS.items()}
    expected["ngram_embedding.weight_scale"] = ("BF16", [1], b"\x80\x3f")
    for name, (dtype, shape, data) in expected.items():
        key = _PLE + "ple_embedding." + name
        entry = tensors.get(key)
        if not entry or entry["dtype"] != dtype or entry["shape"] != shape:
            raise ValueError(f"Missing or incompatible PLE constant: {key}")
        with (root / weight_map[key]).open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            f.seek(8 + n + entry["data_offsets"][0])
            if f.read(len(data)) != data:
                raise ValueError(f"Unexpected PLE constant: {key}")


def _check_text_layout(text, model, groups, tensors, mtp):
    """Check the supported Qwen4 layout before budgeting data and cache tensors."""
    h, i, e = model.hidden_size, model.moe_interm_size, model.num_routed_experts
    required = {"language_model.lm_head": (model.vocab_size, h),
                "language_model.model.embed_tokens": (model.vocab_size, h),
                _PLE + "key_proj": (h * text["hc_count"], h), _PLE + "value_proj": (h, h)}
    width = h * text["hc_count"]
    rank = text["hc_lowrank"]
    shared = text["shared_expert_intermediate_size"]
    raw = {_PLE + "conv1d.weight": [width, text["ple_conv_kernel_size"], 1]}
    for name in ("conv", "key", "query"):
        raw[_PLE + f"norm_{name}.weight"] = [width]

    def mixer(stem, inject):
        raw[stem + ".hc_norm.weight"] = [width]
        required[stem + ".input_mix_weight_down"] = (rank, width)
        required[stem + ".input_mix_weight_up"] = (width, rank)
        if inject:
            required[stem + ".block_inject_weight"] = (text["hc_count"], width)

    mixer("language_model.model.hyper_connection_mixer", False)
    banks = [(f"language_model.model.layers.{l}", kind) for l, kind in enumerate(text["layer_types"])]
    if mtp:
        banks.append(("mtp.layers.0", "full_attention"))
        mixer("mtp.hyper_connection_mixer", False)
        required["mtp.fc_embedding"] = required["mtp.fc_hidden"] = (h, h)
        raw["mtp.pre_fc_norm_embedding.weight"] = [h]
        raw["mtp.pre_fc_norm_hidden.weight"] = [width]
    for bank, kind in banks:
        mixer(bank + ".attn_hyper_connection", True)
        mixer(bank + ".mlp_hyper_connection", True)
        for proj, dims in (("gate", (e, i, h)), ("up", (e, i, h)), ("down", (e, h, i))):
            required[f"{bank}.mlp.switch_mlp.{proj}_proj"] = dims
            required[f"{bank}.mlp.shared_expert.{proj}_proj"] = (h, shared) if proj == "down" else (shared, h)
        required[f"{bank}.mlp.shared_expert_gate"] = (1, h)
        gate = tensors.get(f"{bank}.mlp.gate.weight")
        if not gate or gate["shape"] != [e, h] or gate["dtype"] not in ("F32", "F16", "BF16"):
            raise ValueError(f"Missing or incompatible router: {bank}")
        if kind == "full_attention":
            q = text["num_attention_heads"] * text["head_dim"]
            required[f"{bank}.self_attn.q_proj"] = (2 * q, h)
            required[f"{bank}.self_attn.o_proj"] = (h, q)
            for axis in ("q", "k"):
                raw[f"{bank}.self_attn.{axis}_norm.weight"] = [text["head_dim"]]
                raw[f"{bank}.self_attn.indexer.{axis}_layernorm.weight"] = [text["indexer_head_dim"]]
            required[f"{bank}.self_attn.k_proj"] = (text["num_key_value_heads"] * text["head_dim"], h)
            required[f"{bank}.self_attn.v_proj"] = required[f"{bank}.self_attn.k_proj"]
            required[f"{bank}.self_attn.indexer.index_qk_proj"] = (
                (text["indexer_n_heads"] + text["indexer_kv_heads"]) * text["indexer_head_dim"], h)
        else:
            qk = 2 * text["linear_num_key_heads"] * text["linear_key_head_dim"]
            v = text["linear_num_value_heads"] * text["linear_value_head_dim"]
            for letter in ("a", "b"):
                required[f"{bank}.linear_attn.in_proj_{letter}"] = (text["linear_num_value_heads"], h)
            required[f"{bank}.linear_attn.in_proj_z"] = (v, h)
            required[f"{bank}.linear_attn.in_proj_qkv"] = (qk + v, h)
            required[f"{bank}.linear_attn.out_proj"] = (h, v)
            raw[f"{bank}.linear_attn.A_log"] = raw[f"{bank}.linear_attn.dt_bias"] = [text["linear_num_value_heads"]]
            raw[f"{bank}.linear_attn.norm.weight"] = [text["linear_value_head_dim"]]
            raw[f"{bank}.linear_attn.conv1d.weight"] = [qk + v, text["linear_conv_kernel_dim"], 1]
    for name, shape in raw.items():
        if name not in tensors or tensors[name]["dtype"] != "BF16" or tensors[name]["shape"] != shape:
            raise ValueError(f"Missing or incompatible BF16 tensor: {name}")
    for name, shape in required.items():
        if name not in groups or groups[name][2] != shape:
            raise ValueError(f"Missing or incompatible packed projection: {name}")
    # The pinned architecture has 160,003,086 usable rows plus padding to 512.
    prefix = _PLE + "ple_embedding.ngram_embedding.shards."
    expected = {prefix + str(s) for s in range(128)}
    if ({name for name in groups if ".ngram_embedding." in name} != expected
            or any(groups[name][2] != (1_250_028, 128) for name in expected)
            or len({groups[name][:2] for name in expected}) != 1):
        raise ValueError("Incomplete or incompatible n-gram table")
    if any(tensors[name + ".scales"]["dtype"] != "BF16" for name in required.keys() | expected):
        raise ValueError("BF16 scale storage required by this text cache profile")


def checkpoint_capacity(directory, door: DoorSpec, model: ModelSpec) -> dict:
    """Check existing tensor residency only. No synthetic fidelity or speed scores."""
    if (model.id != "qwen4-35b-a3b" or not door.unified_memory or door.tp_ranks != 1
            or door.arch != "metal4" or model.block_draft):
        raise ValueError("MLX capacity inspection requires the Qwen4 Metal UMA profile")
    root = Path(directory)
    cfg_bytes = (root / "config.json").read_bytes()
    index_bytes = (root / "model.safetensors.index.json").read_bytes()
    cfg = json.loads(cfg_bytes, object_pairs_hook=_unique)
    text = cfg.get("text_config") if isinstance(cfg, dict) else None
    expected = dict(num_hidden_layers=model.num_layers, hidden_size=model.hidden_size,
                    num_experts=model.num_routed_experts, num_experts_per_tok=model.top_k_experts,
                    moe_intermediate_size=model.moe_interm_size, vocab_size=model.vocab_size,
                    num_attention_heads=16, num_key_value_heads=2, head_dim=256,
                    indexer_kv_heads=1, indexer_head_dim=128, shared_expert_intermediate_size=512,
                    indexer_n_heads=4, linear_num_key_heads=16, linear_num_value_heads=32,
                    linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
                    hc_count=4, hc_lowrank=256, ple_layer_ids=[2], split_ngram_parts=128, ple_conv_kernel_size=4,
                    make_ngram_vocab_size_divisible_by=512, eos_token_id=248044, tie_word_embeddings=False,
                    dtype="bfloat16", mamba_ssm_dtype="float32",
                    ple_embed_dim=2048, ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=10_000_000,
                    layer_types=(["linear_attention"] * 3 + ["full_attention"]) * (model.num_layers // 4))
    if (not isinstance(text, dict) or cfg.get("model_type") != "qwen4_moe"
            or any(type(text.get(k)) is not type(v) or text[k] != v for k, v in expected.items())
            or text.get("seed", 1234) != 1234 or text.get("max_position_embeddings", 0) < door.context_tokens):
        raise ValueError("Checkpoint does not match the selected model")
    quant = cfg["quantization"]
    if cfg.get("quantization_config", quant) != quant:
        raise ValueError("Conflicting quantization configs")
    index = json.loads(index_bytes, object_pairs_hook=_unique)
    tensors, total, headers = _headers(root, index)
    groups = _affine_groups(tensors, quant)
    rates = Counter()
    components = Counter()
    for key, entry in tensors.items():
        category = ("mtp" if key.startswith("mtp.") else "vision" if key.startswith("vision_tower.")
                    else "ngram" if ".ngram_embedding." in key else "routed" if ".switch_mlp." in key
                    else "head" if ".lm_head." in key else "embedding" if ".embed_tokens." in key else "other")
        start, stop = entry["data_offsets"]
        components[category] += stop - start
    for bits, group, shape in groups.values():
        rates[f"w{bits}_g{group}"] += prod(shape)
    _check_text_layout(text, model, groups, tensors, door.verify_tokens > 1 or "mtp" in components)
    _check_constants(root, index["weight_map"], tensors)
    payload = sum(components.values())
    layout = _cache_layout(door, text)
    kv = layout["total_bytes"] / GIB
    scratch = runtime_scratch_gib(door, model, door.verify_tokens > 1)
    reserved = payload / GIB + kv + scratch
    return {
        "format": "mlx_affine_capacity_v1", "door": door.id, "model": model.id,
        "scope": "All stored tensors resident. Estimate uses mlx-lm BF16 KV and index buffers, FP32 GDN, "
                 "and reserves one additional attention cache for MTP when verify_tokens > 1. "
                 "Inspected headers and 282 bytes of PLE constants. Weight values, scratch, MTP and "
                 "long-context execution are unverified.",
        "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
        "index_sha256": hashlib.sha256(index_bytes).hexdigest(), "shard_header_sha256": headers,
        "tensor_count": len(tensors), "file_bytes": total, "tensor_bytes": payload,
        "component_bytes": dict(sorted(components.items())), "affine_weights": dict(sorted(rates.items())),
        "context_tokens": door.context_tokens, "max_concurrent_seqs": door.max_concurrent_seqs,
        "verify_tokens": door.verify_tokens, "cache_layout": layout,
        "ledger": {"kv_gib_per_rank": kv, "runtime_scratch_gib_per_rank": scratch,
                   "total_resident_gib_per_rank": reserved, "ceiling_gib_per_rank": door.max_resident_model_gib_per_rank,
                   "fits_memory": reserved <= door.max_resident_model_gib_per_rank},
    }
