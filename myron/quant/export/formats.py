"""The export formats and how each one is produced."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Format:
    name: str
    kind: str            # "compressed" (compressed-tensors) or "gguf"
    scheme: str          # llm-compressor preset scheme, or llama-quantize type
    algorithm: str       # "gptq", "awq", "rtn" (round to nearest) or "gguf"
    calibrated: bool     # needs calibration text
    engine: str          # where the gate loads it
    note: str


FORMATS = {f.name: f for f in (
    Format("w4a16-gptq", "compressed", "W4A16", "gptq", True, "vllm", "INT4 weights, group 128, GPTQ"),
    Format("w4a16-awq", "compressed", "W4A16_ASYM", "awq", True, "vllm", "INT4 asymmetric weights, AWQ scaling"),
    Format("w8a8-int8", "compressed", "W8A8", "gptq", True, "vllm", "INT8 weights and activations"),
    Format("fp8", "compressed", "FP8_DYNAMIC", "rtn", False, "vllm", "FP8 weights, dynamic FP8 activations"),
    Format("nvfp4", "compressed", "NVFP4", "rtn", True, "vllm", "NVFP4 weights and activations (Blackwell)"),
    Format("mxfp4", "compressed", "MXFP4", "gptq", True, "vllm", "MXFP4 weights and activations, GPTQ"),
    Format("gguf-q8_0", "gguf", "Q8_0", "gguf", False, "llama.cpp", "8-bit GGUF"),
    Format("gguf-q6_k", "gguf", "Q6_K", "gguf", False, "llama.cpp", "6-bit k-quant GGUF"),
    Format("gguf-q5_k_m", "gguf", "Q5_K_M", "gguf", True, "llama.cpp", "5-bit k-quant GGUF with an importance matrix"),
    Format("gguf-q4_k_m", "gguf", "Q4_K_M", "gguf", True, "llama.cpp", "4-bit k-quant GGUF with an importance matrix"),
)}

# Layers no format quantizes: output heads, embeddings, vision towers and projectors, MoE
# routers, and the small gated-DeltaNet projections whose scales break 4-bit grids.
DEFAULT_IGNORE = (
    "lm_head",
    "re:.*lm_head$",
    "re:.*embed_tokens$",
    "re:.*visual.*",
    "re:.*vision_tower.*",
    "re:.*multi_modal_projector.*",
    "re:.*mlp\\.gate$",
    "re:.*router.*",
    "re:.*linear_attn\\.in_proj_a$",
    "re:.*linear_attn\\.in_proj_b$",
)


# Compute capabilities on which vLLM 0.35 serves a scheme, where it does not serve it everywhere.
# Measured: on an RTX PRO 6000 (SM120) vLLM 0.35.0 refuses INT8 W8A8 ("Int8 not supported on SM120").
VLLM_ARCH = {
    "w8a8-int8": (lambda cap: cap[0] < 10, "vLLM 0.35 has INT8 W8A8 kernels only below SM100; gate on SM80/SM89/SM90"),
}


def vllm_gate_blocked(fmt, capability):
    """None when vLLM can serve `fmt` on a GPU of `capability` (major, minor), else the reason."""
    rule = VLLM_ARCH.get(fmt.name)
    if rule is None or capability is None or rule[0](tuple(capability)):
        return None
    return rule[1]


# Output size as a fraction of the BF16 checkpoint, for the disk check before an export starts.
SIZE_FRACTION = {
    "w4a16-gptq": 0.32, "w4a16-awq": 0.33, "w8a8-int8": 0.56, "fp8": 0.56, "nvfp4": 0.33, "mxfp4": 0.32,
    "gguf-q8_0": 0.54, "gguf-q6_k": 0.42, "gguf-q5_k_m": 0.37, "gguf-q4_k_m": 0.31,
}


def disk_needed(fmts, source_bytes):
    """Bytes an export run writes: each format's output, plus one BF16 GGUF when any GGUF format is asked for."""
    need = sum(SIZE_FRACTION.get(f.name, 1.0) for f in fmts) * source_bytes
    if any(f.kind == "gguf" for f in fmts):
        need += source_bytes
    return int(need * 1.1)


# Ladder for a GGUF export whose gate fails: each step keeps more tensor classes in BF16.
# Steps are cumulative. The order follows where 8-bit errors concentrate: tied or scaled embeddings,
# then down projections that receive massive activations, then attention outputs.
GGUF_REPAIR = (
    dict(name="token_embd", args=("--token-embedding-type", "bf16")),
    dict(name="token_embd+ffn_down", args=("--token-embedding-type", "bf16", "--tensor-type", "ffn_down=bf16")),
    dict(name="token_embd+ffn_down+attn_output", args=("--token-embedding-type", "bf16", "--tensor-type",
                                                       "ffn_down=bf16", "--tensor-type", "attn_output=bf16")),
)


def get(name):
    try:
        return FORMATS[name]
    except KeyError:
        raise ValueError(f"Unknown format {name!r}; choose from {', '.join(FORMATS)}") from None


def recipe(fmt, ignore=DEFAULT_IGNORE):
    """Build the llm-compressor recipe for a compressed-tensors format."""
    if fmt.kind != "compressed":
        raise ValueError(f"{fmt.name} is not a compressed-tensors format")
    from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier
    ignore = list(ignore)
    if fmt.algorithm == "gptq":
        return [GPTQModifier(targets="Linear", scheme=fmt.scheme, ignore=ignore)]
    if fmt.algorithm == "awq":
        from llmcompressor.modifiers.transform.awq import AWQModifier
        return [AWQModifier(), QuantizationModifier(targets="Linear", scheme=fmt.scheme, ignore=ignore)]
    return [QuantizationModifier(targets="Linear", scheme=fmt.scheme, ignore=ignore)]
