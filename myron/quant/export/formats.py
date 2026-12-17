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
