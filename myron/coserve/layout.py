"""compressed-tensors integer storage and its exact map onto Myron's group-affine codes (no GPU needed).

A compressed-tensors integer checkpoint stores w = s * q with q in [-2^(b-1), 2^(b-1) - 1] and one
scale per group of input columns. Myron's group-affine codes store w = code * step + bias. With
code = q + 2^(b-1), step = s and bias = -2^(b-1) * s, every weight decodes to the same BF16 value,
provided s is exact in FP16. to_affine checks that for every tensor and refuses otherwise.
"""

import importlib.util

import torch


def scheme(config):
    """(bits, group) of a symmetric integer group scheme in a compressed-tensors config, or ValueError."""
    qc = config.get("quantization_config") or {}
    if qc.get("quant_method") != "compressed-tensors":
        raise ValueError("Expected a compressed-tensors checkpoint")
    found = set()
    for name, g in (qc.get("config_groups") or {}).items():
        w = g.get("weights") or {}
        if g.get("input_activations"):
            raise ValueError(f"{name}: activations are quantized; only weight-only schemes have an exact training base")
        if w.get("type") != "int" or not w.get("symmetric") or w.get("strategy") != "group":
            raise ValueError(f"{name}: expected symmetric integer group weights, got {w}")
        if w.get("num_bits") not in (4, 8) or w.get("group_size") not in (16, 32, 64, 128):
            raise ValueError(f"{name}: unsupported bits/group {w.get('num_bits')}/{w.get('group_size')}")
        if w.get("actorder") == "group":
            raise ValueError(f"{name}: group activation order permutes groups (g_idx); not an affine layout")
        found.add((w["num_bits"], w["group_size"]))
    if len(found) != 1:
        raise ValueError(f"Expected one weight scheme, found {sorted(found)}")
    fmt = qc.get("format")
    if fmt not in (None, "pack-quantized"):
        raise ValueError(f"Expected pack-quantized storage, got {fmt}")
    return found.pop()


def unpack_int32(packed, bits, columns):
    """Signed integers from compressed-tensors pack-quantized storage (little-end first, offset binary)."""
    per = 32 // bits
    shifts = torch.arange(per, device=packed.device, dtype=torch.int32) * bits
    mask = (1 << bits) - 1
    u = (packed.to(torch.int32).unsqueeze(-1) >> shifts) & mask
    u = u.reshape(*packed.shape[:-1], packed.shape[-1] * per)[..., :columns]
    return u.to(torch.int16) - (1 << (bits - 1))


def library_unpack():
    """compressed-tensors' own unpacker as an independent check of unpack_int32, or None without the package.

    An installed package that has it in neither place is an error, so that the check cannot drop out unnoticed.
    """
    if importlib.util.find_spec("compressed_tensors") is None:
        return None
    try:
        from compressed_tensors.compressors.pack_quantized import unpack_from_int32
    except ModuleNotFoundError:  # before 0.15
        from compressed_tensors.compressors.quantized_compressors.pack_quantized import unpack_from_int32
    return unpack_from_int32


def to_affine(q, scale, bits, group):
    """Myron codes and FP16 (step, bias) grid for w = scale * q; raises if not exact."""
    if q.shape[-1] != scale.shape[-1] * group:
        raise ValueError(f"Scale shape {tuple(scale.shape)} does not match {tuple(q.shape)} with group {group}")
    step = scale.to(torch.float16)
    if not torch.equal(step.to(scale.dtype), scale) or not torch.isfinite(step).all():
        raise ValueError("A group scale is not exact in FP16; the base would not match the served weights")
    half = 1 << (bits - 1)
    bias = step * -half
    if not torch.equal(bias.float(), step.float() * -half):
        raise ValueError("A group bias is not exact in FP16")
    codes = (q + half).to(torch.uint8)
    if bits == 4:
        codes = codes[..., 0::2] | (codes[..., 1::2] << 4)
    grid = torch.stack((step, bias), dim=-1).contiguous()
    return codes.contiguous(), grid


def reference(q, scale, group):
    """The textbook dequantized BF16 weight: scale * q per group, rounded once to BF16."""
    return (q.float() * scale.float().repeat_interleave(group, dim=-1)).to(torch.bfloat16)
