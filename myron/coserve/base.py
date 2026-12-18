"""The served checkpoint as a frozen Myron base, so QLoRA trains on the exact weights vLLM serves."""

import json
from pathlib import Path

import torch
from torch import nn

from myron.quant.affine.weights import Packed

from .layout import reference, scheme, to_affine, unpack_int32


class PackedLinear(Packed):
    """A frozen packed matrix with the nn.Linear surface that LoRALinear reads."""

    def __init__(self, w, grid, bits, group, bias=None):
        super().__init__(w, grid, bits, group)
        self.bias = None if bias is None else nn.Parameter(bias, requires_grad=False)

    @property
    def weight(self):
        # LoRALinear reads only .weight.device from its base.
        return self.codes

    def dequantize_weight(self, dtype=None):
        from myron.quant.affine.kernels import decode
        w = decode(self.codes, self.grid, self.bits, self.group)
        return w if dtype is None else w.to(dtype)

    def forward(self, x):
        y = super().forward(x)
        return y if self.bias is None else y + self.bias


class Checkpoint:
    """Lazy tensor access across the safetensors shards of one directory."""

    def __init__(self, path):
        from safetensors import safe_open
        self.path = Path(path)
        self.config = json.loads((self.path / "config.json").read_text())
        files = sorted(self.path.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No safetensors in {self.path}")
        self._open = {f: safe_open(str(f), framework="pt") for f in files}
        self.where = {k: f for f, h in self._open.items() for k in h.keys()}

    def tensor(self, key):
        return self._open[self.where[key]].get_tensor(key)

    def quantized(self):
        return sorted(k[: -len(".weight_packed")] for k in self.where if k.endswith(".weight_packed"))


def import_linear(ckpt, name, bits, group, device):
    packed = ckpt.tensor(name + ".weight_packed").to(device)
    scale = ckpt.tensor(name + ".weight_scale").to(device)
    rows, cols = (int(v) for v in ckpt.tensor(name + ".weight_shape").tolist())
    if name + ".weight_g_idx" in ckpt.where:
        g = ckpt.tensor(name + ".weight_g_idx").to(device)
        if not torch.equal(g.long(), torch.arange(cols, device=device) // group):
            raise ValueError(f"{name}: permuted groups (g_idx); not an affine layout")
    if name + ".weight_zero_point" in ckpt.where:
        if ckpt.tensor(name + ".weight_zero_point").any():
            raise ValueError(f"{name}: nonzero zero points; expected symmetric weights")
    q = unpack_int32(packed, bits, cols)
    if q.shape != (rows, cols):
        raise ValueError(f"{name}: unpacked {tuple(q.shape)}, expected {(rows, cols)}")
    codes, grid = to_affine(q, scale.reshape(rows, cols // group), bits, group)
    bias = ckpt.tensor(name + ".bias").to(device=device, dtype=torch.bfloat16) if name + ".bias" in ckpt.where else None
    return PackedLinear(codes, grid, bits, group, bias), q, scale.reshape(rows, cols // group)


def load_base(path, device="cuda"):
    """The causal LM with every quantized linear as a PackedLinear and the rest in BF16, frozen."""
    from transformers import AutoConfig, AutoModelForCausalLM

    from myron.adapters.moe_qlora import _reinit_meta_buffer_submodules

    ckpt = Checkpoint(path)
    bits, group = scheme(ckpt.config)
    cfg = AutoConfig.from_pretrained(path)
    if hasattr(cfg, "quantization_config"):
        # The importer replaces the quantized layers itself; transformers must build plain ones.
        del cfg.quantization_config
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg).to(torch.bfloat16)
    names = ckpt.quantized()
    for name in names:
        if not isinstance(model.get_submodule(name), nn.Linear):
            raise ValueError(f"{name} is not a linear layer in {type(model).__name__}")
        model.set_submodule(name, import_linear(ckpt, name, bits, group, device)[0])
    rest = {}
    for key, t in model.state_dict(keep_vars=True).items():
        if t.is_meta:
            if key not in ckpt.where:
                continue
            rest[key] = ckpt.tensor(key).to(device=device, dtype=t.dtype if t.is_floating_point() else None)
    model.load_state_dict(rest, strict=False, assign=True)
    if getattr(cfg, "tie_word_embeddings", False):
        model.tie_weights()
    _reinit_meta_buffer_submodules(model, cfg, torch.device(device))
    missing = [k for k, t in model.state_dict(keep_vars=True).items() if t.is_meta]
    if missing:
        raise ValueError(f"Tensors missing from the checkpoint: {missing[:8]}")
    model.requires_grad_(False).eval()
    model.config.use_cache = False
    return model, dict(bits=bits, group=group, quantized_linears=len(names))


def _library_unpack():
    """compressed-tensors' own unpacker, when installed, as an independent check of unpack_int32."""
    try:
        from compressed_tensors.compressors.quantized_compressors.pack_quantized import unpack_from_int32
    except ImportError:
        return None
    return unpack_from_int32


def verify(path, device="cuda", limit=None):
    """Decode every imported matrix and compare it with the textbook dequantization, bit for bit.

    When compressed-tensors is installed, its unpacker must also agree with Myron's on every integer.
    """
    ckpt = Checkpoint(path)
    bits, group = scheme(ckpt.config)
    names = ckpt.quantized()[:limit]
    lib = _library_unpack()
    worst, unpack_mismatch = 0.0, 0
    for name in names:
        layer, q, scale = import_linear(ckpt, name, bits, group, device)
        diff = (layer.dequantize_weight().float() - reference(q, scale, group).float()).abs().max().item()
        worst = max(worst, diff)
        if lib is not None:
            theirs = lib(ckpt.tensor(name + ".weight_packed").to(device), bits, torch.Size(q.shape))
            unpack_mismatch += int(not torch.equal(theirs.to(torch.int16), q))
        del layer, q, scale
    return dict(bits=bits, group=group, checked=len(names), max_abs_diff=worst,
                library_unpack="compressed-tensors" if lib else None, unpack_mismatches=unpack_mismatch,
                exact=worst == 0.0 and unpack_mismatch == 0)


def inject(model, targets, rank, alpha):
    """Wrap matching PackedLinear modules in Myron's LoRALinear; returns the count."""
    from myron.adapters.lora import LoRALinear, matches_lora_target
    hits = [n for n, m in model.named_modules() if isinstance(m, PackedLinear) and matches_lora_target(n, targets)]
    for n in hits:
        model.set_submodule(n, LoRALinear(model.get_submodule(n), rank=rank, alpha=alpha))
    if not hits:
        raise ValueError(f"No packed linear matches {targets}")
    return len(hits)
