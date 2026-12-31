"""Read MLX affine weights without rounding uint32 codes through float32.

Expand each frozen projection once into BF16 for torch GEMMs. The only
parameters we change are already unquantized in the deployed assistant.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ..model import D2Config, DFlash2
from .fingerprint import language_name


class Affine:
    def __init__(self, path, *, group):
        self.root = Path(path)
        self.group = group
        self.config = json.loads((self.root / "config.json").read_text())
        q = self.config.get("quantization")
        self.converted = q is None
        if self.converted:
            q = self.config.get("quantization_config", {})
            if (
                group != 64
                or q.get("quant_method") != "mlx_affine"
                or q.get("modules") != "language_model"
            ):
                raise ValueError("expected MLX affine language export")
        self.quantization = q
        if (q["bits"], q["group_size"], q.get("mode", "affine")) != (
            4,
            group,
            "affine",
        ):
            raise ValueError(f"expected affine INT4, group size {group}")
        self.index = json.loads(
            (self.root / "model.safetensors.index.json").read_text()
        )
        mapping = self.index["weight_map"]
        self.names = {(language_name(k) if self.converted else k): k for k in mapping}
        if len(mapping) != len(self.names):
            raise ValueError("duplicate affine tensor name")
        self.shards = {name: mapping[key] for name, key in self.names.items()}
        for name in set(self.shards.values()):
            path = (self.root / name).resolve()
            if (
                Path(name).name != name
                or path.parent != self.root.resolve()
                or path.suffix != ".safetensors"
                or not path.is_file()
            ):
                raise ValueError(f"invalid shard {name}")

    def load(self, reference, device, dtype, *, prefix="", strict=True):
        used = set()
        out = {}
        with ExitStack() as stack:
            handles = {}

            def get(name):
                shard = self.shards[name]
                if shard not in handles:
                    handles[shard] = stack.enter_context(
                        safe_open(self.root / shard, framework="pt", device="cpu")
                    )
                used.add(name)
                return handles[shard].get_tensor(self.names[name])

            for k, template in reference.items():
                key = prefix + k
                raw = get(key)
                if self.converted and raw.dtype == torch.int32 and template.ndim == 2:
                    raw = raw.view(torch.uint32)
                if (
                    key.startswith("language_model.")
                    and template.ndim == 2
                    and raw.dtype != torch.uint32
                ):
                    raise ValueError(f"expected a packed Q24 projection for {key}")
                if raw.dtype == torch.uint32:
                    stem = key.removesuffix(".weight")
                    q = self.quantization.get(
                        self.names[key].removesuffix(".weight"), {}
                    )
                    if (
                        q.get("bits", 4),
                        q.get("group_size", self.group),
                        q.get("mode", "affine"),
                    ) != (4, self.group, "affine"):
                        raise ValueError(f"unexpected quantization override for {key}")
                    scales = get(stem + ".scales")
                    biases = get(stem + ".biases")
                    raw = _expand(raw, scales, biases, self.group, device, dtype)
                if raw.shape != template.shape or not raw.is_floating_point():
                    raise ValueError(
                        f"{key}: wrong shape or dtype {raw.shape} {raw.dtype}"
                    )
                out[k] = raw.to(device=device, dtype=dtype)
        if strict:
            extra = sorted({k for k in self.shards if k.startswith(prefix)} - used)
            if extra:
                raise ValueError(f"unexpected weights {extra[:4]}")
        return out


def _expand(raw, scales, biases, group, device, dtype):
    rows, words = raw.shape
    width = words * 8
    if (
        width % group
        or tuple(scales.shape) != (rows, width // group)
        or biases.shape != scales.shape
        or not scales.is_floating_point()
        or biases.dtype != scales.dtype
    ):
        raise ValueError("wrong affine group geometry or scale dtype")
    out = torch.empty((rows, width), dtype=dtype, device=device)
    # Shift signed integers then mask, including the high nibble. Keep only
    # a few million unpacked codes and scales live, even for the large head.
    shifts = torch.arange(0, 32, 4, device=device, dtype=torch.int32)
    stride = max(1, (1 << 22) // width)
    for start in range(0, rows, stride):
        idx = slice(start, start + stride)
        bits = raw[idx].view(torch.int32).to(device)
        codes = ((bits[..., None] >> shifts) & 15).reshape(len(bits), -1, group)
        s = scales[idx].to(device=device, dtype=torch.float32)
        b = biases[idx].to(device=device, dtype=torch.float32)
        # CPU parity runs may ask for FP32 compute. Reconstruct the stored
        # grid at serving precision before promoting, just as on CUDA.
        values = codes.float() * s[..., None] + b[..., None]
        out[idx].copy_(values.to(scales.dtype).reshape(-1, width))
    return out


def assistant(source, *, device, dtype, window):
    cfg = D2Config.from_json(source.root / "config.json")
    c = source.config
    draft = c["dflash_config"]
    if any(
        draft.get(k, c.get(k, 1.0)) != 1.0
        for k in ("output_multiplier", "input_embedding_scale")
    ) or draft.get("final_logit_softcapping", c.get("final_logit_softcapping")):
        raise ValueError(
            "expected Glimmer's unit draft scale and uncapped proposal head"
        )
    if (
        c.get("no_rope_layers")
        or not c.get("rope_is_neox_style", True)
        or c.get("hidden_act", "silu") != "silu"
        or c.get("attention_bias")
        or not 0 <= cfg.mask_token < cfg.vocab
        or not 1 <= cfg.top_k <= cfg.vocab
    ):
        raise ValueError("incompatible Glimmer draft geometry")
    if (
        cfg.causal
        or not 1 < window <= cfg.window
        or source.group != 128
        or "DFlash2DraftModel" not in source.config.get("architectures", [])
    ):
        raise ValueError(
            "expected Glimmer's noncausal G128 assistant and a valid context window"
        )
    with torch.device("meta"):
        m = DFlash2(replace(cfg, window=window))
    sd = source.load(m.state_dict(), device, dtype)
    m.load_state_dict(sd, assign=True)
    return m.requires_grad_(False).eval()


def _selected(key, mode):
    if key == "candidate_selector.hidden_projection.weight":
        return True
    if mode in ("selector", "joint") and key.startswith("candidate_selector."):
        return True
    return mode == "joint" and (
        key.endswith(
            ("_conv.kernel_projection.weight", "_conv.base_kernel", "norm.weight")
        )
    )


def trainable(model, mode):
    """FP32 masters for weights that remain BF16 in the shipped assistant."""
    if mode not in ("projection", "selector", "joint"):
        raise ValueError(f"invalid adaptation mode {mode}")
    model.requires_grad_(False)
    changed = {}
    for name, p in model.named_parameters():
        if _selected(name, mode):
            p.data = p.detach().float().clone()
            p.requires_grad_(True)
            changed[name] = p
    return changed


def export_assistant(source, changed, destination):
    """Atomically publish a new MLX directory. Never overwrite the reference."""
    deltas = {}
    out = Path(destination)
    if out.exists():
        raise FileExistsError(out)
    if not changed or any(
        not _selected(k, "joint") or k not in source.shards for k in changed
    ):
        raise ValueError("only unpacked trainable weights can be exported")
    if source.root.resolve() in out.resolve().parents:
        raise ValueError("destination must be outside the reference")
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".glimmer-") as tmp:
        stage = Path(tmp)
        for name in (
            "config.json",
            "model.safetensors.index.json",
            "LICENSE",
            "USAGE_POLICY.md",
        ):
            if (source.root / name).is_file():
                shutil.copyfile(source.root / name, stage / name)
        for shard in sorted(set(source.shards.values())):
            with safe_open(source.root / shard, framework="pt", device="cpu") as f:
                keys = f.keys()
                expected = {
                    k for k, filename in source.shards.items() if filename == shard
                }
                if set(keys) != expected:
                    raise ValueError(f"inconsistent weight index for {shard}")
                state = {k: f.get_tensor(k) for k in keys}
                for name, p in changed.items():
                    if source.shards[name] != shard:
                        continue
                    orig = state[name]
                    x = p.detach().to(device="cpu", dtype=orig.dtype).contiguous()
                    if (
                        not orig.is_floating_point()
                        or orig.shape != x.shape
                        or not torch.isfinite(x).all()
                    ):
                        raise ValueError(f"invalid export for {name}")
                    deltas[name] = {
                        "changed": int((x != orig).sum()),
                        "elements": x.numel(),
                    }
                    state[name] = x
                save_file(state, stage / shard, metadata=f.metadata())
        stage.rename(out)
    return deltas
