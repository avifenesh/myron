"""Text-only Qwen training backbones. No generation head, vision, MTP or KV cache."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from .weights import Packed, Routed


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    config: str
    index: str
    tokenizer: str
    manifest: str
    layers: int


SOURCES = {
    "q4": Source(
        "Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8",
        "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
        "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947",
        "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
        "b1ced9a2c47167db782018981ee5b6c7087dca76652d4e32c81673abc766f07e", 40,
    ),
    "q38": Source(
        "Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0",
        "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab",
        "77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df",
        "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
        "3ebc83ee545cc54cb2558d805802d4a4e9da42c316d1b248846debee545b99c9", 64,
    ),
}
TEXT = "model.language_model."
TABLE = "layers.1.ple.ple_embedding.ngram_embedding"
TARGETS = ("q_proj", "v_proj", "out_proj")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as src:
        while block := src.read(8 << 20):
            h.update(block)
    return h.hexdigest()


def download(name):
    from huggingface_hub import snapshot_download
    src = SOURCES[name]
    return Path(snapshot_download(
        src.repo, revision=src.revision,
        allow_patterns=["config.json", "model.safetensors.index.json", "*.safetensors",
                        "tokenizer-compat/tokenizer.json" if name == "q4" else "tokenizer.json"],
    ))


def tokenizer(name, root):
    from tokenizers import Tokenizer
    root = Path(root)
    path = root / ("tokenizer-compat/tokenizer.json" if name == "q4" and not (root / "drinkme.json").exists()
                   else "tokenizer.json")
    if sha256(path) != SOURCES[name].tokenizer:
        raise ValueError("Tokenizer differs from pinned source")
    return Tokenizer.from_file(str(path))


class Shards:
    def __init__(self, name, root, verify=True):
        self.name, self.root = name, Path(root)
        src = SOURCES[name]
        cfg, index = self.root / "config.json", self.root / "model.safetensors.index.json"
        if sha256(cfg) != src.config or sha256(index) != src.index:
            raise ValueError(f"Expected {src.repo}@{src.revision}")
        self.config = json.loads(cfg.read_bytes())["text_config"]
        self.index = json.loads(index.read_bytes())["weight_map"]
        if verify:
            manifest = "".join(f"{sha256(self.root / p)}  {p}\n" for p in sorted(set(self.index.values())))
            if hashlib.sha256(manifest.encode()).hexdigest() != src.manifest:
                raise ValueError("BF16 shard hashes differ from the source revision")

    def tensor(self, key):
        with safe_open(self.root / self.index[key], framework="pt", device="cpu") as file:
            return file.get_tensor(key)


class HostWords(nn.Module):
    """Frozen embedding; never move the full table to CUDA."""
    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def forward(self, ids):
        return F.embedding(ids.cpu(), self.weight).to(ids.device)


class HostNGrams(nn.Module):
    """Use Transformers' hash, history and EOS handling, replacing just the row gather."""
    def __init__(self, shards):
        super().__init__()
        self.parts = tuple(shards)
        if len(self.parts) != 128 or any(
            p.shape != (1_250_028, 128) or p.dtype != torch.bfloat16 or p.device.type != "cpu"
            for p in self.parts
        ):
            raise ValueError("Expected all 128 BF16 n-gram parts")
        # Transformers checks weight.device to place the row indices.
        self.weight = self.parts[0]

    def forward(self, ids):
        rows = ids.numpy().ravel()
        order = np.argsort(rows)
        ordered = rows[order]
        stride, width = self.weight.shape
        if ordered.size and (ordered[0] < 0 or ordered[-1] >= stride * len(self.parts)):
            raise IndexError("N-gram id out of range")
        offsets = np.searchsorted(ordered, np.arange(len(self.parts) + 1) * stride)
        result = np.empty((len(order), width), dtype=np.uint16)
        for i in np.nonzero(np.diff(offsets))[0]:
            ix = order[offsets[i]:offsets[i + 1]]
            result[ix] = self.parts[i].view(torch.uint16).numpy()[rows[ix] - i * stride]
        return torch.from_numpy(result).view(torch.bfloat16).view(*ids.shape, width)


def skeleton(name, config):
    from accelerate import init_empty_weights
    if name == "q4":
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            Qwen4MoeTextConfig as Config, Qwen4MoeTextModel as Text,
        )
    elif name == "q38":
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5TextConfig as Config, Qwen3_5TextModel as Text,
        )
    else:
        raise ValueError("Unknown text backbone")
    cfg = Config(**config)
    cfg.use_cache = False
    cfg._attn_implementation = "sdpa"
    if name == "q4":
        cfg._experts_implementation = "grouped_mm"
    with init_empty_weights(include_buffers=False):
        base = Text(cfg)
    return base.requires_grad_(False)


def matrix_layout(name, profile, key):
    """Return (bits, group) or None to keep this weight in original BF16."""
    if profile == "bf16":
        return None
    if profile not in ("a100", "l4"):
        raise ValueError("Profile must be a100 or l4")
    high = profile == "a100"
    if name == "q4":
        if key in ("mlp.experts.gate_up_proj", "mlp.experts.down_proj"):
            return (8, 64) if high else (4, 128)
        return None
    if key in ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
        return (8, 16) if high else (4, 64)
    if not high and key in (
        "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight",
        "self_attn.k_proj.weight", "self_attn.o_proj.weight",
    ):
        return 8, 64
    return None


def prepare(src, device="cuda"):
    """Build the small common state. Layers remain on meta until materialized."""
    base = skeleton(src.name, src.config)
    keys = {k.removeprefix(TEXT) for k in src.index if k.startswith(TEXT)}
    if src.name == "q4":
        parts = [f"{TABLE}.shard_{i}.weight" for i in range(128)]
        base.set_submodule(TABLE, HostNGrams(src.tensor(TEXT + p) for p in parts))
        keys.difference_update(parts)
    if set(base.state_dict()) != keys:
        raise ValueError(f"Text tensor census mismatch: {set(base.state_dict()) ^ keys}")
    embed = src.tensor(TEXT + "embed_tokens.weight")
    if embed.shape != base.embed_tokens.weight.shape or embed.dtype != torch.bfloat16:
        raise ValueError("Wrong token embedding")
    base.embed_tokens = HostWords(embed)
    base.rotary_emb.to(device)
    final = "hyper_connection_mixer" if src.name == "q4" else "norm"
    module = base.get_submodule(final)
    module.load_state_dict({k: src.tensor(TEXT + final + "." + k).to(device)
                            for k in module.state_dict()}, strict=True, assign=True)
    return base


def layer_weights(src, layer, i, profile, device="cuda", *, refit=2):
    """Load one block. Quantize one tensor at a time, including 3-D expert parameters."""
    packed = {}
    keep = {}
    for key, reference in layer.state_dict().items():
        x = src.tensor(f"{TEXT}layers.{i}.{key}")
        if x.shape != reference.shape or x.dtype != (torch.bfloat16 if reference.is_floating_point()
                                                     else reference.dtype):
            raise ValueError(f"Unexpected shape or dtype for {i}.{key}: {x.shape} {x.dtype}")
        layout = matrix_layout(src.name, profile, key)
        if layout:
            packed[key] = Packed.pack(x.to(device), *layout, refit=refit)
        else:
            keep[key] = x.to(device)
    return install(layer, packed, keep)


def install(layer, packed, keep):
    if "mlp.experts.gate_up_proj" in packed:
        layer.mlp.experts = Routed(packed.pop("mlp.experts.gate_up_proj"), packed.pop("mlp.experts.down_proj"))
    for key, weight in packed.items():
        module = key.removesuffix(".weight")
        if not isinstance(layer.get_submodule(module), nn.Linear):
            raise ValueError(f"Unknown projection {module}")
        layer.set_submodule(module, weight)
    # Include exactly the installed packed buffers in strict loading.
    keep.update({k: t for k, t in layer.named_buffers() if k.endswith((".codes", ".grid"))})
    layer.load_state_dict(keep, strict=True, assign=True)
    return layer.requires_grad_(False)


def load_base(src, profile, device="cuda"):
    if profile not in ("a100", "l4"):
        raise ValueError("Choose a100 or l4 for single-card training")
    base = prepare(src, device)
    for i, layer in enumerate(base.layers):
        layer_weights(src, layer, i, profile, device)
    if any(t.is_meta for t in (*base.parameters(), *base.buffers())):
        raise ValueError("Unloaded backbone tensor")
    return base


class Classifier(nn.Module):
    def __init__(self, base, *, rank=16, labels=18, checkpoint=True, last_layers=None):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        n = len(base.layers)
        depth = n if last_layers is None else last_layers
        if not 0 < depth <= n or rank < 1 or labels < 2:
            raise ValueError("Invalid layer count, LoRA rank or label count")
        if checkpoint:
            base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        lora = LoraConfig(
            r=rank, lora_alpha=2 * rank, lora_dropout=0., bias="none",
            target_modules=list(TARGETS), layers_to_transform=list(range(n - depth, n)),
            layers_pattern="layers",
        )
        self.backbone = get_peft_model(base, lora)
        self.head = nn.Linear(base.config.hidden_size, labels, device=next(base.parameters()).device,
                              dtype=torch.float32)

    def forward(self, input_ids, attention_mask, labels=None):
        # No language-model logits or token-level training loss. Keep the
        # punctuation and exact casing; pool only non-padding states.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                                   use_cache=False).last_hidden_state
        mask = attention_mask.unsqueeze(-1)
        pooled = (hidden.float() * mask).sum(1) / mask.sum(1).clamp_min(1)
        logits = self.head(pooled)
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return {"loss": loss, "logits": logits}
