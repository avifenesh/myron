"""Audit 2026-12-29, group `adapters`: LoRA merging, and the signature loader's trunks, experts, save and reload.

Reference: transformers 5.27 (`from_pretrained`, `use_experts_implementation`, the checkpoint conversion table) and
PEFT, where a loaded adapter brings its own rank, alpha and rsLoRA flag.
"""

from __future__ import annotations

import copy
import gc
import importlib
import itertools
import json
import os
import shutil
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

hf = pytest.importorskip("transformers", minversion="5.0.0")

import myron.adapters.moe_qlora as mq  # noqa: E402
import myron.hf as myron_hf  # noqa: E402
from myron.adapters import (  # noqa: E402
    LoRALinear,
    MoeExpertsLoRA,
    QuantizedLinear4bit,
    disable_adapters,
    load_hf_signature_classifier,
    load_signature_pretrained,
    merged_lora,
    save_signature_pretrained,
    wrap_hf_signature_backbone,
)
from myron.recipes import signature_varlen as sv  # noqa: E402
from myron.recipes.rl_grpo import make_hf_kv_rollout_generator  # noqa: E402

DECODER = {
    "vocab_size": 128,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "max_position_embeddings": 64,
    "attention_dropout": 0.0,
    "use_cache": False,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
}
MOE = {
    "num_experts": 4,
    "num_local_experts": 4,
    "n_routed_experts": 4,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 24,
    "moe_hidden_size": 32,
}
ENCODER = {
    "vocab_size": 128,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "max_position_embeddings": 66,
}


def _model(model_type: str, seed: int = 0, **config) -> nn.Module:
    torch.manual_seed(seed)
    return hf.AutoModel.from_config(hf.AutoConfig.for_model(model_type, **config)).float().eval()


def _classifier(source, **kw):
    args = {
        "n_target_classes": 5,
        "depths": (1, 2),
        "load_in_4bit": False,
        "compute_dtype": torch.float32,
        "lora_r": 0,
        "lora_dropout": 0.0,
        "sig_dim": 16,
        "prompt_dim": 12,
        "sub_centers": 2,
        "head_dropout": 0.0,
        "gradient_checkpointing": False,
        "device": "cpu",
    }
    return load_hf_signature_classifier(source, **{**args, **kw}).eval()


def _ids(rows: int = 2, width: int = 9, seed: int = 1) -> torch.Tensor:
    return torch.randint(3, 120, (rows, width), generator=torch.Generator().manual_seed(seed))


@torch.no_grad()
def _hidden(trunk: nn.Module, ids: torch.Tensor | None = None) -> torch.Tensor:
    ids = _ids() if ids is None else ids
    return trunk(input_ids=ids, attention_mask=torch.ones_like(ids)).last_hidden_state


def _randomize_lora(module: nn.Module, seed: int) -> None:
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            if name.endswith("lora_b"):
                p.copy_(torch.randn(p.shape, generator=gen) * 0.2)


# =====================================================================================
# L2-1, R7-7: merged_lora on quantized bases, and when folding fails half way
# =====================================================================================


class _PackedW8(nn.Module):
    """The surface of coserve's PackedLinear at 8 bits: `.weight` is the uint8 code matrix, [out, in] like a float one."""

    def __init__(self, codes: torch.Tensor, scale: float) -> None:
        super().__init__()
        self.out_features, self.in_features = codes.shape
        self.codes = nn.Parameter(codes, requires_grad=False)
        self.scale = scale
        self.bias = None

    @property
    def weight(self) -> torch.Tensor:
        return self.codes

    def dequantize_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        return (self.codes.float() - 128) * self.scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dequantize_weight())


def _coserve_packed_w8() -> nn.Module:
    pytest.importorskip("triton")
    from myron.coserve.base import PackedLinear

    codes = torch.randint(20, 235, (16, 16), dtype=torch.uint8)
    return PackedLinear(codes, torch.full((16, 1, 2), 1e-3, dtype=torch.float16), 8, 16)


QUANTIZED_BASES = {
    "nf4": lambda: QuantizedLinear4bit.from_float(torch.randn(16, 16) * 0.1, compute_dtype=torch.float32),
    "w8_codes": lambda: _PackedW8(torch.randint(20, 235, (16, 16), dtype=torch.uint8), 1e-3),
    "coserve_w8": _coserve_packed_w8,
}


class _TwoLinears(nn.Module):
    def __init__(self, second: nn.Module) -> None:
        super().__init__()
        self.first = LoRALinear(nn.Linear(16, 16, bias=False), rank=4, alpha=8.0)
        self.second = LoRALinear(second, rank=4, alpha=8.0)
        _randomize_lora(self, seed=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.second(self.first(x))

    def generate(self, **kw) -> torch.Tensor:
        return kw["input_ids"]


@pytest.mark.parametrize("kind", QUANTIZED_BASES)
@pytest.mark.parametrize("entry", ["merged_lora", "rollout_generator"])
def test_merged_lora_refuses_quantized_base_and_touches_nothing(kind: str, entry: str) -> None:
    torch.manual_seed(0)
    net = _TwoLinears(QUANTIZED_BASES[kind]())
    x = torch.randn(3, 16)
    first, packed = net.first.base.weight, net.second.base.weight
    before = (first.detach().clone(), packed.detach().clone())
    out = net(x).detach()
    generate = make_hf_kv_rollout_generator(net, pad_token_id=0, eos_token_ids=2)

    with pytest.raises(TypeError, match="second"):
        if entry == "merged_lora":
            with merged_lora(net):
                pass
        else:
            generate(lambda *_: None, first, torch.ones(1, 4, dtype=torch.long), 2)

    assert torch.equal(net.first.base.weight, before[0]) and torch.equal(net.second.base.weight, before[1])
    assert net.first.adapter_enabled and net.second.adapter_enabled
    assert torch.equal(net(x), out)
    net(x).sum().backward()
    assert net.first.lora_b.grad.abs().sum() > 0 and net.second.lora_b.grad.abs().sum() > 0


@pytest.mark.parametrize("use_dora", [False, True])
def test_merged_lora_restores_earlier_modules_when_a_later_fold_fails(monkeypatch, use_dora: bool) -> None:
    torch.manual_seed(0)
    net = nn.Sequential(
        LoRALinear(nn.Linear(8, 8), rank=2, use_dora=use_dora), LoRALinear(nn.Linear(8, 8), rank=2, use_dora=use_dora)
    )
    _randomize_lora(net, seed=3)
    x = torch.randn(2, 8)
    weights = [m.base.weight.detach().clone() for m in net]
    out = net(x).detach()
    with disable_adapters(net):
        base_out = net(x).detach()

    def out_of_memory(dtype=None):
        raise torch.OutOfMemoryError("no memory for the merged weight")

    monkeypatch.setattr(net[1], "delta_weight", out_of_memory)
    with pytest.raises(torch.OutOfMemoryError), merged_lora(net):
        pass
    monkeypatch.undo()

    assert all(m.adapter_enabled for m in net)
    assert all(torch.equal(m.base.weight, w) for m, w in zip(net, weights, strict=True))
    assert torch.equal(net(x), out)
    with disable_adapters(net):
        assert torch.equal(net(x), base_out)


def test_merged_lora_on_a_tied_head_leaves_the_embedding_alone() -> None:
    torch.manual_seed(0)
    embed = nn.Embedding(12, 8)
    head = nn.Linear(8, 12, bias=False)
    head.weight = embed.weight
    net = nn.Sequential(embed, LoRALinear(head, rank=2))
    _randomize_lora(net, seed=4)
    ids = torch.arange(12)[None]
    out = net(ids).detach()
    with merged_lora(net), torch.no_grad():
        torch.testing.assert_close(net(ids), out, atol=1e-6, rtol=1e-5)
    assert net[1].base.weight is embed.weight

