"""Audit 2026-12-29, group `adapters`: LoRA merging, and the signature loader's trunks, experts, save and reload.

Reference: transformers 5.27 (`from_pretrained`, `use_experts_implementation`, the checkpoint conversion table) and
PEFT, where a loaded adapter brings its own rank, alpha and rsLoRA flag.
"""

from __future__ import annotations

import copy
import errno
import gc
import importlib
import itertools
import json
import os
import shutil
import sys
import warnings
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
from myron.recipes.orthogonal_signature import SignatureBatch, compute_orthogonal_signature_loss  # noqa: E402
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
    """The surface of coserve's PackedLinear at 8 bits: `.weight` is the uint8 code matrix, [out, in] like a float."""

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
    """The real one. Its kernels are Triton on CUDA, take BF16 and pack at least 1,024 codes."""
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("the packed kernels need CUDA")
    from myron.coserve.base import PackedLinear

    codes = torch.randint(20, 235, (64, 16), dtype=torch.uint8, device="cuda")
    return PackedLinear(codes, torch.full((64, 1, 2), 1e-3, dtype=torch.float16, device="cuda"), 8, 16)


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
    if kind == "coserve_w8":
        net.first.base.to(torch.bfloat16)
        net, x = net.cuda(), x.to("cuda", torch.bfloat16)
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


# =====================================================================================
# R7-1: buffers a checkpoint does not carry
# =====================================================================================

# Their sinusoid table is computed from scratch, with frequencies in the default dtype of that moment.
SINUSOIDAL = {
    "vocab_size": 128,
    "n_embd": 64,
    "n_layer": 2,
    "n_head": 4,
    "rotary_dim": 16,
    "n_positions": 2048,
    "attn_pdrop": 0.0,
    "embd_pdrop": 0.0,
    "resid_pdrop": 0.0,
    "bos_token_id": 1,
    "eos_token_id": 2,
}
TRUNKS = {
    "bert": ENCODER,
    "roberta": ENCODER,
    "deberta-v2": ENCODER,
    "electra": {**ENCODER, "embedding_size": 32},
    "mpnet": ENCODER,
    "gemma3_text": DECODER,
    "diffllama": DECODER,
    "qwen3": DECODER,
    "gptj": SINUSOIDAL,
    "codegen": SINUSOIDAL,
}


@pytest.mark.parametrize("lora_r", [0, 4])
@pytest.mark.parametrize("model_type", TRUNKS)
def test_stream_loader_gives_the_from_pretrained_model(tmp_path: Path, model_type: str, lora_r: int) -> None:
    _model(model_type, seed=3, **TRUNKS[model_type]).save_pretrained(tmp_path)
    ref = hf.AutoModel.from_pretrained(tmp_path, dtype=torch.float32).eval()

    trunk = _classifier(tmp_path, lora_r=lora_r).backbone
    params = {n.replace(".base.", "."): p for n, p in trunk.named_parameters() if "lora_" not in n}
    assert params.keys() == dict(ref.named_parameters()).keys()
    for name, p in ref.named_parameters():
        assert torch.equal(params[name], p), name
        assert not params[name].requires_grad, name
    assert torch.equal(_hidden(trunk), _hidden(ref))


@pytest.mark.parametrize("model_type", [*TRUNKS, "glm4_moe", "deepseek_v4", "hy_v4"])
def test_stream_loader_keeps_from_pretrained_dtypes_and_buffers_in_bf16(tmp_path: Path, model_type: str) -> None:
    """Computed buffers, what is checkpoint state, and the tensors transformers keeps in FP32 (routing bias, sinks)."""
    _model(model_type, seed=3, **TRUNKS.get(model_type, {**DECODER, **MOE})).save_pretrained(tmp_path)
    ref = hf.AutoModel.from_pretrained(tmp_path, dtype=torch.bfloat16)

    trunk = _classifier(tmp_path, compute_dtype=torch.bfloat16).backbone
    got = {**dict(trunk.named_buffers()), **trunk.state_dict()}
    want = {**dict(ref.named_buffers()), **ref.state_dict()}
    assert got.keys() == want.keys()
    for name, t in want.items():
        assert got[name].dtype == t.dtype and torch.equal(got[name], t), name
    assert trunk.state_dict().keys() == ref.state_dict().keys()


def test_stream_loader_reads_the_original_bert_file(tmp_path: Path) -> None:
    """bert-base-uncased still has LayerNorm.gamma/beta names, a `bert.` prefix and a stored position_ids."""
    model = _model("bert", seed=3, **ENCODER)
    model.config.save_pretrained(tmp_path)
    old_names = {"LayerNorm.weight": "LayerNorm.gamma", "LayerNorm.bias": "LayerNorm.beta"}
    state = {}
    for k, v in model.state_dict().items():
        for new, old in old_names.items():
            k = k.replace(new, old)
        state[f"bert.{k}"] = v.clone()
    state["bert.embeddings.position_ids"] = torch.arange(66)[None]
    save_file(state, tmp_path / "model.safetensors")
    trunk = _classifier(tmp_path).backbone
    assert torch.equal(_hidden(trunk), _hidden(model))
    assert trunk.state_dict().keys() == model.state_dict().keys()


@pytest.mark.parametrize("prefix", ["", "model.", "language_model.", "language_model.model."])
def test_stream_loader_finds_a_text_trunk_under_a_prefix(tmp_path: Path, prefix: str) -> None:
    model = _model("qwen3_moe", seed=3, **DECODER, **MOE)
    model.save_pretrained(tmp_path)
    path = tmp_path / "model.safetensors"
    save_file({prefix + k: v for k, v in load_file(path).items()}, path)
    assert "layers.0.mlp.experts.0.up_proj.weight" in {k.removeprefix(prefix) for k in load_file(path)}
    torch.testing.assert_close(_hidden(_classifier(tmp_path).backbone), _hidden(model), atol=1e-6, rtol=1e-6)


def test_stream_loader_works_without_a_conversion_table(tmp_path: Path, monkeypatch) -> None:
    """transformers 4 has no `conversion_mapping`: its module trees carry the names of the checkpoint."""
    model = _model("qwen3", seed=3, **DECODER)
    model.config.save_pretrained(tmp_path)
    save_file({f"model.{k}": v.clone() for k, v in model.state_dict().items()}, tmp_path / "model.safetensors")
    monkeypatch.setitem(sys.modules, "transformers.conversion_mapping", None)
    assert torch.equal(_hidden(_classifier(tmp_path).backbone), _hidden(model))


@pytest.mark.parametrize("model_type", ["bert", "gemma3_text"])
def test_wrapping_a_model_does_not_turn_computed_buffers_into_checkpoint_state(model_type: str) -> None:
    model = _model(model_type, **TRUNKS[model_type])
    keys = set(model.state_dict())
    wrap_hf_signature_backbone(model, lora_r=0, compute_dtype=torch.float32, gradient_checkpointing=False)
    assert set(model.state_dict()) == keys


CAUSAL_LMS = {
    "GPTBigCodeForCausalLM": lambda: hf.GPTBigCodeConfig(
        vocab_size=128, n_embd=32, n_layer=2, n_head=4, n_positions=64
    ),
    "Gemma3ForCausalLM": lambda: hf.Gemma3TextConfig(**DECODER),
    "Qwen3ForCausalLM": lambda: hf.Qwen3Config(**DECODER),
    "GPTJForCausalLM": lambda: hf.GPTJConfig(**SINUSOIDAL),
    "CodeGenForCausalLM": lambda: hf.CodeGenConfig(**SINUSOIDAL),
}


@pytest.mark.parametrize("name", CAUSAL_LMS)
def test_meta_buffer_helper_keeps_the_weights_coserve_loaded(name: str) -> None:
    """coserve.load_base casts a meta model to BF16, assigns the checkpoint tensors, then calls the shared helper."""
    cfg = CAUSAL_LMS[name]()
    torch.manual_seed(5)
    source = getattr(hf, name)(cfg)
    with torch.device("meta"):
        model = getattr(hf, name)(cfg).to(torch.bfloat16)
    model.load_state_dict({k: v.to(torch.bfloat16) for k, v in source.state_dict().items()}, strict=False, assign=True)
    loaded = {n: (p, p.detach().clone()) for n, p in model.named_parameters()}

    mq._reinit_meta_buffer_submodules(model, cfg, torch.device("cpu"))

    for n, p in model.named_parameters():
        assert p is loaded[n][0] and torch.equal(p, loaded[n][1]), n
    for n, b in source.named_buffers():
        got = model.get_buffer(n)
        # Rotary frequencies stay FP32 in a BF16 model, as from_pretrained keeps them.
        assert got.dtype == (torch.bfloat16 if n.endswith("embed_scale") else b.dtype), n
        assert torch.equal(got, b.to(got.dtype)), n


# =====================================================================================
# R7-2: MoE expert modules whose gate or output is not plain SwiGLU
# =====================================================================================

EXPERT_CONFIG = {
    "_experts_implementation": "eager",
    "hidden_size": 32,
    "hidden_act": "silu",
    "mlp_hidden_act": "silu",
    "mlp_bias": False,
    "num_experts": 4,
    "num_local_experts": 4,
    "n_routed_experts": 4,
    "moe_num_experts": 4,
    "moe_intermediate_size": 24,
    "moe_hidden_size": 32,
    "moe_latent_size": None,
    "intermediate_size": 24,
    "swiglu_limit": 10.0,
    "swiglu_limits": [7.0],
    "limit_after_act": True,
    "swiglu_alpha": 1.702,
    "mlp_gate_softcap": 8.0,
    "mlp_up_softcap": 8.0,
    "post_norm_eps": 1e-8,
    "rms_norm_eps": 1e-6,
}
SUPPORTED_EXPERTS = {
    "qwen3_moe.Qwen3MoeExperts": (),
    "olmoe.OlmoeExperts": (),
    "mixtral.MixtralExperts": (),
    "deepseek_v4.DeepseekV4Experts": (),
    "bailing_hybrid.BailingHybridExperts": (0,),
    "step3p7.Step3p7Experts": (0,),
    "muse_spark.MuseSparkExperts": (),
    "inkling2.Inkling2Experts": (),
    "hy_v4.HYV4Experts": (),
    "glm5_next.Glm5NextTextExperts": (),
    "minimax_m3_vl.MiniMaxM3VLExperts": (),
}
REFUSED_EXPERTS = [
    "aria.AriaExperts",
    "gpt_oss.GptOssExperts",
    "openai_privacy_filter.OpenAIPrivacyFilterExperts",
    "llama4.Llama4TextExperts",
    "nemotron_h.NemotronHExperts",
]


def _hf_experts(name: str, *extra) -> nn.Module:
    model_type, cls = name.split(".")
    module = importlib.import_module(f"transformers.models.{model_type}.modeling_{model_type}")
    torch.manual_seed(5)
    experts = getattr(module, cls)(SimpleNamespace(**EXPERT_CONFIG), *extra)
    with torch.no_grad():
        for n, p in experts.named_parameters():
            p.normal_(1.0, 0.3) if "norm" in n else p.normal_(0.0, 0.25)
    return experts


def _routed_inputs(scale: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(6)
    x = torch.randn(16, 32, generator=gen) * scale
    index = torch.stack([torch.randperm(4, generator=gen)[:2] for _ in range(16)])
    return x, index, torch.softmax(torch.randn(16, 2, generator=gen), dim=-1)


# At 4.0 most pre-activations are past the swiglu limits, at 1.0 almost none.
@pytest.mark.parametrize("scale", [1.0, 4.0])
@pytest.mark.parametrize("name", SUPPORTED_EXPERTS)
def test_expert_wrapper_computes_what_the_hf_module_computes(name: str, scale: float) -> None:
    experts = _hf_experts(name, *SUPPORTED_EXPERTS[name])
    inputs = _routed_inputs(scale)
    for rank in (0, 4):
        wrapped = MoeExpertsLoRA.from_hf_experts(experts, load_in_4bit=False, compute_dtype=torch.float32, rank=rank)
        with torch.no_grad():
            torch.testing.assert_close(wrapped(*inputs), experts(*inputs), atol=1e-5, rtol=1e-5)
        assert {n for n, p in wrapped.named_parameters() if p.requires_grad} == {
            n for n, _ in wrapped.named_parameters() if "lora" in n
        }


@pytest.mark.parametrize("name", ["deepseek_v4.DeepseekV4Experts", "muse_spark.MuseSparkExperts"])
def test_expert_wrapper_keeps_gate_and_norm_in_4bit(name: str) -> None:
    experts = _hf_experts(name)
    wrapped = MoeExpertsLoRA.from_hf_experts(experts, load_in_4bit=True, compute_dtype=torch.float32, rank=0)
    with torch.no_grad():
        for e in range(4):
            experts.gate_up_proj[e] = wrapped.gate_up_4bit.dequantize_expert(e, torch.float32)
            experts.down_proj[e] = wrapped.down_4bit.dequantize_expert(e, torch.float32)
        inputs = _routed_inputs(4.0)
        torch.testing.assert_close(wrapped(*inputs), experts(*inputs), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "name", ["qwen3_moe.Qwen3MoeExperts", "deepseek_v4.DeepseekV4Experts", "muse_spark.MuseSparkExperts"]
)
@pytest.mark.parametrize("how", ["pickle", "deepcopy"])
def test_wrapped_experts_can_be_copied_and_pickled(tmp_path: Path, name: str, how: str) -> None:
    wrapped = MoeExpertsLoRA.from_hf_experts(_hf_experts(name), load_in_4bit=False, compute_dtype=torch.float32, rank=4)
    inputs = _routed_inputs(4.0)
    with torch.no_grad():
        want = wrapped(*inputs)
        if how == "pickle":
            torch.save(wrapped, tmp_path / "experts.pt")
            other = torch.load(tmp_path / "experts.pt", weights_only=False)
        else:
            other = copy.deepcopy(wrapped)
        assert torch.equal(other(*inputs), want)
        # The gate and norm of the copy use the copy's own parameters.
        for p in other.parameters():
            p.zero_()
        assert not other(*inputs).any()
        assert torch.equal(wrapped(*inputs), want)


class _UndeclaredClampedExperts(nn.Module):
    """Same parameters as an HF bank, but the clamp in its forward is not declared through the experts interface."""

    def __init__(self) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(4, 48, 32))
        self.down_proj = nn.Parameter(torch.randn(4, 32, 24))
        self.act_fn = nn.SiLU()


@pytest.mark.parametrize("name", [*REFUSED_EXPERTS, "undeclared"])
def test_expert_wrapper_refuses_what_it_cannot_reproduce(name: str) -> None:
    experts = _UndeclaredClampedExperts() if name == "undeclared" else _hf_experts(name)
    assert mq.is_hf_3d_experts_module(experts)
    with pytest.raises(TypeError, match=type(experts).__name__):
        MoeExpertsLoRA.from_hf_experts(experts, load_in_4bit=False, compute_dtype=torch.float32, rank=0)


def _clamped_moe_trunk(model_type: str) -> nn.Module:
    model = _model(model_type, **DECODER, **MOE)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "experts.gate_up_proj" in n:
                p.mul_(400)  # init std 0.02 becomes 8, so pre-activations pass the limit
            elif "post_expert_norm" in n:
                p.normal_(0.0, 0.3)
    return model


@pytest.mark.parametrize("model_type", ["qwen3_moe", "deepseek_v4", "muse_spark_text"])
def test_wrapped_moe_trunk_computes_what_the_hf_trunk_computes(model_type: str) -> None:
    model = _clamped_moe_trunk(model_type)
    trunk = wrap_hf_signature_backbone(
        copy.deepcopy(model), compute_dtype=torch.float32, lora_r=4, lora_dropout=0.0, gradient_checkpointing=False
    )
    assert any(isinstance(m, MoeExpertsLoRA) for m in trunk.modules())
    assert all("lora" in n for n, p in trunk.named_parameters() if p.requires_grad)
    torch.testing.assert_close(_hidden(trunk), _hidden(model), atol=2e-5, rtol=1e-4)


def test_linear_subclass_with_its_own_forward_is_left_alone(tmp_path: Path) -> None:
    """DeepSeek-V4's output projection is an nn.Linear subclass whose forward is block diagonal over head groups."""
    model = _model("deepseek_v4", **DECODER, **MOE)
    grouped = [n for n, m in model.named_modules() if type(m).__name__ == "DeepseekV4GroupedLinear"]
    assert grouped
    model.save_pretrained(tmp_path)
    for source in (tmp_path, copy.deepcopy(model)):
        trunk = _classifier(source, load_in_4bit=True, lora_r=4).backbone
        for name in grouped:
            kept = trunk.get_submodule(name)
            assert type(kept).__name__ == "DeepseekV4GroupedLinear" and not kept.weight.requires_grad
            assert torch.equal(kept.weight, model.get_submodule(name).weight)
        assert _hidden(trunk).isfinite().all()
    with pytest.raises(TypeError, match="o_a_proj"):
        _classifier(model, lora_r=4, lora_targets=("o_a_proj",))


@pytest.mark.parametrize("model_type", ["deepseek_v4", "glm_moe_dsa", "hy_v4"])
def test_causal_lm_trains_with_all_linear_around_the_layers_that_cannot_carry_lora(model_type: str) -> None:
    """Review of 30 December: only the signature loader left these layers out, and `myron train` still failed on them."""
    config = {**DECODER, "num_key_value_heads": 4, **MOE, **({} if model_type == "deepseek_v4" else {"index_topk": 4})}
    torch.manual_seed(0)
    model = hf.AutoModelForCausalLM.from_config(hf.AutoConfig.for_model(model_type, **config)).float()
    ids = _ids(2, 24)  # rows longer than index_topk, so that the indexer selects tokens
    with torch.no_grad():
        want = model.eval()(ids).logits
    wrapped = myron_hf.wrap_hf_causal_lm(
        model, lora_r=4, dtype=torch.float32, device="cpu", gradient_checkpointing=False, load_tokenizer=False
    )
    logits = F.linear(wrapped.backbone_fn(ids), wrapped.lm_head_weight)
    torch.testing.assert_close(logits, want, atol=1e-5, rtol=1e-5)
    logits.square().mean().backward()
    adapted = {n for n, m in wrapped.trunk.named_modules() if isinstance(m, LoRALinear)}
    assert {n.rpartition(".")[2] for n in adapted} >= {"gate_proj", "up_proj", "down_proj"}
    plain = ("o_a_proj", "compressor.", "indexer.weights_proj")
    assert not [n for n in adapted if any(part in n for part in plain)]


@pytest.mark.parametrize("model_type", ["glm_moe_dsa", "hy_v4"])
def test_sparse_attention_indexer_is_neither_quantized_nor_adapted(model_type: str) -> None:
    """The indexer casts its input to `weights_proj.weight.dtype`, so transformers keeps that layer out of 4-bit."""
    # Both use MLA, with one key per head. With fewer key heads the plain GLM model fails as well, except on macOS,
    # where the attention kernel does not compare the shapes.
    model = _model(model_type, **{**DECODER, "num_key_value_heads": 4}, **MOE, index_topk=4)
    ids = _ids(2, 24)  # rows longer than index_topk, so that the indexer selects tokens
    adapted = wrap_hf_signature_backbone(
        copy.deepcopy(model), compute_dtype=torch.float32, lora_r=4, lora_dropout=0.0, gradient_checkpointing=False
    )
    torch.testing.assert_close(_hidden(adapted, ids), _hidden(model, ids), atol=1e-6, rtol=1e-6)

    quantized = wrap_hf_signature_backbone(
        copy.deepcopy(model), load_in_4bit=True, compute_dtype=torch.float32, lora_r=0, gradient_checkpointing=False
    )
    with torch.no_grad():
        for name, q in quantized.named_modules():
            if isinstance(q, QuantizedLinear4bit):
                model.get_submodule(name).weight.copy_(q.dequantize_weight(torch.float32))
            elif isinstance(q, MoeExpertsLoRA):
                experts = model.get_submodule(name)
                for e in range(q.num_experts):
                    experts.gate_up_proj[e] = q.gate_up_4bit.dequantize_expert(e, torch.float32)
                    experts.down_proj[e] = q.down_4bit.dequantize_expert(e, torch.float32)
    torch.testing.assert_close(_hidden(quantized, ids), _hidden(model, ids), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("load_in_4bit", [False, True])
def test_explicit_target_that_must_stay_plain_is_refused(load_in_4bit: bool) -> None:
    """T5's feed-forward reads `wo.weight.dtype`. "all-linear" leaves `wo` out; asking for it by name is an error."""
    common = {"load_in_4bit": load_in_4bit, "compute_dtype": torch.float32, "lora_r": 4, "lora_dropout": 0.0}

    def encoder() -> nn.Module:
        torch.manual_seed(0)
        cfg = hf.T5Config(vocab_size=128, d_model=32, d_ff=64, d_kv=8, num_layers=2, num_heads=4, dropout_rate=0.0)
        return hf.T5EncoderModel(cfg).eval()

    for targets in (("wo",), ("q", "v", "wo"), r".*\.wo"):
        with pytest.raises(TypeError, match=r"DenseReluDense\.wo .*FP32"):
            wrap_hf_signature_backbone(encoder(), lora_targets=targets, gradient_checkpointing=False, **common)
    trunk = _classifier(encoder(), **common).backbone
    adapted = {n.rpartition(".")[2] for n, m in trunk.named_modules() if isinstance(m, LoRALinear)}
    assert adapted == {"q", "k", "v", "o", "wi"}
    assert _hidden(trunk).isfinite().all()


def test_target_name_shared_with_a_plain_layer_can_be_narrowed() -> None:
    """DeepSeek-V4 has a `kv_proj` in the attention and one in its compressor, which transformers keeps in FP32."""
    model = _model("deepseek_v4", **DECODER, **MOE)
    common = {"lora_r": 4, "lora_moe_experts": False}
    with pytest.raises(TypeError, match=r"compressor\.kv_proj .*FP32.*lora_targets"):
        _classifier(copy.deepcopy(model), lora_targets=("kv_proj",), **common)
    trunk = _classifier(model, lora_targets=("self_attn.kv_proj",), **common).backbone
    adapted = [n for n, m in trunk.named_modules() if isinstance(m, LoRALinear)]
    assert adapted == ["layers.0.self_attn.kv_proj", "layers.1.self_attn.kv_proj"]


def test_wrapping_in_4bit_frees_the_original_banks() -> None:
    model = _clamped_moe_trunk("deepseek_v4")
    banks = [weakref.ref(m.gate_up_proj) for m in model.modules() if mq.is_hf_3d_experts_module(m)]
    assert banks
    wrap_hf_signature_backbone(model, load_in_4bit=True, compute_dtype=torch.float32, gradient_checkpointing=False)
    gc.collect()
    assert all(ref() is None for ref in banks)


@pytest.mark.parametrize("model_type", ["gpt_oss", "nemotron_h"])
@pytest.mark.parametrize("from_path", [False, True])
def test_experts_that_cannot_be_wrapped_stay_dense_and_frozen(tmp_path: Path, model_type: str, from_path: bool) -> None:
    """Review of 30 December: the default call refused trunks that it used to load without a word about their experts."""
    model = _model(model_type, **DECODER, **MOE)
    ref = _hidden(model)
    banks = {n: m for n, m in model.named_modules() if mq.is_hf_3d_experts_module(m)}
    model.save_pretrained(tmp_path)
    for four_bit, expert_lora in ((True, True), (True, False), (False, True)):
        source = tmp_path if from_path else copy.deepcopy(model)
        with pytest.warns(UserWarning, match=rf"{type(next(iter(banks.values()))).__name__}.* stay dense and frozen"):
            trunk = _classifier(source, lora_r=4, load_in_4bit=four_bit, lora_moe_experts=expert_lora).backbone
        for name, bank in banks.items():
            kept = trunk.get_submodule(name)
            assert type(kept) is type(bank) and not any(p.requires_grad for p in kept.parameters())
            assert all(map(torch.equal, kept.parameters(), bank.parameters()))
        assert any(isinstance(m, LoRALinear) for m in trunk.modules())
        torch.testing.assert_close(_hidden(trunk), ref, atol=float("inf") if four_bit else 1e-6, rtol=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _classifier(tmp_path if from_path else model, lora_r=4, load_in_4bit=False, lora_moe_experts=False)


# =====================================================================================
# R7-3: which trunks may train through the packed variable-length attention
# =====================================================================================

PACKED_TRUNKS = [
    "apertus", "apertus1p5_text", "arcee", "aria_text", "bitnet", "cohere", "ernie4_5", "ernie4_5_moe", "flex_olmo",
    "gemma", "glm", "glm4", "glm4_moe", "granite", "granite_docling_text", "granitemoe", "granitemoeshared", "helium",
    "hunyuan_v1_dense", "hunyuan_v1_moe", "hy_v3", "hyperclovax", "jais2", "llama", "mellum", "minicpm5_moe",
    "minimax_m2", "minimax_m3_vl_text", "ministral3", "mistral", "mixtral", "molmo2_text", "molmo3_text", "nanochat",
    "olmo", "olmo2", "olmoe", "persimmon", "phi", "phi3", "phimoe", "qwen2", "qwen3", "qwen3_moe", "qwen3_vl_moe_text",
    "qwen3_vl_text", "seed_oss", "smollm3", "solar_open", "starcoder2",
]  # fmt: skip
# Attention sinks and top-k indices, top-k indices alone, a state-space mixer, a convolution before attention.
UNPACKED_TRUNKS = {"hy_v4": {}, "glm_moe_dsa": {"index_topk": 4}, "falcon_h1": {}, "zaya": {"num_experts_per_tok": 1}}
LENGTHS = [5, 2, 11, 3]


def _varlen_reference(q, k, v, offsets, maximum, scale):
    """CPU stand-in for the CUDA-only varlen_attn."""
    out, repeats = [], q.shape[1] // k.shape[1]
    for a, b in itertools.pairwise(offsets.tolist()):
        qs, ks, vs = (t[a:b].transpose(0, 1).unsqueeze(0) for t in (q, k, v))
        ks, vs = ks.repeat_interleave(repeats, 1), vs.repeat_interleave(repeats, 1)
        row = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True, scale=scale)
        out.append(row.squeeze(0).transpose(0, 1))
    return torch.cat(out)


def _padded_batch() -> tuple[torch.Tensor, torch.Tensor]:
    return _ids(4, 11), (torch.arange(11)[None] < torch.tensor(LENGTHS)[:, None]).long()


@pytest.mark.parametrize("model_type", PACKED_TRUNKS)
def test_auto_packed_trunk_matches_unpadded_rows(monkeypatch, model_type: str) -> None:
    monkeypatch.setattr(sv, "_kernel", _varlen_reference)
    trunk = _model(model_type, **DECODER, **MOE, sliding_window=None)
    assert mq._supports_packed_varlen(trunk)
    ids, mask = _padded_batch()
    with torch.no_grad():
        packed = sv.packed_varlen_states(trunk, ids, mask, (0, 1, 2), 0.0)
        for i, n in enumerate(LENGTHS):
            row = trunk(input_ids=ids[i : i + 1, :n], output_hidden_states=True).hidden_states
            for depth, state in enumerate(row):
                torch.testing.assert_close(packed[depth][i, :n], state[0], atol=5e-6, rtol=1e-5)


def test_every_auto_packed_trunk_is_covered_above() -> None:
    names = {type(_model(t, **DECODER, **MOE)).__name__ for t in PACKED_TRUNKS}
    assert names == sv.PACKED_VARLEN_TRUNKS


@pytest.mark.parametrize("model_type", UNPACKED_TRUNKS)
def test_trunk_that_mixes_tokens_another_way_is_not_packed(monkeypatch, model_type: str) -> None:
    monkeypatch.setattr(sv, "_kernel", _varlen_reference)
    trunk = _model(model_type, **{**DECODER, **MOE, **UNPACKED_TRUNKS[model_type]})
    assert not mq._supports_packed_varlen(trunk)
    assert _classifier(copy.deepcopy(trunk)).training_batching.packed_varlen is False
    with pytest.raises(ValueError, match=type(trunk).__name__):
        _classifier(copy.deepcopy(trunk), packed_varlen=True)
    with pytest.raises(ValueError, match=type(trunk).__name__):
        sv.packed_varlen_states(trunk, *_padded_batch(), (2,), 0.0)


@pytest.mark.parametrize("extra", ["s_aux", "indices", "attention_mask"])
def test_packed_kernel_refuses_inputs_it_would_ignore(monkeypatch, extra: str) -> None:
    monkeypatch.setattr(sv, "_kernel", _varlen_reference)
    rows = sv._Rows(torch.tensor([0, 3, 5]), 3)
    q = torch.randn(1, 4, 5, 8)
    module = SimpleNamespace(is_causal=True)
    kw = {"attention_mask": None, "position_ids": torch.arange(5)[None], "use_cache": False, "myron_varlen_rows": rows}
    assert sv._attention(module, q, q, q, **kw)[0].shape == (1, 5, 4, 8)
    with pytest.raises(ValueError, match=extra):
        sv._attention(module, q, q, q, **{**kw, extra: torch.zeros(1, 1, 5, 5)})


# =====================================================================================
# R7-6: checkpoint layouts
# =====================================================================================

# One key of each family's Hub layout, whose names differ from the module tree's.
HUB_LAYOUTS = {
    "mixtral": "model.layers.0.block_sparse_moe.experts.0.w1.weight",
    "minimax_m2": "model.layers.0.block_sparse_moe.experts.0.w1.weight",
    "phimoe": "model.layers.0.block_sparse_moe.gate.weight",
    "olmoe": "model.layers.0.mlp.experts.0.gate_proj.weight",
    "deepseek_v4": "layers.0.ffn.experts.0.w1.weight",
    "muse_spark_text": "layers.0.mlp.experts.post_expert_norm.weight",
}


def _save_hub_layout(model: nn.Module, out: Path) -> dict[str, str]:
    """Save as the Hub checkpoint of the family is, in several shards. Returns the shard of every key."""
    if HUB_LAYOUTS[model.config.model_type].startswith("model."):
        lm = hf.AutoModelForCausalLM.from_config(model.config).float()
        lm.base_model.load_state_dict(model.state_dict())
        model = lm
    model.save_pretrained(out, max_shard_size="60KB")
    return json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]


@pytest.mark.parametrize("load_in_4bit", [False, True])
@pytest.mark.parametrize("model_type", HUB_LAYOUTS)
def test_stream_loader_reads_hub_moe_layouts(tmp_path: Path, model_type: str, load_in_4bit: bool) -> None:
    model = _clamped_moe_trunk(model_type)
    keys = _save_hub_layout(model, tmp_path)
    assert HUB_LAYOUTS[model_type] in keys
    ref = hf.AutoModel.from_pretrained(tmp_path, dtype=torch.float32).eval()
    assert torch.equal(_hidden(ref), _hidden(model))

    streamed = _classifier(tmp_path, load_in_4bit=load_in_4bit).backbone
    wrapped = _classifier(ref, load_in_4bit=load_in_4bit).backbone
    want = wrapped.state_dict()
    assert streamed.state_dict().keys() == want.keys()
    for name, t in streamed.state_dict().items():
        assert torch.equal(t, want[name]), name
    if not load_in_4bit:
        torch.testing.assert_close(_hidden(streamed), _hidden(model), atol=2e-5, rtol=1e-4)


def test_stream_loader_reports_a_missing_expert(tmp_path: Path) -> None:
    keys = _save_hub_layout(_clamped_moe_trunk("mixtral"), tmp_path)
    lost = "model.layers.1.block_sparse_moe.experts.2.w3.weight"
    shard = tmp_path / keys[lost]
    save_file({k: v for k, v in load_file(shard).items() if k != lost}, shard)
    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    del index["weight_map"][lost]
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(KeyError, match=r"layers\.1\.mlp\.experts"):
        _classifier(tmp_path)


@pytest.mark.parametrize(
    ("change", "message"),
    [(lambda w: w.to(torch.float8_e4m3fn), "float8_e4m3fn"), (lambda w: w[:, :-1].contiguous(), "shape")],
    ids=["quantized", "wrong_shape"],
)
def test_stream_loader_refuses_weights_it_would_misread(tmp_path: Path, change, message: str) -> None:
    model = _model("qwen3", **DECODER)
    model.config.save_pretrained(tmp_path)
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    state["norm.weight"] = change(state["norm.weight"][None])[0].contiguous()
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match=message):
        _classifier(tmp_path)


# =====================================================================================
# R7-4 and R7-5: saving and reloading a trained signature classifier
# =====================================================================================


@pytest.fixture(scope="module")
def olmoe_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("olmoe")
    _model("olmoe", seed=8, **DECODER, **MOE).save_pretrained(out)
    return out


def _trained(source: Path, seed: int, **kw) -> nn.Module:
    clf = _classifier(source, **{"lora_r": 4, "lora_alpha": 8.0, **kw})
    _randomize_lora(clf.backbone, seed)
    gen = torch.Generator().manual_seed(seed + 100)
    with torch.no_grad():
        for p in (*clf.readout.parameters(), *clf.head.parameters()):
            p.add_(torch.randn(p.shape, generator=gen) * 0.1)
        for m in clf.backbone.modules():
            if isinstance(m, MoeExpertsLoRA) and m.rank > 0:
                m.gate_up_lora_b.copy_(torch.randn(m.gate_up_lora_b.shape, generator=gen) * 0.2)
                m.down_lora_b.copy_(torch.randn(m.down_lora_b.shape, generator=gen) * 0.2)
    return clf


@torch.no_grad()
def _outputs(clf: nn.Module) -> tuple[torch.Tensor, ...]:
    ids = _ids(3, 10)
    return (_hidden(clf.backbone, ids), *clf(ids, torch.ones_like(ids)))


def _same(a: tuple[torch.Tensor, ...], b: tuple[torch.Tensor, ...]) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a, b, strict=True))


def _experts_of(clf: nn.Module) -> list[MoeExpertsLoRA]:
    return [m for m in clf.backbone.modules() if isinstance(m, MoeExpertsLoRA)]


@pytest.mark.parametrize(
    "trained", [{}, {"use_rslora": True}, {"lora_r": 1}, {"lora_alpha": 3.0, "lora_dropout": 0.25}], ids=str
)
@pytest.mark.parametrize(
    "rebuilt", [{}, {"lora_alpha": 32.0}, {"use_rslora": True}, {"lora_r": 2}, {"lora_r": 0}], ids=str
)
def test_reload_restores_the_exported_expert_adapter(tmp_path: Path, olmoe_dir: Path, trained, rebuilt) -> None:
    clf = _trained(olmoe_dir, 3, **trained)
    fresh = _classifier(olmoe_dir, **{"lora_r": 4, "lora_alpha": 8.0, **rebuilt})
    n = load_signature_pretrained(fresh, save_signature_pretrained(clf, tmp_path / "out"))

    assert n == sum(p.requires_grad for p in clf.parameters()) + 1  # and which first token the readout leaves out
    for got, want in zip(_experts_of(fresh), _experts_of(clf), strict=True):
        for setting in ("rank", "alpha", "use_rslora", "scaling"):
            assert getattr(got, setting) == getattr(want, setting), setting
        assert getattr(got.drop, "p", 0.0) == getattr(want.drop, "p", 0.0)
        assert all(p.requires_grad for name, p in got.named_parameters() if "lora" in name)
    assert _same(_outputs(fresh), _outputs(clf))


def test_reload_keeps_parameter_objects_of_an_equal_rank(tmp_path: Path, olmoe_dir: Path) -> None:
    out = save_signature_pretrained(_trained(olmoe_dir, 3), tmp_path / "out")
    fresh = _classifier(olmoe_dir, lora_r=4, lora_alpha=32.0)
    before = {n: p for n, p in fresh.named_parameters() if p.requires_grad}
    load_signature_pretrained(fresh, out)
    assert all(p is before[n] for n, p in fresh.named_parameters() if p.requires_grad)


def _drop_expert_settings(out: Path) -> None:
    """What exports looked like before the expert settings were stored with the tensors."""
    path = out / "moe_experts_lora.safetensors"
    save_file(load_file(path), path)


def test_export_without_expert_settings_takes_them_from_the_peft_config(tmp_path: Path, olmoe_dir: Path) -> None:
    clf = _trained(olmoe_dir, 3, use_rslora=True)
    out = save_signature_pretrained(clf, tmp_path / "out")
    _drop_expert_settings(out)
    fresh = _classifier(olmoe_dir, lora_r=4, lora_alpha=32.0)
    load_signature_pretrained(fresh, out)
    assert _same(_outputs(fresh), _outputs(clf))


@pytest.mark.parametrize("case", ["no_2d_adapter", "alpha_differs_per_module"])
def test_export_without_expert_settings_takes_the_classifiers_when_nothing_else_settles_them(
    tmp_path: Path, olmoe_dir: Path, case: str
) -> None:
    """Review of 30 December: these older exports loaded before the branch and were refused in it."""
    clf = _trained(olmoe_dir, 3, **({"lora_targets": ("no_such_layer",)} if case == "no_2d_adapter" else {}))
    if case == "alpha_differs_per_module":
        first = next(m for m in clf.backbone.modules() if isinstance(m, LoRALinear))
        first.reset_adapter(alpha=2.0, dropout=0.0, use_rslora=False, use_dora=False)
    out = save_signature_pretrained(clf, tmp_path / "out")
    _drop_expert_settings(out)
    alpha = _experts_of(clf)[0].alpha
    fresh = _classifier(olmoe_dir, lora_r=4, lora_alpha=alpha)
    with pytest.warns(UserWarning, match=rf"does not record .* alpha={alpha}, use_rslora=False"):
        load_signature_pretrained(fresh, out)
    assert _same(_outputs(fresh), _outputs(clf))
    with pytest.raises(ValueError, match="shape"):  # its rank is known, and is not the classifier's
        load_signature_pretrained(_classifier(olmoe_dir, lora_r=2, lora_alpha=alpha), out)


@pytest.mark.parametrize("kw", [{}, {"lora_targets": ("no_such_layer",)}, {"lora_moe_experts": False}], ids=str)
def test_second_lora_on_the_same_trunk_is_refused(kw: dict[str, object]) -> None:
    """Review of 30 December: a second fold on one trunk object trained on top of the first fold's adapters."""
    trunk = _model("olmoe", **DECODER, **MOE)
    _classifier(trunk, lora_r=4, load_in_4bit=False, **kw)
    before = [(n, type(m)) for n, m in trunk.named_modules()]
    with pytest.raises(ValueError, match="already carries LoRA"):
        _classifier(trunk, lora_r=4, load_in_4bit=False, **kw)
    assert [(n, type(m)) for n, m in trunk.named_modules()] == before


def _edit_expert_file(out: Path, rename=lambda k: k, change=lambda k, v: v) -> None:
    path = out / "moe_experts_lora.safetensors"
    with safe_open(path, framework="pt") as f:
        meta = {k: rename(v) for k, v in (f.metadata() or {}).items()}
    edited = {rename(k): change(k, v) for k, v in load_file(path).items()}
    save_file({k: v for k, v in edited.items() if v is not None}, path, metadata=meta)


@pytest.mark.parametrize(
    ("edit", "error"),
    [
        ({"rename": lambda k: k.replace("layers.1.", "layers.7.")}, KeyError),
        ({"change": lambda k, v: None if k == "layers.1.mlp.experts.down_lora_b" else v}, KeyError),
        ({"change": lambda k, v: v[:1].clone() if k == "layers.1.mlp.experts.down_lora_b" else v}, ValueError),
    ],
    ids=["unknown_module", "missing_tensor", "wrong_shape"],
)
def test_reload_refuses_an_expert_adapter_that_does_not_fit(tmp_path: Path, olmoe_dir: Path, edit, error) -> None:
    out = save_signature_pretrained(_trained(olmoe_dir, 3), tmp_path / "out")
    _edit_expert_file(out, **edit)
    fresh = _classifier(olmoe_dir, lora_r=4)
    before = _outputs(fresh)
    with pytest.raises(error, match=r"layers\.[17]\.mlp\.experts"):
        load_signature_pretrained(fresh, out)
    assert _same(_outputs(fresh), before)


@pytest.mark.parametrize("older", [{}, {"lora_moe_experts": False}], ids=["2d_and_experts", "2d_only"])
def test_export_without_lora_replaces_an_older_lora_export(tmp_path: Path, olmoe_dir: Path, older) -> None:
    out = save_signature_pretrained(_trained(olmoe_dir, 3, **older), tmp_path / "out")
    plain = _trained(olmoe_dir, 4, lora_r=0)
    save_signature_pretrained(plain, out)
    fresh = _classifier(olmoe_dir)
    load_signature_pretrained(fresh, out)
    assert not any(isinstance(m, LoRALinear) for m in fresh.backbone.modules())
    assert _same(_outputs(fresh), _outputs(plain))


def test_reload_never_mixes_an_export_with_other_trained_lora(tmp_path: Path, olmoe_dir: Path) -> None:
    head_only = save_signature_pretrained(_trained(olmoe_dir, 4, lora_r=0), tmp_path / "head_only")
    no_experts = _trained(olmoe_dir, 4, lora_moe_experts=False)
    no_experts_dir = save_signature_pretrained(no_experts, tmp_path / "no_experts")
    for out in (head_only, no_experts_dir):
        with pytest.raises(ValueError, match="LoRA"):
            load_signature_pretrained(_trained(olmoe_dir, 3), out)
    # Untrained adapters change nothing, so a classifier built with them still loads the export exactly.
    fresh = _classifier(olmoe_dir, lora_r=4)
    load_signature_pretrained(fresh, no_experts_dir)
    assert _same(_outputs(fresh), _outputs(no_experts))


@torch.no_grad()
def _on_left_padded_rows(clf: nn.Module) -> torch.Tensor:
    return clf(_ids(3, 10), (torch.arange(10)[None] >= torch.tensor([0, 3, 6])[:, None]).long())[0]


def test_an_export_keeps_the_rule_its_head_was_trained_with(tmp_path: Path, olmoe_dir: Path) -> None:
    """Which token of a left-padded row the readout leaves out has changed. An export from before says nothing."""
    out = save_signature_pretrained(_trained(olmoe_dir, 3), tmp_path / "out")
    head = out / "signature_head.safetensors"
    new = _classifier(olmoe_dir, lora_r=4)
    load_signature_pretrained(new, out)
    before = load_file(head)
    del before["readout.first_token_of_row"]
    save_file(before, head)
    old = _classifier(olmoe_dir, lora_r=4)
    load_signature_pretrained(old, out)
    assert _same(_outputs(old), _outputs(new))
    assert not torch.equal(_on_left_padded_rows(old), _on_left_padded_rows(new))
    # Column 0 holds no token of the padded rows, so there the older rule leaves nothing out.
    old_scores = _on_left_padded_rows(old)
    old.readout.drop_first_token = False
    torch.testing.assert_close(old_scores[1:], _on_left_padded_rows(old)[1:])
    old.readout.drop_first_token = True

    for clf in (old, new):
        again = _classifier(olmoe_dir, lora_r=4)
        load_signature_pretrained(again, save_signature_pretrained(clf, tmp_path / "again"))
        assert torch.equal(_on_left_padded_rows(again), _on_left_padded_rows(clf))


def test_an_export_keeps_the_sub_centre_temperature_of_its_head(tmp_path: Path, olmoe_dir: Path) -> None:
    """The scores depend on it. A classifier built with one of its own keeps that, and an older export does not name it."""
    built = lambda temp: _classifier(olmoe_dir, lora_r=0, sub_centers=3, subcenter_temp=temp)
    clf = built(0.12)
    out = save_signature_pretrained(clf, tmp_path / "out")
    fresh, other = built(0.0), built(0.2)
    for model in (fresh, other):
        load_signature_pretrained(model, out)
    assert _same(_outputs(fresh), _outputs(clf)) and (fresh.head.subcenter_temp, other.head.subcenter_temp) == (0.12, 0.2)
    head = out / "signature_head.safetensors"
    save_file(load_file(head), head)
    older = built(0.0)
    load_signature_pretrained(older, out)
    assert older.head.subcenter_temp == 0.0 and not _same(_outputs(older), _outputs(clf))
    # One classifier that scores several exports, as for an ensemble, is each of them in turn.
    exports = [(temp, save_signature_pretrained(built(temp), tmp_path / f"of {temp}")) for temp in (0.3, 0.0, 0.2)]
    for temp, export in [*exports, (0.0, out), exports[0]]:
        load_signature_pretrained(fresh, export)
        load_signature_pretrained(other, export)
        assert (fresh.head.subcenter_temp, other.head.subcenter_temp) == (temp, 0.2)


def test_the_loader_builds_the_parts_of_the_head_that_the_loss_weights_need(olmoe_dir: Path) -> None:
    clf = _classifier(olmoe_dir, subcenter_temp=0.12, n_routes=3, prompt_purity_weight=0.1)
    ids, labels = _ids(6, 10), torch.arange(6) % 3
    batch = SignatureBatch(ids, torch.ones_like(ids), labels, labels, torch.arange(6), route_ids=labels)
    weights = {"subcenter_diversity_weight": 0.1, "route_adv_weight": 0.1, "prompt_purity_weight": 0.1}
    assert torch.isfinite(compute_orthogonal_signature_loss(clf, batch, **weights)[0])
    with pytest.raises(ValueError, match="subcenter_temp"):
        compute_orthogonal_signature_loss(_classifier(olmoe_dir), batch, subcenter_diversity_weight=0.1)


def test_export_keeps_unrelated_files(tmp_path: Path, olmoe_dir: Path) -> None:
    out = tmp_path / "run"
    (out / "ckpt").mkdir(parents=True)
    (out / "labels.json").write_text("{}")
    (out / "ckpt" / "trainer_state.pt").write_text("state")
    for seed in (3, 4):
        clf = _trained(olmoe_dir, seed)
        save_signature_pretrained(clf, out)
        assert (out / "labels.json").read_text() == "{}"
        assert (out / "ckpt" / "trainer_state.pt").read_text() == "state"
        assert {p.name for p in out.iterdir()} == {
            "ckpt", "labels.json", "adapter_config.json", "adapter_model.safetensors",
            "moe_experts_lora.safetensors", "signature_head.safetensors",
        }  # fmt: skip
        fresh = _classifier(olmoe_dir, lora_r=4)
        load_signature_pretrained(fresh, out)
        assert _same(_outputs(fresh), _outputs(clf))


class _Killed(BaseException):
    pass


def _kill_after(monkeypatch, steps: float) -> list[str]:
    """Let `steps` filesystem changes through, then stop every later one: a killed process cleans nothing up."""
    done: list[str] = []

    def guard(name, fn, partial=None):
        def call(*args, **kw):
            if len(done) >= steps:
                if partial is not None:
                    partial(*args)
                raise _Killed(name)
            done.append(name)
            return fn(*args, **kw)

        return call

    for name in ("mkdir", "rename", "replace", "link", "unlink", "remove", "rmdir"):
        monkeypatch.setattr(os, name, guard(name, getattr(os, name)))
    cut = guard("copyfile", shutil.copyfile, partial=lambda _source, path: Path(path).write_bytes(b"cut short"))
    monkeypatch.setattr(shutil, "copyfile", cut)
    for module in (mq, myron_hf):
        cut = guard("save_file", save_file, partial=lambda _tensors, path, *_: Path(path).write_bytes(b"cut short"))
        monkeypatch.setattr(module, "save_file", cut)
    return done


@pytest.mark.parametrize("killed_has_expert_lora", [False, True])
@pytest.mark.parametrize("hard_links", [True, False])
def test_killed_export_leaves_the_old_or_the_new_one_complete(
    tmp_path: Path, monkeypatch, olmoe_dir: Path, hard_links: bool, killed_has_expert_lora: bool
) -> None:
    def no_links(*_args, **_kw):
        raise OSError(errno.ENOTSUP, "no hard links on this filesystem")

    if not hard_links:
        monkeypatch.setattr(os, "link", no_links)
    old = _trained(olmoe_dir, 3, lora_moe_experts=not killed_has_expert_lora)
    new = _trained(olmoe_dir, 4, lora_moe_experts=killed_has_expert_lora)
    no_experts = "old" if killed_has_expert_lora else "new"
    start = tmp_path / "start"
    save_signature_pretrained(old, start)
    (start / "labels.json").write_text("{}")
    want = {"old": _outputs(old), "new": _outputs(new)}

    def outcome(out: Path) -> str:
        fresh = _classifier(olmoe_dir, lora_r=4)
        load_signature_pretrained(fresh, out)
        got = _outputs(fresh)
        return next(name for name, ref in want.items() if _same(got, ref))

    whole = shutil.copytree(start, tmp_path / "whole")
    with monkeypatch.context() as m:
        steps = _kill_after(m, float("inf"))
        save_signature_pretrained(new, whole)
    assert outcome(whole) == "new"

    outcomes = []
    for k in range(len(steps)):
        out = shutil.copytree(start, tmp_path / f"kill_{k}")
        with monkeypatch.context() as m:
            _kill_after(m, k)
            with pytest.raises(_Killed):
                save_signature_pretrained(new, out)
        outcomes.append(outcome(out))
        assert (out / "labels.json").read_text() == "{}"
        # The next export into the same directory succeeds and leaves nothing of the interrupted one behind.
        save_signature_pretrained({"old": old, "new": new}[no_experts], out)
        assert outcome(out) == no_experts
        assert {p.name for p in out.iterdir()} == {
            "labels.json", "adapter_config.json", "adapter_model.safetensors", "signature_head.safetensors",
        }  # fmt: skip
    # One rename switches from the old export to the new one.
    assert outcomes == sorted(outcomes, reverse=True) and set(outcomes) == {"old", "new"}
