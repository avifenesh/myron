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


# =====================================================================================
# R7-3: which trunks may train through the packed variable-length attention
# =====================================================================================

PACKED_TRUNKS = [
    "apertus", "arcee", "bitnet", "cohere", "ernie4_5", "ernie4_5_moe", "flex_olmo", "gemma", "glm", "glm4",
    "glm4_moe", "granite", "granitemoe", "granitemoeshared", "helium", "hunyuan_v1_dense", "hunyuan_v1_moe",
    "hy_v3", "hyperclovax", "jais2", "llama", "minicpm5_moe", "minimax_m2", "ministral3", "mistral", "mixtral",
    "nanochat", "olmo", "olmo2", "olmoe", "persimmon", "phi", "phi3", "phimoe", "qwen2", "qwen3", "qwen3_moe",
    "seed_oss", "smollm3", "solar_open", "starcoder2",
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
        packed = sv.packed_varlen_states(trunk, ids, mask, (2,), 0.0)[-1]
        for i, n in enumerate(LENGTHS):
            row = trunk(input_ids=ids[i : i + 1, :n]).last_hidden_state[0]
            torch.testing.assert_close(packed[i, :n], row, atol=5e-6, rtol=1e-5)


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

    assert n == sum(p.requires_grad for p in clf.parameters())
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
def test_export_without_expert_settings_is_refused_when_they_are_unknown(
    tmp_path: Path, olmoe_dir: Path, case: str
) -> None:
    clf = _trained(olmoe_dir, 3, **({"lora_targets": ("no_such_layer",)} if case == "no_2d_adapter" else {}))
    if case == "alpha_differs_per_module":
        first = next(m for m in clf.backbone.modules() if isinstance(m, LoRALinear))
        first.reset_adapter(alpha=2.0, dropout=0.0, use_rslora=False, use_dora=False)
    out = save_signature_pretrained(clf, tmp_path / "out")
    load_signature_pretrained(_classifier(olmoe_dir, lora_r=4), out)
    _drop_expert_settings(out)
    with pytest.raises(ValueError, match="alpha"):
        load_signature_pretrained(_classifier(olmoe_dir, lora_r=4), out)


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


@pytest.mark.parametrize("hard_links", [True, False])
def test_killed_export_leaves_the_old_or_the_new_one_complete(
    tmp_path: Path, monkeypatch, olmoe_dir: Path, hard_links: bool
) -> None:
    def no_links(*_args, **_kw):
        raise OSError(errno.ENOTSUP, "no hard links on this filesystem")

    if not hard_links:
        monkeypatch.setattr(os, "link", no_links)
    old, new = _trained(olmoe_dir, 3), _trained(olmoe_dir, 4, lora_moe_experts=False)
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
        save_signature_pretrained(new, out)
        assert outcome(out) == "new"
        assert {p.name for p in out.iterdir()} == {
            "labels.json", "adapter_config.json", "adapter_model.safetensors", "signature_head.safetensors",
        }  # fmt: skip
    # One rename switches from the old export to the new one.
    assert outcomes == sorted(outcomes, reverse=True) and set(outcomes) == {"old", "new"}
