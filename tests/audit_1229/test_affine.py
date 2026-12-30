"""Audit 2026-12-29, group `affine`: the group-affine encoder, its frozen modules and the pack exporter.

The products in myron/quant/affine/kernels.py are Triton kernels for CUDA. The `cpu` arm imports the package
over a small stand-in for Triton that runs the same kernel bodies with torch operations, so encode(), decode(),
grouped(), Packed, Routed and export() are Myron's own code there. The `cuda` arm repeats the checks on the compiled
kernels and skips without CUDA and Triton.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import hashlib
import importlib
import importlib.util
import itertools
import json
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

MODULES = ("kernels", "weights", "qwen", "checkpoint")


class Pointer:
    """A Triton pointer: a flat tensor and the element index of every lane."""

    def __init__(self, tensor, index=0):
        self.tensor, self.index = tensor, index

    def __add__(self, offset):
        return Pointer(self.tensor, self.index + offset)


class Kernel:
    """triton.jit on the CPU: kernel[grid](...) runs the undecorated body once per program."""

    program = (0,)

    def __init__(self, body):
        self.body = body

    def __call__(self, *args):
        return self.body(*args)

    def __getitem__(self, grid):
        def launch(*args, num_stages=None):
            args = [Pointer(a.reshape(-1)) if isinstance(a, torch.Tensor) else a for a in args]
            for program in itertools.product(*map(range, grid)):
                Kernel.program = program
                self.body(*args)

        return launch


def _load(ptr, mask=None, other=None):
    if mask is None:
        return ptr.tensor[ptr.index]
    return torch.where(mask, ptr.tensor[ptr.index.clamp(max=ptr.tensor.numel() - 1)], other)


def _store(ptr, value, mask=True):
    index, value, mask = torch.broadcast_tensors(ptr.index, value, torch.as_tensor(mask))
    ptr.tensor[index[mask]] = value[mask].to(ptr.tensor.dtype)


def _triton_on_cpu():
    triton, tl = types.ModuleType("triton"), types.ModuleType("triton.language")
    triton.language, triton.jit, triton.cdiv = tl, Kernel, lambda a, b: -(-a // b)
    tl.constexpr = object
    tl.float32, tl.float16, tl.bfloat16, tl.int32 = torch.float32, torch.float16, torch.bfloat16, torch.int32
    tl.program_id = lambda axis: Kernel.program[axis]
    tl.static_range, tl.arange, tl.where, tl.reshape = range, torch.arange, torch.where, torch.reshape
    tl.full = lambda shape, value, dtype: torch.full(shape, value, dtype=dtype)
    tl.load, tl.store = _load, _store
    tl.sum = lambda x, axis: x.sum(axis)
    # Triton lowers these to minnum and maxnum, which drop a NaN operand.
    tl.minimum = lambda a, b: torch.fmin(a, torch.as_tensor(b, dtype=a.dtype))
    tl.maximum = lambda a, b: torch.fmax(a, torch.as_tensor(b, dtype=a.dtype))
    tl.min = lambda x, axis: functools.reduce(torch.fmin, x.unbind(axis))
    tl.max = lambda x, axis: functools.reduce(torch.fmax, x.unbind(axis))
    tl.split = lambda x: x.unbind(-1)
    tl.trans = lambda x: x.mT
    tl.dot = lambda a, b, acc: acc + a.float() @ b.float()
    return {"triton": triton, "triton.language": tl}


@functools.cache
def _affine_on_cpu():
    """myron/quant/affine under a private name, so myron.quant.affine and a real Triton stay as they are."""
    import myron.quant

    package = types.ModuleType("affine_on_cpu")
    package.__path__ = [str(Path(myron.quant.__file__).with_name("affine"))]
    sys.modules[package.__name__] = package
    with pytest.MonkeyPatch.context() as patch:
        for name, module in _triton_on_cpu().items():
            patch.setitem(sys.modules, name, module)
        return {name: importlib.import_module(f"{package.__name__}.{name}") for name in MODULES}


NEEDS_CUDA = pytest.mark.skipif(not torch.cuda.is_available() or importlib.util.find_spec("triton") is None,
                                reason="needs CUDA and Triton")


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=NEEDS_CUDA)])
def affine(request, monkeypatch):
    """The modules of myron/quant/affine. In the cpu arm, tensors sent to "cuda" stay on the CPU."""
    if request.param == "cuda":
        modules = {name: importlib.import_module(f"myron.quant.affine.{name}") for name in MODULES}
        return types.SimpleNamespace(**modules)
    to = torch.Tensor.to

    def stay(self, *args, **kwargs):
        args = ("cpu" if isinstance(a, (str, torch.device)) and torch.device(a).type == "cuda" else a for a in args)
        return to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", stay)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    return types.SimpleNamespace(**_affine_on_cpu())


def _normal(*shape, scale=0.02):
    return (torch.randn(shape, generator=torch.Generator().manual_seed(29)) * scale).bfloat16()


# ---------------------------------------------------------------------------
# Q9-3: _encode keeps its zero defaults for a group in which no candidate grid has a finite error, and a refit
# can collapse such a group to its mean. encode() returned both without an error.
# Reached by: Packed.pack on weights with a NaN or infinity, or a group outside the range of its FP16 grid.
# ---------------------------------------------------------------------------


# Each entry overwrites one group of 64 weights. `steps` is 2**bits - 1.
LOST = {
    "nan": lambda row, steps: row[5].fill_(float("nan")),
    "inf": lambda row, steps: row[5].fill_(float("inf")),
    "minus_inf": lambda row, steps: row[5].fill_(float("-inf")),
    "bias_above_fp16": lambda row, steps: row.add_(70144),
    "bias_below_fp16": lambda row, steps: row.sub_(70144),
    "step_above_fp16": lambda row, steps: row.copy_(torch.linspace(0, 80000 * steps, 64)),
    # A refit finds a finite grid for these two, but one that is tens of thousands away from the weights.
    "only_minimum_below_fp16": lambda row, steps: row.copy_(torch.linspace(-66000, 60000, 64)),
    "opposite_ends_outside_fp16": lambda row, steps: row.zero_()[:2].copy_(torch.tensor([40000.0, -40000.0]) * steps),
}


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("damage", LOST.values(), ids=LOST)
def test_q9_3_pack_refuses_a_group_that_its_grid_cannot_hold(affine, bits, damage):
    w = _normal(16, 128)
    damage(w[3, 64:], 2**bits - 1)
    with pytest.raises(ValueError, match=r"1 of 32 weight groups .*\[3, 1\]"):
        affine.weights.Packed.pack(w.to("cuda"), bits, 64)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("refit", [0, 2])
def test_q9_3_pack_keeps_large_weights_whose_bias_and_step_fit(affine, bits, refit):
    steps = 2**bits - 1
    w = _normal(16, 64)
    w[1] = 0
    w[2] += 60000
    w[3] = torch.linspace(-65000, 65000, 64)
    w[4] = torch.linspace(0, 60000 * steps, 64)
    layer = affine.weights.Packed.pack(w.to("cuda"), bits, 64, refit=refit)
    w = w.float()
    error = affine.kernels.decode(layer.codes, layer.grid, bits, 64).float().cpu() - w
    # Every candidate the encoder accepts beats min/max, which is off by half a step plus the rounding of the
    # FP16 grid and of the BF16 result.
    bound = (w.amax(1) - w.amin(1)) / steps / 2 + w.abs().amax(1) * 2**-8
    assert torch.all(error.square().mean(1).sqrt() <= bound)


# ---------------------------------------------------------------------------
# Q9-2: the (step, bias) grid is a floating parameter, so model.to(torch.bfloat16) rounded it from 11 to 8
# significant bits. The kernels read a grid of any dtype, so the frozen base changed without an error.
# Reached by: any model-wide cast of a base from checkpoint.load, load_base or coserve's load_base.
# ---------------------------------------------------------------------------


CASTS = {
    "to_bf16": (lambda m: m.to(torch.bfloat16), torch.bfloat16),
    "bfloat16": (nn.Module.bfloat16, torch.bfloat16),
    "float": (nn.Module.float, torch.float32),
    "type_fp16": (lambda m: m.type(torch.float16), torch.float16),
}


def _frozen_model(affine):
    """One ordinary layer, one packed matrix and one packed expert bank."""
    def pack(bits, *shape):
        return affine.weights.Packed.pack(_normal(*shape).to("cuda"), bits, 64)

    return nn.ModuleDict({
        "plain": nn.Linear(4, 4, dtype=torch.float64),
        "dense": pack(8, 16, 128),
        "experts": affine.weights.Routed(pack(8, 3, 128, 64), pack(4, 3, 64, 64)),
    })


def _run_frozen(model, part):
    """The output and the input gradient of the packed matrix or of the expert bank."""
    device = model["dense"].codes.device
    x = _normal(5, 128 if part == "dense" else 64, scale=1.0).to(device).requires_grad_()
    if part == "dense":
        y = model["dense"](x)
    else:
        ids = torch.tensor([[0, 2], [2, 1], [0, 1], [1, 0], [2, 0]], device=device)
        y = model["experts"](x, ids, torch.full(ids.shape, 0.5, dtype=torch.bfloat16, device=device))
    return {"output": y.detach(), "input gradient": torch.autograd.grad(y.float().square().sum(), x)[0]}


@pytest.mark.parametrize("cast,dtype", CASTS.values(), ids=CASTS)
def test_q9_2_a_model_wide_cast_leaves_packed_weights_as_stored(affine, cast, dtype):
    model = _frozen_model(affine)
    stored = {k: t.clone() for k, t in model.state_dict().items() if k.endswith((".codes", ".grid"))}
    assert len(stored) == 6
    before = {part: _run_frozen(model, part) for part in ("dense", "experts")}
    assert cast(model) is model
    assert model["plain"].weight.dtype == dtype
    for part, results in before.items():
        for name, t in _run_frozen(model, part).items():
            assert torch.equal(t, results[name]), f"the cast changed the {name} of {part}"
    state = model.state_dict()
    for key, t in stored.items():
        assert state[key].dtype == t.dtype, f"{key} became {state[key].dtype}"
        assert torch.equal(state[key], t), f"{key} changed"


def test_q9_2_packed_weights_follow_a_device_move_without_the_cast(affine):
    layer = affine.weights.Packed.pack(_normal(16, 128).to("cuda"), 8, 64)
    codes, grid = layer.codes.detach().cpu().clone(), layer.grid.detach().cpu().clone()
    layer.to("cpu", torch.bfloat16)
    assert (layer.codes.device.type, layer.grid.device.type) == ("cpu", "cpu")
    assert (layer.codes.dtype, layer.grid.dtype) == (torch.uint8, torch.float16)
    assert torch.equal(layer.codes, codes) and torch.equal(layer.grid, grid)
    layer.to("meta", torch.bfloat16)
    assert (layer.codes.device.type, layer.grid.device.type) == ("meta", "meta")
    assert (layer.codes.dtype, layer.grid.dtype) == (torch.uint8, torch.float16)


def _grids_to(dtype):
    """Cast every grid through p.data, which no module method sees."""
    def cast(model):
        for name, p in model.named_parameters():
            if name.endswith(".grid"):
                p.data = p.data.to(dtype)

    return cast


def _peft_kbit_training(model):
    """The standard first step of QLoRA. It casts FP16 and BF16 parameters to FP32 through p.data."""
    pytest.importorskip("peft").prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)


def _peft_bf16(model):
    """Casts every frozen parameter through p.data, the codes too."""
    pytest.importorskip("peft.utils.other").cast_mixed_precision_params(model, torch.bfloat16)


def _peft_bf16_then_kbit_training(model):
    """Leaves the grids in FP32 like the exact upcast, but rounded to BF16 before it."""
    _peft_bf16(model)
    _peft_kbit_training(model)


@pytest.mark.parametrize("part", ["dense", "experts"])
@pytest.mark.parametrize("cast", [_grids_to(torch.float32), _peft_kbit_training], ids=["data", "peft_kbit_training"])
def test_q9_2_an_fp32_grid_gives_the_same_results(affine, part, cast):
    model = _frozen_model(affine)
    before = _run_frozen(model, part)
    cast(model)
    assert {p.dtype for name, p in model.named_parameters() if name.endswith(".grid")} == {torch.float32}
    for name, t in _run_frozen(model, part).items():
        assert torch.equal(t, before[name]), f"the upcast changed the {name}"


@pytest.mark.parametrize("part", ["dense", "experts"])
@pytest.mark.parametrize("cast", [_grids_to(torch.bfloat16), _peft_bf16, _peft_bf16_then_kbit_training],
                         ids=["data", "peft_bf16", "peft_bf16_then_kbit_training"])
def test_q9_2_kernels_refuse_a_grid_that_a_cast_in_place_has_rounded(affine, part, cast):
    model = _frozen_model(affine)
    cast(model)
    with pytest.raises(ValueError, match="uint8 codes and an FP16 grid"):
        _run_frozen(model, part)


# ---------------------------------------------------------------------------
# Q9-4: export() verified the tokenizer through tokenizer(), which knows the pack layout, then copied the file of
# the original Qwen4 layout. With --tokenizer <pack> it failed after creating the output directory, or packed a
# file that nobody had verified. Any export that failed after that point blocked the corrected run.
# Reached by: `python -m myron.quant.affine.checkpoint q4 l4 SOURCE OUT --tokenizer PACK`.
# ---------------------------------------------------------------------------


SIZES = dict(vocab_size=128, hidden_size=128, num_hidden_layers=2, head_dim=32, linear_key_head_dim=16,
             linear_value_head_dim=16, linear_num_key_heads=4, linear_num_value_heads=8)
CONFIG = {
    "q38": dict(SIZES, intermediate_size=256),
    "q4": dict(SIZES, moe_intermediate_size=128, shared_expert_intermediate_size=128, num_experts=2,
               num_experts_per_tok=1, hc_lowrank=16, ple_layer_ids=[2], ngram_vocab_size_base=100, eos_token_id=1),
}


def _write_tokenizer(path, word):
    from tokenizers import Tokenizer, models

    path.parent.mkdir(parents=True, exist_ok=True)
    Tokenizer(models.WordLevel({word: 0, "[UNK]": 1}, unk_token="[UNK]")).save(str(path))


def _directory(root, *files):
    """A tokenizer source. A file whose name ends in ! holds the pinned tokenizer, any other holds a different one."""
    for name in files:
        path = root / name.removesuffix("!")
        if path.name == "drinkme.json":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({}))
        else:
            _write_tokenizer(path, "pinned" if name.endswith("!") else "other")
    return root


@pytest.fixture
def source(affine, monkeypatch, tmp_path):
    """Write a small original model and pin its files in SOURCES, as the released ones are."""
    for name in ("accelerate", "tokenizers", "transformers.models.qwen3_5", "transformers.models.qwen4_moe"):
        pytest.importorskip(name)
    qwen = affine.qwen

    def small_table(self, shards):
        nn.Module.__init__(self)
        self.parts = tuple(shards)
        self.weight = self.parts[0]

    # The size of the n-gram table is fixed in the code, not in SOURCES.
    monkeypatch.setattr(qwen.HostNGrams, "__init__", small_table)

    def write(name):
        tokenizer = "tokenizer-compat/tokenizer.json" if name == "q4" else "tokenizer.json"
        root = _directory(tmp_path / f"{name}-original", tokenizer + "!")
        tensors = {}
        for key, t in qwen.skeleton(name, CONFIG[name]).state_dict().items():
            t = _normal(*t.shape) if t.is_floating_point() else t
            if key == f"{qwen.TABLE}.weight":
                parts = {f"{qwen.TABLE}.shard_{i}.weight": part.clone() for i, part in enumerate(t.chunk(128))}
            else:
                parts = {key: t}
            tensors |= {qwen.TEXT + k: part for k, part in parts.items()}
        weights, config = root / "model.safetensors", root / "config.json"
        index = root / "model.safetensors.index.json"
        save_file(tensors, weights)
        config.write_text(json.dumps({"text_config": CONFIG[name]}))
        index.write_text(json.dumps({"weight_map": dict.fromkeys(tensors, weights.name)}))
        monkeypatch.setitem(qwen.SOURCES, name, dataclasses.replace(
            qwen.SOURCES[name], config=qwen.sha256(config), index=qwen.sha256(index),
            tokenizer=qwen.sha256(root / tokenizer), layers=CONFIG[name]["num_hidden_layers"],
            manifest=hashlib.sha256(f"{qwen.sha256(weights)}  {weights.name}\n".encode()).hexdigest()))
        return qwen.Shards(name, root)

    return write


LAYOUTS = {
    "q4_pack": ("q4", "drinkme.json", "tokenizer.json!"),
    "q4_pack_with_compat_folder": ("q4", "drinkme.json", "tokenizer.json!", "tokenizer-compat/tokenizer.json"),
    "q4_original": ("q4", "tokenizer.json", "tokenizer-compat/tokenizer.json!"),
    "q38_pack": ("q38", "drinkme.json", "tokenizer.json!"),
    "q38_original": ("q38", "tokenizer.json!"),
}


@pytest.mark.parametrize("layout", LAYOUTS.values(), ids=LAYOUTS)
def test_q9_4_export_packs_the_tokenizer_file_it_verified(affine, source, tmp_path, layout):
    name, *files = layout
    src, out = source(name), tmp_path / "out"
    affine.checkpoint.export(src, "l4", out, _directory(tmp_path / "tokenizer", *files))
    assert affine.qwen.sha256(out / "tokenizer.json") == affine.qwen.SOURCES[name].tokenizer
    affine.checkpoint.load(out, name, "l4")


FAILURES = {
    "profile": (ValueError, "Unknown profile"),
    "wrong_tokenizer": (ValueError, "Tokenizer differs from pinned source"),
    "missing_tokenizer": (FileNotFoundError, "tokenizer.json"),
    "embedding": (ValueError, "Wrong token embedding"),
    "nan_in_the_last_layer": (ValueError, r"1\.mlp\.experts\.down_proj: 1 of 256 weight groups"),
    "interrupted_in_the_last_layer": (KeyboardInterrupt, None),
}


@pytest.mark.parametrize("reason", FAILURES)
def test_q9_4_a_failed_export_can_be_run_again(affine, source, tmp_path, reason):
    src, out = source("q4"), tmp_path / "out"
    tokenizers = {"wrong_tokenizer": _directory(tmp_path / "wrong", "tokenizer-compat/tokenizer.json"),
                  "missing_tokenizer": tmp_path / "missing"}
    read = src.tensor

    def damaged(key):
        t = read(key)
        if reason == "embedding" and key.endswith("embed_tokens.weight"):
            return t.float()
        if key.endswith("layers.1.mlp.experts.down_proj"):
            if reason == "nan_in_the_last_layer":
                t[1, 3, 5] = float("nan")
            if reason == "interrupted_in_the_last_layer":
                raise KeyboardInterrupt
        return t

    src.tensor = damaged
    error, message = FAILURES[reason]
    with pytest.raises(error, match=message):
        affine.checkpoint.export(src, "w8" if reason == "profile" else "l4", out, tokenizers.get(reason))
    assert not out.exists()
    src.tensor = read
    affine.checkpoint.export(src, "l4", out)
    affine.checkpoint.load(out, "q4", "l4")


@pytest.mark.parametrize("kind,error", [("below_a_file", NotADirectoryError), ("dangling_link", FileExistsError)])
def test_q9_4_an_unusable_output_path_fails_before_the_source_is_read(affine, source, tmp_path, kind, error):
    src, out = source("q4"), tmp_path / "out"
    src.tensor = lambda key: pytest.fail(f"read {key} first")
    if kind == "below_a_file":
        out.write_text("")
        out = out / "pack"
    else:
        out.symlink_to(tmp_path / "missing")
    with pytest.raises(error):
        affine.checkpoint.export(src, "l4", out)


@pytest.mark.parametrize("created", ["before_the_export", "after_its_first_check"])
def test_q9_4_export_leaves_a_directory_that_it_did_not_create(affine, source, monkeypatch, tmp_path, created):
    src, out = source("q4"), tmp_path / "out"
    out.mkdir()
    (out / "notes.txt").write_text("keep")
    if created == "after_its_first_check":
        monkeypatch.setattr(Path, "exists", lambda path: False)
    with pytest.raises(FileExistsError):
        affine.checkpoint.export(src, "l4", out)
    assert [p.name for p in out.iterdir()] == ["notes.txt"]
