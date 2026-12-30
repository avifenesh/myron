"""Audit 2026-12-29, group `affine`: the group-affine encoder, its frozen modules and the pack exporter.

The products in myron/quant/affine/kernels.py are Triton kernels for CUDA. The `cpu` arm imports the package
over a small stand-in for Triton that runs the same kernel bodies with torch operations, so encode(), decode(),
grouped(), Packed, Routed and export() are Myron's own code there. The `cuda` arm repeats the numerical checks on
the compiled kernels and skips without CUDA and Triton.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import importlib
import importlib.util
import itertools
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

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


class OnDevice(torch.Tensor):
    """A CPU tensor that passes encode()'s check for CUDA weights."""

    is_cuda = True


NEEDS_CUDA = pytest.mark.skipif(not torch.cuda.is_available() or importlib.util.find_spec("triton") is None,
                                reason="needs CUDA and Triton")


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=NEEDS_CUDA)])
def affine(request, monkeypatch):
    if request.param == "cpu":
        monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
        return types.SimpleNamespace(**_affine_on_cpu(), put=lambda x: x.as_subclass(OnDevice))
    modules = {name: importlib.import_module(f"myron.quant.affine.{name}") for name in MODULES}
    return types.SimpleNamespace(**modules, put=torch.Tensor.cuda)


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
        affine.weights.Packed.pack(affine.put(w), bits, 64)


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("refit", [0, 2])
def test_q9_3_pack_keeps_large_weights_whose_bias_and_step_fit(affine, bits, refit):
    steps = 2**bits - 1
    w = _normal(16, 64)
    w[1] = 0
    w[2] += 60000
    w[3] = torch.linspace(-65000, 65000, 64)
    w[4] = torch.linspace(0, 60000 * steps, 64)
    layer = affine.weights.Packed.pack(affine.put(w), bits, 64, refit=refit)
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
        return affine.weights.Packed.pack(affine.put(_normal(*shape)), bits, 64)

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
    layer = affine.weights.Packed.pack(affine.put(_normal(16, 128)), 8, 64)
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
# file that nobody had verified. Any input rejected after that directory existed blocked the corrected run.
# Reached by: `python -m myron.quant.affine.checkpoint q4 l4 SOURCE OUT --tokenizer PACK`.
# ---------------------------------------------------------------------------


class Accepted(Exception):
    """export() has accepted its inputs and writes the first tensor file."""


def _write_tokenizer(path, word):
    from tokenizers import Tokenizer, models

    path.parent.mkdir(parents=True, exist_ok=True)
    Tokenizer(models.WordLevel({word: 0, "[UNK]": 1}, unk_token="[UNK]")).save(str(path))


@pytest.fixture
def exporter(monkeypatch, tmp_path):
    """export() up to its first tensor file, with a small pinned tokenizer and no model behind prepare()."""
    pytest.importorskip("tokenizers")
    modules = types.SimpleNamespace(**_affine_on_cpu())
    original = tmp_path / "original"
    original.mkdir()
    (original / "config.json").write_text("{}")
    _write_tokenizer(tmp_path / "pinned.json", "pinned")
    pinned = modules.qwen.sha256(tmp_path / "pinned.json")
    for name, source in modules.qwen.SOURCES.items():
        monkeypatch.setitem(modules.qwen.SOURCES, name, dataclasses.replace(source, tokenizer=pinned))

    prepare = MagicMock()
    monkeypatch.setattr(modules.checkpoint, "prepare", prepare)
    monkeypatch.setattr(modules.checkpoint, "skeleton", MagicMock())
    monkeypatch.setattr(modules.checkpoint, "save_file", MagicMock(side_effect=Accepted))

    def export(name, tokenizer_root, out, profile="l4"):
        src = types.SimpleNamespace(name=name, root=original, config={})
        with pytest.raises(Accepted):
            modules.checkpoint.export(src, profile, out, tokenizer_root)

    return types.SimpleNamespace(run=export, prepare=prepare, pinned=pinned, qwen=modules.qwen)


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


LAYOUTS = {
    "q4_pack": ("q4", "drinkme.json", "tokenizer.json!"),
    "q4_pack_with_compat_folder": ("q4", "drinkme.json", "tokenizer.json!", "tokenizer-compat/tokenizer.json"),
    "q4_original": ("q4", "tokenizer.json", "tokenizer-compat/tokenizer.json!"),
    "q38_pack": ("q38", "drinkme.json", "tokenizer.json!"),
    "q38_original": ("q38", "tokenizer.json!"),
}


@pytest.mark.parametrize("layout", LAYOUTS.values(), ids=LAYOUTS)
def test_q9_4_export_packs_the_tokenizer_file_it_verified(exporter, tmp_path, layout):
    name, *files = layout
    out = tmp_path / "out"
    exporter.run(name, _directory(tmp_path / "tokenizer", *files), out)
    assert exporter.qwen.sha256(out / "tokenizer.json") == exporter.pinned
    # The same check as in load(), which reads a finished pack.
    (out / "drinkme.json").write_text(json.dumps({}))
    exporter.qwen.tokenizer(name, out)


REJECTED = {
    "profile": (ValueError, "Unknown profile"),
    "wrong_tokenizer": (ValueError, "Tokenizer differs from pinned source"),
    "missing_tokenizer": (FileNotFoundError, "tokenizer.json"),
    "source": (ValueError, "Text tensor census mismatch"),
}


@pytest.mark.parametrize("reason", REJECTED)
def test_q9_4_a_rejected_export_can_be_run_again(exporter, tmp_path, reason):
    out = tmp_path / "out"
    good = _directory(tmp_path / "good", "tokenizer-compat/tokenizer.json!")
    bad = {"wrong_tokenizer": _directory(tmp_path / "wrong", "tokenizer-compat/tokenizer.json"),
           "missing_tokenizer": tmp_path / "original"}
    error, message = REJECTED[reason]
    if reason == "source":
        exporter.prepare.side_effect = ValueError(message)
    with pytest.raises(error, match=message):
        exporter.run("q4", bad.get(reason, good), out, profile="w8" if reason == "profile" else "l4")
    assert not out.exists()
    exporter.prepare.side_effect = None
    exporter.run("q4", good, out)
    with pytest.raises(FileExistsError):
        exporter.run("q4", good, out)
