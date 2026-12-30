"""Partial activation checkpointing: a fraction of decoder layers keeps checkpointing; gradients do not change.

"auto" picks the fraction from the GPU memory that is free.
"""

import json
import os

import pytest
import torch
from safetensors.torch import load_file

from myron import cli
from myron.adapters.lora import LoRALinear
from myron.cli import build_parser, train_causal_lm
from myron.data import capture_topk_shards
from myron.hf import _checkpoint_evenly, _largest_that_fits, fit_activation_checkpointing, wrap_hf_causal_lm


SMALL = {
    "vocab_size": 128, "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 4, "num_attention_heads": 4,
    "num_key_value_heads": 2, "head_dim": 16, "max_position_embeddings": 1024, "attn_implementation": "eager",
}


def _model(seed: int = 0, **shape):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    return Qwen3ForCausalLM(Qwen3Config(**(SMALL | shape))).float()


def _wrapped(setting, seed: int = 0, device: str = "cpu", **shape):
    w = wrap_hf_causal_lm(
        _model(seed, **shape), dtype=torch.float32, device=device, attn_implementation=None,
        gradient_checkpointing=setting, load_tokenizer=False,
    )
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for m in w.model.modules():
            if isinstance(m, LoRALinear):
                m.lora_b.copy_(torch.randn(m.lora_b.shape, generator=g) * 0.2)
    return w


def _layers(w):
    from transformers.modeling_layers import GradientCheckpointingLayer

    return [m for m in w.model.modules() if isinstance(m, GradientCheckpointingLayer)]


def _flags(w):
    return [m.gradient_checkpointing for m in _layers(w)]


@pytest.mark.parametrize(("setting", "expected"), [(True, 4), (False, 0), (1.0, 4), (0.5, 2), (0.25, 1), (0.0, 0)])
def test_fraction_sets_the_number_of_checkpointed_layers(setting, expected):
    w = _wrapped(setting)
    assert w.checkpointed_layers == expected
    assert sum(_flags(w)) == expected


def test_fraction_does_not_change_gradients():
    ids = torch.randint(0, 128, (2, 12), generator=torch.Generator().manual_seed(3))
    grads = []
    for setting in (True, 0.5, False):
        w = _wrapped(setting)
        w.model.train()
        loss = w.model(input_ids=ids, labels=ids).loss
        loss.backward()
        grads.append(torch.cat([p.grad.flatten() for p in w.model.parameters() if p.requires_grad]))
    torch.testing.assert_close(grads[0], grads[1], rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(grads[0], grads[2], rtol=1e-5, atol=1e-7)


def test_fraction_out_of_range_raises():
    with pytest.raises(ValueError, match="fraction"):
        _wrapped(1.5)


@pytest.mark.parametrize("limit", range(29))
def test_auto_searches_from_the_fastest_setting(limit):
    tried = []

    def fits(kept):
        tried.append(kept)
        return kept <= limit

    assert _largest_that_fits(fits, 28) == limit
    assert tried[0] == 28 and len(tried) == len(set(tried)) <= 6


def test_auto_checkpoints_every_layer_without_cuda():
    w = _wrapped(True)
    assert fit_activation_checkpointing(w.model, lambda: pytest.fail("tried a step"), torch.device("cpu")) == 4
    assert all(_flags(w))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="measures GPU memory")
def test_auto_fills_free_gpu_memory():
    layers, device = 8, torch.device("cuda")
    w = _wrapped(
        True, device="cuda", hidden_size=512, intermediate_size=1536, num_hidden_layers=layers, head_dim=128,
        attn_implementation="sdpa",
    )
    blocks = _layers(w)
    ids = torch.randint(0, 128, (8, 1024), device=device)

    def step():
        w.model(input_ids=ids, labels=ids).loss.backward()

    def peak(count):
        _checkpoint_evenly(blocks, count)
        w.model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        step()
        return torch.cuda.max_memory_allocated()

    w.model.train()
    least, most = peak(layers), peak(0)
    assert most > 1.5 * least
    w.model.zero_grad(set_to_none=True)
    w.model.eval()
    random_state = torch.cuda.get_rng_state()
    cap = (least + most) / 2 / torch.cuda.mem_get_info()[1]
    _checkpoint_evenly(blocks, layers)
    torch.cuda.set_per_process_memory_fraction(cap)
    try:
        count = fit_activation_checkpointing(w.model, step, device)
        assert 0 < count < layers and sum(_flags(w)) == count
        assert torch.cuda.get_per_process_memory_fraction() == pytest.approx(cap)
        assert torch.equal(torch.cuda.get_rng_state(), random_state) and not w.model.training
        assert all(p.grad is None for p in w.model.parameters())
        w.model.train()
        assert least < peak(count) < most
        with pytest.raises(torch.OutOfMemoryError):
            peak(count - 1)
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
    _checkpoint_evenly(blocks, layers)
    assert fit_activation_checkpointing(w.model, step, device) == 0 and not any(_flags(w))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="measures GPU memory")
def test_auto_reads_the_out_of_memory_errors_of_every_kernel():
    w = _wrapped(True, device="cuda")

    def step(error):
        if sum(_flags(w)) < 3:
            raise error

    for error in (torch.cuda.OutOfMemoryError("CUDA out of memory."), RuntimeError("CUDA out of memory. Tried 86 MiB.")):
        _checkpoint_evenly(_layers(w), 4)
        assert fit_activation_checkpointing(w.model, lambda e=error: step(e), torch.device("cuda")) == 3
    _checkpoint_evenly(_layers(w), 4)
    with pytest.raises(RuntimeError, match="shapes"):
        fit_activation_checkpointing(w.model, lambda: step(RuntimeError("shapes differ")), torch.device("cuda"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="trains on the GPU")
@pytest.mark.parametrize("mode", ["sft", "smpo", "dpo", "topk_kd"])
def test_auto_trains_the_same_adapter_in_every_mode(tmp_path, mode):
    from test_slice9_usability_hf_cli import _DeterministicWordTokenizer

    tokenizer, answers = _DeterministicWordTokenizer(), [f"answer {i} has some more words " * (i + 1) for i in range(8)]
    if mode in ("smpo", "dpo"):
        rows = [{"prompt": f"question {i}", "chosen": a, "rejected": a[::-1]} for i, a in enumerate(answers)]
    else:
        rows = [{"prompt": f"question {i}", "response": a} for i, a in enumerate(answers)]
    data = {"train_jsonl": rows}
    if mode == "topk_kd":
        capture_topk_shards(_model(seed=1), tokenizer, rows, tmp_path / "shards", top_k=16, dtype=torch.float32)
        data = {"shard_dir": tmp_path / "shards", "mark_shards_used": False}
    adapters = []
    for setting, expected in ((True, 4), ("auto", 0)):
        out = tmp_path / str(setting)
        _, peft = train_causal_lm(
            _model(), out_dir=out, mode=mode, tokenizer=tokenizer, total_steps=3, batch_size=4, lr=1e-3,
            dtype=torch.float32, gradient_checkpointing=setting, **data,
        )
        assert json.loads((out / "stage_receipt.json").read_text())["checkpointed_layers"] == expected
        adapters.append(load_file(peft / "adapter_model.safetensors"))
    assert adapters[0].keys() == adapters[1].keys()
    for name, value in adapters[0].items():
        torch.testing.assert_close(adapters[1][name], value, rtol=1e-3, atol=1e-6, msg=name)


def test_auto_is_the_default_of_myron_train(capsys):
    args = ["train", "--model", "m", "--out-dir", "o", "--train-jsonl", "t"]
    assert build_parser().parse_args(args).grad_ckpt_fraction == "auto"
    assert build_parser().parse_args([*args, "--grad-ckpt-fraction", "0.5"]).grad_ckpt_fraction == 0.5
    with pytest.raises(SystemExit):
        build_parser().parse_args([*args, "--grad-ckpt-fraction", "half"])
    assert "invalid fraction value: 'half'" in capsys.readouterr().err
    with pytest.raises(ValueError, match="'auto', a bool or a fraction, got 'all'"):
        train_causal_lm("no-such-model", out_dir="o", gradient_checkpointing="all")


@pytest.mark.parametrize(
    ("own", "expected"),
    [
        ({}, "expandable_segments:True"),
        ({"PYTORCH_ALLOC_CONF": "max_split_size_mb:64"}, None),
        ({"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:64"}, "max_split_size_mb:64"),
    ],
)
def test_myron_train_shares_memory_between_batch_widths(monkeypatch, own, expected):
    for name in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        monkeypatch.setenv(name, "")  # so that the old state comes back after the test
        monkeypatch.delenv(name)
    for name, value in own.items():
        monkeypatch.setenv(name, value)

    def stop(*args, **options):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "train_causal_lm", stop)
    with pytest.raises(KeyboardInterrupt):
        cli.main(["train", "--model", "m", "--out-dir", "o", "--train-jsonl", "t"])
    # PyTorch 2.8 and older read only this name, and newer versions still do.
    assert os.environ.get("PYTORCH_CUDA_ALLOC_CONF") == expected
