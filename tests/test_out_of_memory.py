"""A step that runs out of GPU memory is repeated when the recipe can reduce what it needs."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from myron.backends.torch_cuda import CudaEngineRunner, memory
from myron.backends.torch_cuda.runner import TorchTrainState
from myron.cli import train_causal_lm
from myron.protocol import ParityReport, RunConfig
from myron.recipes.sft_pref import SftPreferenceRecipe

GIB = 2**30
FROM_PYTORCH = torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 150.00 MiB.")
FROM_A_HUB_KERNEL = RuntimeError("CUDA out of memory. Tried to allocate 86.00 MiB.")
FROM_THE_DRIVER = RuntimeError("CUDA error: out of memory")


class _Regression:
    """Two micro-batches per step. The sixth one, the second of step 3, fails the first time with `error`."""

    def __init__(self, error=None):
        self.error, self.passes = error, 0
        g = torch.Generator().manual_seed(0)
        self.batches = [(torch.randn(4, 3, generator=g), torch.randn(4, 1, generator=g)) for _ in range(8)]

    def build_state(self, cfg):
        torch.manual_seed(1)
        self.model = nn.Linear(3, 1)
        return TorchTrainState(model=self.model)

    def build_data(self, cfg):
        return self.batches, {}

    def parity_gate(self, state):
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

    def forward_and_loss(self, state, batch):
        self.passes += 1
        if self.passes == 6 and self.error is not None:
            raise self.error
        loss = (state.model(batch[0]) - batch[1]).square().mean()
        return loss, {"mse": float(loss)}


def _run(recipe, run_dir):
    CudaEngineRunner(RunConfig(run_dir=run_dir, total_steps=6, lr=0.05, warmup_steps=0, grad_accum=2)).run(recipe)
    steps = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()]
    return recipe.model.weight.detach(), [(row["step"], row["loss"]) for row in steps if row["event"] == "step"]


@pytest.mark.parametrize(
    "error", [FROM_PYTORCH, FROM_A_HUB_KERNEL, FROM_THE_DRIVER], ids=["pytorch", "hub kernel", "driver"]
)
def test_step_is_repeated_from_clean_gradients(tmp_path, error):
    weight, steps = _run(_Regression(), tmp_path / "clean")
    recipe, freed = _Regression(error), []
    recipe.on_out_of_memory = lambda: freed.append(recipe.passes) or True
    repeated_weight, repeated_steps = _run(recipe, tmp_path / "repeated")
    assert freed == [6] and recipe.passes == 14  # 12 passes, and both of step 3 again
    assert torch.equal(repeated_weight, weight) and repeated_steps == steps


@pytest.mark.parametrize(
    ("error", "hook", "calls"),
    [(FROM_PYTORCH, False, 0), (FROM_PYTORCH, True, 1), (RuntimeError("shapes do not match"), True, 0)],
    ids=["no hook", "nothing left to free", "another error"],
)
def test_other_failures_still_stop_the_run(tmp_path, error, hook, calls):
    recipe, asked = _Regression(error), []
    if hook:
        recipe.on_out_of_memory = lambda: bool(asked.append(1))
    with pytest.raises(RuntimeError) as raised:
        _run(recipe, tmp_path)
    assert raised.value is error and len(asked) == calls


@pytest.mark.parametrize(
    ("integrated", "available", "expected"),
    [(False, 100, 3), (True, 100, 76), (True, 10, 0)],
    ids=["own memory", "shared with the CPU", "shared and nearly full"],
)
def test_memory_that_a_process_can_take(monkeypatch, tmp_path, integrated, available, expected):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal: {120 << 20} kB\nMemFree: {3 << 20} kB\nMemAvailable: {available << 20} kB\nHugePages_Total: 0\n")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: (3 * GIB, 120 * GIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda index: 5 * GIB)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(is_integrated=integrated))
    assert memory.available_share(0, meminfo) == pytest.approx((expected + 5) / 120)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs out of GPU memory")
def test_train_goes_on_with_every_layer_checkpointed(tmp_path, monkeypatch, capsys):
    from test_slice9_usability_hf_cli import _DeterministicWordTokenizer
    from transformers import Qwen3Config, Qwen3ForCausalLM

    rows = [{"prompt": f"question {i}", "response": f"{i} is the answer to it. " * 40} for i in range(16)]
    share, limits, held = 0.25, [], []

    def train(name, **options):
        torch.manual_seed(0)
        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=128, hidden_size=512, intermediate_size=1536, num_hidden_layers=8, num_attention_heads=4,
                num_key_value_heads=2, head_dim=128, max_position_embeddings=1024,
            )
        )
        receipt, adapter = train_causal_lm(
            model, out_dir=tmp_path / name, train_jsonl=rows, tokenizer=_DeterministicWordTokenizer(), total_steps=4,
            batch_size=8, max_length=1024, grad_accum=1, lr=1e-3, **options,
        )
        saved = json.loads((tmp_path / name / "stage_receipt.json").read_text())
        return saved["checkpointed_layers"], load_file(adapter / "adapter_model.safetensors")

    expected = train("expected", gradient_checkpointing=True)
    forward = SftPreferenceRecipe.forward_and_loss

    def crowded(self, state, batch):
        if hasattr(self, "on_out_of_memory"):  # the tries are over
            limits.append(torch.cuda.get_per_process_memory_fraction())
            if len(limits) == 3:
                torch.cuda.empty_cache()
                left = limits[-1] * torch.cuda.mem_get_info()[1] - torch.cuda.memory_reserved()
                held.append(torch.empty(int(left) - GIB // 8, dtype=torch.uint8, device="cuda"))
        return forward(self, state, batch)

    monkeypatch.setattr(SftPreferenceRecipe, "forward_and_loss", crowded)
    monkeypatch.setattr(memory, "available_share", lambda index: torch.cuda.empty_cache() or share)
    layers, adapter = train("crowded")
    said = capsys.readouterr().err
    assert "checkpointing on 0 of 8 layers" in said and "checkpointing all 8 layers from here on" in said
    assert limits == [share] * 3 + [1.0] * 2 and torch.cuda.get_per_process_memory_fraction() == 1.0
    assert layers == expected[0] == 8 and adapter.keys() == expected[1].keys()
    for name, value in adapter.items():
        torch.testing.assert_close(value, expected[1][name], rtol=1e-3, atol=1e-5, msg=name)
