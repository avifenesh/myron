"""Opt-in multi-depth readout and learning-rate schedule for the Qwen style recipe."""

from types import SimpleNamespace

import pytest
import torch


def _trunk(n=3, h=4, hash_="a" * 64):
    from transformers import PretrainedConfig

    class Trunk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = PretrainedConfig(hidden_size=h)
            self.layers = torch.nn.ModuleList(
                [torch.nn.ModuleDict({"q_proj": torch.nn.Linear(h, h)}) for _ in range(n)])
            self.drinkme_manifest_sha256 = hash_

        def activation_checkpointing_enable(self, **kwargs):
            pass

        def disable_input_require_grads(self):
            pass

        def forward(self, input_ids, output_hidden_states=False, **kwargs):
            x = torch.nn.functional.one_hot(input_ids % h, h).float()
            states = [x]
            for layer in self.layers:
                x = layer["q_proj"](x) * 3.0
                states.append(x)
            return SimpleNamespace(last_hidden_state=x,
                                   hidden_states=tuple(states) if output_hidden_states else None)
    return Trunk()


def test_default_readout_is_unchanged_and_pooled_readout_concatenates_unit_rms_means():
    pytest.importorskip("peft")
    from myron.recipes.qwen_style.data import batch
    from myron.recipes.qwen_style.model import Classifier
    torch.manual_seed(7)
    rows = [([1, 2, 3], 0), ([3], 1)]
    inputs = batch(rows, device="cpu")
    plain = Classifier(_trunk(), labels=3, rank=2, checkpoint=False)
    assert plain.pool_layers is None and plain.head.in_features == 4
    hidden = plain.backbone(input_ids=inputs["input_ids"]).last_hidden_state
    mask = inputs["attention_mask"].unsqueeze(-1)
    mean = (hidden * mask).sum(1) / mask.sum(1)
    torch.testing.assert_close(plain(**inputs)["logits"], plain.head(mean))

    pooled = Classifier(_trunk(), labels=3, rank=2, checkpoint=False, pool_layers=[1, 3])
    assert pooled.head.in_features == 8
    states = pooled.backbone(input_ids=inputs["input_ids"], output_hidden_states=True).hidden_states
    parts = []
    for i in (1, 3):
        m = (states[i] * mask).sum(1) / mask.sum(1)
        parts.append(m * torch.rsqrt(m.pow(2).mean(-1, keepdim=True) + 1e-6))
    torch.testing.assert_close(pooled(**inputs)["logits"], pooled.head(torch.cat(parts, -1)))
    trainable = {k for k, p in pooled.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in k or k.startswith("head.") for k in trainable)


@pytest.mark.parametrize("layers", [[], [1, 1], [-1], [4]])
def test_pool_layers_are_rejected_outside_the_trunk(layers):
    pytest.importorskip("peft")
    from myron.recipes.qwen_style.model import Classifier
    with pytest.raises(ValueError, match="Pool layers"):
        Classifier(_trunk(), labels=3, rank=2, checkpoint=False, pool_layers=layers)


def test_pooled_adapter_round_trip_and_mismatch(tmp_path):
    pytest.importorskip("triton")
    pytest.importorskip("myron.quant.affine")
    pytest.importorskip("peft")
    import json
    from myron.recipes.qwen_style import adapter
    from myron.recipes.qwen_style.data import batch
    from myron.recipes.qwen_style.model import Classifier
    torch.manual_seed(11)
    model = Classifier(_trunk(), labels=3, rank=2, checkpoint=False, pool_layers=[2, 3])
    # The reload below wraps a fresh trunk; seed it the same so its frozen weights match.
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.normal_()
    rows = [([1, 2], 0), ([3], 1)]
    expected = model(**batch(rows, device="cpu"))["logits"].detach()
    adapter.save(model, tmp_path / "a", name="q38", profile="a100", label_names=["x", "y", "z"])
    assert json.loads((tmp_path / "a" / "style.json").read_text())["pool_layers"] == [2, 3]
    torch.manual_seed(11)
    loaded, labels = adapter.load(_trunk(), tmp_path / "a", name="q38", profile="a100")
    assert labels == ["x", "y", "z"] and loaded.pool_layers == (2, 3)
    assert torch.equal(loaded(**batch(rows, device="cpu"))["logits"], expected)
    plain = Classifier(_trunk(), labels=3, rank=2, checkpoint=False)
    with pytest.raises(ValueError, match="pooled layers"):
        adapter.restore(plain, tmp_path / "a", name="q38", profile="a100")
    adapter.save(plain, tmp_path / "b", name="q38", profile="a100", label_names=["x", "y", "z"])
    assert "pool_layers" not in json.loads((tmp_path / "b" / "style.json").read_text())


def test_schedule_arguments_reach_the_runner_config():
    from myron.recipes.qwen_style.train import add_arguments
    import argparse
    args = add_arguments(argparse.ArgumentParser()).parse_args(
        ["--model", "q38", "--profile", "a100", "--train", "t", "--out", "o",
         "--warmup", "5", "--min-lr-ratio", "0.1", "--pool-layers", "16,32,64"])
    assert (args.warmup, args.min_lr_ratio, args.pool_layers) == (5, 0.1, [16, 32, 64])
    defaults = add_arguments(argparse.ArgumentParser()).parse_args(
        ["--model", "q38", "--profile", "a100", "--train", "t", "--out", "o"])
    assert (defaults.warmup, defaults.min_lr_ratio, defaults.pool_layers) == (0, 1.0, None)
