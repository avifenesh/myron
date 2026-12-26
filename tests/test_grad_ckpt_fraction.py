"""Partial activation checkpointing: a fraction of decoder layers keeps checkpointing; gradients do not change."""

import pytest
import torch

from myron.adapters.lora import LoRALinear
from myron.hf import wrap_hf_causal_lm


def _wrapped(setting, seed: int = 0):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, max_position_embeddings=64, attn_implementation="eager",
    )
    model = Qwen3ForCausalLM(cfg).float()
    w = wrap_hf_causal_lm(
        model, dtype=torch.float32, device="cpu", attn_implementation=None, gradient_checkpointing=setting,
        load_tokenizer=False,
    )
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for m in w.model.modules():
            if isinstance(m, LoRALinear):
                m.lora_b.copy_(torch.randn(m.lora_b.shape, generator=g) * 0.2)
    return w


def _flags(w):
    from transformers.modeling_layers import GradientCheckpointingLayer

    return [m.gradient_checkpointing for m in w.model.modules() if isinstance(m, GradientCheckpointingLayer)]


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
