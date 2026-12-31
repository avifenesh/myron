"""Glimmer is bidirectional inside each masked proposal block, never across blocks."""

import json

import pytest
import torch

from myron.dflash2.model import D2Config, DFlash2


def glimmer(tmp_path, **overrides):
    cfg = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "is_causal": False,
        "layer_types": ["sliding_attention"] * 2,
        "sliding_window": 9,
        "vocab_size": 128,
        "num_target_layers": 52,
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 105,
            "selector_top_k": 16,
            "target_layer_ids": [1, 13, 25, 37, 49],
            "conv_kernel_size": 2,
            "conv_group_size": 8,
            "selector_rank": 8,
        },
    }
    cfg.update(overrides)
    p = tmp_path / "config.json"
    p.write_text(json.dumps(cfg))
    return D2Config.from_json(p)


@pytest.mark.parametrize("width", [8, 16])
def test_each_anchor_reads_own_whole_block_and_previous_window_only(tmp_path, width):
    c = glimmer(tmp_path)
    assert not c.causal and c.rope_theta == 500000 and c.block == 16
    torch.manual_seed(18)
    m = DFlash2(c).eval()
    anchors = torch.tensor([13, 18, 21])
    ctx = torch.randn(35, c.hidden, requires_grad=True)
    blk = torch.randn(3, width, c.hidden, requires_grad=True)
    batched = m(ctx, blk, anchors)
    for idx, a in enumerate(anchors):
        start = int(a) - c.window + 1
        single = m(ctx[start:a], blk[idx : idx + 1], a[None], ctx_start=start)
        torch.testing.assert_close(single[0], batched[idx], rtol=1e-5, atol=2e-6)
    # Even the final query can see the oldest retained row. Earlier queries
    # see future MASK embeddings, but no other anchor and no future context.
    dx, dy = torch.autograd.grad(batched[1, -1, 1] + batched[1, 1, 2], (ctx, blk))
    assert dx.abs().sum(-1).nonzero().flatten().tolist() == list(range(10, 18))
    assert not dy[[0, 2]].count_nonzero()
    last = blk.detach().clone()
    last[1, -1] *= -1
    assert not torch.allclose(batched[1, 1], m(ctx, last, anchors)[1, 1])


def test_config_legacy_and_ambiguous_modes(tmp_path):
    c = glimmer(tmp_path, is_causal=True, rope_parameters=None, rope_theta=1e7)
    assert c.causal and c.rope_theta == 1e7
    with pytest.raises(ValueError, match="is_causal"):
        glimmer(tmp_path, is_causal=None)
    with pytest.raises(ValueError, match="rope"):
        glimmer(tmp_path, rope_parameters={"rope_type": "linear", "factor": 2})
    with pytest.raises(ValueError, match="layer"):
        glimmer(tmp_path, layer_types=["sliding_attention", "full_attention"])


def test_config_rejects_reordered_taps(tmp_path):
    config = glimmer(tmp_path)
    path = tmp_path / "config.json"
    c = json.loads(path.read_text())
    c["dflash_config"]["target_layer_ids"] = list(reversed(config.taps))
    path.write_text(json.dumps(c))
    with pytest.raises(ValueError, match="target layer"):
        D2Config.from_json(path)
