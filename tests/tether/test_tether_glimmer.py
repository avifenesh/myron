"""Tether for Muse Glimmer 1.5: NoPE target layers and the Glimmer preset."""

import torch

from myron.tether.model import Qwen4TetherConfig, Qwen4TetherModel, TargetKvCrossAttention


def _cfg():
    return Qwen4TetherConfig.glimmer_defaults(num_draft_layers=2, d_draft=256)


def test_glimmer_preset_reads_nope_full_attention_layers():
    cfg = Qwen4TetherConfig.glimmer_defaults()
    assert cfg.target_kv_layer_ids == (39, 43, 47, 51)
    assert all(i % 4 == 3 for i in cfg.target_kv_layer_ids)
    assert cfg.target_kv_nope == (True, True, True, True)
    assert (cfg.hidden_size, cfg.hc_count, cfg.vocab_size, cfg.target_head_dim) == (6656, 1, 202048, 128)
    assert not cfg.use_ple_ngram


def test_config_round_trip_keeps_nope_flags():
    cfg = _cfg()
    back = Qwen4TetherConfig.from_dict(cfg.to_dict())
    assert back.target_kv_nope == cfg.target_kv_nope
    assert back.target_kv_layer_ids == cfg.target_kv_layer_ids


def test_nope_cross_attention_ignores_query_position_rope_does_not():
    torch.manual_seed(0)
    cfg = _cfg()
    h = torch.randn(1, 2, 4, cfg.d_draft)
    k = torch.randn(1, 2, 32, cfg.target_head_dim)
    v = torch.randn(1, 2, 32, cfg.target_head_dim)
    model = Qwen4TetherModel(cfg)

    def run(attn, pos):
        q_pos = torch.full((1, 8), pos, dtype=torch.long)
        cos_sin = model.rotary_emb(q_pos, h.dtype)
        return attn.eval()(h, k, v, cos_sin)

    nope = TargetKvCrossAttention(cfg, nope=True)
    rope = TargetKvCrossAttention(cfg, nope=False)
    rope.load_state_dict(nope.state_dict())
    for attn in (nope, rope):
        torch.nn.init.normal_(attn.gate, mean=1.0, std=0.1)
    assert torch.allclose(run(nope, 5), run(nope, 900), atol=1e-6)
    assert not torch.allclose(run(rope, 5), run(rope, 900), atol=1e-4)


def test_model_layers_take_their_nope_flag():
    model = Qwen4TetherModel(_cfg())
    assert [layer.ctx_attn.nope for layer in model.layers] == [True, True]
