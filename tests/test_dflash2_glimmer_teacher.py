"""Target taps are layer outputs. Proposal embeddings are the unnormalized table."""

import pytest
import torch
from test_dflash2_glimmer_weights import packed, write_model

from myron.dflash2.glimmer.teacher import Teacher
from myron.dflash2.glimmer.weights import Affine

hf = pytest.importorskip("transformers.models.muse_glimmer.modeling_muse_glimmer")


def target(folder):
    c = hf.MuseGlimmerTextConfig(
        hidden_size=128,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_hidden_layers=3,
        sliding_window=8,
        vocab_size=96,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        layer_types=["sliding_attention", "full_attention", "sliding_attention"],
        layer_rope_theta=[500000.0, 0.0, 500000.0],
    )
    c._attn_implementation = "sdpa"
    m = hf.MuseGlimmerTextModel(c).eval()
    torch.manual_seed(393)
    sd = {}
    with torch.no_grad():
        for k, p in m.named_parameters():
            stem = "language_model.model." + k
            if p.ndim == 2:
                q, v = packed(*p.shape, 64)
                p.copy_(v)
                sd.update({stem.removesuffix("weight") + s: t for s, t in q.items()})
            else:
                sd[stem] = p.detach().clone()
        q, head = packed(c.vocab_size, c.hidden_size, 64)
        sd.update({"language_model.lm_head." + s: t for s, t in q.items()})
        # A target may include vision tensors. The reader should not touch them.
        sd["vision_tower.unused.weight"] = torch.zeros(4)
    config = {
        "model_type": "muse_glimmer",
        "text_config": c.to_dict(),
        "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
    }
    write_model(folder, config, sd)
    return m, head.float()


def test_training_export_and_mlx_target_have_same_language_only(tmp_path):
    import json

    from safetensors.torch import load_file

    from myron.dflash2.glimmer.fingerprint import language_digest

    d = tmp_path / "mlx"
    target(d)
    c = json.loads((d / "config.json").read_text())
    c["quantization_config"] = dict(
        c.pop("quantization"), quant_method="mlx_affine", modules="language_model"
    )
    hf_export = {}
    for key, t in load_file(d / "model.safetensors").items():
        if not key.startswith("language_model."):
            continue
        new = key.replace("language_model.model.", "model.language_model.").replace(
            "language_model.lm_head.", "lm_head."
        )
        hf_export[new] = t.view(torch.int32) if t.dtype == torch.uint32 else t
    other = tmp_path / "teacher"
    write_model(other, c, hf_export)
    assert language_digest(d) == language_digest(other)

    def read(src):
        return Teacher(
            Affine(src, group=64),
            taps=(0, 2),
            device="cpu",
            dtype=torch.float32,
            chunk=7,
            attention="sdpa",
        )

    a, b = read(d), read(other)
    for key, value in a.model.state_dict().items():
        assert torch.equal(value, b.model.state_dict()[key])
    assert torch.equal(a.head, b.head)
    hf_export["lm_head.weight"][0, 0] ^= 1
    tampered = tmp_path / "changed"
    write_model(tampered, c, hf_export)
    assert language_digest(tampered) != language_digest(d)
    c["quantization_config"]["modules"] = "vision"
    (other / "config.json").write_text(json.dumps(c))
    with pytest.raises(ValueError, match="affine"):
        Affine(other, group=64)


def test_chunked_teacher_keeps_exact_positions_and_logits(tmp_path):
    m, head = target(tmp_path / "t")
    ids = torch.arange(2, 35)
    captures = []
    for i in (0, 2):
        m.layers[i].register_forward_hook(
            lambda mod, args, out: captures.append(out.detach())
        )
    with torch.no_grad():
        y = m(ids[None], use_cache=False).last_hidden_state[0]
    teacher = Teacher(
        Affine(tmp_path / "t", group=64),
        taps=(0, 2),
        device="cpu",
        dtype=torch.float32,
        chunk=6,
        attention="sdpa",
    )
    positions = torch.tensor([4, 7, 12, 13, 23, 27, 31])
    f = teacher.replay(ids, start=12, end=29, positions=positions)
    assert f.taps.shape == (17, 256)
    torch.testing.assert_close(
        f.taps, torch.cat(captures, dim=-1)[0, 12:29], atol=2e-5, rtol=2e-5
    )
    torch.testing.assert_close(f.final, y[positions], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(teacher.embed, m.embed_tokens.weight)
    assert not torch.equal(teacher.embed[ids], m.embed_tokens(ids))
    raw = y[positions] @ head.T
    ref = torch.tanh(
        raw * m.config.output_multiplier / m.config.final_logit_softcapping
    )
    torch.testing.assert_close(
        teacher.logits(f.final),
        ref * m.config.final_logit_softcapping,
        atol=1e-5,
        rtol=1e-5,
    )
    assert not f.taps.requires_grad and not teacher.head.requires_grad
    again = teacher.replay(ids, start=12, end=29, positions=positions)
    assert torch.equal(again.final, f.final)
    assert not any(layer._forward_hooks for layer in teacher.model.layers)
    with pytest.raises(ValueError, match="positions"):
        teacher.replay(ids, start=0, end=3, positions=torch.tensor([7, 1]))


def test_fresh_greedy_history_equals_full_prefix_and_respects_end_tokens(tmp_path):
    m, head = target(tmp_path / "t")
    teacher = Teacher(
        Affine(tmp_path / "t", group=64),
        taps=(0, 2),
        device="cpu",
        dtype=torch.float32,
        chunk=4,
        attention="sdpa",
    )
    prompt = torch.tensor([1, 3, 11, 13, 12, 16, 29, 15, 32, 11])
    with torch.no_grad():
        ref = prompt.clone()
        for _ in range(5):
            out = m(ref[None], use_cache=False).last_hidden_state[0, -1]
            logits = torch.tanh(
                (out @ head.T)
                * m.config.output_multiplier
                / m.config.final_logit_softcapping
            )
            ref = torch.cat([ref, logits.argmax().view(1)])
    observed = teacher.greedy(prompt, 5, stop_ids=[])
    assert torch.equal(observed, ref[len(prompt) :])
    stopped = teacher.greedy(prompt, 5, stop_ids=[94, int(observed[0])])
    assert stopped.tolist() == [int(observed[0])]
    assert prompt[-1].item() == 11

    from myron.dflash2.glimmer.teacher import Reuse

    memo = Reuse(teacher, 1 << 20, window=7)
    tokens = memo.greedy(prompt, 5, stop_ids=[])
    assert tokens.tolist() == observed.tolist()
    args = {"start": 5, "end": 13, "positions": torch.tensor([10, 12, 13])}
    same = memo.replay(ref, **args)
    direct = teacher.replay(ref, **args)
    torch.testing.assert_close(same.taps, direct.taps, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(same.final, direct.final, atol=2e-5, rtol=1e-5)
    assert memo.stats["replay_misses"] == 0
    changed = ref.clone()
    changed[4] += 1
    memo.replay(changed, **args)
    memo.replay(changed, **args)
    memo.replay(changed, **{**args, "end": 12})
    memo.replay(ref, **{**args, "start": 0})
    assert memo.stats["replay_misses"] == 3 and memo.stats["replay_hits"] == 2
    tiny = Reuse(teacher, 1, window=7)
    tiny.greedy(prompt, 5, stop_ids=[])
    tiny.replay(ref, **args)
    assert tiny.stats["bytes"] == 0 and tiny.stats["replay_misses"] == 1
