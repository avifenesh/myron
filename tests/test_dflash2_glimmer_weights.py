"""Round trips keep the G128 draft's packed projections byte-identical."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from myron.dflash2.glimmer.weights import Affine, assistant, export_assistant, trainable
from myron.dflash2.model import D2Config, DFlash2


def packed(out, width, group):
    assert width % group == 0
    codes = (torch.arange(out * width).reshape(out, -1) * 13 + 9) % 16
    w = (codes.reshape(out, -1, 8) << torch.arange(0, 32, 4)).sum(-1)
    scales = (torch.rand(out, width // group) / 50).bfloat16()
    biases = (-scales.float() * 7.5).bfloat16()
    values = (
        codes.float() * scales.float().repeat_interleave(group, 1)
        + biases.float().repeat_interleave(group, 1)
    ).bfloat16()
    return {"weight": w.to(torch.uint32), "scales": scales, "biases": biases}, values


def config(hidden=128):
    return {
        "hidden_size": hidden,
        "intermediate_size": 128,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "is_causal": False,
        "layer_types": ["sliding_attention"],
        "sliding_window": 2048,
        "vocab_size": 96,
        "num_target_layers": 3,
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 85,
            "selector_top_k": 16,
            "target_layer_ids": [0, 2],
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 8,
        },
        "quantization": {"group_size": 128, "mode": "affine", "bits": 4},
        "architectures": ["DFlash2DraftModel"],
    }


def write_model(folder, config, sd):
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(config))
    save_file(sd, folder / "model.safetensors")
    index = {"weight_map": {k: "model.safetensors" for k in sd}}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))


def draft(folder):
    c = config()
    with torch.random.fork_rng():
        torch.manual_seed(9)
        cfg = D2Config(
            hidden=128,
            inter=128,
            layers=1,
            heads=4,
            kv_heads=2,
            taps=(0, 2),
            head_dim=32,
            vocab=96,
            rank=8,
        )
        m = DFlash2(cfg)
        sd = m.bfloat16().state_dict()
        sd["candidate_selector.predecessor_codebook"].normal_()
        sd["candidate_selector.successor_codebook"].normal_()
        raw, ref = packed(128, 256, 128)
        sd.update({"fc." + name: value for name, value in raw.items()})
        write_model(folder, c, sd)
        (folder / "LICENSE").write_text("preserve me")
        return ref


def test_codec_and_trainable_export(tmp_path):
    source = tmp_path / "original"
    ref = draft(source)
    a = Affine(source, group=128)
    m = assistant(a, device="cpu", dtype=torch.float32, window=1024)
    assert m.cfg.window == 1024 and not m.cfg.causal
    assert torch.equal(m.fc.weight, ref.float())
    names = trainable(m, "projection")
    assert list(names) == ["candidate_selector.hidden_projection.weight"]
    with torch.no_grad():
        names[next(iter(names))].add_(1.25)
    out = tmp_path / "new"
    export_assistant(a, names, out)
    changed = load_file(out / "model.safetensors")
    base = load_file(source / "model.safetensors")
    assert changed.keys() == base.keys()
    assert {k for k in base if not torch.equal(base[k], changed[k])} == set(names)
    assert (out / "LICENSE").read_text() == "preserve me"
    m2 = assistant(
        Affine(out, group=128), device="cpu", dtype=torch.float32, window=1024
    )
    assert torch.equal(
        m2.candidate_selector.hidden_projection.weight,
        names[next(iter(names))].bfloat16().float(),
    )
    with pytest.raises(FileExistsError):
        export_assistant(a, names, source)
    with pytest.raises(ValueError, match="packed|trainable"):
        export_assistant(a, {"fc.weight": m.fc.weight}, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_bad_layout_and_index_rejected(tmp_path):
    source = tmp_path / "model"
    draft(source)
    with pytest.raises(ValueError, match="group"):
        Affine(source, group=64)
    index = source / "model.safetensors.index.json"
    d = json.loads(index.read_text())
    d["weight_map"]["fc.weight"] = "../other.safetensors"
    index.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="shard"):
        Affine(source, group=128)


def test_no_silent_dense_teacher_or_scaled_draft(tmp_path):
    dense = tmp_path / "wrong"
    cfg = {"quantization": {"group_size": 64, "bits": 4, "mode": "affine"}}
    values = torch.randn(4, 128)
    write_model(dense, cfg, {"language_model.lm_head.weight": values})
    with pytest.raises(ValueError, match="packed"):
        Affine(dense, group=64).load(
            {"weight": values}, "cpu", torch.float32, prefix="language_model.lm_head."
        )
    src = tmp_path / "draft"
    draft(src)
    cfg = config()
    cfg["dflash_config"]["output_multiplier"] = 0.2
    (src / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="scale"):
        assistant(
            Affine(src, group=128), device="cpu", dtype=torch.float32, window=1024
        )


@torch.no_grad()
def test_parity_catches_a_winner_outside_the_recorded_shortlist(tmp_path):
    from types import SimpleNamespace

    from myron.dflash2.glimmer.parity import parity
    from myron.dflash2.glimmer.tree import corrected

    src = tmp_path / "draft"
    draft(src)
    m = assistant(
        Affine(src, group=128), device="cpu", dtype=torch.float32, window=1024
    )
    torch.manual_seed(42)
    taps = torch.randn(5, 256)
    ctx = m.context(taps)
    embed = torch.randn(96, 128)
    head = torch.zeros_like(embed)
    final = torch.ones(1, 128)
    teacher = SimpleNamespace(
        embed=embed,
        head=head,
        replay=lambda *a, **kw: SimpleNamespace(taps=taps, final=final),
        logits=lambda x: torch.ones(len(x), 96),
    )
    data = {
        "layers": torch.tensor([0, 2]),
        "ids": torch.arange(5),
        "taps": taps,
        "fused": ctx,
        "anchor": torch.tensor([3]),
        "final": final,
        "teacher_logits": torch.ones(96),
        "teacher_top": torch.zeros(1, dtype=torch.long),
    }
    for width in (8, 16):
        b = embed[[3] + [m.cfg.mask_token] * (width - 1)]
        states = m(ctx, b[None], torch.tensor([5]))[0, 1:]
        c = torch.arange(16).repeat(width - 1, 1)
        prev = torch.full((width - 1,), 3)
        u = torch.zeros_like(c, dtype=torch.float32)
        sel = m.candidate_selector
        gate = sel.hidden_projection(states)
        for i in range(1, len(prev)):
            prev[i] = corrected(
                sel, gate[i - 1 : i], prev[i - 1 : i], c[i - 1 : i], u[i - 1 : i]
            ).argmax()
        scores = corrected(sel, gate, prev, c, u)
        for k, v in {
            "emb": b,
            "h": states,
            "candidates": c,
            "prev": prev,
            "score": scores,
            "unary": u,
            "head": head[c],
            "path": scores.argmax(-1),
        }.items():
            data[f"w{width}.{k}"] = v.clone()
    f = tmp_path / "oracle.safetensors"
    save_file(data, f)
    assert parity(m, f, teacher=teacher)["discrete_match"]
    # Standalone mx.argpartition returns the candidate set in arbitrary
    # column order. Change no scores, selected tokens or memberships.
    other = tmp_path / "unordered.safetensors"
    permuted = dict(data)
    for width in (8, 16):
        for field in ("head", "candidates", "unary", "score"):
            key = f"w{width}.{field}"
            permuted[key] = data[key].flip(1).contiguous()
    save_file(permuted, other)
    unordered = parity(m, other, teacher=teacher)
    assert unordered["discrete_match"]
    assert unordered["blocks"][16]["full_membership"] == 15
    head[75] = states[0] * 100
    result = parity(m, f, teacher=teacher)
    assert not result["discrete_match"]
    assert result["blocks"][16]["full_membership"] < 15
    assert result["blocks"][16]["full_choices"] < 15


def test_parity_reports_fixed_candidate_mismatch_and_bad_layers(tmp_path):
    from myron.dflash2.glimmer.parity import parity

    src = tmp_path / "init"
    draft(src)
    m = assistant(
        Affine(src, group=128), device="cpu", dtype=torch.float32, window=1024
    )
    torch.manual_seed(41)
    x = torch.arange(34)
    taps = torch.randn(34, 256)
    ctx = m.context(taps)
    ref = {
        "ids": x,
        "taps": taps,
        "fused": ctx,
        "anchor": torch.tensor([3]),
        "layers": torch.tensor([0, 2]),
    }
    for width in (8, 16):
        b = torch.randn(width, 128)
        states = m(ctx, b[None], torch.tensor([len(x)]))[0, 1:]
        c = torch.arange(16).repeat(width - 1, 1)
        # A strong margin keeps the path deterministic. Change only the last
        # expected choice below so all predecessor checks remain valid.
        heads = torch.zeros(width - 1, 16, 128)
        heads[:, 3] = states * 8
        u = (states[:, None] * heads).sum(-1)
        prev = torch.full((width - 1,), 3)
        scores = m.candidate_selector.scores(states, prev, c, u)
        assert (scores.argmax(-1) == 3).all()
        for k, value in {
            "emb": b,
            "h": states,
            "candidates": c,
            "prev": prev,
            "score": scores,
            "unary": u,
            "head": heads,
            "path": prev.clone(),
        }.items():
            ref[f"w{width}.{k}"] = value.clone()
    f = tmp_path / "probe.safetensors"
    save_file(ref, f)
    result = parity(m, f)
    assert result["discrete_match"]
    ref["w16.path"][-1] = 4
    save_file(ref, f)
    mismatch = parity(m, f)
    assert not mismatch["discrete_match"]
    assert mismatch["blocks"][16]["fixed_candidates"] == 14
    ref["layers"][0] = 1
    save_file(ref, f)
    with pytest.raises(ValueError, match="layers"):
        parity(m, f)
