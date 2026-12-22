import json

import numpy as np
import pytest

from myron.quant import glimmer_vision as gv
from myron.quant.glimmer import Checkpoint, bf16_bits, bf16_value, write_safetensors


def _bf16(x):
    return bf16_value(bf16_bits(np.asarray(x, np.float32)))


def test_pack_puts_the_first_code_in_the_low_bits():
    codes = np.array([[1, 2, 3, 4, 5, 6, 7, 8]], np.uint8)
    words = gv.pack(codes, 4)
    assert words.shape == (1, 1) and int(words[0, 0]) == 0x87654321
    rng = np.random.default_rng(0)
    for bits in (4, 8):
        c = rng.integers(0, 1 << bits, (5, 64)).astype(np.uint8)
        assert np.array_equal(gv.unpack(gv.pack(c, bits), bits), c)


def test_rtn_error_is_at_most_half_a_step_plus_the_stored_rounding():
    rng = np.random.default_rng(1)
    w = _bf16(rng.normal(size=(16, 128)))
    for group in (32, 64):
        codes, s, b = gv.rtn(w, 4, group)
        assert codes.max() <= 15 and s.shape == (16, 128 // group)
        assert np.array_equal(s, _bf16(s)) and np.array_equal(b, _bf16(b))  # stored as bf16 exactly
        err = np.abs(gv.dequantize(codes, s, b, group) - w).reshape(16, -1, group)
        # half a step, plus what bf16 rounding of the bias and of 15 steps can move the grid
        bound = 0.5 * s[..., None] + 2.0 ** -8 * (np.abs(b)[..., None] + 15 * s[..., None]) + 1e-7
        assert (err <= bound).all()


def test_constant_group_is_exact():
    w = np.full((2, 32), 0.25, np.float32)
    codes, s, b = gv.rtn(w, 4, 32)
    assert (s == 0).all() and np.array_equal(gv.dequantize(codes, s, b, 32), w)


def test_gptq_beats_rtn_on_correlated_inputs_and_matches_it_without_correlation():
    rng = np.random.default_rng(2)
    cols = 128
    mix = rng.normal(size=(cols, cols)) * 0.3 + np.eye(cols)
    x = rng.normal(size=(4096, cols)) @ mix * rng.uniform(0.2, 3, cols)
    h = x.T @ x
    w = _bf16(rng.normal(size=(24, cols)))
    rtn_err = gv.output_error(w, gv.dequantize(*gv.rtn(w, 4, 32), 32), h)
    g = gv.gptq(w, h, 4, 32)
    assert gv.output_error(w, gv.dequantize(*g, 32), h) < 0.7 * rtn_err
    # With uncorrelated inputs of one scale there is nothing to spread: GPTQ rounds like RTN.
    same = gv.gptq(w, np.eye(cols), 4, 32, damp=0.0)
    assert np.array_equal(same[0], gv.rtn(w, 4, 32)[0])


def test_inverse_cholesky_upper():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(400, 48))
    h = x.T @ x + np.eye(48)
    u = gv.inverse_cholesky_upper(h)
    assert np.allclose(np.tril(u, -1), 0)
    assert np.allclose(u.T.astype(np.float64) @ u @ h, np.eye(48), atol=1e-3)


def test_gptq_handles_dead_inputs():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(512, 64))
    x[:, 5] = 0
    w = rng.normal(size=(4, 64)).astype(np.float32)
    codes, s, b = gv.gptq(w, x.T @ x, 4, 32)
    assert np.isfinite(s).all() and np.isfinite(b).all()


def test_select_reads_bits_leaves_and_layers():
    stems = [f"vision_tower.layers.{i}.{p}" for i in range(3)
             for p in ("attn.q_proj", "attn.v_proj", "mlp.fc1", "mlp.fc2")]
    table = {"group_size": 32, "bits": 4,
             **{s: {"group_size": 32, "bits": 8} for s in stems if s.endswith(("v_proj", "fc2"))}}
    assert gv.select(table, stems, "8bit") == [s for s in stems if s.endswith(("v_proj", "fc2"))]
    assert gv.select(table, stems, "fc1,layers=1-2") == ["vision_tower.layers.1.mlp.fc1", "vision_tower.layers.2.mlp.fc1"]
    assert len(gv.select(table, stems, "all")) == 12
    assert gv.select(table, stems, "8bit,-fc2@1-2") == ["vision_tower.layers.0.attn.v_proj", "vision_tower.layers.0.mlp.fc2",
                                                       "vision_tower.layers.1.attn.v_proj", "vision_tower.layers.2.attn.v_proj"]
    assert gv.select(table, stems, "fc1@2,q_proj@0") == ["vision_tower.layers.0.attn.q_proj", "vision_tower.layers.2.mlp.fc1"]
    with pytest.raises(ValueError):
        gv.select(table, stems, "fc3")


def _module(rng, rows, cols, bits, group):
    w = _bf16(rng.normal(size=(rows, cols)) * 0.05)
    codes, s, b = gv.rtn(w, bits, group)
    return w, gv.pack(codes, bits), bf16_bits(s), bf16_bits(b)


@pytest.fixture
def builds(tmp_path):
    """A two-layer base build (q 4-bit, v and fc2 8-bit, groups of 32), its BF16 release and a language tensor."""
    rng = np.random.default_rng(4)
    base, dense = [], []
    table = {"group_size": 64, "bits": 4}
    for layer in range(2):
        for leaf, bits, shape in (("attn.q_proj", 4, (8, 128)), ("attn.v_proj", 8, (8, 128)),
                                  ("mlp.fc2", 8, (8, 256))):
            stem = f"vision_tower.layers.{layer}.{leaf}"
            w, words, s, b = _module(rng, *shape, bits, 32)
            table[stem] = {"group_size": 32, "bits": bits}
            base += [(stem + ".weight", "U32", words.shape, words), (stem + ".scales", "BF16", s.shape, s),
                     (stem + ".biases", "BF16", b.shape, b),
                     (stem + ".bias", "BF16", (shape[0],), bf16_bits(rng.normal(size=shape[0])))]
            dense.append(("model." + stem + ".weight", "BF16", w.shape, bf16_bits(w)))
    base.append(("vision_tower.ln_post.weight", "BF16", (8,), bf16_bits(np.ones(8))))
    base.append(("language_model.model.norm.weight", "BF16", (8,), bf16_bits(np.ones(8))))
    for root, rows, config in ((tmp_path / "base", base, {"model_type": "muse_glimmer", "quantization": table,
                                                          "quantization_config": table}),
                               (tmp_path / "bf16", dense, {"model_type": "muse_glimmer"})):
        root.mkdir()
        half = len(rows) // 2
        write_safetensors(root / "model-00001-of-00002.safetensors", rows[:half])
        write_safetensors(root / "model-00002-of-00002.safetensors", rows[half:])
        (root / "config.json").write_text(json.dumps(config))
    (tmp_path / "base" / "tokenizer.json").write_text("{}")
    return tmp_path


def test_write_rewrites_the_chosen_modules_and_copies_the_rest(builds):
    plan = gv.Plan(builds / "base", builds / "bf16", "8bit", bits=4, group=64)
    assert plan.stems == ["vision_tower.layers.0.attn.v_proj", "vision_tower.layers.0.mlp.fc2",
                          "vision_tower.layers.1.attn.v_proj", "vision_tower.layers.1.mlp.fc2"]
    receipt = plan.write({s: plan.quantize(s) for s in plan.stems}, builds / "out")
    out = Checkpoint(builds / "out")
    base = Checkpoint(builds / "base")
    dense = Checkpoint(builds / "bf16")
    config = json.loads((builds / "out" / "config.json").read_text())
    for key in ("quantization", "quantization_config"):
        assert config[key]["vision_tower.layers.1.mlp.fc2"] == {"group_size": 64, "bits": 4}
        assert config[key]["vision_tower.layers.1.attn.q_proj"] == {"group_size": 32, "bits": 4}
    for stem in plan.stems:
        words = np.asarray(out.array(stem + ".weight", "<u4"))
        s = bf16_value(np.asarray(out.array(stem + ".scales", np.uint16)))
        b = bf16_value(np.asarray(out.array(stem + ".biases", np.uint16)))
        w = bf16_value(np.asarray(dense.array("model." + stem + ".weight", np.uint16)))
        assert words.shape[1] * 8 == w.shape[1] and s.shape[1] * 64 == w.shape[1]
        assert np.abs(gv.dequantize(gv.unpack(words, 4), s, b, 64) - w).max() <= 0.6 * s.max()
        assert np.array_equal(np.asarray(out.raw(stem + ".bias")), np.asarray(base.raw(stem + ".bias")))
    for name in ("vision_tower.layers.0.attn.q_proj.weight", "language_model.model.norm.weight"):
        assert np.array_equal(np.asarray(out.raw(name)), np.asarray(base.raw(name)))
    assert (builds / "out" / "tokenizer.json").is_file()
    assert receipt["bytes"]["vision_after"]["quantized"] < receipt["bytes"]["vision_before"]["quantized"]
    assert receipt["before"] == {"8bit-g32": 4}
    assert str(builds) not in (builds / "out" / "myron-vision-requant.json").read_text()


def test_vision_only_writes_one_vision_shard(builds):
    plan = gv.Plan(builds / "base", builds / "bf16", "fc2", bits=4, group=32)
    plan.write({s: plan.quantize(s) for s in plan.stems}, builds / "vo", vision_only=True)
    out = Checkpoint(builds / "vo")
    assert all(n.startswith("vision_") for n in out.tensors)
    assert [p.name for p in (builds / "vo").glob("*.safetensors")] == ["model-vision.safetensors"]


def test_write_refuses_a_missing_result_and_leaves_nothing(builds):
    plan = gv.Plan(builds / "base", builds / "bf16", "8bit")
    results = {s: plan.quantize(s) for s in plan.stems[:-1]}
    with pytest.raises(ValueError):
        plan.write(results, builds / "out")
    assert not (builds / "out").exists() and not list(builds.glob("out.*.partial"))


def test_mlx_dequantizes_the_written_codes_as_written(builds):
    mx = pytest.importorskip("mlx.core")
    mx.set_default_device(mx.cpu)
    rng = np.random.default_rng(5)
    w = _bf16(rng.normal(size=(8, 256)))
    for group in (32, 64):
        codes, s, b = gv.rtn(w, 4, group)
        got = mx.dequantize(mx.array(gv.pack(codes, 4).view(np.uint32)),
                            mx.array(bf16_bits(s)).view(mx.bfloat16), mx.array(bf16_bits(b)).view(mx.bfloat16),
                            group_size=group, bits=4)
        # MLX computes q * s + b in bfloat16: each term and the sum round to 8 bits.
        bound = 2.0 ** -8 * (np.abs(b) + 2 * 15 * s)
        diff = np.abs(np.array(got.astype(mx.float32)) - gv.dequantize(codes, s, b, group)).reshape(8, -1, group)
        assert (diff <= bound[..., None]).all()
