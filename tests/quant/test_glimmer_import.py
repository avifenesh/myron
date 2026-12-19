"""The fractional_q4 import must keep every trained code and move weights only by stored-grid rounding."""

import json

import numpy as np
import pytest

from myron.quant.glimmer import (
    Checkpoint,
    bf16_bits,
    bf16_value,
    fit,
    import_checkpoint,
    mlx_name,
    unpack4,
    verify,
    write_safetensors,
)


def _pack4(codes):
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)


def _fractional_q4(w, group=256):
    """The release's quantizer: one FP16 scale and fractional zero point per group."""
    g = w.reshape(w.shape[0], -1, group).astype(np.float32)
    low, high = g.min(-1), g.max(-1)
    span = np.where(high - low > 0, high - low, np.abs(high))
    scale = np.maximum(span / 15.0, 2.0 ** -24).astype(np.float16)
    offset = (low / scale.astype(np.float32)).astype(np.float16)
    q = np.clip(np.rint(g / scale.astype(np.float32)[..., None] - offset.astype(np.float32)[..., None]), 0, 15)
    return _pack4(q.astype(np.uint8).reshape(w.shape)), scale, offset


def _bf16(x):
    return bf16_bits(np.asarray(x, dtype=np.float32))


@pytest.fixture
def release(tmp_path):
    rng = np.random.default_rng(1219)
    rows = []
    truth = {}
    for name, shape in (("model.language_model.layers.0.self_attn.q_proj", (24, 512)),
                        ("model.language_model.layers.0.mlp.down_proj", (16, 768)),
                        ("model.language_model.embed_tokens", (40, 256)), ("lm_head", (40, 256))):
        w = (rng.standard_normal(shape) * rng.uniform(0.01, 0.05, (shape[0], 1))).astype(np.float32)
        w[0, :256] = 0.0  # a constant group: span 0, scale floor
        packed, scale, offset = _fractional_q4(w)
        q = unpack4(packed).reshape(shape[0], -1, 256).astype(np.float32)
        truth[name] = bf16_value(bf16_bits((q + offset.astype(np.float32)[..., None])
                                           * scale.astype(np.float32)[..., None])).reshape(shape)
        rows += [(name + ".weight_packed", "U8", packed.shape, packed),
                 (name + ".weight_scale", "F16", scale.shape, scale),
                 (name + ".weight_offset", "F16", offset.shape, offset)]
    # vision: 4-bit affine in groups of 32 with a min, and symmetric int8 in groups of 32
    codes = rng.integers(0, 16, (12, 128), dtype=np.uint8)
    scale = rng.uniform(1e-3, 1e-2, (12, 4)).astype(np.float16)
    low = rng.uniform(-0.08, -0.01, (12, 4)).astype(np.float16)
    name = "model.vision_tower.layers.0.attn.q_proj"
    truth[name] = bf16_value(bf16_bits(codes.reshape(12, 4, 32).astype(np.float32) * scale.astype(np.float32)[..., None]
                                       + low.astype(np.float32)[..., None])).reshape(12, 128)
    rows += [(name + ".weight_packed", "U8", (12, 64), _pack4(codes)), (name + ".weight_scale", "F16", (12, 4), scale),
             (name + ".weight_min", "F16", (12, 4), low), (name + ".bias", "BF16", (12,), _bf16(rng.standard_normal(12)))]
    signed = rng.integers(-127, 128, (12, 64), dtype=np.int8)
    scale8 = rng.uniform(1e-4, 1e-3, (12, 2)).astype(np.float16)
    name = "model.vision_tower.layers.0.attn.v_proj"
    truth[name] = bf16_value(bf16_bits(signed.reshape(12, 2, 32).astype(np.float32)
                                       * scale8.astype(np.float32)[..., None])).reshape(12, 64)
    rows += [(name + ".weight", "I8", (12, 64), signed), (name + ".weight_scale", "F16", (12, 2), scale8)]
    norm = _bf16(rng.standard_normal(512))
    rows += [("model.language_model.layers.0.input_layernorm.weight", "BF16", (512,), norm),
             ("model.vision_projection.weight", "BF16", (4, 8), _bf16(rng.standard_normal((4, 8))))]
    src = tmp_path / "src"
    src.mkdir()
    write_safetensors(src / "model-00001-of-00002.safetensors", rows[:9])
    write_safetensors(src / "model-00002-of-00002.safetensors", rows[9:])
    (src / "config.json").write_text(json.dumps({
        "model_type": "muse_glimmer", "text_config": {"hidden_size": 512},
        "quantization_config": {"quant_method": "fractional_q4", "bits": 4, "group_size": 256}}))
    (src / "tokenizer.json").write_text("{}")
    return src, truth


def _restore(out, name, dtype):
    """Decode an imported matrix the way MLX does: scale * code + bias in float32."""
    cfg = json.loads((out / "config.json").read_text())["quantization"]
    ck = Checkpoint(out)
    spec = cfg.get(name, cfg)
    raw = ck.raw(name + ".weight").reshape(ck.shape(name + ".weight")[0], -1)
    codes = unpack4(raw) if spec["bits"] == 4 else np.asarray(raw)
    load = {"bf16": lambda n: bf16_value(ck.array(n, np.uint16)), "fp16": lambda n: ck.array(n, np.float16).astype(np.float32),
            "fp32": lambda n: np.asarray(ck.array(n, np.float32))}[dtype]
    s, b = load(name + ".scales"), load(name + ".biases")
    g = codes.reshape(codes.shape[0], -1, spec["group_size"]).astype(np.float32)
    size = (np.abs(g * s[..., None]) + np.abs(b[..., None])).reshape(codes.shape)
    return (g * s[..., None] + b[..., None]).reshape(codes.shape), size, spec


def test_bf16_rounds_to_nearest_even():
    x = np.array([1.0, 1.0 + 2 ** -8, 1.0 + 3 * 2 ** -8, -(1.0 + 2 ** -8), 1.0 + 2 ** -8 + 2 ** -20, 0.0, 3e-5], np.float32)
    got = bf16_value(bf16_bits(x))
    assert got.tolist()[:5] == [1.0, 1.0, 1.0 + 2 ** -6, -1.0, 1.0 + 2 ** -7]
    assert got[5] == 0.0 and abs(got[6] - x[6]) <= abs(x[6]) * 2 ** -8
    mx = pytest.importorskip("mlx.core")
    wide = np.random.default_rng(3).standard_normal(4096).astype(np.float32) * 1e-3
    assert np.array_equal(bf16_value(bf16_bits(wide)), np.array(mx.array(wide).astype(mx.bfloat16).astype(mx.float32)))


@pytest.mark.parametrize("group", [64, 128])
@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
def test_import_keeps_codes_and_names(release, tmp_path, group, dtype):
    src, truth = release
    out = tmp_path / "out"
    receipt = import_checkpoint(src, out, group=group, dtype=dtype, workers=2)
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["quantization"] == cfg["quantization_config"]
    assert {k: cfg["quantization"][k] for k in ("group_size", "bits", "mode")} == {
        "group_size": group, "bits": 4, "mode": "affine"}
    assert cfg["quantization"]["vision_tower.layers.0.attn.q_proj"] == {"group_size": 32, "bits": 4}
    assert cfg["quantization"]["vision_tower.layers.0.attn.v_proj"] == {"group_size": 32, "bits": 8}
    assert (out / "tokenizer.json").read_text() == "{}"
    srck, ck = Checkpoint(src), Checkpoint(out)
    for name, want in truth.items():
        dst = mlx_name(name, "muse_glimmer")
        assert not dst.startswith("model.")
        restored, size, spec = _restore(out, dst, dtype)
        raw = ck.raw(dst + ".weight")
        if spec["bits"] == 4:
            assert np.array_equal(raw, srck.raw(name + ".weight_packed"))
        else:
            assert np.array_equal(raw.astype(np.int16) - 128, srck.raw(name + ".weight").view(np.int8))
        # Half a BF16 unit (7 fraction bits) of the trained weight, plus up to one and a half units of
        # each stored term, since the refit may move a scale or bias to its neighbour.
        bound = 2.0 ** -8 * np.abs(want) * 1.01 + size * {"fp32": 2.0 ** -22, "fp16": 3 * 2.0 ** -11, "bf16": 3 * 2.0 ** -8}[dtype]
        assert (np.abs(restored - want) <= bound).all()
    assert ck.dtype("language_model.model.layers.0.input_layernorm.weight") == "BF16"
    assert np.array_equal(ck.raw("vision_projection.weight"), srck.raw("model.vision_projection.weight"))
    report = verify(src, out, workers=2)
    assert report["codes_identical"] and report["quantized_modules"] == 6 and report["copied_tensors"] == 3
    assert receipt["quantized_weights"] == sum(v.size for v in truth.values())
    for key, stat in receipt["kinds"].items():
        assert stat["rms_steps"] <= stat["rms_steps_nearest"] + 1e-12, key


def test_refit_never_worse_and_helps_bf16(release, tmp_path):
    src, _ = release
    a = import_checkpoint(src, tmp_path / "nearest", dtype="bf16", refit=False, workers=2)
    b = import_checkpoint(src, tmp_path / "refit", dtype="bf16", refit=True, workers=2)
    key = "q4:g256->g128"
    assert a["kinds"][key]["rms_steps"] == pytest.approx(b["kinds"][key]["rms_steps_nearest"])
    assert b["kinds"][key]["rms_steps"] < 0.9 * a["kinds"][key]["rms_steps"]
    va, vb = verify(src, tmp_path / "nearest", workers=2), verify(src, tmp_path / "refit", workers=2)
    assert vb["kinds"][key + ":bf16"]["rms_steps"] < va["kinds"][key + ":bf16"]["rms_steps"]
    # the fit's closed-form error is the error verify measures weight by weight
    assert vb["kinds"][key + ":bf16"]["rms_steps"] == pytest.approx(b["kinds"][key]["rms_steps"], rel=1e-6)
    # without the refit, scales of one trained group are equal
    ck = Checkpoint(tmp_path / "nearest")
    s = ck.array("language_model.model.layers.0.self_attn.q_proj.scales", np.uint16)
    assert np.array_equal(s[:, 0::2], s[:, 1::2])


def test_fit_matches_brute_force():
    rng = np.random.default_rng(7)
    codes = rng.integers(0, 16, (5, 256), dtype=np.uint8)
    scale = rng.uniform(1e-3, 1e-2, (5, 2)).astype(np.float16).astype(np.float32)
    bias = (scale * rng.uniform(-9, -6, (5, 2)).astype(np.float16).astype(np.float32)).astype(np.float32)
    exact = codes.reshape(5, 2, 128).astype(np.float32) * scale[..., None] + bias[..., None]
    trained = bf16_value(bf16_bits(exact)).reshape(5, 256)
    s, b, nearest, best = fit(codes, scale, bias, trained, 128, "bf16", refit=True)
    restored = codes.reshape(5, 2, 128).astype(np.float64) * bf16_value(s)[..., None] + bf16_value(b)[..., None]
    brute = np.square(restored - trained.reshape(5, 2, 128)).sum(-1)
    assert np.allclose(best, brute, rtol=1e-6, atol=1e-18) and (best <= nearest).all()


def test_verify_catches_a_changed_code_scale_and_copy(release, tmp_path):
    src, _ = release
    out = tmp_path / "out"
    import_checkpoint(src, out, dtype="fp16", workers=2)
    ck = Checkpoint(out)

    def flip(name, index, value):
        path, _, _, offset, _ = ck.tensors[name]
        with open(path, "r+b") as fh:
            fh.seek(offset + index)
            old = fh.read(1)
            fh.seek(offset + index)
            fh.write(bytes([old[0] ^ value]))

    for name in ("lm_head.weight", "language_model.model.layers.0.input_layernorm.weight"):
        name = name if name in ck.tensors else "language_model." + name
        flip(name, 3, 0x10)
        with pytest.raises(ValueError):
            verify(src, out, workers=2)
        flip(name, 3, 0x10)
    verify(src, out, workers=2)
    flip("language_model.model.embed_tokens.scales", 1, 0x7C)  # the high byte: an FP16 infinity or NaN
    with pytest.raises(ValueError):
        verify(src, out, workers=2)


def test_import_refuses_other_sources(release, tmp_path):
    src, _ = release
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "x").write_text("")
    with pytest.raises(ValueError):
        import_checkpoint(src, tmp_path / "busy")
    cfg = json.loads((src / "config.json").read_text())
    cfg.pop("quantization_config")
    (src / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        import_checkpoint(src, tmp_path / "plain")


def test_many_tensors_need_one_descriptor_per_file(tmp_path):
    resource = pytest.importorskip("resource")
    rows = [(f"t{i}", "F16", (4,), np.full(4, i, np.float16)) for i in range(400)]
    write_safetensors(tmp_path / "model.safetensors", rows)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, hard))
    try:
        ck = Checkpoint(tmp_path)
        held = [ck.array(f"t{i}", np.float16) for i in range(400)]
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert all(a[0] == i for i, a in enumerate(held))


def test_drafter_names_stay():
    assert mlx_name("layers.0.self_attn.q_proj", "qwen3") == "layers.0.self_attn.q_proj"
    assert mlx_name("lm_head", "muse_glimmer") == "language_model.lm_head"


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
def test_mlx_decodes_the_import(release, tmp_path, dtype):
    mx = pytest.importorskip("mlx.core")
    src, truth = release
    out = tmp_path / "out"
    import_checkpoint(src, out, group=128, dtype=dtype, workers=2)
    tensors = {}
    for path in sorted(out.glob("*.safetensors")):
        tensors.update(mx.load(str(path)))
    cfg = json.loads((out / "config.json").read_text())["quantization"]
    for name, want in truth.items():
        dst = mlx_name(name, "muse_glimmer")
        spec = cfg.get(dst, cfg)
        w, s, b = (tensors[dst + k] for k in (".weight", ".scales", ".biases"))
        assert w.dtype == mx.uint32 and s.dtype == {"fp32": mx.float32, "fp16": mx.float16, "bf16": mx.bfloat16}[dtype]
        mine, _, _ = _restore(out, dst, dtype)
        theirs = np.array(mx.dequantize(w, s.astype(mx.float32), b.astype(mx.float32),
                                        group_size=spec["group_size"], bits=spec["bits"]))
        assert np.array_equal(theirs, mine)
        x = mx.random.normal((3, want.shape[1])).astype(s.dtype)
        y = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=spec["group_size"], bits=spec["bits"])
        ref = np.array(x.astype(mx.float32)) @ want.T
        assert np.linalg.norm(np.array(y.astype(mx.float32)) - ref) < 0.02 * np.linalg.norm(ref)
