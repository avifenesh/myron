"""The fractional_q4 import must keep every trained code and move weights only by stored-grid rounding."""

import hashlib
import importlib.util
import json
import math
import time
import types
from pathlib import Path

import numpy as np
import pytest

from myron.quant import glimmer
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


def _poke(root, name, index, change):
    """Rewrite one stored 16-bit value of a tensor in place. Returns the old bits."""
    path, _, _, offset, _ = Checkpoint(root).tensors[name]
    with open(path, "r+b") as fh:
        fh.seek(offset + 2 * index)
        old = int.from_bytes(fh.read(2), "little")
        fh.seek(offset + 2 * index)
        fh.write(change(old).to_bytes(2, "little"))
    return old


def _direct(codes, s, b, trained, group):
    """Squared error per group of BF16 scales and biases, weight by weight in float64."""
    q = codes.reshape(codes.shape[0], -1, group).astype(np.float64)
    return np.square(q * bf16_value(s)[..., None] + bf16_value(b)[..., None] - trained.reshape(q.shape)).sum(-1)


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
        # the fit's closed-form error is the error verify measures weight by weight
        assert report["kinds"][f"{key}:{dtype}"]["rms_steps"] == pytest.approx(stat["rms_steps"], rel=1e-4), key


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
    s, b, _, best = fit(codes, scale, bias, trained, 128, "bf16", refit=True)
    restored = codes.reshape(5, 2, 128).astype(np.float64) * bf16_value(s)[..., None] + bf16_value(b)[..., None]
    brute = np.square(restored - trained.reshape(5, 2, 128)).sum(-1)
    assert np.allclose(best, brute, rtol=1e-6, atol=1e-18)
    s0, b0, _, _ = fit(codes, scale, bias, trained, 128, "bf16", refit=False)
    assert (brute <= _direct(codes, s0, b0, trained, 128)).all()


def test_refit_searches_scales_and_biases():
    rng = np.random.default_rng(11)
    codes = rng.integers(0, 16, (64, 256), dtype=np.uint8)
    scale = rng.uniform(1e-3, 1e-2, (64, 2)).astype(np.float16).astype(np.float32)
    bias = (scale * rng.uniform(-9, -6, (64, 2)).astype(np.float16).astype(np.float32)).astype(np.float32)
    exact = codes.reshape(64, 2, 128).astype(np.float32) * scale[..., None] + bias[..., None]
    trained = bf16_value(bf16_bits(exact)).reshape(64, 256)
    s0, b0 = bf16_bits(scale), bf16_bits(bias)
    # the nearest stored pair and its eight neighbours, scored weight by weight
    every = np.stack([_direct(codes, s, b, trained, 128) for s in (s0, s0 + 1, s0 - 1) for b in (b0, b0 + 1, b0 - 1)])
    s, b, _, _ = fit(codes, scale, bias, trained, 128, "bf16", refit=True)
    assert np.allclose(_direct(codes, s, b, trained, 128), every.min(0), rtol=1e-6, atol=0)
    # in some groups the best pair needs another scale, not only another bias
    assert (every.min(0) < 0.99 * every[:3].min(0)).any()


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


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_verify_bounds_the_stored_scales_and_biases(release, tmp_path, dtype):
    src, _ = release
    out = tmp_path / "out"
    import_checkpoint(src, out, dtype=dtype, workers=2)
    # all three stay finite: a scale with another exponent, a scale of zero, a bias with the other sign
    for name, change in (("language_model.lm_head.scales", lambda bits: bits ^ 0x0400),
                         ("language_model.lm_head.scales", lambda bits: 0),
                         ("language_model.model.layers.0.self_attn.q_proj.biases", lambda bits: bits ^ 0x8000)):
        old = _poke(out, name, 7, change)
        with pytest.raises(ValueError, match="rounding allows"):
            verify(src, out, workers=2)
        _poke(out, name, 7, lambda bits, old=old: old)
    verify(src, out, workers=2)


@pytest.mark.parametrize("fault", ["shift", "nibbles"])
def test_verify_decodes_the_written_bytes_itself(release, tmp_path, monkeypatch, fault):
    """A fault in a helper of the importer must not pass verify because verify calls the same helper."""
    src, _ = release
    if fault == "shift":  # int8 codes written without the move to unsigned
        monkeypatch.setattr(glimmer._Module, "stored_codes",
                            lambda self, lo=None, hi=None: np.asarray(self.codes[lo:hi]).view(np.uint8))
    else:  # the two codes of a source byte read in the wrong order
        def swapped(packed):
            codes = unpack4(packed)
            return codes.reshape(codes.shape[0], -1, 2)[:, :, ::-1].reshape(codes.shape)
        monkeypatch.setattr(glimmer, "unpack4", swapped)
    with pytest.raises(ValueError, match="codes differ|rounding allows"):
        import_checkpoint(src, tmp_path / "out", dtype="fp32", workers=2)
        verify(src, tmp_path / "out", workers=2)


def test_verify_checks_the_config_and_refuses_extra_tensors(release, tmp_path):
    src, _ = release
    out = tmp_path / "out"
    import_checkpoint(src, out, workers=2)
    text = (out / "config.json").read_text()
    cfg = json.loads(text)
    for change in ({"group_size": 64}, {"vision_tower.layers.0.attn.v_proj": {"group_size": 32, "bits": 4}}):
        (out / "config.json").write_text(json.dumps({**cfg, "quantization": {**cfg["quantization"], **change}}))
        with pytest.raises(ValueError, match="config says"):
            verify(src, out, workers=2)
    (out / "config.json").write_text(text)
    verify(src, out, workers=2)
    write_safetensors(out / "extra.safetensors", [("language_model.stray", "F16", (4,), np.zeros(4, np.float16))])
    with pytest.raises(ValueError, match="no source"):
        verify(src, out, workers=2)


def _rows(src, keep=lambda name, shard: True):
    ck = Checkpoint(src)
    return [(n, ck.dtype(n), ck.shape(n), np.array(ck.raw(n))) for n, row in ck.tensors.items() if keep(n, row[0].name)]


def test_import_reads_a_module_split_across_shards(release, tmp_path):
    src, truth = release
    rows = _rows(src)
    first = {"lm_head.weight_packed", "model.language_model.embed_tokens.weight_scale"}
    write_safetensors(src / "model-00001-of-00002.safetensors", [r for r in rows if r[0] in first])
    write_safetensors(src / "model-00002-of-00002.safetensors", [r for r in rows if r[0] not in first])
    out = tmp_path / "out"
    out.mkdir()  # an empty directory is a valid target
    receipt = import_checkpoint(src, out, workers=2)
    assert receipt["verify"]["quantized_modules"] == 6 and receipt["verify"]["copied_tensors"] == 3
    for name in ("lm_head", "model.language_model.embed_tokens"):
        restored, size, _ = _restore(out, mlx_name(name, "muse_glimmer"), "bf16")
        assert (np.abs(restored - truth[name]) <= 2.0 ** -8 * np.abs(truth[name]) * 1.01 + size * 3 * 2.0 ** -8).all()


def test_a_refused_layout_leaves_nothing_behind(release, tmp_path):
    src, _ = release
    # the last shard gains a matrix in groups of 16, which MLX cannot read
    rows = _rows(src, lambda name, shard: shard == "model-00002-of-00002.safetensors")
    name = "model.vision_tower.layers.1.attn.v_proj"
    rows += [(name + ".weight", "I8", (4, 32), np.zeros((4, 32), np.int8)),
             (name + ".weight_scale", "F16", (4, 2), np.ones((4, 2), np.float16))]
    write_safetensors(src / "model-00002-of-00002.safetensors", rows)
    with pytest.raises(ValueError, match="no affine group of 16"):
        import_checkpoint(src, tmp_path / "out", workers=2)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["src"]


def test_a_failed_verify_leaves_no_output(release, tmp_path, monkeypatch):
    src, _ = release

    def refuse(*args, **kwargs):
        raise ValueError("refused")

    monkeypatch.setattr(glimmer, "verify", refuse)
    with pytest.raises(ValueError, match="refused"):
        import_checkpoint(src, tmp_path / "out", workers=2)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["src"]
    monkeypatch.undo()
    receipt = import_checkpoint(src, tmp_path / "out", workers=2)  # the rerun is not blocked
    assert receipt["verify"]["codes_identical"]
    assert json.loads((tmp_path / "out" / "myron-import.json").read_text())["verify"] == receipt["verify"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out", "src"]


def test_a_zero_scale_is_counted_not_scored(release, tmp_path):
    src, _ = release
    _poke(src, "lm_head.weight_scale", 3, lambda bits: 0)  # row 3 of the head: one group of 256
    out = tmp_path / "out"
    receipt = import_checkpoint(src, out, workers=2)
    assert all(math.isfinite(stat[key]) for stat in receipt["kinds"].values() for key in ("rms_steps", "rms_steps_nearest"))
    stat = receipt["kinds"]["q4:g256->g128"]
    assert stat["zero_step_groups"] == 2  # written as two groups of 128
    seen = verify(src, out, workers=2)["kinds"]["q4:g256->g128:bf16"]
    assert seen["zero_step_groups"] == 2 and 0 < seen["max_steps"] < 0.5
    assert seen["rms_steps"] == pytest.approx(stat["rms_steps"], rel=1e-4)

    def strict(constant):
        raise ValueError(constant)

    json.loads((out / "myron-import.json").read_text(), parse_constant=strict)


@pytest.mark.parametrize(("group", "dtype"), [(32, "fp32"), (128, "bf16")])
def test_disk_check_uses_the_exact_output_size(release, tmp_path, monkeypatch, group, dtype):
    src, _ = release
    import_checkpoint(src, tmp_path / "sized", group=group, dtype=dtype, workers=2)
    needed = sum(p.stat().st_size for p in (tmp_path / "sized").iterdir() if p.name != "myron-import.json")
    free = [needed - 1]
    monkeypatch.setattr(glimmer.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=free[0]))
    with pytest.raises(OSError, match="free"):
        import_checkpoint(src, tmp_path / "out", group=group, dtype=dtype, workers=2)
    assert not (tmp_path / "out").exists()
    free[0] = needed
    import_checkpoint(src, tmp_path / "out", group=group, dtype=dtype, workers=2)


def test_receipt_names_the_source_without_the_home_path(release, tmp_path, monkeypatch):
    src, _ = release
    monkeypatch.setenv("HOME", str(tmp_path))
    receipt = import_checkpoint(src, tmp_path / "a", workers=2)
    assert receipt["source"]["path"] == "~/src" and receipt["source"]["id"] is None
    monkeypatch.setenv("HOME", str(tmp_path / "elsewhere"))
    receipt = import_checkpoint(src, tmp_path / "b", workers=2, source_id="org/name")
    assert receipt["source"]["path"] == "src" and receipt["source"]["id"] == "org/name"
    assert str(tmp_path) not in (tmp_path / "b" / "myron-import.json").read_text()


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
        mine, size, _ = _restore(out, dst, dtype)
        theirs = np.array(mx.dequantize(w, s.astype(mx.float32), b.astype(mx.float32),
                                        group_size=spec["group_size"], bits=spec["bits"]))
        assert np.array_equal(theirs, mine)
        # MLX serves in the stored type: the product and the sum each round once more, by at most
        # half a unit of a term no larger than size (FP16 below its normal range: 2^-25 each).
        served = np.array(mx.dequantize(w, s, b, group_size=spec["group_size"], bits=spec["bits"]).astype(mx.float32))
        unit = {"fp32": 2.0 ** -24, "fp16": 2.0 ** -11, "bf16": 2.0 ** -8}[dtype]
        assert (np.abs(served - mine) <= 2.02 * unit * size + (2.0 ** -24 if dtype == "fp16" else 0.0)).all()
        x = mx.random.normal((3, want.shape[1])).astype(s.dtype)
        y = mx.quantized_matmul(x, w, s, b, transpose=True, group_size=spec["group_size"], bits=spec["bits"])
        ref = np.array(x.astype(mx.float32)) @ want.T
        assert np.linalg.norm(np.array(y.astype(mx.float32)) - ref) < 0.02 * np.linalg.norm(ref)


def test_gate_rounds_from_float32(tmp_path):
    mx = pytest.importorskip("mlx.core")
    from mlx import nn
    spec = importlib.util.spec_from_file_location("glimmer_gate", Path(__file__).parents[2] / "tools/quant/glimmer_gate.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    weight = (mx.random.normal((8, 128)) * 0.02).astype(mx.bfloat16)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {"x.weight": weight})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x.weight": "model.safetensors"}}))
    leaf = gate.Rounded(tmp_path, 8).fill(nn.Linear(128, 8, bias=False), "x.")
    # mx.quantize on the BF16 weight would hand back BF16 scales and biases
    _, scales, biases = mx.quantize(weight.astype(mx.float32), group_size=64, bits=8)
    assert leaf.scales.dtype == mx.float32 and leaf.biases.dtype == mx.float32
    assert mx.array_equal(leaf.scales, scales).item() and mx.array_equal(leaf.biases, biases).item()


def _mlx_build(path, vision_bits, seed, *, quantization=None, entry=True, columns=32, projection=(2, 2),
               tables=("quantization", "quantization_config")):
    """A tiny MLX-layout build: one language module, one vision module and a BF16 projection.

    The vision module is quantized in groups of 32 at vision_bits, or left in BF16 when vision_bits is 0.
    entry=False leaves it to the build's default, as the importer does when the two agree.
    """
    rng = np.random.default_rng(seed)
    path.mkdir()

    def u16(shape):
        return rng.integers(0, 2**15, shape, dtype=np.uint16)

    def u32(shape):
        return rng.integers(0, 2**32, shape, dtype=np.uint32)

    rows = [("language_model.model.layers.0.q.weight", "U32", (4, 2), u32((4, 2))),
            ("language_model.model.layers.0.q.scales", "BF16", (4, 1), u16((4, 1))),
            ("language_model.model.layers.0.q.biases", "BF16", (4, 1), u16((4, 1)))]
    quantization = dict(quantization or {"group_size": 64, "bits": 5, "mode": "affine"})
    if vision_bits:
        packed, grid = (4, columns * vision_bits // 32), (4, columns // 32)
        rows += [("vision_tower.layers.0.fc.weight", "U32", packed, u32(packed)),
                 ("vision_tower.layers.0.fc.scales", "BF16", grid, u16(grid)),
                 ("vision_tower.layers.0.fc.biases", "BF16", grid, u16(grid))]
        if entry:
            quantization["vision_tower.layers.0.fc"] = {"group_size": 32, "bits": vision_bits}
    else:
        rows += [("vision_tower.layers.0.fc.weight", "BF16", (4, columns), u16((4, columns)))]
    rows += [("vision_projection.weight", "BF16", projection, u16(projection))]
    glimmer.write_safetensors(path / "model.safetensors", rows)
    config = {"model_type": "muse_glimmer", "vision_config": {"depth": 1}}
    config.update({table: quantization for table in tables})
    (path / "config.json").write_text(json.dumps(config))
    (path / "tokenizer.json").write_text("{}")
    return {name: (dtype, shape, np.asarray(data).tobytes()) for name, dtype, shape, data in rows}


def _graft(tmp_path, **kwargs):
    return glimmer.graft_vision(tmp_path / "ours", tmp_path / "meta", tmp_path / "out", **kwargs)


def _hashes(paths):
    return {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths}


def _applied(config, module):
    """Group size and bits a loader applies to a module: its own entry, else the default (as verify reads it)."""
    table = config["quantization"]
    entry = table.get(module, table)
    return entry["group_size"], entry["bits"]


def test_graft_takes_language_from_one_build_and_vision_from_the_other(tmp_path):
    ours = _mlx_build(tmp_path / "ours", 0, seed=1)
    meta = _mlx_build(tmp_path / "meta", 8, seed=2)
    (tmp_path / "meta" / "tokenizer.json").write_text('{"from": "the vision build"}')
    (tmp_path / "meta" / "LICENSE").write_text("terms")
    (tmp_path / "meta" / "myron-import.json").write_text("{}")
    receipt = _graft(tmp_path, shard_bytes=40)
    out = tmp_path / "out"
    written = glimmer.Checkpoint(out)
    got = {name: (written.dtype(name), written.shape(name), written.raw(name).tobytes()) for name in written.tensors}
    want = {n: row for n, row in ours.items() if n.startswith("language_model.")}
    want.update({n: row for n, row in meta.items() if n.startswith("vision_")})
    assert got == want  # dtype, shape and bytes of every tensor
    config = json.loads((out / "config.json").read_text())
    table = {"group_size": 64, "bits": 5, "mode": "affine", "vision_tower.layers.0.fc": {"group_size": 32, "bits": 8}}
    assert config["quantization"] == table and config["quantization_config"] == table
    # Side files: the language build's copy, the vision build's where the language build has none, no input receipt.
    assert (out / "tokenizer.json").read_text() == "{}" and (out / "LICENSE").read_text() == "terms"
    assert not (out / "myron-import.json").exists()
    assert receipt["language_tensors"] == 3 and receipt["vision_tensors"] == 4
    shards = sorted(out.glob("*.safetensors"))
    assert len(shards) == 4  # 40 bytes a shard by the running size; the 128-byte vision weight has its own
    assert receipt["files"] == _hashes(shards)
    assert json.loads((out / "myron-graft.json").read_text()) == receipt
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == set(want) and set(index["weight_map"].values()) == {p.name for p in shards}


def test_graft_receipt_names_both_inputs(tmp_path, monkeypatch):
    _mlx_build(tmp_path / "ours", 0, seed=1)
    _mlx_build(tmp_path / "meta", 8, seed=2)
    monkeypatch.setenv("HOME", str(tmp_path))
    receipt = _graft(tmp_path, language_id="org/language", vision_id="org/vision")
    for side, name in (("language", "ours"), ("vision", "meta")):
        assert receipt[side]["path"] == "~/" + name and receipt[side]["id"] == "org/" + side
        assert receipt[side]["files"] == _hashes(sorted((tmp_path / name).iterdir()))  # the shard and the JSON files
    assert str(tmp_path) not in (tmp_path / "out" / "myron-graft.json").read_text()


def test_graft_cli_prints_the_whole_receipt(tmp_path, capsys):
    from myron.quant import cli

    _mlx_build(tmp_path / "ours", 0, seed=1)
    _mlx_build(tmp_path / "meta", 8, seed=2)
    code = cli.main(["graft-glimmer-vision", str(tmp_path / "ours"), str(tmp_path / "meta"), str(tmp_path / "out"),
                     "--language-id", "org/language", "--vision-id", "org/vision"])
    printed = capsys.readouterr().out
    assert code == 0 and printed == (tmp_path / "out" / "myron-graft.json").read_text()
    receipt = json.loads(printed)
    assert receipt["language"]["id"] == "org/language" and receipt["vision"]["id"] == "org/vision"
    assert receipt["files"] == _hashes(sorted((tmp_path / "out").glob("*.safetensors")))


def test_graft_gives_a_vision_module_on_the_donors_default_its_own_entry(tmp_path):
    # import-glimmer --group 32 writes no entry for a 4-bit vision module in groups of 32: it equals the default.
    _mlx_build(tmp_path / "ours", 0, seed=1, quantization={"group_size": 128, "bits": 4, "mode": "affine"})
    _mlx_build(tmp_path / "meta", 4, seed=2, quantization={"group_size": 32, "bits": 4, "mode": "affine"}, entry=False)
    _graft(tmp_path)
    donor = json.loads((tmp_path / "meta" / "config.json").read_text())
    out = json.loads((tmp_path / "out" / "config.json").read_text())
    assert _applied(out, "vision_tower.layers.0.fc") == _applied(donor, "vision_tower.layers.0.fc") == (32, 4)
    assert _applied(out, "language_model.model.layers.0.q") == (128, 4)
    assert out["quantization_config"] == out["quantization"]


def test_graft_checks_the_written_config_against_the_written_tensors(tmp_path, monkeypatch):
    _mlx_build(tmp_path / "ours", 0, seed=1, quantization={"group_size": 128, "bits": 4, "mode": "affine"})
    _mlx_build(tmp_path / "meta", 4, seed=2, quantization={"group_size": 32, "bits": 4, "mode": "affine"}, entry=False)
    real = glimmer._vision_layout

    def lose_the_entries(ck, table, build):
        return real(ck, table, build)[0], {}

    # With no entry written, the vision module would be read in the language build's groups of 128.
    monkeypatch.setattr(glimmer, "_vision_layout", lose_the_entries)
    with pytest.raises(ValueError, match="written"):
        _graft(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["meta", "ours"]


def test_graft_drops_the_language_builds_own_vision_entries(tmp_path):
    _mlx_build(tmp_path / "ours", 8, seed=1)  # a quantized tower of its own, with its entry
    _mlx_build(tmp_path / "meta", 0, seed=2)  # the tower that is taken is BF16
    _graft(tmp_path)
    config = json.loads((tmp_path / "out" / "config.json").read_text())
    assert config["quantization"] == config["quantization_config"] == {"group_size": 64, "bits": 5, "mode": "affine"}


def test_graft_writes_whole_tables_when_the_language_build_lacks_one(tmp_path):
    _mlx_build(tmp_path / "ours", 0, seed=1, tables=("quantization",))
    _mlx_build(tmp_path / "meta", 8, seed=2)
    _graft(tmp_path)
    config = json.loads((tmp_path / "out" / "config.json").read_text())
    assert config["quantization_config"] == config["quantization"] == {
        "group_size": 64, "bits": 5, "mode": "affine", "vision_tower.layers.0.fc": {"group_size": 32, "bits": 8}}


def test_graft_refuses_builds_with_different_vision_configs(tmp_path):
    _mlx_build(tmp_path / "ours", 0, seed=1)
    _mlx_build(tmp_path / "meta", 8, seed=2)
    other = json.loads((tmp_path / "meta" / "config.json").read_text())
    other["vision_config"] = {"depth": 2}
    (tmp_path / "meta" / "config.json").write_text(json.dumps(other))
    with pytest.raises(ValueError, match="vision configs"):
        _graft(tmp_path)


@pytest.mark.parametrize("side", ["ours", "meta"])
def test_graft_refuses_builds_with_different_vision_tensors(tmp_path, side):
    _mlx_build(tmp_path / "ours", 0, seed=1)
    _mlx_build(tmp_path / "meta", 8, seed=2)
    rows = _rows(tmp_path / side) + [("vision_tower.layers.1.norm.weight", "BF16", (4,), np.zeros(4, np.uint16))]
    write_safetensors(tmp_path / side / "model.safetensors", rows)
    with pytest.raises(ValueError, match="same vision tensors"):
        _graft(tmp_path)


def test_graft_refuses_a_vision_tensor_of_another_shape(tmp_path):
    _mlx_build(tmp_path / "ours", 0, seed=1, projection=(2, 2))
    _mlx_build(tmp_path / "meta", 8, seed=2, projection=(3, 2))
    with pytest.raises(ValueError, match="vision_projection.weight"):
        _graft(tmp_path)
    assert not (tmp_path / "out").exists()


def test_graft_refuses_a_quantized_module_of_another_width(tmp_path):
    _mlx_build(tmp_path / "ours", 0, seed=1)
    _mlx_build(tmp_path / "meta", 8, seed=2, columns=64)  # the packed weight unpacks to 64 columns, ours has 32
    with pytest.raises(ValueError, match="vision_tower.layers.0.fc.weight"):
        _graft(tmp_path)


def test_graft_refuses_a_vision_tensor_of_another_dtype(tmp_path):
    _mlx_build(tmp_path / "ours", 0, seed=1)
    _mlx_build(tmp_path / "meta", 8, seed=2)
    rows = [(n, "F16" if n == "vision_projection.weight" else d, s, data) for n, d, s, data in _rows(tmp_path / "meta")]
    write_safetensors(tmp_path / "meta" / "model.safetensors", rows)
    with pytest.raises(ValueError, match="vision_projection.weight: BF16"):
        _graft(tmp_path)


def test_graft_refuses_a_vision_build_whose_config_does_not_fit_its_tensors(tmp_path):
    _mlx_build(tmp_path / "ours", 0, seed=1)
    # four packed words per row are not a whole number of 5-bit codes, and 32 columns are not a group of 64
    _mlx_build(tmp_path / "meta", 4, seed=2, entry=False)
    with pytest.raises(ValueError, match="vision build: .* do not hold groups of 64 at 5 bits"):
        _graft(tmp_path)


def test_graft_refuses_builds_with_different_processor_files(tmp_path):
    _mlx_build(tmp_path / "ours", 0, seed=1)
    _mlx_build(tmp_path / "meta", 8, seed=2)
    (tmp_path / "ours" / "preprocessor_config.json").write_text('{"size": 16}')
    (tmp_path / "meta" / "preprocessor_config.json").write_text('{"size": 32}')
    with pytest.raises(ValueError, match="preprocessor_config.json"):
        _graft(tmp_path)
    (tmp_path / "meta" / "preprocessor_config.json").write_text('{\n  "size": 16\n}\n')  # the same settings
    _graft(tmp_path)
    assert (tmp_path / "out" / "preprocessor_config.json").read_text() == '{"size": 16}'


def test_graft_refuses_an_output_that_is_a_file(tmp_path):
    _mlx_build(tmp_path / "ours", 0, seed=1)
    _mlx_build(tmp_path / "meta", 8, seed=2)
    (tmp_path / "out").write_text("")
    with pytest.raises(FileExistsError, match="not an empty directory"):
        _graft(tmp_path)


def test_graft_checks_the_free_space_for_the_exact_output_size(tmp_path, monkeypatch):
    _mlx_build(tmp_path / "ours", 0, seed=1)
    _mlx_build(tmp_path / "meta", 8, seed=2)
    (tmp_path / "meta" / "LICENSE").write_text("terms")
    glimmer.graft_vision(tmp_path / "ours", tmp_path / "meta", tmp_path / "sized", shard_bytes=40)
    needed = sum(p.stat().st_size for p in (tmp_path / "sized").iterdir() if p.name != "myron-graft.json")
    free = [needed - 1]
    monkeypatch.setattr(glimmer.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=free[0]))
    with pytest.raises(OSError, match="free"):
        _graft(tmp_path, shard_bytes=40)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["meta", "ours", "sized"]
    free[0] = needed
    _graft(tmp_path, shard_bytes=40)


def test_a_failed_graft_leaves_nothing_behind(tmp_path, monkeypatch):
    _mlx_build(tmp_path / "ours", 0, seed=1)
    _mlx_build(tmp_path / "meta", 8, seed=2)
    real, partial = glimmer._sha256, []

    def fail_on_the_output(path):
        if Path(path).parent.name.endswith(".partial"):
            partial.append(sorted(p.name for p in Path(path).parent.iterdir()))
            raise OSError("disk fault")
        return real(path)

    monkeypatch.setattr(glimmer, "_sha256", fail_on_the_output)
    with pytest.raises(OSError, match="disk fault"):
        _graft(tmp_path)
    assert partial and "config.json" in partial[0]  # the failure came after the temporary directory was filled
    assert sorted(p.name for p in tmp_path.iterdir()) == ["meta", "ours"]


def test_graft_reads_back_the_written_bytes(tmp_path, monkeypatch):
    _mlx_build(tmp_path / "ours", 0, seed=1)
    _mlx_build(tmp_path / "meta", 8, seed=2)
    real = glimmer.write_safetensors

    def flip_the_last_byte(path, tensors):
        real(path, tensors)
        with open(path, "r+b") as fh:
            fh.seek(-1, 2)
            last = fh.read(1)[0]
            fh.seek(-1, 2)
            fh.write(bytes([last ^ 1]))

    monkeypatch.setattr(glimmer, "write_safetensors", flip_the_last_byte)
    with pytest.raises(ValueError, match="byte for byte"):
        _graft(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["meta", "ours"]


def _cache_probe():
    spec = importlib.util.spec_from_file_location("cache_probe", Path(__file__).parents[2] / "tools/quant/cache_probe.py")
    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    return probe


def _sse(payload):
    return ("data: " + (payload if isinstance(payload, str) else json.dumps(payload)) + "\n").encode()


def _chunk(delta, finish=None):
    return {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "m",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


_USAGE = {"prompt_tokens": 91345, "completion_tokens": 128, "total_tokens": 91473,
          "prompt_tokens_details": {"cached_tokens": 91000}, "completion_tokens_details": {"reasoning_tokens": 40},
          "model_load_duration": 3.57, "time_to_first_token": 1.7, "time_to_first_visible_token": 1.72,
          "total_time": 14.5, "prompt_eval_duration": 1.6, "generation_duration": 12.8,
          "prompt_tokens_per_second": 215.63, "generation_tokens_per_second": 10.0}


def test_cache_probe_times_the_first_delta_on_the_client():
    probe = _cache_probe()
    now = [0.0]
    # The server's stream: a keep-alive chunk at once and during the prefill, then reasoning, content, usage.
    script = [(0.1, _sse(_chunk({"role": "assistant", "content": ""}))), (0.1, b"\n"),
              (2.0, b": keep-alive\n"),
              (4.0, _sse(_chunk({"role": "assistant", "content": ""}))),
              (5.3, _sse(_chunk({"role": "assistant"}))),
              (5.4, _sse(_chunk({"reasoning_content": "The text"}))),
              (9.0, _sse(_chunk({"content": "A summary"}))),
              (12.0, _sse(_chunk({"content": " of it."}))),
              (18.0, _sse(_chunk({}, finish="stop"))),
              (18.1, _sse({"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                           "choices": [], "usage": _USAGE})),
              (18.2, _sse("[DONE]"))]

    def lines():
        for at, line in script:
            now[0] = at
            yield line

    answer, first, usage = probe.read_stream(lines(), lambda: now[0])
    assert answer == "A summary of it." and first == 5.4 and usage == _USAGE
    row = probe.row(usage, start=0.0, first=first, end=18.21)
    assert row == {"prompt_tokens": 91345, "cached_tokens": 91000, "client_ttft_s": 5.4, "ttft_s": 1.7,
                   "model_load_s": 3.57, "prefill_tok_s": 215.6, "decode_tok_s": 10.0, "completion_tokens": 128,
                   "server_total_s": 14.5, "wall_s": 18.21}


def test_cache_probe_reads_a_stream_with_no_reasoning_and_no_reported_load():
    probe = _cache_probe()
    now = [0.0]
    usage = {k: v for k, v in _USAGE.items() if k not in ("model_load_duration", "prompt_tokens_per_second")}
    script = [(0.1, _sse(_chunk({"role": "assistant", "content": ""}))), (0.6, _sse(_chunk({"content": "Yes"}))),
              (0.9, _sse({"choices": [], "usage": usage})), (0.9, _sse("[DONE]")), (5.0, _sse(_chunk({"content": "late"})))]

    def lines():
        for at, line in script:
            now[0] = at
            yield line

    answer, first, got = probe.read_stream(lines(), lambda: now[0])
    assert answer == "Yes" and first == 0.6
    row = probe.row(got, start=0.0, first=first, end=0.95)
    assert row["client_ttft_s"] == 0.6 and row["model_load_s"] is None and row["prefill_tok_s"] is None
    assert row["ttft_s"] == 1.7 and row["wall_s"] == 0.95


def test_cache_probe_refuses_a_server_error_and_a_stream_without_usage():
    probe = _cache_probe()
    with pytest.raises(RuntimeError, match="out of memory"):
        probe.read_stream([_sse({"error": {"message": "out of memory", "type": "server_error"}}), _sse("[DONE]")], time.time)
    with pytest.raises(RuntimeError, match="usage"):
        probe.read_stream([_sse(_chunk({"content": "Yes"})), _sse("[DONE]")], time.time)


def test_cycle_receipt_counts_verified_tokens_across_cohort_changes():
    from tools.quant.glimmer_cycles import summarize

    lines = [
        "SSD prefetch for private-id done: 483/483 blocks, 43.12 GB in 4.8s (9155 MB/s)",
        "Prefix cache restore for private-id: source=paged cached=988215 suffix=2 blocks=483 lookup=1ms reconstruct=4404.611ms",
        ("MTP[1] finish=batch-standard-calibration tokens=11 cycles=5 tok/cycle=2.20 accept=4/7 (57%) "
         "depth[d1=3/5,d2=1/2] emits[init=2,draft=4,bonus=1,verify=4]"),
        "MTP[1] finish=length tokens=4 cycles=2 tok/cycle=2.00 accept=1/2 (50%) emits[init=2,draft=1,bonus=0,verify=1]",
    ]
    result = summarize(lines)
    assert result["row_cycles"] == 7
    assert result["tokens_per_row_cycle_excluding_init"] == pytest.approx(11 / 7)
    assert result["nominal_tokens_per_row_cycle"] == pytest.approx(12 / 7)
    assert result["stages"][0]["depth"][2] == [1, 2]
    assert result["restores"] == [{"cached": 988215, "suffix": 2, "blocks": 483, "ms": 4404.611}]
    assert result["prefetches"] == [{"blocks": 483, "planned": 483, "gib": 43.12, "elapsed_s": 4.8}]
    assert "private-id" not in json.dumps(result)
    with pytest.raises(ValueError, match="abort"):
        summarize([*lines, "GPU Timeout"])


def test_depth_workload_accepts_local_prose_and_records_truncation(tmp_path):
    from tools.quant.conc_depth import document, response_stats

    text = tmp_path / "body.txt"
    text.write_text("abc")
    assert document(text, "prose", 2, "name", plain=True) == "Session name.\n\nabcabcab\n\n"
    panel = tmp_path / "input.jsonl"
    panel.write_text('{}\n{"domain":"prose","text":"abc"}\n')
    assert document(panel, "prose", 2, "name") == document(text, "prose", 2, "name", plain=True)
    response = {"choices": [{"finish_reason": "length", "message": {"content": None, "reasoning": "private"}}]}
    assert response_stats(response) == {"finish_reason": "length", "answer_chars": 0, "reasoning_chars": 7}
    text.write_text("")
    with pytest.raises(ValueError, match="empty"):
        document(text, "prose", 2, "name", plain=True)


def test_prefetch_workload_uses_the_longest_complete_chain(tmp_path):
    from tools.quant.glimmer_prefetch import longest_prefix

    for key, parent, n in [("a", "", 8), ("b", "a", 3), ("c", "a", 2), ("d", "gone", 32)]:
        meta = {"block_hash": key, "parent_hash": parent, "token_count": str(n), "model_name": "tiny"}
        header = json.dumps({"__metadata__": meta}).encode()
        (tmp_path / f"{key}.safetensors").write_bytes(len(header).to_bytes(8, "little") + header)
    tokens, files = longest_prefix(tmp_path, "tiny")
    assert tokens == 11
    assert [p.stem for p, _ in files] == ["a", "b"]
    with pytest.raises(ValueError, match="complete prefix"):
        longest_prefix(tmp_path, "missing")


def test_recall_requires_the_requested_answer_and_omits_prompt_and_reasoning(monkeypatch):
    import io

    from tools.quant import conc_depth

    replies = iter(["hidden", "Session hidden.", "hidden plus extra words"])

    def respond(request, timeout):
        data = {
            "choices": [{"message": {"content": next(replies), "reasoning_content": "private"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 101, "time_to_first_token": 0.1, "generation_tokens_per_second": 12,
                      "completion_tokens": 15, "prompt_tokens_details": {"cached_tokens": 90}},
        }
        return io.BytesIO(json.dumps(data).encode())

    monkeypatch.setattr(conc_depth.urllib.request, "urlopen", respond)
    rows = [None] * 3
    for i, task in enumerate(conc_depth.RECALL):
        conc_depth.ask(8017, "test", "private input", task, 256, rows, i, 1, "hidden")
    assert [r["matched"] for r in rows] == [True, True, False]
    assert all(r["reasoning_chars"] == 7 for r in rows)
    assert "hidden" not in json.dumps(rows) and "private" not in json.dumps(rows)


def test_stage_profile_separates_actual_widths_and_decomposes_each_cycle():
    from tools.quant.glimmer_cycles import stage_medians

    record = {"batch": 3, "forwards": [[3, 2]], "total_ms": 20, "target_ms": 11, "draft_ms": 4, "sampling_ms": 1}
    result = stage_medians(map(json.dumps, [
        record, {**record, "draft_ms": 6}, {**record, "target_ms": 12}, {**record, "forwards": [[3, 4]]},
        {**record, "forwards": [[1, 2], [2, 2]]},
    ]))
    assert [(row["width"], row["cycles"]) for row in result] == [(2, 3), (4, 1)]
    assert result[0]["other_ms"] == 3


def test_profile_remainders_use_paired_samples_and_layout_follows_each_cache():
    pytest.importorskip("mlx.core")
    from tools.quant.context_depth_profile import Profile

    profile = object.__new__(Profile)
    profile.fmt = "native"
    profile.ids = lambda n: n
    times = iter([(1, 0, 0), (10, 2, 2), (10, 7, 1), (10, 1, 5)] * 2)

    def forward(*args):
        total, attention, head = next(times)
        return total, {"attn_global": attention, "head": head}

    profile.forward = forward
    results = profile.time_case("decode", 1, 3, lambda: ([], lambda: None))
    assert [run["rest"] for run in results["split_runs_ms"]] == [6000, 2000, 4000]
    assert results["split_ms"]["rest"] == 4000
    for offset in (128, 256):
        array = np.zeros((1, 2, offset + 64, 128), dtype=np.float16)
        cache = types.SimpleNamespace(keys=array, values=array, offset=offset)
        layout = profile.layout([cache])
        assert layout["offset"] == offset
        assert layout["keys"] == layout["values"] == [[1, 2, offset + 64, 128], "float16"]


@pytest.mark.parametrize("case", ["timeout", "http", "response"])
def test_depth_receipt_classifies_failures_without_saving_private_details(monkeypatch, case):
    import io
    import urllib.error

    from tools.quant import conc_depth

    def fail(*args, **kwargs):
        if case == "timeout":
            raise urllib.error.URLError(TimeoutError("private"))
        if case == "http":
            raise urllib.error.HTTPError("private", 503, "unavailable", {}, io.BytesIO(b"private"))
        return io.BytesIO(b"private")

    monkeypatch.setattr(conc_depth.urllib.request, "urlopen", fail)
    out = [None]
    conc_depth.ask(8017, "test", "private", "prompt", 256, out, 0, 1, None)
    assert out[0]["error"] == case
    assert out[0]["wall_s"] >= 0
    if case == "http":
        assert out[0]["status"] == 503
    assert "private" not in json.dumps(out)


def test_projection_replay_covers_every_weight_once_and_skips_the_embedding():
    from tools.quant.glimmer_projections import projections

    def layer(i):
        return types.SimpleNamespace(
            self_attn=types.SimpleNamespace(q_proj=i, k_proj=i + 1, v_proj=i + 2, gate_proj=i + 3, o_proj=i + 4),
            mlp=types.SimpleNamespace(gate_proj=i + 5, up_proj=i + 6, down_proj=i + 7),
        )

    body = types.SimpleNamespace(layers=[layer(0), layer(8)], embed_tokens=-1)
    assert list(projections(types.SimpleNamespace(model=body, lm_head=16))) == list(range(17))
