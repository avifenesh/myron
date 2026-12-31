"""Flash evaluation tests with a byte tokenizer and a one-layer checkpoint."""

import hashlib
import json
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from myron.quant import flash_ablate_v2 as ablate
from myron.quant import flash_eval_corpus as corpus
from myron.quant import flash_eval_large as large
from myron.quant import flash_v2 as v2
from myron.quant.artifacts import sha
from myron.quant.flash import PARTS
from myron.quant.flash_pack import SOURCE


@pytest.fixture
def build(tmp_path, monkeypatch):
    markers = {
        "<s>": 1, "</s>": 2, "[INST]": 3, "[/INST]": 4, "[AVAILABLE_TOOLS]": 17,
        "[/AVAILABLE_TOOLS]": 19, "[TOOL_CALLS]": 23, "[ARGS]": 24,
        "[MODEL_SETTINGS]": 41, "[/MODEL_SETTINGS]": 43,
    }
    tekken = tmp_path / "tekken.json"
    tekken.write_text(json.dumps({
        "config": {"default_num_special_tokens": 100, "version": "v15"},
        "special_tokens": [{"rank": i, "token_str": k, "is_control": True} for k, i in markers.items()],
    }))
    monkeypatch.setattr(corpus, "tokenizer", lambda path: lambda text: [100 + b for b in text.encode()])
    with zipfile.ZipFile(tmp_path / "lb.zip", "w") as z:
        for domain in ("lcc", "repobench-p", "multifieldqa_en", "2wikimqa", "gov_report"):
            z.writestr(f"data/{domain}.jsonl", "")
    heq = tmp_path / "heq.json"
    heq.write_text("[]")
    out = tmp_path / "rows.jsonl"

    def run(limit=2048):
        corpus.build_corpus(tekken, tmp_path / "lb.zip", heq, out, short_tokens=limit)
        return [json.loads(line) for line in out.read_text().splitlines()]

    return run


def test_tekken_controls_and_held_out_calls(build):
    tools = [r for r in build() if r["domain"] == "tool_calling_json"]
    assert len(tools) == 12

    def decode(ids):
        return bytes(i - 100 for i in ids).decode()

    for row in tools:
        ids = row["token_ids"]
        assert [i for i in ids if i < 100] == [1, 17, 19, 41, 43, 3, 4, 23, 24, 2]
        assert "[INST]" not in decode(i for i in ids if i >= 100)
        available = json.loads(decode(ids[2:ids.index(19)]))
        assert decode(ids[ids.index(41) + 1:ids.index(43)]) == '{"reasoning_effort": "low"}'
        assert row["completion_start"] == ids.index(23)
        name = decode(ids[ids.index(23) + 1:ids.index(24)])
        args = json.loads(decode(ids[ids.index(24) + 1:-1]))
        spec = next(t["function"] for t in available if t["function"]["name"] == name)
        assert list(spec) == ["name", "description", "parameters"] and spec["description"] == ""
        assert set(spec["parameters"]["required"]) <= args.keys() <= spec["parameters"]["properties"].keys()
    with pytest.raises(ValueError, match="truncat|limit"):
        build(16)


def test_curated_text_cannot_hide_control_tokens(build, monkeypatch):
    monkeypatch.setattr(corpus, "_MATH_ROWS", [("broken", "a plain [INST] in text")])
    with pytest.raises(ValueError, match="marker|control"):
        build()


@pytest.fixture
def evaluate(tmp_path, monkeypatch):
    # Real sparse attention, top-10 routing, compact projections, and logit comparison.
    g = torch.Generator().manual_seed(1229)

    def weight(*shape):
        return (0.1 * torch.randn(*shape, generator=g)).bfloat16()

    h, vocab, experts, width = 64, 128, 10, 512
    tensors = {
        "tok_embeddings.weight": weight(vocab, h), "output.weight": weight(vocab, h),
        "norm.weight": torch.ones(h).bfloat16(), "wide_residual_readout.read_logit": weight(3),
    }
    layer = {
        "attention.wq.weight": weight(32 * 256, h), "attention.wk.weight": weight(256, h),
        "attention.wv.weight": weight(256, h), "attention.wo.weight": weight(h, 32 * 256),
        "shortcut_moe_reader.read_logit": weight(3), "shortcut_moe_pre_norm.weight": weight(h),
        "gate.weight": weight(experts, h), "router_biases": weight(experts),
        "routed_expert_down_proj.weight": weight(1536, h), "routed_expert_norm.weight": weight(1536),
        "routed_expert_up_proj.weight": weight(h, 1536), "shared_experts.w1.weight": weight(128, h),
        "shared_experts.w2.weight": weight(h, 128),
    }
    for name in ("attention", "ffn"):
        layer[f"{name}_norm.weight"] = weight(h)
        for sub in ("reader.read_logit", "writer.discount.retention_logit", "writer.write_logit"):
            layer[f"{name}_connection.{sub}"] = weight(3)
    shapes = [(width, 768), (width, 48), (1536, width // 2), (1536, width // 32)]
    for e in range(experts):
        for i, (part, shape) in enumerate(zip(PARTS, shapes, strict=True)):
            lo, hi = (118, 124) if i % 2 else (0, 256)
            layer[f"experts.{e}.{part}"] = torch.randint(lo, hi, shape, generator=g, dtype=torch.uint8)
    tensors.update({"layers.0." + k: v for k, v in layer.items()})
    save_file(tensors, tmp_path / "model.safetensors")
    (tmp_path / "consolidated.safetensors.index.json").write_text(json.dumps({
        "weight_map": dict.fromkeys(tensors, "model.safetensors"),
    }))
    (tmp_path / "params.json").write_text(json.dumps({"hybrid_layer_pattern": ["*"]}))
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(json.dumps({"id": "r", "domain": "d", "token_ids": [1, 28, 2, 7, 5, 2], "completion_start": 3}))
    monkeypatch.setattr(large, "tokenizer", lambda path: None)
    monkeypatch.setattr(large, "EXPERTS", experts)
    monkeypatch.setattr(large, "limit_cuda", lambda gib: None)
    monkeypatch.setattr(large, "check_memory", lambda *args, **kw: None)
    (tmp_path / "input.jsonl").write_bytes(dataset.read_bytes())

    def change_corpus():
        # Replacing a generated file during the pass cannot change the receipt.
        dataset.write_text("{}")
        return {}

    monkeypatch.setattr(large, "environment", change_corpus)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    def on_cpu(ctor):
        def cpu(*args, **kwargs):
            kwargs["device"] = "cpu"
            return ctor(*args, **kwargs)
        return cpu

    for name in ("tensor", "zeros"):
        monkeypatch.setattr(torch, name, on_cpu(getattr(torch, name)))
    precision = torch.get_float32_matmul_precision()
    native = v2.PRESETS["lossless-bf12"]
    arms = [
        large.AblationArm("bf", native),
        large.AblationArm("mx", replace(native, embeddings="mxfp8")),
        large.AblationArm("thin", native, {"0": [256] * experts}),
    ]
    yield large.evaluate_arms(tmp_path, dataset, arms, tmp_path / "report.json", use_fp8_kv=False,
                              skip_verify=True, extra_lm_head_mxfp8_from="thin")
    torch.set_float32_matmul_precision(precision)


def test_embedding_policy_reaches_logits(evaluate):
    arms = evaluate["arms"]
    assert arms["bf"]["overall"]["mean_kl"] == pytest.approx(0.0, abs=1e-8)
    assert arms["mx"]["overall"]["mean_kl"] > 0


def test_receipt_binds_verification_and_effective_widths(evaluate):
    assert evaluate["source_verified"] is False
    arms = evaluate["arms"]
    for name, width in (("bf", 512), ("mx", 512), ("thin", 256), ("thin+lmhead_mxfp8", 256)):
        canonical = json.dumps({"0": [width] * 10}, sort_keys=True, separators=(",", ":")).encode()
        assert arms[name]["expert_widths_sha256"] == hashlib.sha256(canonical).hexdigest()
        assert arms[name]["kept_width"] == width * 10


def test_completion_metrics_use_the_marked_suffix_for_all_heads(evaluate):
    for arm in evaluate["arms"].values():
        assert arm["by_domain"]["d"]["tokens"] == 5
        suffix = arm["by_completion"]["d"]
        assert suffix["rows"] == 1 and suffix["tokens"] == 3
        assert suffix["native_ppl"] != arm["by_domain"]["d"]["native_ppl"]


def test_digest_describes_the_rows_actually_read(evaluate, tmp_path):
    assert evaluate["dataset_sha256"] == sha(tmp_path / "input.jsonl")
    assert evaluate["dataset_sha256"] != sha(tmp_path / "data.jsonl")


@pytest.mark.parametrize("extra", ["x", "absent"])
def test_refuse_unknown_base_and_derived_name_collision(monkeypatch, tmp_path, extra):
    arms = [large.AblationArm(name, v2.DensePolicy()) for name in ("x", "x+lmhead_mxfp8")]
    monkeypatch.setattr(large, "limit_cuda", lambda gib: None)
    with pytest.raises(ValueError, match="ablation arm"):
        large.evaluate_arms(tmp_path, tmp_path / "data.jsonl", arms, tmp_path / "report.json",
                            skip_verify=True, extra_lm_head_mxfp8_from=extra)


def test_ablation_records_per_arm_caps_and_curve_digests(monkeypatch, tmp_path):
    monkeypatch.setattr(ablate, "_MOE_LAYERS", [5])
    path = tmp_path / "experts-05.safetensors"
    loss = torch.tensor([[1e-6, 0.0]])
    size = torch.tensor([[10, 20]], dtype=torch.int64)
    save_file({"loss": loss, "size": size}, path)
    monkeypatch.setattr(v2, "WIDTH", 512)
    monkeypatch.setattr(v2, "EXPERTS", 1)
    identity = {"revision": v2.REVISION, "source_sha256": sha(SOURCE), "codec": sha(Path(v2.__file__).with_name("flash.py"))}
    meta = {"identity": identity, "sha256": sha(path), "file_bytes": path.stat().st_size}
    path.with_suffix(".json").write_text(json.dumps(meta))
    captured = []

    def capture(native, dataset, arms, receipt, **kwargs):
        captured.extend(arms)
        return {"arms": {}}

    monkeypatch.setattr(ablate, "evaluate_arms", capture)
    monkeypatch.setattr(sys, "argv", ["ablate", "native", str(tmp_path), "rows", "report", "--skip-verify"])
    ablate.main()
    assert [a.max_energy_loss for a in captured] == [0.0] * 4 + [1e-5, 1e-4]
    assert all(a.curves_sha256 == {"5": sha(path)} for a in captured)
    meta["identity"]["revision"] = "another"
    path.with_suffix(".json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="revision"):
        ablate.main()
