"""myron quant export: formats, calibration windows, gate parsing and receipts (CPU)."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from myron.quant.export import calib, cli, formats, gate, gguf, receipt


def test_every_format_names_its_engine_and_unknown_formats_fail():
    assert {f.engine for f in formats.FORMATS.values()} == {"vllm", "llama.cpp"}
    assert formats.get("w4a16-gptq").scheme == "W4A16"
    with pytest.raises(ValueError, match="Unknown format"):
        formats.get("int3")


def test_int8_gate_is_skipped_on_blackwell_with_a_reason():
    f = formats.get("w8a8-int8")
    assert "SM100" in formats.vllm_gate_blocked(f, [12, 0])
    assert formats.vllm_gate_blocked(f, [8, 9]) is None
    assert formats.vllm_gate_blocked(formats.get("fp8"), [12, 0]) is None


def test_disk_estimate_counts_one_bf16_gguf_for_any_gguf_formats():
    fmts = [formats.get("w4a16-gptq"), formats.get("gguf-q4_k_m"), formats.get("gguf-q8_0")]
    assert formats.disk_needed(fmts, 100) == int((0.32 + 0.31 + 0.54 + 1.0) * 100 * 1.1)
    assert formats.disk_needed([formats.get("fp8")], 100) == int(0.56 * 100 * 1.1)


def test_compressed_recipes_build_when_llm_compressor_is_installed():
    pytest.importorskip("llmcompressor")
    for f in formats.FORMATS.values():
        if f.kind == "compressed":
            assert formats.recipe(f)
    with pytest.raises(ValueError):
        formats.recipe(formats.get("gguf-q8_0"))


def test_texts_from_jsonl_and_plain_text(tmp_path):
    j = tmp_path / "a.jsonl"
    j.write_text(json.dumps({"text": "one"}) + "\n\n" + json.dumps({"text": "two"}) + "\n")
    assert calib.read_texts(j) == ["one", "two"]
    bad = tmp_path / "b.jsonl"
    bad.write_text(json.dumps({"text": ""}) + "\n")
    with pytest.raises(ValueError, match="nonempty"):
        calib.read_texts(bad)
    t = tmp_path / "c.txt"
    t.write_text("first para\n\nsecond para\n")
    assert calib.read_texts(t) == ["first para", "second para\n"]


def test_hub_datasets_are_not_read_with_the_vulnerable_brotli_decoder(monkeypatch):
    old = SimpleNamespace(__version__="25.0.1", cpp_version_info=(25, 0, 1))
    monkeypatch.setitem(sys.modules, "pyarrow", old)
    rows = SimpleNamespace(load_dataset=lambda *args, **kwargs: [{"text": "a row"}])
    monkeypatch.setitem(sys.modules, "datasets", rows)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=None))
    with pytest.raises(ImportError, match="pyarrow 25.0.1 .*CVE-2026-111497"):
        calib.hub_texts("some/dataset", None, "train", 1, revision="main")
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    with pytest.raises(ImportError, match="pyarrow is not installed"):
        calib.hub_texts("some/dataset", None, "train", 1, revision="main")
    old.cpp_version_info = (26, 0, 1)
    monkeypatch.setitem(sys.modules, "pyarrow", old)
    assert calib.hub_texts("some/dataset", None, "train", 1, revision="main") == (["a row"], "main")


class _Tok:
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [len(w) for w in text.split()]}


def test_windows_are_exact_length_and_count():
    texts = ["a bb ccc dddd"] * 10
    out = calib.windows(_Tok(), texts, 8, 5)
    assert len(out) == 5 and all(len(w) == 8 for w in out)
    with pytest.raises(ValueError, match="Only"):
        calib.windows(_Tok(), ["a b"], 8, 5)


def test_overlapping_calibration_and_heldout_text_is_rejected():
    words = " ".join(f"w{i}" for i in range(60))
    calib.check_disjoint([words], ["a completely different passage about other things entirely here"])
    with pytest.raises(ValueError, match="overlap"):
        calib.check_disjoint([words], ["prefix " + words])


KLD_OUTPUT = """
====== Perplexity statistics ======
Mean PPL(Q)                   :   7.034411 ±   0.045291
Mean PPL(base)                :   6.986613 ±   0.044947
====== KL divergence statistics ======
Mean    KLD:   0.010469 ±   0.000132
Maximum KLD:   4.519430
99.9%   KLD:   0.677112
99.0%   KLD:   0.123215
====== Token probability statistics ======
Same top p: 95.123 ± 0.132 %
"""


def test_llama_perplexity_kl_summary_is_parsed():
    r = gguf.parse_kld(KLD_OUTPUT)
    assert r == dict(ppl_quant=7.034411, ppl_base=6.986613, kl_mean=0.010469, kl_p99=0.123215,
                     kl_p999=0.677112, kl_max=4.51943, top1_agreement_pct=95.123)
    with pytest.raises(ValueError, match="lacks"):
        gguf.parse_kld("Mean PPL(Q) : 7.0")


def test_vllm_comparison_counts_agreement_overlap_and_perplexity():
    base = dict(actual=np.log(np.array([0.5, 0.25], np.float32)),
                top_ids=np.array([[1, 2, 3], [4, 5, 6]]), top_lp=np.zeros((2, 3), np.float32),
                sample=np.array("x"))
    quant = dict(actual=np.log(np.array([0.5, 0.125], np.float32)),
                 top_ids=np.array([[1, 3, 9], [5, 4, 6]]), top_lp=np.zeros((2, 3), np.float32),
                 sample=np.array("Paris"))
    r = gate.compare(base, quant)
    assert r["top1_agreement_pct"] == 50 and r["topk"] == 3
    assert r["topk_overlap_pct"] == pytest.approx(100 * (2 / 3 + 1) / 2)
    assert r["ppl_quant"] > r["ppl_base"] and r["sample"] == "Paris"


def test_receipt_hashes_every_output_file(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"abc")
    path = receipt.write(tmp_path, {"format": "fp8"})
    data = json.loads(path.read_text())
    assert data["files"]["model.safetensors"] == {
        "bytes": 3, "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}
    assert "myron-export.json" not in data["files"]


def test_cli_rejects_unknown_formats_and_ungated_vllm_exports(tmp_path, capsys):
    assert cli.main(["m", "--format", "int3", "--out", str(tmp_path)]) == 2
    assert "Unknown format" in capsys.readouterr().err
    assert cli.main([str(tmp_path), "--format", "fp8", "--out", str(tmp_path / "o")]) == 2
    assert "--vllm-python" in capsys.readouterr().err


def test_vllm_comparison_reports_tails_and_near_tie_flips():
    base = dict(actual=np.zeros(4, np.float32), top_ids=np.array([[1, 2], [3, 4], [5, 6], [7, 8]]),
                top_lp=np.array([[-0.1, -0.15], [-0.1, -3.0], [-0.2, -2.0], [-0.5, -0.55]], np.float32),
                sample=np.array(""))
    quant = dict(actual=np.array([0, -0.5, 0, -2.0], np.float32), top_ids=np.array([[2, 1], [4, 3], [5, 6], [7, 8]]),
                 top_lp=base["top_lp"], sample=np.array(""))
    r = gate.compare(base, quant)
    assert r["top1_agreement_pct"] == 50
    assert r["near_tie_positions_pct"] == 50        # rows 0 and 3 have a margin below 0.1
    assert r["flips_at_near_ties_pct"] == 50        # of the two flips, row 0 was a near tie
    assert r["flips_with_margin_over_1_pct"] == 25  # row 1 flipped with a margin of 2.9
    assert r["max_abs_delta_logprob"] == 2.0


def test_verdicts_for_gguf_tails_and_vllm_against_the_noise_floor():
    from myron.quant.export import verdict
    q8 = formats.get("gguf-q8_0")
    assert verdict.judge(q8, dict(kl_mean=0.0015, kl_p99=0.013, kl_max=0.28))["verdict"] == "PASS"
    granite = verdict.judge(q8, dict(kl_mean=0.060, kl_p99=2.5, kl_max=11.1))
    assert granite["verdict"] == "FAIL" and any("kl_max" in r for r in granite["reasons"])
    fp8 = formats.get("fp8")
    gate_ = dict(top1_agreement_pct=95.2, ppl_base=13.71, ppl_quant=13.85, p999_abs_delta_logprob=1.0)
    assert verdict.judge(fp8, gate_, noise=dict(top1_agreement_pct=97.0))["verdict"] == "PASS"
    assert verdict.judge(fp8, gate_, noise=dict(top1_agreement_pct=100.0))["verdict"] == "WARN"
    assert verdict.judge(fp8, dict(skipped="no INT8 kernel"))["verdict"] == "UNGATED"


def test_repair_ladder_stops_at_the_first_passing_step(tmp_path, monkeypatch):
    from types import SimpleNamespace
    calls = []

    def quantize(bin_dir, base, out, qtype, imat=None, extra=()):
        calls.append(tuple(extra))
        out.write_bytes(b"x")

    results = iter([dict(kl_mean=0.05, kl_p99=1.0, kl_max=10.0), dict(kl_mean=0.002, kl_p99=0.02, kl_max=0.5)])
    fake = SimpleNamespace(quantize=quantize, gate=lambda *a, **k: next(results))
    target = tmp_path / "m-Q8_0.gguf"
    target.write_bytes(b"old")
    rec = dict(export={})
    args = SimpleNamespace(gate_length=512, gate_windows=8)
    attempts = cli._repair_gguf(fake, tmp_path, tmp_path / "b", target, formats.get("gguf-q8_0"), None,
                                tmp_path / "h", tmp_path, args, rec)
    assert [a["step"] for a in attempts] == ["token_embd", "token_embd+attn_output"]
    assert rec["export"]["kept_bf16"] == "token_embd+attn_output" and rec["verdict"]["verdict"] == "PASS"
    assert target.read_bytes() == b"x" and len(calls) == 2
