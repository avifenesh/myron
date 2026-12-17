"""myron quant export: formats, calibration windows, gate parsing and receipts (CPU)."""

import json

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
                     kl_max=4.51943, top1_agreement_pct=95.123)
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
