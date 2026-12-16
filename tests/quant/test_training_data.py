"""Training-specific input, split and checkpoint checks independent of CUDA."""

import json

import pytest

torch = pytest.importorskip("torch")
from drinkme.training.data import batch, read_rows


class Raw:
    @staticmethod
    def encode(text, *, add_special_tokens):
        from types import SimpleNamespace
        assert not add_special_tokens
        return SimpleNamespace(ids=[ord(c) for c in text])


def test_lexical_features_and_explicit_padding(tmp_path):
    f = tmp_path / "data.jsonl"
    f.write_text('{"text":" A! Lost suffix","label":17}\n{"text":"a","label":0}\n')
    rows = read_rows(f, Raw(), 3)
    assert rows == [([32, 65, 33], 17), ([97], 0)]
    output = batch(rows + [([248044, 10], 1)], device="cpu")
    assert output["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0], [1, 1, 0]]
    assert output["labels"].tolist() == [17, 0, 1]


@pytest.mark.parametrize("text,label", [("  ", 1), ("Ada", True), ("Ada", -1), ("Ada", 18), ("Ada", "1")])
def test_no_bad_labels(tmp_path, text, label):
    f = tmp_path / "rows.jsonl"
    f.write_text(json.dumps(dict(text=text, label=label)))
    with pytest.raises(ValueError):
        read_rows(f, Raw(), 512)


def test_adapter_rejects_unrelated_base_and_corruption(tmp_path):
    pytest.importorskip("triton")
    pytest.importorskip("safetensors")
    from drinkme.training.adapter import metadata
    from drinkme.training.qwen import SOURCES, sha256
    hashes = {}
    for name in ("classifier.safetensors", "adapter_config.json", "adapter_model.safetensors"):
        (tmp_path / name).write_bytes(b"immutable")
        hashes[name] = sha256(tmp_path / name)
    meta = dict(model="q38", revision=SOURCES["q38"].revision, format="drinkme-style-v1",
                pooling="masked_mean", files=hashes, profile="a100", label_names=["one", "two"])
    (tmp_path / "style.json").write_text(json.dumps(meta))
    assert metadata(tmp_path, "q38", "a100") == meta
    for name, profile in [("q38", "l4"), ("q4", "a100")]:
        with pytest.raises(ValueError, match="Different"):
            metadata(tmp_path, name, profile)
    (tmp_path / "classifier.safetensors").write_bytes(b"another head")
    with pytest.raises(ValueError, match="Corrupt"):
        metadata(tmp_path, "q38", "a100")
