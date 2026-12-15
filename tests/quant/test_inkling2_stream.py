"""Integration contracts for the streaming teacher (requires ExLlama and Myron)."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("exllamav3")
pytest.importorskip("experiments.qwen_machine_code.pack_myron_shards_from_hidden")


def test_full_vocab_metrics_ignore_nonassistant_nll():
    from drinkme.inkling2_receipt import totals

    z = torch.arange(129, dtype=torch.float).expand(2, -1).clone()
    q = z.clone()
    q[0, 0] = 129
    q[1, 126] += 1
    kl, hit, overlap, nll, nllq, count = totals(z, q, torch.tensor([-100, 126]))
    ref = torch.distributions.kl_divergence(
        torch.distributions.Categorical(logits=z.double()), torch.distributions.Categorical(logits=q.double())
    )
    torch.testing.assert_close(kl, ref.sum())
    assert (hit, overlap, count) == (1, 255, 1)
    torch.testing.assert_close(nll, -z[1].double().log_softmax(-1)[126])
    torch.testing.assert_close(nllq, -q[1].double().log_softmax(-1)[126])


def test_kd_rejects_natural_even_on_resume():
    from types import SimpleNamespace

    from drinkme.inkling2_stream import KD_TAG, advance

    site = SimpleNamespace(src_slots=range(9))
    block = SimpleNamespace(mlp=SimpleNamespace(is_quantized=False), attn_hc=site, mlp_hc=site)
    with pytest.raises(RuntimeError, match="KD requires reloaded EXL3"):
        advance(SimpleNamespace(modules=[None] * 3 + [block]), 0, KD_TAG, [])
    assert not site.use_kernels


def test_nonconsecutive_source_lifecycle(tmp_path, monkeypatch):
    from drinkme import inkling2_stream as stream

    raw = tmp_path / "raw"
    drive = tmp_path / "drive"
    raw.mkdir()
    drive.mkdir()
    monkeypatch.setattr(stream, "RAW", raw)
    monkeypatch.setattr(stream, "ROOT", tmp_path)
    monkeypatch.setattr(stream, "DRIVE", drive)
    name = "shard.safetensors"
    (raw / name).write_bytes(b"pinned")
    digest = stream.sha(raw / name)
    monkeypatch.setattr(stream, "raw_digest", lambda _: digest)
    index = {"weight_map": {f"model.llm.layers.{i}.weight": name for i in (0, 1, 10)}}
    (raw / "model.safetensors.index.json").write_text(json.dumps(index))
    with pytest.raises(RuntimeError, match="shared"):
        stream.close_layer(0)
    (tmp_path / "shared.safetensors").touch()
    stream.close_layer(0)
    assert (raw / name).is_file()
    stream.close_layer(1)
    assert not (raw / name).exists() and stream.sha(drive / name) == digest
    stream.restore(name)
    assert stream.sha(raw / name) == digest
    stream.close_layer(10)
    assert not (raw / name).exists() and not (drive / name).exists()


def test_retained_payload_corruption_is_rejected(tmp_path):
    from drinkme.inkling2_verify import sha, verify_file

    dst = tmp_path / "exl-0-0.safetensors"
    dst.write_bytes(b"original")
    record = {"sha256": sha(dst)}
    assert verify_file(dst, record)["file_bytes"] == 8
    dst.write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_file(dst, record)
