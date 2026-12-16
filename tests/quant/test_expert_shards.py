"""Layer barriers and deterministic worker restarts without model weights or CUDA."""

import hashlib
import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pytest

from drinkme.expert_shards import Batch, ExpertLayer, LayerStore

PLAN = ExpertLayer(3, 13, 3, 256, 128, 3.5, 4, 111, *[str(i) * 64 for i in range(5)])


def make(batch, path, *, fault=None):
    # Independent small safetensors writer with half-rate gate / up and
    # full-rate down projections. Every batch has a different little-endian payload.
    header, data = {}, bytearray()
    for expert in range(batch.first, batch.end):
        for proj in ("w1", "w2", "w3"):
            n, m, words = (128, 256, 64) if proj == "w2" else (256, 128, 56)
            for key, shape, dtype in (("trellis", [n // 16, m // 16, words], "I16"),
                                      ("suh", [n], "F16"), ("svh", [m], "F16"), ("mul1", [], "I32")):
                if fault == "missing" and key == "suh":
                    continue
                name = f"experts.{expert}.{proj}.{key}"
                start = len(data)
                if dtype == "I32":
                    data.extend((0 if fault == "marker" else 0x83DCD12D).to_bytes(4, "little"))
                elif dtype == "F16":
                    data.extend((b"\0\x7c" if fault == "scale" else b"\0\x3c") * math.prod(shape))
                else:
                    data.extend((batch.seed + expert).to_bytes(2, "little") * math.prod(shape))
                    if fault == "rate":
                        shape[-1] = 72
                header[name] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(data)])
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + data)


def test_partitions_do_not_change_numeric_batches_or_seed_ranges():
    plan = replace(PLAN, experts=384, batch_size=32, layer=47, seed=123)
    assert len(plan.batches()) == 12
    for count in (1, 2, 3, 4, 5, 7, 12):
        batches = tuple(b for p in range(count) for b in plan.batches(f"{p}/{count}"))
        assert batches == plan.batches()
        assert [b.seed + 3 * i + j for b in batches for i in range(b.end - b.first)
                for j in range(3)] == list(range(123 + 3 * 47 * 384, 123 + 3 * 48 * 384))
    assert PLAN.batches()[-1] == Batch(12, 13, 264)
    for invalid in ("1/0", "0/0", "1/1", "-1/2", "1", "0/13", "1/2\n", "1.0/2", "00/1", True):
        with pytest.raises(ValueError):
            plan.batches(invalid)
    for field, value in (("k_down", 4.5), ("batch_size", 0), ("experts", True), ("seed", 2**64),
                         ("prefix_sha256", "x" * 64), ("hidden", 16)):
        with pytest.raises(ValueError):
            replace(PLAN, **{field: value})


def test_parallel_parts_match_one_worker_including_last_short_batch(tmp_path):
    reference = LayerStore(tmp_path / "serial", PLAN)
    serial = reference.run("0/1", make)
    for count in (2, 4):
        directory = tmp_path / str(count)

        def worker(i, directory=directory, count=count):
            return LayerStore(directory, PLAN).run(f"{i}/{count}", make)

        with ThreadPoolExecutor(max_workers=count) as pool:
            parts = list(pool.map(worker, reversed(range(count))))
        assert sorted((r for part in parts for r in part), key=lambda r: r["first"]) == serial
        loaded = []
        manifest = LayerStore(directory, PLAN).reload(
            lambda batch, path, loaded=loaded: loaded.append((batch, hashlib.sha256(path.read_bytes()).hexdigest()))
        )
        assert loaded == list(zip(PLAN.batches(), (r["sha256"] for r in serial), strict=True))
        assert manifest == reference.verify()
        assert (directory / "sealed.json").read_bytes() == (reference.root / "sealed.json").read_bytes()


def test_partial_failure_preserves_commits_and_retry_can_repartition(tmp_path):
    store = LayerStore(tmp_path, PLAN)
    calls = []

    def interrupt(batch, path):
        calls.append(batch.first)
        make(batch, path)
        if batch.first == 3:
            raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        store.run("0/1", interrupt)
    assert calls == [0, 3] and not (tmp_path / PLAN.batches()[1].name).exists()
    with pytest.raises(ValueError, match="missing"):
        store.reload(lambda *_: pytest.fail("incomplete layer exposed"))
    assert not (tmp_path / "sealed.json").exists()
    restarted = LayerStore(tmp_path, PLAN)
    events = restarted.run("1/2", make) + restarted.run("0/2", make)
    assert [e["first"] for e in events if e["status"] == "reused"] == [0]
    assert sorted(e["first"] for e in events if e["status"] == "encoded") == [3, 6, 9, 12]
    original = restarted.verify()
    restarted.run("0/1", lambda *_: pytest.fail("re-encoded finished work"))
    assert restarted.verify() == original


def test_duplicate_worker_never_encodes_a_live_batch(tmp_path):
    entered, release = Event(), Event()
    store = LayerStore(tmp_path, PLAN)

    def held(batch, path):
        entered.set()
        assert release.wait(5)
        make(batch, path)

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(store.run, "0/5", held)
        try:
            assert entered.wait(5)
            with pytest.raises(BlockingIOError):
                LayerStore(tmp_path, PLAN).run("0/1", lambda *_: pytest.fail("duplicated work"))
        finally:
            release.set()
        assert future.result()[0]["status"] == "encoded"


@pytest.mark.parametrize("field", ["prefix_sha256", "calibration_sha256", "source_sha256", "encoder_sha256",
                                   "plan_sha256", "batch_size", "seed", "k_down", "layer"])
def test_refuses_numerical_or_provenance_changes(tmp_path, field):
    store = LayerStore(tmp_path, PLAN)
    store.run("0/5", make)
    changed = replace(PLAN, **{field: "f" * 64 if field.endswith("sha256") else getattr(PLAN, field) + 1})
    with pytest.raises(ValueError, match="layer.json"):
        LayerStore(tmp_path, changed)


@pytest.mark.parametrize("fault", ["missing", "marker", "scale", "rate"])
def test_invalid_output_never_becomes_visible(tmp_path, fault):
    store = LayerStore(tmp_path, PLAN)
    with pytest.raises(ValueError):
        store.run("0/5", lambda b, p: make(b, p, fault=fault))
    assert not (tmp_path / PLAN.batches()[0].name).exists()


@pytest.mark.parametrize("fault", ["swap", "trailing", "corruption", "duplicate", "symlink", "gap", "receipt", "seal"])
def test_barrier_rejects_tampering_even_after_a_seal(tmp_path, fault):
    store = LayerStore(tmp_path, PLAN)
    store.run("0/1", make)
    store.verify()
    a, b = [tmp_path / v.name for v in PLAN.batches()[:2]]
    payload = a / "packed.safetensors"
    if fault == "swap":
        a.rename(tmp_path / "hold")
        b.rename(a)
        (tmp_path / "hold").rename(b)
    elif fault == "trailing":
        with payload.open("ab") as f:
            f.write(b"x")
    elif fault == "corruption":
        with payload.open("r+b") as f:
            f.seek(5000)
            f.write(b"\xaa\xbb")
    elif fault == "duplicate":
        shutil.copytree(a, tmp_path / "batch-other")
    elif fault == "symlink":
        payload.rename(a / ".saved")
        (a / ".saved").rename(tmp_path / ".saved")
        payload.symlink_to(tmp_path / ".saved")
    elif fault == "gap":
        shutil.rmtree(a)
        with pytest.raises(ValueError, match="sealed"):
            store.run("0/5", make)
    elif fault == "receipt":
        meta = a / "receipt.json"
        meta.write_text(meta.read_text().replace('"first":0', '"first":false'))
    else:
        (tmp_path / "sealed.json").write_text("{}")
    with pytest.raises(ValueError):
        store.reload(lambda *_: pytest.fail("invalid layer exposed"))


def test_changed_earlier_batch_during_reload_aborts_before_return(tmp_path):
    store = LayerStore(tmp_path, PLAN)
    store.run("0/1", make)
    files = []

    def mutate(batch, path):
        files.append(path)
        if batch.end == PLAN.experts:
            files[0].write_bytes(b"invalid")

    with pytest.raises(ValueError, match="Changed during verification"):
        store.reload(mutate)
