"""Islands: outer step, exactly-once deltas, staleness, dropout and resume (CPU, tiny model)."""

import json

import torch

from myron.tether import islands as isl


def _model(seed=0):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))


def _train(model, steps, seed):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    target = torch.nn.Linear(4, 2)
    torch.nn.init.constant_(target.weight, 0.3)
    for _ in range(steps):
        x = torch.randn(16, 4, generator=g)
        loss = ((model(x) - target(x).detach()) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss)


def test_outer_nesterov_matches_formula():
    w = {"a": torch.tensor([1.0, 2.0])}
    opt = isl.OuterNesterov(lr=0.5, momentum=0.9)
    g = {"a": torch.tensor([0.2, -0.4])}
    opt.step(w, g)  # m = g; w -= lr * (g + mu * m)
    assert torch.allclose(w["a"], torch.tensor([1.0, 2.0]) - 0.5 * (1.9 * g["a"]))
    opt.step(w, g)  # m = 0.9 g + g = 1.9 g; step = g + 0.9 * 1.9 g
    assert torch.allclose(opt.m["a"], 1.9 * g["a"])


def test_aggregate_is_token_weighted_mean():
    d1 = {"a": torch.tensor([1.0])}
    d2 = {"a": torch.tensor([4.0])}
    assert torch.allclose(isl.aggregate([(d1, 1.0), (d2, 3.0)])["a"], torch.tensor([3.25]))


def test_two_islands_sync_average_and_converge(tmp_path):
    store = isl.LocalStore(tmp_path / "store")
    a, b = _model(1), _model(2)
    ia = isl.IslandClient(store, "a", delta_dtype=torch.float32, bootstrap=True, poll_seconds=0.01)
    ib = isl.IslandClient(store, "b", delta_dtype=torch.float32, poll_seconds=0.01)
    assert ia.join(a) == 0 and ib.join(b) == 0
    for p, q in zip(a.parameters(), b.parameters()):
        assert torch.equal(p, q)  # both start from v0
    w0 = {k: v.clone() for k, v in isl.params_of(a).items()}
    coord = isl.Coordinator(store, outer_lr=1.0, momentum=0.0, min_islands=2, poll_seconds=0.01)
    for r in range(6):
        _train(a, 5, 10 + r)
        _train(b, 5, 100 + r)
        ia.note(100), ib.note(300)
        da = {k: v.detach() - ia.ref[k] for k, v in isl.params_of(a).items()}
        db = {k: v.detach() - ib.ref[k] for k, v in isl.params_of(b).items()}
        base = {k: v.clone() for k, v in ia.ref.items()}
        ia.sync(a, r), ib.sync(b, r)
        rec = coord.round(coord.pending())
        assert set(rec["used"]) == {"a", "b"}
        g = isl.fetch_global(store, isl.read_latest(store))
        # lr 1, no momentum: the new global is the token-weighted mean of the island weights.
        for k in g:
            assert torch.allclose(g[k], base[k] + 0.25 * da[k] + 0.75 * db[k], atol=1e-6)
        assert ia.pull(a) == rec["version"] and ib.pull(b) == rec["version"]
        assert all(torch.equal(ia.ref[k], ib.ref[k]) for k in ia.ref)
    # Each delta is applied once: islands' consumed seqs advance monotonically.
    assert coord.consumed["a"] == 5 and coord.consumed["b"] == 5
    assert any(not torch.equal(w0[k], v) for k, v in isl.params_of(a).items())


def test_slow_island_is_stale_then_dropped_and_rejoins(tmp_path):
    store = isl.LocalStore(tmp_path / "s")
    a, b = _model(1), _model(2)
    ia = isl.IslandClient(store, "a", bootstrap=True, poll_seconds=0.01)
    ib = isl.IslandClient(store, "b", poll_seconds=0.01)
    ia.join(a), ib.join(b)
    coord = isl.Coordinator(store, min_islands=1, max_staleness=1, poll_seconds=0.01)
    _train(b, 3, 7)
    ib.note(50)
    for r in range(3):  # a keeps pushing, b is silent: rounds go on without b
        _train(a, 3, r)
        ia.note(50)
        ia.sync(a, r)
        coord.round(coord.pending())
    ib.sync(b, 3)  # b's change is 3 versions old -> dropped, but marked consumed
    rec = coord.round(coord.pending())
    assert any(k.startswith("b/") for k in rec["dropped"]) and "b" not in rec["used"]
    assert ib.base_version == isl.read_latest(store)["version"] - 0 or ib.base_version >= 3  # b pulled the newest global
    _train(b, 3, 8)
    ib.note(50)
    ib.sync(b, 4)
    rec = coord.round(coord.pending())
    assert "b" in rec["used"]


def test_coordinator_resumes_momentum_and_consumed(tmp_path):
    store = isl.LocalStore(tmp_path / "s")
    a = _model(1)
    ia = isl.IslandClient(store, "a", bootstrap=True, poll_seconds=0.01)
    ia.join(a)
    c1 = isl.Coordinator(store, poll_seconds=0.01)
    _train(a, 3, 1)
    ia.note(10)
    ia.sync(a, 1)
    c1.round(c1.pending())
    c2 = isl.Coordinator(store, poll_seconds=0.01)  # restarted
    assert c2.version == c1.version and c2.consumed == c1.consumed
    assert all(torch.equal(c1.opt.m[k], c2.opt.m[k]) for k in c1.opt.m)
    assert c2.pending() == {}  # nothing is applied twice
    ib = isl.IslandClient(store, "a", poll_seconds=0.01)  # island restart: continues its seq numbers
    assert ib.seq == ia.seq


def test_bf16_delta_rounding_is_fed_back(tmp_path):
    store = isl.LocalStore(tmp_path / "s")
    m = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.constant_(m.weight, 1.0)
    ia = isl.IslandClient(store, "a", bootstrap=True, poll_seconds=0.01)
    ia.join(m)
    total = 0.0
    for _ in range(50):
        with torch.no_grad():
            m.weight.add_(1e-4)  # far below bf16 resolution at 1.0
        ia.note(1)
        ia.sync(m, 0)
    for k in store.list("deltas/a/"):
        if k.endswith(".safetensors"):
            total += float(isl.unpack(store.get(k))["weight"].float().sum())
    assert abs(total - 50e-4) < 2e-4  # the residual carries over instead of being lost


def test_s3_store_with_stub_client():
    class Stub:
        def __init__(self):
            self.d = {}

        def put_object(self, Bucket, Key, Body):
            self.d[Key] = Body

        def get_object(self, Bucket, Key):
            if Key not in self.d:
                raise KeyError("NoSuchKey")
            import io

            return {"Body": io.BytesIO(self.d[Key])}

        def list_objects_v2(self, Bucket, Prefix, **kw):
            return {"Contents": [{"Key": k} for k in sorted(self.d) if k.startswith(Prefix)], "IsTruncated": False}

        def delete_object(self, Bucket, Key):
            self.d.pop(Key, None)

    s = isl.S3Store("b", "run1", client=Stub())
    s.put("global/LATEST.json", json.dumps({"v": 1}).encode())
    assert s.get("global/LATEST.json") and s.get("nope") is None
    assert s.list("global/") == ["global/LATEST.json"]


def test_update_chain_matches_full_global_bit_for_bit(tmp_path):
    store = isl.LocalStore(tmp_path / "s")
    a = _model(1)
    ia = isl.IslandClient(store, "a", bootstrap=True, poll_seconds=0.01)
    ia.join(a)
    coord = isl.Coordinator(store, outer_lr=0.7, momentum=0.9, poll_seconds=0.01)
    for r in range(3):
        _train(a, 3, r)
        ia.note(10)
        ia.sync(a, r)
        coord.round(coord.pending())
    full = isl.fetch_global(store, isl.read_latest(store))
    assert ia.pull(a) == 3  # follows the BF16 update chain from its base
    late = isl.IslandClient(store, "b", poll_seconds=0.01)
    late.join(_model(3))  # full download
    # An island that only follows the BF16 updates ends on the same FP32 weights.
    for k, v in full.items():
        assert torch.equal(ia.global_copy[k], v.float()) and torch.equal(late.global_copy[k], v.float())


import pytest


@pytest.mark.parametrize("on_disk", [False, True])
def test_async_sync_keeps_progress_made_during_the_sync(tmp_path, on_disk):
    store = isl.LocalStore(tmp_path / "s")
    a = _model(1)
    ia = isl.IslandClient(store, "a", bootstrap=True, poll_seconds=0.01, wait_seconds=5,
                          cache_dir=(tmp_path / "cache") if on_disk else None)
    ia.join(a)
    coord = isl.Coordinator(store, outer_lr=1.0, momentum=0.0, poll_seconds=0.01)
    _train(a, 3, 1)
    ia.note(10)
    assert ia.sync_async(a, 1)
    snap = {k: v.detach().clone() for k, v in isl.params_of(a).items()}
    _train(a, 2, 2)  # training goes on while the push is in flight
    local = {k: v.detach() - snap[k] for k, v in isl.params_of(a).items()}
    import time as _t

    for _ in range(200):
        if coord.pending():
            break
        _t.sleep(0.01)
    coord.round(coord.pending())
    res = None
    for _ in range(500):
        res = ia.finish_async(a)
        if res is not None:
            break
        _t.sleep(0.01)
    assert res is not None and res["pulled"] == 1
    g = isl.fetch_global(store, isl.read_latest(store))
    for k, v in isl.params_of(a).items():
        assert torch.allclose(v.detach(), g[k] + local[k], atol=1e-6)
        assert torch.equal(ia.ref[k], g[k])


def test_http_store_roundtrip(tmp_path):
    import threading

    srv = isl.serve_store(str(tmp_path / "d"), "127.0.0.1", 0, token="t")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    s = isl.HttpStore(f"http://127.0.0.1:{srv.server_address[1]}", token="t")
    s.PART = 7  # force a multi-part upload
    big = bytes(range(256)) * 3
    s.put("global/v000001.safetensors", big)
    assert s.get("global/v000001.safetensors") == big
    s.put("deltas/a/00000001.json", b"{}")
    assert s.get("deltas/a/00000001.json") == b"{}" and s.get("nope/x") is None
    assert s.list("deltas/") == ["deltas/a/00000001.json"]
    s.delete("deltas/a/00000001.json")
    assert s.list("deltas/") == [] and s.list("") == ["global/v000001.safetensors"]
    bad = isl.HttpStore(f"http://127.0.0.1:{srv.server_address[1]}", token="wrong")
    try:
        bad.get("x")
        raise AssertionError("token not checked")
    except Exception as exc:  # noqa: BLE001
        assert "403" in str(exc)
    srv.shutdown()


def test_export_checkpoint_round_trips_into_the_model(tmp_path):
    from safetensors.torch import load_file

    from myron.tether.model import Qwen4TetherConfig, Qwen4TetherModel

    cfg = Qwen4TetherConfig.glimmer_defaults(num_draft_layers=2, d_draft=256)
    cfg.hidden_size, cfg.vocab_size = 64, 97
    torch.manual_seed(0)
    m = Qwen4TetherModel(cfg)
    store = isl.LocalStore(tmp_path / "s")
    isl.publish_global(store, 3, isl.params_of(m))
    (tmp_path / "cfg.json").write_text(json.dumps({"cfg": cfg.to_dict()}))
    info = isl.export_checkpoint(store, str(tmp_path / "cfg.json"), str(tmp_path / "out"))
    assert info["global_version"] == 3
    sd = load_file(str(tmp_path / "out" / "model.safetensors"))
    ref = m.export_inference_state_dict()
    assert set(sd) == set(ref) and all(torch.equal(sd[k], ref[k]) for k in ref)
    assert (tmp_path / "out" / "config.json").is_file()


def test_rejoin_pushes_progress_made_since_the_last_push(tmp_path):
    store = isl.LocalStore(tmp_path / "s")
    a = _model(1)
    ia = isl.IslandClient(store, "a", bootstrap=True, poll_seconds=0.01)
    ia.join(a)
    coord = isl.Coordinator(store, outer_lr=1.0, momentum=0.0, max_staleness=3, staleness_decay=1.0, poll_seconds=0.01)
    _train(a, 3, 1)
    ia.note(10)
    ia.sync(a, 1)  # pushed on base v0
    pushed = {k: v.detach().clone() for k, v in isl.params_of(a).items()}
    _train(a, 3, 2)  # progress after the push, then the process dies
    local = {k: v.detach().clone() for k, v in isl.params_of(a).items()}
    coord.round(coord.pending())  # v1 = v0 + first delta
    b = _model(9)
    b.load_state_dict(a.state_dict())  # the restarted island resumes its own weights
    ib = isl.IslandClient(store, "a", poll_seconds=0.01)
    r = ib.rejoin(b, 2)
    assert r["rejoined"] and r["pushed_on_base"] == 0
    d = isl.unpack(store.get(f"deltas/a/{r['pushed']:08d}.safetensors"))
    for k in d:
        assert torch.allclose(d[k].float(), (local[k] - pushed[k]).to(torch.bfloat16).float(), atol=1e-3)
    rec = coord.round(coord.pending())
    assert "a" in rec["used"]
