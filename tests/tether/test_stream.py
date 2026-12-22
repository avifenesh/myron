"""Teacher/student split: the streamed record rebuilds the online trainer's batch exactly."""

import contextlib
import random
import sys
import threading
import types

import numpy as np
import pytest
import torch

from myron.tether import stream as st


class _SP:
    def __init__(self, **kw):
        self.kw = kw


class _TP(dict):
    def __init__(self, prompt_token_ids):
        super().__init__(prompt_token_ids=prompt_token_ids)
        self.ids = prompt_token_ids


@pytest.fixture(autouse=True)
def fake_vllm(monkeypatch):
    mod = types.ModuleType("vllm")
    mod.SamplingParams = _SP
    mod.TokensPrompt = _TP
    monkeypatch.setitem(sys.modules, "vllm", mod)
    monkeypatch.setattr(torch.cuda, "device", lambda *a, **k: contextlib.nullcontext())


H, D, C, V = 2, 8, 32, 97


class FakeCapturer:
    """Stands in for TeacherFeatureCapture: features are a deterministic function of (token, position)."""

    def __init__(self, layers):
        g = torch.Generator().manual_seed(0)
        self.layer_ids = layers
        self.gdn_layer_ids = ()
        self.embed_weight = torch.randn(V, C, generator=g).to(torch.bfloat16)
        self.lm_head_weight = torch.randn(V, C, generator=g).to(torch.bfloat16)
        self.ple_emb = None
        self.use_ple = False
        self.eos_token_id = 5
        self.captured_gdn_raw = {}
        self.clear()

    def clear(self):
        self.captured_mixed = None
        self.captured_hc = None
        self.captured_input_ids = None
        self.captured_kv = {}


class FakeLLM:
    def __init__(self, cap, shuffle_seed=1):
        self.cap = cap
        self.rng = random.Random(shuffle_seed)

    def generate(self, prompts, sp, use_tqdm=False):
        order = list(prompts)
        self.rng.shuffle(order)  # vLLM may schedule requests in another order
        ids = torch.tensor([t for p in order for t in p.ids], dtype=torch.long)
        pos = torch.cat([torch.arange(len(p.ids)) for p in order])
        n = ids.numel()
        base = torch.sin(ids[:, None].float() * 0.37 + pos[:, None].float() * 0.011 + torch.arange(C)[None, :] * 0.5)
        self.cap.captured_mixed = (base * 3).to(torch.bfloat16)
        self.cap.captured_hc = self.cap.captured_mixed
        self.cap.captured_input_ids = ids.clone()
        for li, l in enumerate(self.cap.layer_ids):
            k = torch.cos(ids[:, None, None].float() * (0.1 + li) + pos[:, None, None].float() * 0.003
                          + torch.arange(H * D).view(1, H, D) * 0.2)
            self.cap.captured_kv[l] = (k.to(torch.bfloat16), (k * -0.5).to(torch.bfloat16))
        assert n == self.cap.expected_tokens


def _batch(seed=0, lens=(37, 150, 90)):
    rng = random.Random(seed)
    out = []
    for i, ln in enumerate(lens):
        ids = [rng.randrange(6, V) for _ in range(ln)]
        mask = [j > ln // 3 for j in range(ln)]
        out.append((ids, mask, f"d{i}"))
    return out


def _old(cap, batch, num_anchors, block, seed):
    from myron.tether.train import extract_batch_training_tensors

    return extract_batch_training_tensors(FakeLLM(cap), cap, batch, num_anchors=num_anchors, block_size=block,
                                          teacher_top_k=16, rng=random.Random(seed), device=torch.device("cpu"))


def _new(cap, batch, num_anchors, block, seed, window, sink, **kw):
    rec = st.capture_record(FakeLLM(cap), cap, batch, num_anchors=num_anchors, block_size=block, window=window,
                            sink=sink, rng=random.Random(seed), **kw)
    t = st.finish_host_copy(rec)
    data = st.encode_record(t, {"domains": rec["domains"]}, codec="zlib")
    meta, t2 = st.decode_record(data)
    assert meta["domains"] == [b[2] for b in batch]
    return st.assemble_batch(t2, embed_weight=cap.embed_weight, lm_head_weight=cap.lm_head_weight, teacher_top_k=16,
                             block_size=block, device=torch.device("cpu"), eos_id=cap.eos_token_id), t


def _visible(anchors, max_l, window, sink):
    kv_pos = torch.arange(max_l).view(1, 1, -1)
    anc = anchors.unsqueeze(-1)
    local_w = max(1, window - sink) if sink else window
    if sink:
        return ((kv_pos <= anc) & ((kv_pos < sink) | (kv_pos > anc - local_w))).any(dim=1)
    return ((kv_pos <= anc) & (kv_pos > anc - window)).any(dim=1)


@pytest.mark.parametrize("window,sink", [(24, 4), (16, 0), (4096, 16)])
def test_record_rebuilds_online_batch(window, sink):
    cap = FakeCapturer((3, 7))
    batch = _batch()
    old = _old(cap, batch, 12, 4, 7)
    new, _ = _new(cap, batch, 12, 4, 7, window, sink)
    exact = ["prev2_ids", "prev1_ids", "bonus_ids", "bonus_emb", "anchor_hidden", "teacher_mixed_h", "anchors",
             "prefix_ids", "prefix_emb", "target_top_ids", "target_top_lp", "valid_mask", "ctx_valid"]
    for k in exact:
        assert torch.equal(old[k], new[k]), k
    assert old["max_l"] == new["max_l"] and old["total_tokens"] == new["total_tokens"]
    vis = _visible(old["anchors"], old["max_l"], window, sink)  # [B, L]
    for (ko, vo), (kn, vn) in zip(old["kv_padded"], new["kv_padded"]):
        m = vis[:, None, :, None].expand_as(ko)
        assert torch.equal(ko[m], kn[m])
        assert torch.count_nonzero(kn[~m]) == 0  # nothing outside a window travels


def test_region_anchors_and_fp8_wire_shrink_bytes():
    cap = FakeCapturer((3, 7))
    batch = _batch(lens=(400, 380))
    _, t_rand = _new(cap, batch, 24, 4, 3, 64, 4)
    _, t_reg = _new(cap, batch, 24, 4, 3, 64, 4, region_len=24)
    assert t_reg["kv_pos"].numel() < t_rand["kv_pos"].numel()
    b8, t8 = _new(cap, batch, 24, 4, 3, 64, 4, region_len=24, kv_wire="fp8")
    assert "kv_q8" in t8 and "kv" not in t8
    bb, _ = _new(cap, batch, 24, 4, 3, 64, 4, region_len=24)
    for (k8, _), (kb, _) in zip(b8["kv_padded"], bb["kv_padded"]):
        err = (k8.float() - kb.float()).abs().max() / kb.float().abs().max()
        assert err < 0.07
    assert torch.equal(b8["target_top_ids"], bb["target_top_ids"])  # hidden stayed bf16


def test_region_sampler_contiguous_and_valid():
    rng = random.Random(0)
    mask = [i > 50 for i in range(600)]
    anc, vs = st.sample_region_anchors(mask, 600, 8, 64, 32, rng)
    assert len(anc) == 64 and anc == sorted(anc)
    gaps = np.diff(anc)
    assert (gaps == 1).mean() > 0.8
    assert all(any(v) for v in vs)


def test_codec_roundtrip_all_dtypes():
    t = {"a": torch.randn(33, 7).to(torch.bfloat16), "b": torch.arange(10, dtype=torch.int32),
         "c": torch.randint(0, 255, (5000,), dtype=torch.uint8), "d": torch.randn(3000)}
    for codec in ("none", "zlib") + (("zstd",) if st._zstd is not None else ()):
        meta, out = st.decode_record(st.encode_record(t, {"x": 1}, codec=codec))
        assert meta == {"x": 1}
        for k, v in t.items():
            assert out[k].dtype == v.dtype and torch.equal(out[k], v)


def test_agreement_mask_cuts_after_first_disagreement():
    b = {"prefix_ids": torch.tensor([[[1, 2, 3]]]), "target_top_ids": torch.tensor([[[[1], [9], [3], [4]]]]),
         "valid_mask": torch.ones(1, 1, 4, dtype=torch.bool)}
    kept = st.apply_agreement_mask(b)
    assert b["valid_mask"].tolist() == [[[True, True, False, False]]]
    assert kept == 0.5


def test_queue_claim_ack_backpressure_and_resume(tmp_path):
    q = st.RecordQueue(capacity=2, state_path=tmp_path / "state.json")
    assert q.put(0, b"r0") and q.put(1, b"r1")
    assert not q.put(2, b"r2", timeout=0.2)  # full: the producer waits
    s = q.claim("a", wait=0.1)
    assert s == 0 and q.get(0) == b"r0"
    assert q.claim("b", wait=0.1) == 1
    assert q.claim("c", wait=0.1) is None  # all claimed
    q.ack(0)
    assert q.put(2, b"r2", timeout=0.2)
    q.claim_ttl = 0.0
    assert q.claim("c", wait=0.1) in (1, 2)  # expired claim is reissued
    q2 = st.RecordQueue(capacity=2, state_path=tmp_path / "state.json")
    assert q2.is_acked(0) and not q2.is_acked(1)


def test_spool_queue_survives_restart(tmp_path):
    sp = st.Spool(tmp_path / "spool")
    q = st.RecordQueue(capacity=1, spool=sp, state_path=tmp_path / "s.json")
    for i in range(4):
        assert q.put(i, b"x%d" % i, timeout=0.1)  # spool: memory capacity does not block
    q.ack(1)
    q2 = st.RecordQueue(capacity=1, spool=st.Spool(tmp_path / "spool"), state_path=tmp_path / "s.json")
    assert q2.pending == [0, 2, 3]
    assert q2.get(3) == b"x3"


def test_http_feed_end_to_end(tmp_path):
    q = st.RecordQueue(capacity=4)
    srv = st.serve_queue(q, "127.0.0.1", 0, {"run": "t"}, None, token="tok")
    url = f"http://127.0.0.1:{srv.server_address[1]}"

    def produce():
        for i in range(6):
            t = {"tokens": torch.arange(i + 3, dtype=torch.int32), "anchors": torch.zeros(1, 2, dtype=torch.int32)}
            q.put(i, st.encode_record(t, {"i": i}))
        q.finish()

    threading.Thread(target=produce, daemon=True).start()
    feed = st.HttpFeed([url], student="s1", streams=2, prefetch=2, token="tok")
    assert feed.info()["run"] == "t"
    got = []
    for item in feed:
        got.append(item[2]["i"])
        feed.ack(item)
    assert sorted(got) == list(range(6))
    assert q.snapshot()["acked_through"] == 5
    feed.close()
    srv.shutdown()


def test_student_loss_matches_online_batch():
    """A Tether step on the rebuilt batch gives the online trainer's loss (keys outside every window are
    zeros on the student side and masked out)."""
    from myron.tether.model import (
        Qwen4TetherConfig,
        Qwen4TetherModel,
        compute_dpace_tether_loss,
    )

    cfg = Qwen4TetherConfig.glimmer_defaults(num_draft_layers=2, d_draft=256, kv_window_size=24, kv_sink_tokens=4)
    cfg.hidden_size, cfg.vocab_size, cfg.target_head_dim, cfg.target_num_kv_heads = C, V, D, H
    cfg.target_kv_layer_ids = (3, 7)
    cfg.teacher_top_k, cfg.shortlist_k, cfg.default_block_size = 16, 8, 4
    torch.manual_seed(0)
    model = Qwen4TetherModel(cfg).float()
    cap = FakeCapturer((3, 7))
    batch = _batch()
    old = _old(cap, batch, 12, 4, 7)
    new, _ = _new(cap, batch, 12, 4, 7, 24, 4)

    def loss(b):
        mask = model.build_window_bool_mask(b["anchors"], b["max_l"], block_size=4, ctx_valid_mask=b["ctx_valid"])
        emb = cap.embed_weight.float()
        head = cap.lm_head_weight.float()
        base_h, deltas, u = model.forward_training(
            b["bonus_emb"].float(), b["anchor_hidden"].float(),
            [(k.float(), v.float()) for k, v in b["kv_padded"]], b["anchors"], b["prefix_emb"].float(),
            bonus_ple_emb=None, prefix_ple_embs=None, use_dagger=False, bonus_ids=b["bonus_ids"],
            prev2_ids=b["prev2_ids"], prev1_ids=b["prev1_ids"], embed_weight=emb, lm_head_weight=head,
            ple_lookup_fn=lambda *a: None, gdn_states=None, block_size=4, bool_attn_mask=mask)
        val, _ = compute_dpace_tether_loss(base_h, deltas, b["teacher_mixed_h"].float(), b["target_top_ids"],
                                          b["target_top_lp"], head, b["valid_mask"], u_slots=u,
                                          bonus_ids=b["bonus_ids"], teacher_prefix_ids=b["prefix_ids"],
                                          shortlist_k=8, feedback_from_slot0=True)
        return val

    with torch.no_grad():
        lo, ln = loss(old), loss(new)
    assert torch.isfinite(lo)
    assert torch.allclose(lo, ln, rtol=1e-5, atol=1e-6), (lo.item(), ln.item())


def test_split_record_rebuilds_the_same_rows():
    cap = FakeCapturer((3, 7))
    batch = _batch(lens=(60, 150, 90, 120, 33))
    for wire in ("bf16", "fp8"):
        rec = st.capture_record(FakeLLM(cap), cap, batch, num_anchors=10, block_size=4, window=24, sink=4,
                                rng=random.Random(5), kv_wire=wire)
        t = st.finish_host_copy(rec)
        kw = {"embed_weight": cap.embed_weight, "lm_head_weight": cap.lm_head_weight, "teacher_top_k": 16,
              "block_size": 4, "device": torch.device("cpu"), "eos_id": 5}
        whole = st.assemble_batch(t, **kw)
        parts = [st.assemble_batch(p, **kw) for p in st.split_record(t, 2)]
        assert [int(p["anchors"].shape[0]) for p in parts] == [2, 2, 1]
        r = 0
        for p in parts:
            for i in range(p["anchors"].shape[0]):
                v = p["valid_mask"][i]
                assert torch.equal(v, whole["valid_mask"][r])
                # Slots past a row's end read a clamped position that depends on the batch's longest row
                # (as online); they are invalid, so only valid slots must agree.
                assert torch.equal(p["target_top_ids"][i][v], whole["target_top_ids"][r][v])
                assert torch.equal(p["anchor_hidden"][i], whole["anchor_hidden"][r])
                ml = p["max_l"]
                for (kp, _), (kw_, _) in zip(p["kv_padded"], whole["kv_padded"]):
                    assert torch.equal(kp[i], kw_[r][:, :ml])
                r += 1
