"""Teacher / student split for Tether training: features over the wire.

The online trainer runs the target (vLLM) and the Tether in one process; ~94% of a step is the
teacher's forward. Here a teacher worker runs prefill-only forwards over the corpus and ships, per
batch, what the student step reads from the teacher:

  tokens       int32  [T]                    every token of every row (ids feed bonus/prefix inputs)
  anchors      int32  [B, M]                 anchor positions chosen on the teacher
  valid        uint8  [B, M, K]              slot validity (assistant mask)
  kv_pos/kv    int32 [Nk], bf16 [L, 2, Nk, H, D]   K/V of the Tether's target layers, only at the
                                             positions some anchor's sink + local window can see
  h_pos/hidden int32 [Nh], bf16 [Nh, C]      backbone hidden at anchors and at anchor+1..anchor+K
                                             (the anchor input and the teacher targets)

The student rebuilds exactly the batch dict that `extract_batch_training_tensors` returns (padded
KV and hidden with zeros where no query can look), recomputes the teacher's top-k logprobs from the
hidden with the target's own lm_head, and trains. Records are framed and compressed here, served by
the teacher over HTTP (pull: the student claims the next record, acks it after training on it) and
optionally spooled to disk, where a student can read them again as a feature cache.

Glimmer-shaped targets only (one hidden stream, no PLE table, no GDN readout).
"""

from __future__ import annotations

import json
import os
import random
import struct
import threading
import time
import zlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

MAGIC = b"TTR2"
FORMAT = "tether-teacher-record/2"

try:  # zstandard is optional: zlib is the fallback codec
    import zstandard as _zstd
except Exception:  # pragma: no cover - depends on the environment  # noqa: BLE001
    _zstd = None


# ----------------------------------------------------------------------------------------------
# Which positions a student can read
# ----------------------------------------------------------------------------------------------

def kv_needed_positions(anchors: Iterable[int], seq_len: int, window: int, sink: int) -> np.ndarray:
    """Sorted positions p < seq_len that some anchor's attention window reads.

    Mirrors `Qwen4TetherModel.build_window_bool_mask`: with sinks, key p is visible from anchor a
    when p <= a and (p < sink or p > a - (window - sink)); without sinks when a - window < p <= a.
    """
    cover = np.zeros(seq_len + 1, dtype=np.int32)
    if sink > 0:
        local_w = max(1, window - sink)
    else:
        local_w = window
    for a in anchors:
        a = int(a)
        if a < 0:
            continue
        hi = min(a, seq_len - 1)
        lo = max(0, a - local_w + 1)
        if lo <= hi:
            cover[lo] += 1
            cover[hi + 1] -= 1
    need = np.cumsum(cover[:seq_len]) > 0
    if sink > 0 and len(anchors):
        amax = min(max(int(a) for a in anchors), seq_len - 1)
        s_hi = min(sink, amax + 1)
        need[:s_hi] = True
    return np.nonzero(need)[0].astype(np.int32)


def hidden_needed_positions(anchors: Iterable[int], seq_len: int, max_l: int, block_size: int) -> np.ndarray:
    """Positions whose hidden the student reads: each anchor (its input) and anchor+1..anchor+K
    clamped to the batch's last position (the teacher targets), restricted to this row."""
    pos = set()
    for a in anchors:
        a = int(a)
        if 0 <= a < seq_len:
            pos.add(a)
        for k in range(block_size):
            p = min(a + 1 + k, max_l - 1)
            if p < seq_len:
                pos.add(p)
    return np.array(sorted(pos), dtype=np.int32)


# ----------------------------------------------------------------------------------------------
# Teacher side: run the target, gather the record
# ----------------------------------------------------------------------------------------------

def sample_region_anchors(asst_mask, seq_len: int, block_size: int, num_anchors: int, region_len: int,
                          rng: random.Random) -> tuple[list[int], list[list[bool]]]:
    """Anchors in contiguous regions instead of scattered single positions.

    Every anchor needs the KV of the ~window positions before it. Scattered anchors over a row need
    the whole row's KV for a few dozen anchors; anchors packed into regions of `region_len` share one
    window, so the bytes per anchor on the wire fall by roughly (window + R) / R against ~L / M.
    Regions start at random anchor candidates (assistant positions, as in the random sampler) until
    `num_anchors` are chosen; short rows repeat anchors like the random sampler does.
    """
    cand = [a for a in range(seq_len - 2) if asst_mask[a + 1] or asst_mask[a + 2]]
    if not cand:
        cand = list(range(max(1, seq_len - 2)))
    cand_set = set(cand)
    chosen: set[int] = set()
    tries = 0
    while len(chosen) < num_anchors and tries < 64 and len(chosen) < len(cand):
        tries += 1
        s = rng.choice(cand)
        for a in range(s, min(seq_len - 2, s + region_len)):
            if a in cand_set:
                chosen.add(a)
                if len(chosen) >= num_anchors:
                    break
    out = sorted(chosen)
    if len(out) < num_anchors:
        out = sorted(out + rng.choices(out, k=num_anchors - len(out)))
    valid_slots = []
    for a in out:
        row_v = [(a + 2 + s < seq_len) and bool(asst_mask[a + 2 + s]) for s in range(block_size)]
        if not any(row_v) and (a + 2 < seq_len):
            row_v[0] = True
        valid_slots.append(row_v)
    return out, valid_slots


def sample_batch_anchors(batch_seqs, num_anchors: int, block_size: int, rng: random.Random, *,
                         region_len: int = 0):
    from myron.tether.train import sample_anchors_for_sequence

    anchors, valid = [], []
    for ids, amask, *_ in batch_seqs:
        if region_len > 0:
            anc, vs = sample_region_anchors(amask, len(ids), block_size, num_anchors, region_len, rng)
        else:
            anc, vs = sample_anchors_for_sequence(amask, len(ids), block_size, num_anchors, rng)
        anchors.append(anc)
        valid.append(vs)
    return anchors, valid


FP8_MAX = 448.0


def quantize_fp8_groups(x: torch.Tensor, group: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3 with one bf16 scale per `group` values along the last dim. Returns (uint8 codes, scales)."""
    shp = x.shape
    d = shp[-1]
    g = group if d % group == 0 else d
    xg = x.reshape(-1, d // g, g).float()
    amax = xg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = (amax / FP8_MAX).to(torch.bfloat16)
    q = (xg / scale.float()).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.view(torch.uint8).reshape(shp), scale.reshape(*shp[:-1], d // g)


def dequantize_fp8_groups(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    shp = q.shape
    d = shp[-1]
    ng = scale.shape[-1]
    xg = q.view(torch.float8_e4m3fn).reshape(-1, ng, d // ng).float() * scale.reshape(-1, ng, 1).float()
    return xg.to(torch.bfloat16).reshape(shp)


def wire_to_bf16(t: dict[str, torch.Tensor], name: str, device: torch.device) -> torch.Tensor:
    if name in t:
        return t[name].to(device, non_blocking=True)
    q = t[name + "_q8"].to(device, non_blocking=True)
    s = t[name + "_s"].to(device, non_blocking=True)
    return dequantize_fp8_groups(q, s)


@torch.no_grad()
def capture_record(
    llm: Any,
    capturer: Any,
    batch_seqs: list,
    *,
    num_anchors: int,
    block_size: int,
    window: int,
    sink: int,
    rng: random.Random,
    region_len: int = 0,
    kv_wire: str = "bf16",
    hidden_wire: str = "bf16",
    copy_stream: torch.cuda.Stream | None = None,
    native: bool = False,
    native_wire: str = "",
    fixed_anchors: tuple[list, list] | None = None,
    ext_layers: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
) -> dict[str, Any]:
    """One prefill-only teacher forward over `batch_seqs`; returns the record's tensors.

    Tensors come back on the host (pinned, copied on `copy_stream` when given) together with an
    event; call `finish_host_copy` before reading them, so the next forward overlaps the copy.
    """
    from vllm import SamplingParams, TokensPrompt

    lengths = [len(s[0]) for s in batch_seqs]
    total = sum(lengths)
    max_l = max(lengths)
    capturer.clear()
    capturer.expected_tokens = total
    capturer.enabled = True
    try:
        prompts = [TokensPrompt(prompt_token_ids=(s[0].tolist() if hasattr(s[0], "tolist") else list(s[0])))
                   for s in batch_seqs]
        dev = capturer.embed_weight.device
        ctx = torch.cuda.device(dev) if dev.type == "cuda" else _nullctx()
        with ctx:
            llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False)
    finally:
        capturer.enabled = False
    assert capturer.captured_mixed is not None, "teacher forward did not reach the capture hooks"
    assert len(capturer.captured_kv) == len(capturer.layer_ids)

    offsets = _align_offsets(capturer, batch_seqs, lengths, total)
    if fixed_anchors is not None:  # re-capture of existing records (same rows, same anchors)
        anchors, valid = fixed_anchors
    else:
        anchors, valid = sample_batch_anchors(batch_seqs, num_anchors, block_size, rng, region_len=region_len)

    dev = capturer.captured_mixed.device
    kv_pos_rows, h_pos_rows, kv_idx, h_idx = [], [], [], []
    for b, ln in enumerate(lengths):
        kp = kv_needed_positions(anchors[b], ln, window, sink)
        hp = hidden_needed_positions(anchors[b], ln, max_l, block_size)
        kv_pos_rows.append(kp)
        h_pos_rows.append(hp)
        kv_idx.append(kp.astype(np.int64) + offsets[b])
        h_idx.append(hp.astype(np.int64) + offsets[b])
    kv_index = torch.from_numpy(np.concatenate(kv_idx)).to(dev)
    h_index = torch.from_numpy(np.concatenate(h_idx)).to(dev)

    # [L, 2, Nk, H, D]: one gather per layer, then stacked.
    kv = torch.stack(
        [torch.stack((capturer.captured_kv[l][0].index_select(0, kv_index),
                      capturer.captured_kv[l][1].index_select(0, kv_index)))
         for l in capturer.layer_ids]
    ).to(torch.bfloat16)
    hidden = capturer.captured_mixed.index_select(0, h_index).to(torch.bfloat16)
    native_host, native_dev = {}, {}
    if native:
        # Glimmer-native Tether fields (gn_*): real h47 and the mirror layers' K/V the drafter reads.
        from myron.tether.glimmer_native import native_record_fields

        native_host, native_dev = native_record_fields(capturer, lengths, offsets, anchors, block_size,
                                                       wire=native_wire or kv_wire)
    if ext_layers is not None:
        from myron.tether.glimmer_native import ext_record_fields

        eh, ed = ext_record_fields(capturer, lengths, offsets, anchors, block_size, ext_layers[0], ext_layers[1],
                                   wire=native_wire or kv_wire)
        native_host.update(eh)
        native_dev.update(ed)
    capturer.clear()

    tokens = np.concatenate([np.asarray(s[0], dtype=np.int32) for s in batch_seqs])
    host = {
        "tokens": torch.from_numpy(tokens),
        "lengths": torch.tensor(lengths, dtype=torch.int32),
        "anchors": torch.tensor(anchors, dtype=torch.int32),
        "valid": torch.tensor(valid, dtype=torch.uint8),
        "kv_pos": torch.from_numpy(np.concatenate(kv_pos_rows)),
        "kv_cnt": torch.tensor([len(x) for x in kv_pos_rows], dtype=torch.int32),
        "h_pos": torch.from_numpy(np.concatenate(h_pos_rows)),
        "h_cnt": torch.tensor([len(x) for x in h_pos_rows], dtype=torch.int32),
        **native_host,
    }
    dev_t: dict[str, torch.Tensor] = dict(native_dev)
    for name, x, wire in (("kv", kv, kv_wire), ("hidden", hidden, hidden_wire)):
        if wire == "fp8":
            q, s = quantize_fp8_groups(x)
            dev_t[name + "_q8"], dev_t[name + "_s"] = q, s
        else:
            dev_t[name] = x
    event = None
    if dev.type == "cuda":
        stream = copy_stream or torch.cuda.current_stream(dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            for name, x in dev_t.items():
                h = torch.empty(x.shape, dtype=x.dtype, pin_memory=True)
                h.copy_(x, non_blocking=True)
                x.record_stream(stream)
                host[name] = h
            event = torch.cuda.Event()
            event.record(stream)
    else:
        for name, x in dev_t.items():
            host[name] = x.cpu()
    return {"tensors": host, "event": event, "domains": [s[2] for s in batch_seqs], "total_tokens": total}


def finish_host_copy(rec: dict[str, Any]) -> dict[str, torch.Tensor]:
    if rec.get("event") is not None:
        rec["event"].synchronize()
        rec["event"] = None
    return rec["tensors"]


class _nullctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _align_offsets(capturer: Any, batch_seqs: list, lengths: list[int], total: int) -> list[int]:
    """Where each row starts inside vLLM's flattened prefill (vLLM may reorder requests)."""
    ids_t = capturer.captured_input_ids
    if ids_t is None or int(ids_t.numel()) != total:
        out, cur = [], 0
        for ln in lengths:
            out.append(cur)
            cur += ln
        return out
    cap = ids_t.numpy() if hasattr(ids_t, "numpy") else np.asarray(ids_t)
    used: set[int] = set()
    out = []
    # Candidate starts: positions whose first token matches; check the full row there.
    for ids, *_ in batch_seqs:
        row = np.asarray(ids, dtype=cap.dtype)
        ln = len(row)
        found = -1
        for pos in np.nonzero(cap[: total - ln + 1] == row[0])[0]:
            pos = int(pos)
            if pos in used:
                continue
            if np.array_equal(cap[pos : pos + ln], row):
                found = pos
                break
        if found < 0:
            raise RuntimeError("could not align a row inside vLLM's prefill input_ids")
        used.add(found)
        out.append(found)
    return out


# ----------------------------------------------------------------------------------------------
# Student side: rebuild the training batch
# ----------------------------------------------------------------------------------------------

@torch.no_grad()
def assemble_batch(
    t: dict[str, torch.Tensor],
    *,
    embed_weight: torch.Tensor,
    lm_head_weight: torch.Tensor,
    teacher_top_k: int,
    block_size: int,
    device: torch.device,
    eos_id: int,
    topk_chunk: int = 2048,
    teacher_logit: tuple[float, float] = (1.0, 0.0),
) -> dict[str, Any]:
    """The dict `extract_batch_training_tensors` returns, from a record (Glimmer-shaped targets)."""
    lengths = [int(x) for x in t["lengths"].tolist()]
    bsz, max_l = len(lengths), max(lengths)
    kv = wire_to_bf16(t, "kv", device)
    hidden = wire_to_bf16(t, "hidden", device)
    n_layers, _, _, n_heads, hd = kv.shape
    hid_c = hidden.shape[-1]

    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
    kv_cnt = t["kv_cnt"].numpy().astype(np.int64)
    h_cnt = t["h_cnt"].numpy().astype(np.int64)
    kv_row = np.repeat(np.arange(bsz), kv_cnt)
    h_row = np.repeat(np.arange(bsz), h_cnt)
    kv_pos = t["kv_pos"].numpy().astype(np.int64)
    h_pos = t["h_pos"].numpy().astype(np.int64)
    kv_flat = torch.from_numpy(kv_row * max_l + kv_pos).to(device)
    h_flat = torch.from_numpy(h_row * max_l + h_pos).to(device)

    tokens = t["tokens"].numpy().astype(np.int64)
    tok_pad_np = np.zeros((bsz, max_l), dtype=np.int64)
    ctx_np = np.zeros((bsz, max_l), dtype=bool)
    for b, ln in enumerate(lengths):
        tok_pad_np[b, :ln] = tokens[starts[b] : starts[b] + ln]
        ctx_np[b, :ln] = True
    tokens_pad = torch.from_numpy(tok_pad_np).to(device)
    ctx_valid = torch.from_numpy(ctx_np).to(device)

    kv_padded = []
    for li in range(n_layers):
        pair = []
        for j in range(2):
            dst = torch.zeros((bsz * max_l, n_heads, hd), dtype=torch.bfloat16, device=device)
            dst.index_copy_(0, kv_flat, kv[li, j])
            pair.append(dst.view(bsz, max_l, n_heads, hd).transpose(1, 2).contiguous())
        kv_padded.append((pair[0], pair[1]))
    mixed_flat = torch.zeros((bsz * max_l, hid_c), dtype=torch.bfloat16, device=device)
    mixed_flat.index_copy_(0, h_flat, hidden)
    mixed_pad = mixed_flat.view(bsz, max_l, hid_c)

    anchors_t = t["anchors"].to(device=device, dtype=torch.long)
    valid_mask_t = t["valid"].to(device=device, dtype=torch.bool)[..., :block_size]
    num_anchors = anchors_t.shape[1]
    emb_w = embed_weight if embed_weight.device == device else embed_weight.to(device)
    head_w = lm_head_weight if lm_head_weight.device == device else lm_head_weight.to(device)

    batch_idx = torch.arange(bsz, device=device).unsqueeze(1)
    anchor_hidden = mixed_pad[batch_idx, anchors_t]
    prev1_ids = tokens_pad[batch_idx, anchors_t]
    prev2_raw = tokens_pad[batch_idx, (anchors_t - 1).clamp_min(0)]
    prev2_ids = torch.where(anchors_t > 0, prev2_raw, torch.full_like(prev2_raw, eos_id))
    bonus_pos = (anchors_t + 1).clamp(max=max_l - 1)
    bonus_ids = tokens_pad[batch_idx, bonus_pos]
    bonus_emb = F.embedding(bonus_ids, emb_w)
    slot_offsets_km1 = torch.arange(block_size - 1, device=device).view(1, 1, -1)
    prefix_pos = (anchors_t.unsqueeze(-1) + 2 + slot_offsets_km1).clamp(max=max_l - 1)
    prefix_ids = tokens_pad[batch_idx.unsqueeze(-1), prefix_pos]
    # The observed token each slot continues to (anchor+2+s): the hard label of SFT on the target's own tokens.
    next_pos = (anchors_t.unsqueeze(-1) + 2 + torch.arange(block_size, device=device).view(1, 1, -1)).clamp(max=max_l - 1)
    next_ids = tokens_pad[batch_idx.unsqueeze(-1), next_pos]
    prefix_emb = F.embedding(prefix_ids, emb_w)
    slot_offsets_k = torch.arange(block_size, device=device).view(1, 1, -1)
    teacher_h_pos = (anchors_t.unsqueeze(-1) + 1 + slot_offsets_k).clamp(max=max_l - 1)
    teacher_mixed_h = mixed_pad[batch_idx.unsqueeze(-1), teacher_h_pos]

    th_flat = teacher_mixed_h.reshape(-1, hid_c)
    ids_c, lp_c = [], []
    for s in range(0, th_flat.shape[0], topk_chunk):
        e = min(th_flat.shape[0], s + topk_chunk)
        logits = F.linear(th_flat[s:e], head_w)
        if teacher_logit != (1.0, 0.0):
            from myron.tether.model import served_logits

            logits = served_logits(logits, *teacher_logit)  # the distribution the target samples from
        vals, idx = torch.topk(logits, k=teacher_top_k, dim=-1)
        ids_c.append(idx)
        lp_c.append(torch.log_softmax(vals.float(), dim=-1).to(torch.bfloat16))
        del logits
    target_top_ids = torch.cat(ids_c).view(bsz, num_anchors, block_size, teacher_top_k)
    target_top_lp = torch.cat(lp_c).view(bsz, num_anchors, block_size, teacher_top_k)

    return {
        "prev2_ids": prev2_ids,
        "prev1_ids": prev1_ids,
        "bonus_ids": bonus_ids,
        "bonus_emb": bonus_emb,
        "bonus_ple_emb": None,
        "anchor_hidden": anchor_hidden,
        "teacher_mixed_h": teacher_mixed_h,
        "kv_padded": kv_padded,
        "gdn_states": None,
        "anchors": anchors_t,
        "prefix_ids": prefix_ids,
        "next_ids": next_ids,
        "prefix_emb": prefix_emb,
        "prefix_ple_embs": None,
        "target_top_ids": target_top_ids,
        "target_top_lp": target_top_lp,
        "valid_mask": valid_mask_t,
        "ctx_valid": ctx_valid,
        "max_l": max_l,
        "total_tokens": int(sum(lengths)),
    }


def split_record(t: dict[str, torch.Tensor], rows_per: int) -> list[dict[str, torch.Tensor]]:
    """Cut a record into records of at most `rows_per` rows (the teacher batches wide for the GPU;
    the student's memory sets its own micro-batch)."""
    bsz = int(t["lengths"].numel())
    if rows_per <= 0 or bsz <= rows_per:
        return [t]
    lengths = t["lengths"].tolist()
    kv_cnt = t["kv_cnt"].tolist()
    h_cnt = t["h_cnt"].tolist()
    tok_off = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    kv_off = np.concatenate([[0], np.cumsum(kv_cnt)]).astype(np.int64)
    h_off = np.concatenate([[0], np.cumsum(h_cnt)]).astype(np.int64)
    out = []
    for a in range(0, bsz, rows_per):
        b = min(bsz, a + rows_per)
        part = {
            "tokens": t["tokens"][tok_off[a] : tok_off[b]],
            "lengths": t["lengths"][a:b],
            "anchors": t["anchors"][a:b],
            "valid": t["valid"][a:b],
            "kv_pos": t["kv_pos"][kv_off[a] : kv_off[b]],
            "kv_cnt": t["kv_cnt"][a:b],
            "h_pos": t["h_pos"][h_off[a] : h_off[b]],
            "h_cnt": t["h_cnt"][a:b],
        }
        for name in ("kv", "kv_q8", "kv_s"):
            if name in t:
                part[name] = t[name][:, :, kv_off[a] : kv_off[b]]
        for name in ("hidden", "hidden_q8", "hidden_s"):
            if name in t:
                part[name] = t[name][h_off[a] : h_off[b]]
        out.append(part)
    return out


def apply_agreement_mask(b: dict[str, Any], row_select: torch.Tensor | None = None) -> float:
    """Drop slots whose conditioning prefix leaves the teacher's greedy path.

    Slot k conditions on the observed tokens at anchor+2 .. anchor+1+k. Serving only reaches slot k
    when the earlier proposals matched the target, so on text the target would not have written the
    slot trains on a context that never occurs. Slot k stays valid only if every observed token
    before it equals the teacher's top-1 at that position. Returns the fraction of slots kept.
    """
    pref = b["prefix_ids"]  # [B, M, K-1]: observed tokens at anchor+2+j
    top1 = b["target_top_ids"][..., 0]  # [B, M, K]: teacher top-1 for the token at anchor+2+j
    agree = pref == top1[..., : pref.shape[-1]]
    ok = torch.ones_like(b["valid_mask"])
    ok[..., 1:] = torch.cumprod(agree.to(torch.int32), dim=-1).bool()
    if row_select is not None:
        ok = ok | ~row_select.view(-1, 1, 1)
    before = b["valid_mask"].sum().clamp_min(1)
    b["valid_mask"] = b["valid_mask"] & ok
    return float(b["valid_mask"].sum().item() / before.item())


# ----------------------------------------------------------------------------------------------
# Wire format: header JSON + per-tensor blobs (bf16 split into byte planes, then zstd or zlib)
# ----------------------------------------------------------------------------------------------

_DT = {
    torch.bfloat16: ("bf16", np.uint16),
    torch.float16: ("f16", np.uint16),
    torch.float32: ("f32", np.float32),
    torch.int32: ("i32", np.int32),
    torch.int64: ("i64", np.int64),
    torch.uint8: ("u8", np.uint8),
}
_DT_BACK = {"bf16": (torch.bfloat16, np.uint16), "f16": (torch.float16, np.uint16), "f32": (torch.float32, np.float32),
            "i32": (torch.int32, np.int32), "i64": (torch.int64, np.int64), "u8": (torch.uint8, np.uint8)}


def _np_view(x: torch.Tensor) -> tuple[str, np.ndarray]:
    name, _npt = _DT[x.dtype]
    x = x.detach().contiguous().cpu()
    if x.dtype in (torch.bfloat16, torch.float16):
        arr = x.view(torch.int16).numpy().view(np.uint16)
    else:
        arr = x.numpy()
    return name, arr


def _compress(raw: bytes, codec: str, level: int) -> bytes:
    if codec == "none":
        return raw
    if codec == "zstd":
        if _zstd is None:
            raise RuntimeError("codec zstd needs the zstandard package")
        return _zstd.ZstdCompressor(level=level, threads=0).compress(raw)
    if codec == "zlib":
        return zlib.compress(raw, level)
    raise ValueError(codec)


def _decompress(blob: bytes, codec: str, raw_len: int) -> bytes:
    if codec == "none":
        return blob
    if codec == "zstd":
        if _zstd is None:
            raise RuntimeError("record uses zstd; install zstandard")
        return _zstd.ZstdDecompressor().decompress(blob, max_output_size=raw_len)
    if codec == "zlib":
        return zlib.decompress(blob)
    raise ValueError(codec)


def default_codec() -> str:
    return "zstd" if _zstd is not None else "zlib"


def encode_record(tensors: dict[str, torch.Tensor], meta: dict[str, Any], *, codec: str = "", level: int = 1,
                  min_compress: int = 4096) -> bytes:
    codec = codec or default_codec()
    entries, blobs, off = [], [], 0
    for name, x in tensors.items():
        dt, arr = _np_view(x)
        raw = arr.tobytes()
        shuffle = arr.dtype.itemsize > 1
        if shuffle:
            # Byte planes: the high bytes (sign, exponent) of bf16 compress far better apart.
            raw = arr.view(np.uint8).reshape(-1, arr.dtype.itemsize).T.tobytes()
        c = codec if len(raw) >= min_compress else "none"
        blob = _compress(raw, c, level)
        if c != "none" and len(blob) >= len(raw):
            c, blob = "none", raw
        entries.append({"name": name, "dtype": dt, "shape": list(x.shape), "codec": c, "shuffle": shuffle,
                        "offset": off, "nbytes": len(blob), "raw": len(raw)})
        blobs.append(blob)
        off += len(blob)
    header = json.dumps({"format": FORMAT, "meta": meta, "tensors": entries}).encode()
    return b"".join([MAGIC, struct.pack("<I", len(header)), header] + blobs)


def decode_record(buf: bytes | memoryview) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    mv = memoryview(buf)
    if bytes(mv[:4]) != MAGIC:
        raise ValueError("not a teacher record")
    (hlen,) = struct.unpack("<I", mv[4:8])
    head = json.loads(bytes(mv[8 : 8 + hlen]))
    base = 8 + hlen
    out: dict[str, torch.Tensor] = {}
    for e in head["tensors"]:
        blob = bytes(mv[base + e["offset"] : base + e["offset"] + e["nbytes"]])
        raw = _decompress(blob, e["codec"], e["raw"])
        tdt, npt = _DT_BACK[e["dtype"]]
        isz = np.dtype(npt).itemsize
        if e.get("shuffle") and isz > 1:
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(isz, -1).T.copy().view(npt).reshape(-1)
        else:
            arr = np.frombuffer(raw, dtype=npt).copy()
        arr = arr.reshape(e["shape"])
        if tdt in (torch.bfloat16, torch.float16):
            out[e["name"]] = torch.from_numpy(arr.view(np.int16)).view(tdt)
        else:
            out[e["name"]] = torch.from_numpy(arr)
    return head["meta"], out


def record_wire_stats(tensors: dict[str, torch.Tensor], encoded: bytes) -> dict[str, Any]:
    raw = sum(int(x.numel()) * x.element_size() for x in tensors.values())
    toks = int(tensors["tokens"].numel())
    anchors = int(tensors["anchors"].numel())
    return {"tokens": toks, "anchors": anchors, "wire_bytes_per_anchor": len(encoded) / max(1, anchors), "raw_bytes": raw, "wire_bytes": len(encoded),
            "raw_bytes_per_token": raw / max(1, toks), "wire_bytes_per_token": len(encoded) / max(1, toks)}


# ----------------------------------------------------------------------------------------------
# Spool: one file per record, written atomically; readable as a feature cache
# ----------------------------------------------------------------------------------------------

def spool_name(seq: int) -> str:
    return f"rec-{seq:010d}.ttr"


class Spool:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, seq: int, data: bytes) -> Path:
        p = self.root / spool_name(seq)
        tmp = p.with_suffix(".part")
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, p)
        return p

    def get(self, seq: int) -> bytes | None:
        p = self.root / spool_name(seq)
        try:
            return p.read_bytes()
        except FileNotFoundError:
            return None

    def seqs(self) -> list[int]:
        out = []
        for p in self.root.glob("rec-*.ttr"):
            try:
                out.append(int(p.stem.split("-")[1]))
            except ValueError:
                pass
        return sorted(out)

    def drop(self, seq: int) -> None:
        try:
            (self.root / spool_name(seq)).unlink()
        except FileNotFoundError:
            pass


# ----------------------------------------------------------------------------------------------
# Teacher-side record queue: bounded, claim/ack, resumable
# ----------------------------------------------------------------------------------------------

@dataclass
class _Claim:
    student: str
    t: float


class RecordQueue:
    """Records the teacher produced, waiting for students.

    Students claim the lowest unclaimed sequence number, fetch it and ack it once trained on.
    A claim that is not acked within `claim_ttl` goes back to the pool (a student died or fell
    behind). Without a spool the queue holds at most `capacity` records in memory and the producer
    blocks when it is full: that is the backpressure. With a spool, records live on disk and
    `capacity` bounds only the in-memory copies; `keep_acked` keeps acked records on disk as a
    feature cache. Acked sequence numbers persist in `state_path`, so a restarted teacher skips
    batches a student has already trained on.
    """

    def __init__(self, capacity: int = 16, *, spool: Spool | None = None, keep_acked: bool = False,
                 claim_ttl: float = 900.0, state_path: str | Path | None = None, spool_cap: int = 0):
        self.capacity = max(1, capacity)
        self.spool = spool
        self.keep_acked = keep_acked
        self.claim_ttl = claim_ttl
        self.spool_cap = spool_cap  # max un-acked records on disk (0: unbounded)
        self.state_path = Path(state_path) if state_path else None
        self.mem: dict[int, bytes] = {}
        self.pending: list[int] = []  # produced, not acked, ascending
        self.claims: dict[int, _Claim] = {}
        self.acked: set[int] = set()
        self.produced_through = -1
        self.done = False
        self.cv = threading.Condition()
        self.stats = {"produced": 0, "acked": 0, "bytes_out": 0, "reissued": 0}
        self._load_state()

    # -- persistence
    def _load_state(self) -> None:
        if self.state_path and self.state_path.is_file():
            st = json.loads(self.state_path.read_text())
            self.acked = set(st.get("acked", []))
            lo = st.get("acked_through", -1)
            self._acked_through = lo
        else:
            self._acked_through = -1
        if self.spool is not None:
            for s in self.spool.seqs():
                if not self.is_acked(s):
                    self.pending.append(s)
            self.pending.sort()
            if self.pending:
                self.produced_through = self.pending[-1]

    def is_acked(self, seq: int) -> bool:
        return seq <= self._acked_through or seq in self.acked

    def _compact_acked(self) -> None:
        while (self._acked_through + 1) in self.acked:
            self._acked_through += 1
            self.acked.discard(self._acked_through)

    def _save_state(self) -> None:
        if not self.state_path:
            return
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"acked_through": self._acked_through, "acked": sorted(self.acked)}))
        os.replace(tmp, self.state_path)

    # -- producer
    def room(self) -> bool:
        live = len(self.pending)
        if self.spool is None:
            return live < self.capacity
        return self.spool_cap <= 0 or live < self.spool_cap

    def put(self, seq: int, data: bytes, timeout: float | None = None) -> bool:
        with self.cv:
            t0 = time.monotonic()
            while not self.room():
                left = None if timeout is None else timeout - (time.monotonic() - t0)
                if left is not None and left <= 0:
                    return False
                self.cv.wait(left if left is not None else 1.0)
            if self.spool is not None:
                self.spool.put(seq, data)
                if len(self.mem) < self.capacity:
                    self.mem[seq] = data
            else:
                self.mem[seq] = data
            self.pending.append(seq)
            self.pending.sort()
            self.produced_through = max(self.produced_through, seq)
            self.stats["produced"] += 1
            self.cv.notify_all()
            return True

    def finish(self) -> None:
        with self.cv:
            self.done = True
            self.cv.notify_all()

    # -- consumers
    def _expire(self) -> None:
        now = time.monotonic()
        for s, c in list(self.claims.items()):
            if now - c.t > self.claim_ttl:
                del self.claims[s]
                self.stats["reissued"] += 1

    def claim(self, student: str, wait: float = 20.0) -> int | None:
        """Next unclaimed record for `student`; None after `wait` seconds without one; -1 when the
        teacher is done and nothing is left."""
        with self.cv:
            t0 = time.monotonic()
            while True:
                self._expire()
                for s in self.pending:
                    if s not in self.claims:
                        self.claims[s] = _Claim(student, time.monotonic())
                        return s
                if self.done and not self.pending:
                    return -1
                left = wait - (time.monotonic() - t0)
                if left <= 0:
                    return None
                self.cv.wait(min(left, 1.0))

    def get(self, seq: int) -> bytes | None:
        with self.cv:
            data = self.mem.get(seq)
        if data is None and self.spool is not None:
            data = self.spool.get(seq)
        if data is not None:
            with self.cv:
                self.stats["bytes_out"] += len(data)
                c = self.claims.get(seq)
                if c is not None:
                    c.t = time.monotonic()
        return data

    def ack(self, seq: int) -> None:
        with self.cv:
            if self.is_acked(seq):
                return
            self.acked.add(seq)
            self._compact_acked()
            self.claims.pop(seq, None)
            if seq in self.pending:
                self.pending.remove(seq)
            self.mem.pop(seq, None)
            if self.spool is not None and not self.keep_acked:
                self.spool.drop(seq)
            self.stats["acked"] += 1
            self._save_state()
            self.cv.notify_all()

    def release(self, seq: int) -> None:
        with self.cv:
            self.claims.pop(seq, None)
            self.cv.notify_all()

    def snapshot(self) -> dict[str, Any]:
        with self.cv:
            return {"pending": len(self.pending), "claimed": len(self.claims), "acked_through": self._acked_through,
                    "produced_through": self.produced_through, "done": self.done, **self.stats}


# ----------------------------------------------------------------------------------------------
# HTTP transport (the teacher serves; students pull). Works behind HTTPS port proxies.
# ----------------------------------------------------------------------------------------------

def serve_queue(queue: RecordQueue, host: str, port: int, info: dict[str, Any], frozen_path: str | None,
                token: str = "", extra: dict[str, Any] | None = None) -> Any:
    """Start a threaded HTTP server for `queue`. Endpoints:
      GET  /info                     run description (cfg, codec, frozen sha)
      GET  /frozen                   the target's embedding + lm_head (safetensors), once per student
      POST /claim?student=ID&wait=S  -> {"seq": n} (n = -1: finished, null: nothing yet)
      GET  /rec/N                    record bytes
      POST /ack/N, POST /release/N
      GET  /stats
      GET  <prefix>N                 for each `extra` prefix: fn(N) -> bytes | None (validation records)
    `token`, when set, must arrive as the X-Tether-Token header (keep it in an env var, not argv).
    """
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlparse

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # keep stdout for the worker's own log
            return

        def _auth(self) -> bool:
            if token and self.headers.get("X-Tether-Token", "") != token:
                self._send(403, b"forbidden")
                return False
            return True

        def _send(self, code: int, body: bytes, ctype: str = "application/octet-stream") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, code: int = 200) -> None:
            self._send(code, json.dumps(obj).encode(), "application/json")

        def do_GET(self):
            if not self._auth():
                return
            u = urlparse(self.path)
            if u.path == "/info":
                return self._json(info)
            if u.path == "/stats":
                return self._json(queue.snapshot())
            if u.path == "/frozen":
                if not frozen_path:
                    return self._send(404, b"no frozen weights")
                data = Path(frozen_path).read_bytes()
                return self._send(200, data)
            for pre, fn in (extra or {}).items():
                if u.path.startswith(pre):
                    data = fn(int(u.path[len(pre):]))
                    return self._send(404, b"none") if data is None else self._send(200, data)
            if u.path.startswith("/rec/"):
                data = queue.get(int(u.path.rsplit("/", 1)[1]))
                if data is None:
                    return self._send(404, b"gone")
                return self._send(200, data)
            self._send(404, b"?")

        def do_POST(self):
            if not self._auth():
                return
            u = urlparse(self.path)
            q = parse_qs(u.query)
            n = int(self.headers.get("Content-Length") or 0)
            if n:
                self.rfile.read(n)
            if u.path == "/claim":
                seq = queue.claim(q.get("student", ["?"])[0], float(q.get("wait", ["20"])[0]))
                return self._json({"seq": seq})
            if u.path.startswith("/ack/"):
                queue.ack(int(u.path.rsplit("/", 1)[1]))
                return self._json({"ok": True})
            if u.path.startswith("/release/"):
                queue.release(int(u.path.rsplit("/", 1)[1]))
                return self._json({"ok": True})
            self._send(404, b"?")

    srv = ThreadingHTTPServer((host, port), H)
    srv.daemon_threads = True
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv


class HttpFeed:
    """Student side: `streams` fetcher threads per teacher URL pull records into a bounded queue.

    Each item is (source, seq, meta, tensors). Call `ack(item)` after the optimizer step that used
    it. A record is decoded on the fetcher thread, so the training thread only moves tensors.
    """

    def __init__(self, urls: list[str], *, student: str, streams: int = 4, prefetch: int = 8,
                 token: str = "", timeout: float = 600.0, extra_headers: dict[str, str] | None = None):
        import queue as _q

        self.urls = [u.rstrip("/") for u in urls]
        self.student = student
        self.token = token
        self.timeout = timeout
        self.headers = dict(extra_headers or {})
        if token:
            self.headers["X-Tether-Token"] = token
        self.q: _q.Queue = _q.Queue(maxsize=max(1, prefetch))
        self.finished = {u: False for u in self.urls}
        self.stop = threading.Event()
        self.stats = {"records": 0, "bytes": 0, "fetch_s": 0.0, "decode_s": 0.0, "wait_s": 0.0}
        self.lock = threading.Lock()
        self.transform = None
        self.threads = []
        for u in self.urls:
            for i in range(max(1, streams)):
                th = threading.Thread(target=self._run, args=(u,), daemon=True, name=f"feed-{i}")
                th.start()
                self.threads.append(th)

    def _req(self, method: str, url: str, timeout: float | None = None) -> bytes:
        import urllib.request

        req = urllib.request.Request(url, method=method, headers=self.headers, data=b"" if method == "POST" else None)
        with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
            return r.read()

    def _retry(self, fn, what: str, tries: int = 60):
        for i in range(tries):
            try:
                return fn()
            except Exception as exc:
                if i == tries - 1:
                    raise
                print(f"[feed] {what}: {type(exc).__name__}: {exc}; retry in 30s", flush=True)
                time.sleep(30)
        return None

    def info(self, url: str | None = None) -> dict[str, Any]:
        return self._retry(lambda: json.loads(self._req("GET", (url or self.urls[0]) + "/info", 60)), "info")

    def frozen(self, url: str | None = None) -> bytes:
        return self._retry(lambda: self._req("GET", (url or self.urls[0]) + "/frozen", 3600), "frozen")

    def val_records(self, n: int, url: str | None = None) -> list[tuple[dict[str, Any], dict[str, torch.Tensor]]]:
        return [decode_record(self._req("GET", f"{url or self.urls[0]}/val/{i}", 600)) for i in range(n)]

    def _run(self, url: str) -> None:
        backoff = 1.0
        while not self.stop.is_set():
            try:
                r = json.loads(self._req("POST", f"{url}/claim?student={self.student}&wait=20", 60))
                seq = r.get("seq")
                if seq is None:
                    continue
                if seq == -1:
                    with self.lock:
                        self.finished[url] = True
                    return
                t0 = time.perf_counter()
                data = self._req("GET", f"{url}/rec/{seq}")
                t1 = time.perf_counter()
                meta, tensors = decode_record(data)
                if self.transform is not None:
                    tensors = self.transform(tensors)
                t2 = time.perf_counter()
                with self.lock:
                    self.stats["records"] += 1
                    self.stats["bytes"] += len(data)
                    self.stats["fetch_s"] += t1 - t0
                    self.stats["decode_s"] += t2 - t1
                self.q.put((url, seq, meta, tensors))
                backoff = 1.0
            except Exception as exc:  # network trouble: retry; the claim expires on the teacher  # noqa: BLE001
                if self.stop.is_set():
                    return
                print(f"[feed] {url}: {type(exc).__name__}: {exc}; retry in {backoff:.0f}s", flush=True)
                time.sleep(backoff)
                backoff = min(60.0, backoff * 2)

    def all_finished(self) -> bool:
        with self.lock:
            return all(self.finished.values())

    def __iter__(self) -> Iterator[tuple[str, int, dict[str, Any], dict[str, torch.Tensor]]]:
        import queue as _q

        while True:
            t0 = time.perf_counter()
            try:
                item = self.q.get(timeout=5.0)
            except _q.Empty:
                with self.lock:
                    self.stats["wait_s"] += time.perf_counter() - t0
                if self.all_finished() and self.q.empty():
                    return
                continue
            with self.lock:
                self.stats["wait_s"] += time.perf_counter() - t0
            yield item

    def ack(self, item: tuple) -> None:
        url, seq = item[0], item[1]
        for _ in range(5):
            try:
                self._req("POST", f"{url}/ack/{seq}", 60)
                return
            except Exception as exc:  # noqa: BLE001
                print(f"[feed] ack {seq} failed: {exc}", flush=True)
                time.sleep(2.0)

    def close(self) -> None:
        self.stop.set()


class SpoolFeed:
    """Student side: read records from spool directories (a feature cache), `epochs` times."""

    def __init__(self, dirs: list[str], *, epochs: int = 1, seed: int = 0, shard: tuple[int, int] = (0, 1),
                 prefetch: int = 4):
        import queue as _q

        self.files: list[Path] = []
        for d in dirs:
            self.files.extend(sorted(Path(d).glob("rec-*.ttr")))
        self.files = [f for i, f in enumerate(self.files) if i % shard[1] == shard[0]]
        self.epochs = epochs
        self.seed = seed
        self.transform = None
        self.q: _q.Queue = _q.Queue(maxsize=max(1, prefetch))
        self.stats = {"records": 0, "bytes": 0, "fetch_s": 0.0, "decode_s": 0.0, "wait_s": 0.0}
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self) -> None:
        for ep in range(self.epochs):
            order = list(self.files)
            random.Random(self.seed + ep).shuffle(order)
            for f in order:
                t0 = time.perf_counter()
                data = f.read_bytes()
                t1 = time.perf_counter()
                meta, tensors = decode_record(data)
                if self.transform is not None:  # e.g. the Glimmer-native -> Tether kv rewrite, off the training thread
                    tensors = self.transform(tensors)
                self.stats["records"] += 1
                self.stats["bytes"] += len(data)
                self.stats["fetch_s"] += t1 - t0
                self.stats["decode_s"] += time.perf_counter() - t1
                self.q.put((str(f.parent), int(f.stem.split("-")[1]), meta, tensors))
        self.q.put(None)

    def __iter__(self):
        while True:
            t0 = time.perf_counter()
            item = self.q.get()
            self.stats["wait_s"] += time.perf_counter() - t0
            if item is None:
                return
            yield item

    def ack(self, item: tuple) -> None:
        return

    def close(self) -> None:
        return
