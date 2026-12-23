"""Teacher worker: prefill-only target forwards over the corpus, features served to students.

    TETHER_STREAM_TOKEN=... python -m myron.tether.teacher_worker --tether-glimmer --num-draft-layers 13 \
        --model-path models/q24-bf16 --teacher-quantization fp8 --harvest-glob 'corpus/*.jsonl' \
        --batch-size 32 --max-batch-tokens 65536 --anchors-per-seq 512 --region-len 512 \
        --kv-wire fp8 --listen 127.0.0.1:18080 --spool /data/spool/w0

The worker runs the target in vLLM (eager, with the capture hooks of the online trainer), builds
each batch's record (see myron.tether.stream), compresses it on a pool of threads while the GPU runs
the next forward, and keeps it in a claim/ack queue that students pull over HTTP. The queue is
bounded (in memory, or by --spool-cap on disk): when students fall behind, the GPU waits. Acked
records are remembered in the spool's state file, so a restarted worker resumes where the students
are and skips batches they already trained on. With --keep-acked the spool doubles as a feature
cache that `myron tether student --spool DIR` can train on again without a teacher.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue as _queue
import random
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from myron.tether import stream as st


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--harvest-glob", required=True, help="pre-tokenized or turn rows (as myron tether train reads them)")
    ap.add_argument("--cache-dir", default="/data/tmp", help="tokenized-rows cache (shared with the online trainer)")
    ap.add_argument("--max-seq-len", type=int, default=16384)
    ap.add_argument("--val-size", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=32, help="max rows per teacher forward")
    ap.add_argument("--max-batch-tokens", type=int, default=65536, help="padded token budget per forward (rows x longest)")
    ap.add_argument("--anchors-per-seq", type=int, default=512)
    ap.add_argument("--region-len", type=int, default=512, help="contiguous anchor regions (0: scattered anchors as online)")
    ap.add_argument("--tether-glimmer", action="store_true", default=True)
    ap.add_argument("--num-draft-layers", type=int, default=13)
    ap.add_argument("--d-draft", type=int, default=0)
    ap.add_argument("--kv-window-size", type=int, default=0)
    ap.add_argument("--kv-sink-tokens", type=int, default=-1)
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--cpu-offload-gb", type=float, default=0.0)
    ap.add_argument("--teacher-quantization", default="")
    ap.add_argument("--eager-norms", action="store_true")
    ap.add_argument("--kv-wire", choices=("bf16", "fp8"), default="fp8", help="K/V on the wire (fp8: E4M3, one scale per head row)")
    ap.add_argument("--hidden-wire", choices=("bf16", "fp8"), default="bf16")
    ap.add_argument("--codec", default="", help="zstd | zlib | none (default: zstd when installed)")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--encode-threads", type=int, default=6)
    ap.add_argument("--listen", default="127.0.0.1:18080")
    ap.add_argument("--spool", default="", help="spool directory (records on disk; resume state lives here)")
    ap.add_argument("--spool-cap", type=int, default=64, help="max un-acked records on disk before the GPU waits (0: no cap)")
    ap.add_argument("--keep-acked", action="store_true", help="keep acked records: the spool becomes a feature cache")
    ap.add_argument("--queue-capacity", type=int, default=6, help="records held in memory")
    ap.add_argument("--claim-ttl", type=float, default=900.0)
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1, help="teachers sharing one corpus: batch i goes to worker i % n")
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--seq-offset", type=int, default=0,
                    help="first record number of this plan: a new data plan on an existing spool must not reuse numbers")
    ap.add_argument("--follow-glob", default="",
                    help="target-generated rows arriving while the worker runs (jsonl, complete files), e.g. "
                         "'/data/workspace/tether/islands-run2/harvest/*/chunk-*.jsonl'; mixed into the plan as they land")
    ap.add_argument("--follow-every", type=int, default=2, help="one new-rows batch before every N planned records")
    ap.add_argument("--follow-chunk", type=int, default=256, help="rows packed together (fixed, so restarts rebuild the same batches)")
    ap.add_argument("--max-records", type=int, default=0, help="stop after this many records (0: the whole corpus)")
    ap.add_argument("--state-dir", default="", help="where the acked-state lives without a spool")
    ap.add_argument("--packed-glob", default="", help="packed shards (tools/tether/stream_corpus.py), e.g. '/data/corpus/*/train/*.json'")
    ap.add_argument("--island-id", type=int, default=0, help="with --packed-glob: take shards k with k %% island-count == island-id")
    ap.add_argument("--island-count", type=int, default=1)
    ap.add_argument("--glimmer-native", action="store_true",
                    help="also capture the Glimmer-native Tether fields (gn_*: layer-47 hidden, layers 48-51 K/V); "
                         "records stay readable by the baseline student")
    ap.add_argument("--val-glob", default="",
                    help="validation = the held-out split of these rows only (keeps a fixed set when --harvest-glob grows)")
    ap.add_argument("--ext-kv-layers", default="",
                    help="read-set study: 'local,..;global,..' Glimmer layers whose K/V the record carries (ek_* fields)")
    ap.add_argument("--skip-val", action="store_true", help="no validation records (another spool holds them)")
    ap.add_argument("--val-from", default="",
                    help="directory of validation records (rec-*.ttr) to re-capture with the same rows and anchors "
                         "instead of building validation from the corpus split")
    ap.add_argument("--harvest-frac", type=float, default=-1.0,
                    help="share of training tokens from the target-generated harvest rows when mixing with packed rows "
                         "(harvest rows are repeated or subsampled to reach it; -1: use each row once)")
    return ap


def plan_batches(rows: list, args: Any) -> list[list]:
    """Length-sorted chunks packed to the token budget, shuffled; same plan on every restart."""
    from myron.tether.train import pack_token_budget_batches

    out = []
    for ep in range(args.epochs):
        rng = random.Random(args.seed + ep * 7919)
        data = list(rows)
        rng.shuffle(data)
        mega = args.batch_size * 32
        eb = []
        for i in range(0, len(data), mega):
            chunk = sorted(data[i : i + mega], key=lambda x: len(x[0]))
            eb.extend(pack_token_budget_batches(chunk, args.batch_size, args.max_batch_tokens, drop_incomplete_short=False))
        rng.shuffle(eb)
        out.extend(eb)
    return out


class Follower:
    """New target-generated rows (e.g. from a generator box) turned into batches as files land.

    Files are read in sorted order and rows grouped in fixed chunks of `chunk` rows, so a restarted
    worker rebuilds the same batches under the same record numbers (and skips the acked ones).
    """

    def __init__(self, pattern: str, args: Any, seen: set[str]):
        self.pattern = pattern
        self.args = args
        self.seen = seen
        self.files_done: set[str] = set()
        self.pending_rows: list = []
        self.batches: list = []
        self.rows = 0
        self.tokens = 0
        self.lock = threading.Lock()
        self.stop = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _scan(self) -> None:
        import glob as _glob

        from myron.tether.train import (
            pack_token_budget_batches,
            tokenize_conversation_with_assistant_mask,
        )

        for fp in sorted(_glob.glob(self.pattern)):
            if fp in self.files_done:
                continue
            with open(fp, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    rid = r.get("id") or f"{r.get('sha')}:{r.get('turn', 0)}"
                    if rid in self.seen:
                        continue
                    self.seen.add(rid)
                    res = tokenize_conversation_with_assistant_mask(None, r, self.args.max_seq_len)
                    if res is None:
                        continue
                    self.pending_rows.append((res[0], res[1], r.get("domain", "chat")))
            self.files_done.add(fp)
            while len(self.pending_rows) >= self.args.follow_chunk:
                chunk = sorted(self.pending_rows[: self.args.follow_chunk], key=lambda x: len(x[0]))
                del self.pending_rows[: self.args.follow_chunk]
                bs = pack_token_budget_batches(chunk, self.args.batch_size, self.args.max_batch_tokens,
                                               drop_incomplete_short=False)
                with self.lock:
                    self.batches.extend(bs)
                    self.rows += len(chunk)
                    self.tokens += sum(len(x[0]) for x in chunk)

    def _run(self) -> None:
        while not self.stop:
            try:
                self._scan()
            except Exception as exc:  # noqa: BLE001 - a bad file must not stop the worker
                print(f"[teacher] follow: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(30)

    def take(self):
        with self.lock:
            return self.batches.pop(0) if self.batches else None


def mix_rows(harvest: list, ext: list, frac: float, rng: random.Random) -> list:
    """Harvest rows make up `frac` of the tokens (repeated or subsampled); frac < 0 keeps each row once."""
    if frac < 0 or not harvest or not ext:
        return list(harvest) + list(ext)
    ext_tok = sum(len(r[0]) for r in ext)
    h_tok = sum(len(r[0]) for r in harvest)
    want = frac / max(1e-9, 1.0 - frac) * ext_tok
    out = list(ext)
    reps, rest = divmod(want, h_tok)
    for _ in range(int(reps)):
        out.extend(harvest)
    pool = list(harvest)
    rng.shuffle(pool)
    acc = 0
    for r in pool:
        if acc >= rest:
            break
        out.append(r)
        acc += len(r[0])
    return out


def main() -> None:
    args = build_parser().parse_args()
    from myron.tether.model import Qwen4TetherConfig
    from myron.tether.train import (
        TeacherFeatureCapture,
        build_teacher_llm,
        load_training_rows,
    )

    torch.manual_seed(args.seed)
    model_path = args.model_path
    rows4, val = load_training_rows(args, model_path, True)
    if args.val_glob:
        # Validation is the split of --val-glob alone (the fixed 400 rows); every other row trains,
        # including the rows this larger glob's own split would have held out.
        # Rows are matched by conversation sha, not tokens: the same prompts answered by another
        # quant of the target (oq4c vs q24) must not train while their twins validate.
        import glob as _glob
        import hashlib as _hl

        import numpy as _np

        def _key(ids) -> bytes:
            return _hl.md5(_np.asarray(list(ids)[: args.max_seq_len], dtype=_np.int64).tobytes()).digest()

        sha_of: dict[bytes, str] = {}
        for fp in sorted(set(_glob.glob(args.harvest_glob)) | set(_glob.glob(args.val_glob))):
            with open(fp, encoding="utf-8", errors="ignore") as fh_r:
                for line in fh_r:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if "prompt_ids" in r and "response_ids" in r:
                        sha_of[_key(list(r["prompt_ids"]) + list(r["response_ids"]))] = r.get("sha", "")
        _, val_fixed = load_training_rows(argparse.Namespace(**{**vars(args), "harvest_glob": args.val_glob}), model_path, True)
        vshas = {sha_of.get(_key(x[0])) for x in val_fixed} - {None, ""}
        pool = list(rows4) + [(x[0], x[1], x[2], 1) for x in val]
        rows4 = [x for x in pool if sha_of.get(_key(x[0])) not in vshas]
        del sha_of
        print(f"[teacher] validation = split of {args.val_glob} ({len(val_fixed)} rows, {len(vshas)} conversations); "
              f"{len(pool) - len(rows4)} rows of those conversations removed from training; training rows {len(rows4)}", flush=True)
        val = val_fixed
    rows = [(x[0], x[1], x[2]) for x in rows4]
    if args.packed_glob:
        from myron.tether.packed import load_packed_rows

        ext = [(r[0], r[1], r[2]) for r in load_packed_rows(args.packed_glob, island=args.island_id,
                                                              islands=args.island_count, max_len=args.max_seq_len)]
        rows = mix_rows(rows, ext, args.harvest_frac, random.Random(args.seed + 17))
        print(f"[teacher] mixed {len(ext)} packed rows ({sum(len(r[0]) for r in ext):,} tokens) with harvest rows: "
              f"{len(rows)} rows, {sum(len(r[0]) for r in rows):,} tokens", flush=True)
    cfg = Qwen4TetherConfig.glimmer_defaults(
        num_draft_layers=min(args.num_draft_layers, 13),
        kv_window_size=args.kv_window_size if args.kv_window_size > 0 else 1024,
        kv_sink_tokens=args.kv_sink_tokens if args.kv_sink_tokens >= 0 else 16,
        d_draft=args.d_draft or 2048,
    )
    block = cfg.default_block_size
    plan = plan_batches(rows, args)
    mine = [i for i in range(len(plan)) if i % args.num_workers == args.worker_id]
    if args.max_records:
        mine = mine[: args.max_records]
    # Validation exactly as the online trainer builds it: rows sorted by length, 32 scattered anchors per
    # row from Random(12345), bf16 features, so the student's numbers compare with an online run's.
    val_plan = []
    if args.worker_id == 0 and not args.skip_val:
        from myron.tether.train import pack_token_budget_batches

        val_plan = pack_token_budget_batches(sorted(val, key=lambda x: len(x[0])), min(args.batch_size, 8),
                                             args.max_batch_tokens, drop_incomplete_short=False)

    spool = st.Spool(args.spool) if args.spool else None
    state_dir = Path(args.spool or args.state_dir or ".")
    state_dir.mkdir(parents=True, exist_ok=True)
    q = st.RecordQueue(args.queue_capacity, spool=spool, keep_acked=args.keep_acked, claim_ttl=args.claim_ttl,
                       state_path=state_dir / "acked.json", spool_cap=args.spool_cap)

    llm, max_batched = build_teacher_llm(args, model_path, max_num_seqs=max(16, args.batch_size + 2))
    runner = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
    capturer = TeacherFeatureCapture(runner.get_model(), cfg.target_kv_layer_ids, gdn_layer_ids=(), hc_count=1,
                                     max_batched_tokens=max_batched + 1024, hook_via_norm=True)
    capturer.eos_token_id = int(cfg.eos_token_id)
    if args.glimmer_native:
        from myron.tether.glimmer_native import install_native_hooks

        install_native_hooks(capturer)
    ext = None
    if args.ext_kv_layers:
        from myron.tether.glimmer_native import install_kv_hooks

        loc_s, glo_s = args.ext_kv_layers.split(";")
        ext = (tuple(int(x) for x in loc_s.split(",") if x), tuple(int(x) for x in glo_s.split(",") if x))
        install_kv_hooks(capturer, ext[0] + ext[1])

    # The student needs the target's own embedding and head (quantized teachers included): ship them once.
    frozen_path = state_dir / "frozen.safetensors"
    if frozen_path.is_file():
        # A spool resumed by another teacher (say the exact 4-bit one after the FP8 one) must ship the
        # same embedding and head, or the records on disk and the new ones disagree.
        from safetensors.torch import load_file

        old = load_file(str(frozen_path))
        same = (torch.equal(old["embed"], capturer.embed_weight.detach().to(torch.bfloat16).cpu())
                and torch.equal(old["lm_head"], capturer.lm_head_weight.detach().to(torch.bfloat16).cpu()))
        print(f"[teacher] spool frozen weights {'match' if same else 'DIFFER from'} this teacher's embedding/head", flush=True)
        if not same:
            raise SystemExit("this spool belongs to a teacher with another embedding/head: use a new --spool")
        del old
    if not frozen_path.is_file():
        from safetensors.torch import save_file

        save_file({"embed": capturer.embed_weight.detach().to(torch.bfloat16).cpu().contiguous(),
                   "lm_head": capturer.lm_head_weight.detach().to(torch.bfloat16).cpu().contiguous()},
                  str(frozen_path.with_suffix(".part")))
        os.replace(frozen_path.with_suffix(".part"), frozen_path)
    h = hashlib.sha256()
    with open(frozen_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    frozen_sha = h.hexdigest()

    kw = {"num_anchors": args.anchors_per_seq, "block_size": block, "window": cfg.kv_window_size,
          "sink": cfg.kv_sink_tokens, "region_len": args.region_len, "kv_wire": args.kv_wire,
          "hidden_wire": args.hidden_wire, "native": bool(args.glimmer_native), "ext_layers": ext}
    copy_stream = torch.cuda.Stream(device=capturer.embed_weight.device)

    # Validation records: built first and kept apart (worker 0 only).
    val_records: list[bytes] = []
    vrng = random.Random(12345)
    vdir_old = Path(args.spool) / "val" if args.spool else None
    if vdir_old is not None and len(list(vdir_old.glob("rec-*.ttr"))) == len(val_plan) and val_plan:
        val_records = [p.read_bytes() for p in sorted(vdir_old.glob("rec-*.ttr"))]  # same rows, same anchors
        val_plan = []
    if args.val_from:
        val_plan = []
        for bi, vp in enumerate(sorted(Path(args.val_from).glob("rec-*.ttr"))):
            vmeta, vt = st.decode_record(vp.read_bytes())
            lens = [int(x) for x in vt["lengths"].tolist()]
            offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
            anc_all, val_all = vt["anchors"].tolist(), vt["valid"].tolist()
            # One row per forward (and per record): a validation record may hold more tokens than this
            # teacher's batch budget, and the students validate row by row anyway.
            for i in range(len(lens)):
                seqs = [(vt["tokens"][offs[i] : offs[i + 1]].numpy(), None, vmeta["domains"][i])]
                fixed = ([[int(a) for a in anc_all[i]]], [[[bool(v) for v in s] for s in val_all[i]]])
                rec = st.capture_record(llm, capturer, seqs, rng=vrng, copy_stream=copy_stream, fixed_anchors=fixed,
                                        **{**kw, "num_anchors": len(anc_all[i]), "region_len": 0, "kv_wire": "bf16",
                                           "hidden_wire": "bf16", "native_wire": "bf16"})
                t = st.finish_host_copy(rec)
                val_records.append(st.encode_record(t, {"split": "val", "seq": len(val_records), "src": f"{vp.name}:{i}",
                                                        "domains": rec["domains"]}, codec=args.codec, level=args.level))
        print(f"[teacher] re-captured {len(val_records)} validation records from {args.val_from}", flush=True)
    for bi, batch in enumerate(val_plan):
        rec = st.capture_record(llm, capturer, batch, rng=vrng, copy_stream=copy_stream, **{**kw, "num_anchors": 32, "region_len": 0, "kv_wire": "bf16", "hidden_wire": "bf16", "native_wire": "bf16"})
        t = st.finish_host_copy(rec)
        val_records.append(st.encode_record(t, {"split": "val", "seq": bi, "domains": rec["domains"]}, codec=args.codec, level=args.level))
    info = {"format": st.FORMAT, "cfg": cfg.to_dict(), "frozen_sha256": frozen_sha, "worker_id": args.worker_id,
            "num_workers": args.num_workers, "records": len(mine), "val_records": len(val_records),
            "kv_wire": args.kv_wire, "hidden_wire": args.hidden_wire, "codec": args.codec or st.default_codec(),
            "anchors_per_seq": args.anchors_per_seq, "region_len": args.region_len, "model_path": Path(model_path).name,
            "glimmer_native": bool(args.glimmer_native)}
    (state_dir / "info.json").write_text(json.dumps(info, indent=1))
    if spool is not None and val_records:
        vdir = Path(args.spool) / "val"
        vdir.mkdir(exist_ok=True)
        for i, data in enumerate(val_records):
            (vdir / st.spool_name(i)).write_bytes(data)

    host, port = args.listen.rsplit(":", 1)
    token = os.environ.get("TETHER_STREAM_TOKEN", "")
    srv = st.serve_queue(q, host, int(port), info, str(frozen_path), token=token,
                         extra={"/val/": lambda n: val_records[n] if 0 <= n < len(val_records) else None})
    print(f"[teacher] serving {len(mine)} records ({len(val_records)} val) on {args.listen}; "
          f"cfg layers={cfg.target_kv_layer_ids} win={cfg.kv_window_size}+{cfg.kv_sink_tokens} "
          f"anchors={args.anchors_per_seq} region={args.region_len} kv_wire={args.kv_wire} codec={info['codec']}", flush=True)

    enc_q: _queue.Queue = _queue.Queue(maxsize=max(2, args.encode_threads))
    stats = {"tok": 0, "anchors": 0, "raw": 0, "wire": 0, "enc_s": 0.0, "records": 0}
    lock = threading.Lock()

    def encoder() -> None:
        while True:
            item = enc_q.get()
            if item is None:
                return
            seq, rec, meta = item
            t0 = time.perf_counter()
            t = st.finish_host_copy(rec)
            data = st.encode_record(t, meta, codec=args.codec, level=args.level)
            w = st.record_wire_stats(t, data)
            with lock:
                stats["raw"] += w["raw_bytes"]
                stats["wire"] += w["wire_bytes"]
                stats["anchors"] += w["anchors"]
                stats["enc_s"] += time.perf_counter() - t0
                stats["records"] += 1
            q.put(seq, data)

    pool = [threading.Thread(target=encoder, daemon=True) for _ in range(max(1, args.encode_threads))]
    for th in pool:
        th.start()

    follower = None
    follow_n = 0
    follow_base = args.seq_offset + 50_000_000
    if args.follow_glob:
        follower = Follower(args.follow_glob, args, set())
    harvest_unique_tok = sum(len(x[0]) for x in rows4)

    def items():
        nonlocal follow_n
        for k, bi in enumerate(mine):
            if follower is not None and k % max(1, args.follow_every) == 0:
                # One new-rows batch per slot; drain faster when they pile up.
                for _ in range(1 if len(follower.batches) < 8 else 4):
                    fb = follower.take()
                    if fb is None:
                        break
                    yield k, follow_base + follow_n, fb, follow_base + follow_n
                    follow_n += 1
            yield k, bi + args.seq_offset, plan[bi], bi

    t_start = time.perf_counter()
    gpu_s = 0.0
    last = time.perf_counter()
    done_here = 0
    for k, seq, batch, rkey in items():
        if q.is_acked(seq) or seq in q.pending:
            continue
        rng = random.Random(args.seed * 1000003 + rkey)
        t0 = time.perf_counter()
        rec = st.capture_record(llm, capturer, batch, rng=rng, copy_stream=copy_stream, **kw)
        gpu_s += time.perf_counter() - t0
        meta = {"split": "train", "seq": seq, "worker": args.worker_id, "domains": rec["domains"],
                "tokens": rec["total_tokens"]}
        enc_q.put((seq, rec, meta))
        with lock:
            stats["tok"] += rec["total_tokens"]
        done_here += 1
        if time.perf_counter() - last > 30 or k == len(mine) - 1:
            last = time.perf_counter()
            el = last - t_start
            with lock:
                s = dict(stats)
            snap = q.snapshot()
            print(f"[teacher] rec {k + 1}/{len(mine)} tok/s={s['tok'] / el:,.0f} (gpu-only {s['tok'] / max(gpu_s, 1e-6):,.0f}) "
                  f"anchors/s={s['anchors'] / el:,.0f} wire={s['wire'] / max(1, s['tok']):,.0f} B/tok "
                  f"({s['wire'] / max(1, s['anchors']):,.0f} B/anchor, x{s['raw'] / max(1, s['wire']):.2f} codec) "
                  f"out={snap['bytes_out'] / el / 1e6:.1f} MB/s queue={snap['pending']} claimed={snap['claimed']} "
                  f"acked={snap['acked']}" + (f" | new target rows {follower.rows:,} ({follower.tokens:,} tok, "
                                              f"{follow_n} batches); distinct target tokens "
                                              f"{harvest_unique_tok + follower.tokens:,}" if follower else ""), flush=True)
    for _ in pool:
        enc_q.put(None)
    for th in pool:
        th.join()
    q.finish()
    print(f"[teacher] produced all {len(mine)} records; serving until students ack them", flush=True)
    while True:
        snap = q.snapshot()
        if snap["pending"] == 0:
            break
        time.sleep(10)
    print("[teacher] DONE", json.dumps(q.snapshot()), flush=True)
    srv.shutdown()


if __name__ == "__main__":
    main()
