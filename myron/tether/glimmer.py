"""One-step Glimmer Tether experiments. The linear fit needs only NumPy."""

import argparse
import hashlib
import io
import json
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

MAGIC = b"glimmer-tether/1\n"


def prompts(stream, encode, split, batch, groups, limit):
    """Use only user turns. Group equal token lengths so padding cannot change a capture."""
    seen = set()
    buckets = defaultdict(list)
    ready = []
    for line in stream:
        messages = json.loads(line)["messages"]
        if not messages or messages[0]["role"] != "user":
            continue
        text = messages[0]["content"]
        if not isinstance(text, str) or not text.strip() or len(text) > 2000 or "<|" in text:
            continue
        digest = hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()
        if digest in seen or ("validation" if int(digest[:8], 16) % 5 == 0 else "train") != split:
            continue
        seen.add(digest)
        ids = encode(text)
        if len(ids) > limit or not ids:
            continue
        bucket = buckets[len(ids)]
        bucket.append((digest, ids))
        if len(bucket) == batch:
            ready.append(bucket)
            del buckets[len(ids)]
            if len(ready) == groups:
                return ready
    raise ValueError(f"Only {len(ready)} equal-length groups available for {split}")


def write_batch(stream, data):
    raw = io.BytesIO()
    np.savez(raw, **data)
    stream.write(struct.pack("<Q", raw.tell()))
    stream.write(raw.getbuffer())


def token_digest(group):
    """Separate exact rendered token identity from the normalized text split key."""
    return hashlib.sha256(np.asarray([ids for _, ids in group], dtype="<i4").tobytes()).hexdigest()


def batches(stream, split, *, allow_short=False):
    if stream.readline(128) != MAGIC:
        raise ValueError("Invalid capture format")
    meta = json.loads(stream.readline(8192))
    if meta["split"] != split:
        raise ValueError("Capture split mismatch")
    seen = set()
    for _ in range(meta["groups"]):
        prefix = stream.read(8)
        if not prefix and allow_short:
            return
        if len(prefix) != 8:
            raise ValueError("Truncated capture")
        size = struct.unpack("<Q", prefix)[0]
        if not 0 < size <= 2**30:
            raise ValueError("Invalid capture size")
        payload = stream.read(size)
        if len(payload) != size:
            raise ValueError("Truncated capture")
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            data = dict(archive)
        for digest in data["prompts"].tolist():
            expected = "validation" if int(digest[:8], 16) % 5 == 0 else "train"
            if digest in seen or split != expected:
                raise ValueError("Duplicate or misplaced prompt")
            seen.add(digest)
        lengths = data["lengths"]
        if len(data["prompts"]) != meta["batch"] or lengths.shape != (meta["batch"],):
            raise ValueError("Prompt count mismatch")
        if lengths.dtype.kind not in "iu" or np.any(lengths < 0) or np.any(lengths > meta["steps"]):
            raise ValueError("Invalid continuation lengths")
        if len(data["label"]) != int(lengths.sum()) or data["prev"].shape != data["label"].shape:
            raise ValueError("Inconsistent capture lengths")
        start = 0
        for length in lengths.tolist():
            end = start + length
            if length > 1 and not np.array_equal(data["label"][start:end - 1], data["prev"][start + 1:end]):
                raise ValueError("Misaligned teacher capture")
            start = end
        yield meta, data
    if stream.read(1):
        raise ValueError("Unexpected trailing batch")


def resume(stream, output, meta, groups):
    """Copy complete, verified groups and resume only at a record boundary."""
    offsets = []
    for i, (old, data) in enumerate(batches(stream, meta["split"], allow_short=True)):
        if (old != meta or data["prompts"].tolist() != [digest for digest, _ in groups[i]]
                or str(data.get("token_digest")) != token_digest(groups[i])):
            raise ValueError("Resume source or settings changed")
        write_batch(output, data)
        offsets.append({"prompt_tokens": len(groups[i][0][1]), "rows": len(data["anchor"]),
                        "capped": int((data["lengths"] == meta["steps"]).sum()), "reused": True})
    if not offsets:
        raise ValueError("No completed batches in resume source")
    return offsets


def unpack(bits):
    if bits.dtype != np.uint16:
        raise ValueError("Expected raw BF16 feature words")
    x = (bits.astype(np.uint32) << 16).view(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite captured activation")
    return x


def overlap(ids, probs, other_ids, other_probs):
    """Probability of acceptance under independent proposals with rejection correction."""
    if ids.shape[:-1] != other_ids.shape[:-1]:
        raise ValueError("Mismatched rows")
    for idx, p in ((ids, probs), (other_ids, other_probs)):
        if idx.shape != p.shape or np.any(p < 0) or not np.allclose(p.sum(-1), 1, atol=1e-4):
            raise ValueError("Invalid sparse probabilities")
        if np.any(np.diff(np.sort(idx, axis=-1), axis=-1) == 0):
            raise ValueError("Duplicate support")
    same = ids[..., :, None] == other_ids[..., None, :]
    return np.sum(np.minimum(probs[..., :, None], other_probs[..., None, :]) * same, axis=(-1, -2))


def cycle_screen(stages, batch, reference, candidate, proposal_ms):
    """Sensitivity to cycle cost at fixed overlap, for anchor + one proposal only."""
    estimates = {}
    for row in stages:
        if row["batch"] != batch or row["width"] != 2:
            continue
        cycle, draft = row["total_ms"], row["draft_ms"]
        if not 0 <= draft < cycle or proposal_ms < 0:
            raise ValueError("Invalid stage timing")
        other = cycle - draft
        estimates[row["sample"]] = {
            "break_even_overlap": (1 + reference) * (other + proposal_ms) / cycle - 1,
            "break_even_if_free": (1 + reference) * other / cycle - 1,
            "relative_rate": (1 + candidate) / (1 + reference) * cycle / (other + proposal_ms),
        }
    if not estimates:
        raise ValueError("No one-proposal measurements at the requested batch size")
    return estimates


def copy_bound(ids, probs, draft_ids, draft_probs, anchors, lengths, window=64):
    """Optimistic overlap if any mixture with a recent-token copy proposal were free.

    Outside the copy support the mixture cannot raise q. Inside, credit the entire
    target mass, even if no single mixture weight could achieve it.
    """
    if window < 1 or sum(lengths) != len(anchors) or len(anchors) != len(ids):
        raise ValueError("Invalid copy history")
    seen = np.zeros_like(ids, dtype=bool)
    start = 0
    for length in lengths:
        for i in range(start, start + length):
            recent = anchors[max(start, i - window + 1):i + 1]
            seen[i] = (ids[i, :, None] == recent).any(-1)
        start += length
    q = ((ids[..., None] == draft_ids[:, None]) * draft_probs[:, None]).sum(-1)
    return np.where(seen, probs, np.minimum(probs, q)).sum(-1)


FEATURES = ("prev", "mid", "embed")


def features(data):
    """The only observations available before verifying this anchor."""
    arrays = [unpack(data[key]) for key in FEATURES]
    return np.concatenate([x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) for x in arrays], axis=1)


def fit(records, ridge):
    """Fit the first-slot post-norm readout in FP32, one capture batch at a time."""
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Ridge penalty must be positive")
    gram = cross = metadata = None
    count = 0
    for meta, data in records:
        if meta["split"] != "train":
            raise ValueError("Training data required")
        x, y = features(data), unpack(data["label"])
        if gram is None:
            metadata = meta
            gram = np.zeros((x.shape[1], x.shape[1]), dtype=np.float32)
            cross = np.zeros((x.shape[1], y.shape[1]), dtype=np.float32)
        if meta != metadata or x.shape != (len(y), len(FEATURES) * y.shape[1]):
            raise ValueError("Inconsistent training capture")
        gram += x.T @ x
        cross += x.T @ y
        count += len(x)
    if not count:
        raise ValueError("No teacher states")
    gram.flat[::len(gram) + 1] += ridge * count
    weight = np.linalg.solve(gram, cross)
    if not np.isfinite(weight).all():
        raise ValueError("Non-finite readout")
    return metadata, weight, count


def train(args):
    start = time.monotonic()
    meta, weight, count = fit(batches(sys.stdin.buffer, "train"), args.ridge)
    meta = {**meta, "training_rows": count, "ridge": args.ridge, "features": FEATURES,
            "shape": list(weight.shape), "seconds": round(time.monotonic() - start, 3)}
    with args.out.open("xb") as file:
        np.savez(file, weight=weight.astype(np.float16), metadata=json.dumps(meta))
    args.receipt.write_text(json.dumps(meta, indent=1) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="myron tether glimmer", description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    h = sub.add_parser("harvest", help="Read training JSONL on stdin, write binary teacher batches on stdout")
    h.add_argument("target", type=Path)
    h.add_argument("--draft", type=Path, help="Reference assistant for validation only")
    h.add_argument("--split", choices=["train", "validation"], required=True)
    h.add_argument("--groups", type=int, required=True)
    h.add_argument("--skip-groups", type=int, default=0, help="Skip complete prompt groups before sampling")
    h.add_argument("--batch", type=int, default=3)
    h.add_argument("--steps", type=int, default=128)
    h.add_argument("--max-prompt", type=int, default=384)
    h.add_argument("--seed", type=int, default=20261220)
    h.add_argument("--resume", type=Path, help="Verified partial binary stream ending at a batch boundary")
    h.add_argument("--receipt", type=Path, required=True)
    t = sub.add_parser("fit", help="Fit a one-slot target-state readout on training batches from stdin")
    t.add_argument("--ridge", type=float, default=0.1)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--receipt", type=Path, required=True)
    d = sub.add_parser("distill", help="Fit the one-slot Tether on filtered teacher probabilities using CPU PyTorch")
    d.add_argument("--width", type=int, default=384)
    d.add_argument("--vocab", type=int, default=4096)
    d.add_argument("--epochs", type=int, default=6)
    d.add_argument("--seed", type=int, default=20261220)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--receipt", type=Path, required=True)
    s = sub.add_parser("score", help="Compare the readout to DFlash on validation batches from stdin")
    s.add_argument("target", type=Path)
    s.add_argument("weights", type=Path)
    s.add_argument("--stages", type=Path, help="Engine stage-medians JSON for a one-proposal cost estimate")
    s.add_argument("--receipt", type=Path, required=True)
    w = sub.add_parser("windows", help="Test a frozen assistant with no persistent draft KV")
    w.add_argument("target", type=Path)
    w.add_argument("draft", type=Path)
    w.add_argument("--receipt", type=Path, required=True)
    w.add_argument("--groups", type=int, default=5)
    w.add_argument("--steps", type=int, default=96)
    w.add_argument("--stride", type=int, default=4)
    w.add_argument("--seed", type=int, default=20261220)
    args = parser.parse_args(argv)
    if args.action == "harvest":
        if sys.stdout.isatty():
            parser.error("Redirect the binary capture to a file or pipe")
        if min(args.groups, args.batch, args.steps, args.max_prompt) < 1 or args.skip_groups < 0:
            parser.error("Positive batch sizes and lengths required")
        if (args.split == "validation") != bool(args.draft):
            parser.error("Supply --draft only and always for validation")
        from myron.tether.glimmer_mlx import harvest
        harvest(args)
    elif args.action == "fit":
        train(args)
    elif args.action == "distill":
        if args.vocab < 64 or min(args.epochs, args.width) < 1:
            parser.error("Need at least 64 shortlist entries, a positive width and a positive epoch count")
        from myron.tether.glimmer_distill import distill
        distill(args)
    elif args.action == "windows":
        if min(args.groups, args.steps, args.stride) < 1:
            parser.error("Positive groups, steps and stride required")
        from myron.tether.glimmer_mlx import windows
        windows(args)
    else:
        from myron.tether.glimmer_mlx import score
        score(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
