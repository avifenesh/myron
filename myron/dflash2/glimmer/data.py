"""Preflight Q24 Parquet shards before opening a model or allocating a GPU."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from myron.contracts.arrow import require_pyarrow
from myron.contracts.leak_guard import row_is_held_out
from myron.contracts.library_bridge import training_blocked

RECIPE = {
    "source_model": "meta-models/Muse-Glimmer-1.5-30B",
    "teacher_quant": "oq4e-c435-g64-vl",
    "bits": 4,
    "group_size": 64,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64,
    "sampling_mode": "sample",
    "finish": "stop",
}


def fingerprint(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


@dataclass(slots=True)
class Example:
    key: str
    group: str
    ids: np.ndarray
    p0: int
    domain: str
    effort: str
    turn: int


def _ids(batch, index, part, row, vocab):
    source = batch.column(part + "_ids")[index]
    if not source.is_valid or source.values.null_count:
        raise ValueError(f"missing {part} IDs")
    ids = source.values.to_numpy()
    if (
        ids.dtype.kind not in "iu"
        or not len(ids)
        or ids.min() < 0
        or ids.max() >= vocab
        or len(ids) != row[part + "_tokens"]
        or fingerprint(ids) != row[part + "_sha256"]
    ):
        raise ValueError(f"invalid {part} IDs, length, or SHA-256")
    return ids


def _read(shard, vocab):
    require_pyarrow()
    import pyarrow.parquet as pq

    if training_blocked(shard):
        raise PermissionError(f"protected training shard: {shard}")
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=128):
        fields = [
            k for k in batch.schema.names if k not in ("prompt_ids", "response_ids")
        ]
        for i, row in enumerate(batch.select(fields).to_pylist()):
            if (
                row_is_held_out(row)
                or row.get("train_eligible") is not True
                or row.get("split_reason") != "train"
            ):
                raise PermissionError(f"protected or unclassified row in {shard}")
            wrong = [k for k, v in RECIPE.items() if row.get(k) != v]
            if wrong:
                raise ValueError(f"{shard}: incompatible Q24 archive fields {wrong}")
            if not isinstance(row.get("sha"), str) or not row["sha"].strip():
                raise ValueError("missing conversation ID")
            prompt = _ids(batch, i, "prompt", row, vocab)
            reply = _ids(batch, i, "response", row, vocab)
            if len(prompt) + len(reply) != row["sequence_tokens"]:
                raise ValueError("incorrect sequence length")
            ids = np.concatenate((prompt, reply), dtype=np.int32, casting="unsafe")
            yield row, ids


def strata(row):
    # Align with the three serving comparisons. Count the prompt, not a long
    # answer that happens to carry a short prompt over a context boundary.
    context = "128k+" if row.p0 >= 131072 else "32k+" if row.p0 >= 32768 else "short"
    return (
        "domain/" + row.domain,
        "context/" + context,
        "followup" if row.turn > 0 else "first",
    )


def _diverse_groups(pairs, groups, count, seed):
    """Cover rare domains, long prompts and follow-ups, then sample uniformly.

    This is a diagnostic holdout. Its pooled score is not an estimate of the
    frequency-weighted production mix.
    """
    table = {key: set() for key in groups}
    for row in pairs:
        table[row.group].update(strata(row))
    freq = Counter(k for values in table.values() for k in values)
    order = list(groups)
    random.Random(seed).shuffle(order)
    missing = set(freq)
    held = set()
    while missing and len(held) < count:

        def gain(group):
            new = table[group] & missing
            return len(new), sum(1 / freq[k] for k in sorted(new))

        best = max(order, key=gain)
        held.add(best)
        missing.difference_update(table[best])
    for key in order:
        if len(held) == count:
            break
        held.add(key)
    return held


class Archive:
    """Each pair counts once. Split connected conversations, including shared prompts.

    Read one Arrow batch at a time. Keep the corpus in compact int32 arrays for
    shuffled access (1.84 GB for 459M tokens), never Python token lists or cached taps.
    """

    def __init__(self, path, *, vocab, holdout, seed, diverse=False):
        path = Path(path)
        files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
        if not files:
            raise FileNotFoundError(f"no Q24 Parquet shards under {path}")
        self.seed = seed
        self.counts = Counter()
        representatives = {}
        prompts = {}
        pairs = {}

        def find(group):
            representatives.setdefault(group, group)
            while representatives[group] != group:
                representatives[group] = representatives[representatives[group]]
                group = representatives[group]
            return group

        digest = hashlib.sha256()
        for shard in files:
            for meta, ids in _read(shard, vocab):
                self.counts["read"] += 1
                p = meta["prompt_sha256"]
                g = meta["sha"]
                a = find(g)
                b = find(prompts.setdefault(p, g))
                representatives[max(a, b)] = min(a, b)
                # Bind every row (including duplicate links) to the resume cursor.
                key = p + meta["response_sha256"]
                digest.update(
                    json.dumps(
                        [g, key, meta["domain"], meta["thinking_level"], meta["turn"]],
                        separators=(",", ":"),
                    ).encode()
                    + b"\n"
                )
                if key in pairs:
                    self.counts["duplicates"] += 1
                    continue
                pairs[key] = Example(
                    key,
                    g,
                    ids,
                    meta["prompt_tokens"],
                    meta["domain"],
                    meta["thinking_level"],
                    meta["turn"],
                )
                self.counts["unique_tokens"] += len(ids)
                self.counts["unique_reply_tokens"] += meta["response_tokens"]
                self.counts["previously_unseen"] += int(not meta["used_for_1b"])

        self.digest = digest.hexdigest()
        for row in pairs.values():
            row.group = find(row.group)
        groups = sorted({row.group for row in pairs.values()})
        if not 0 <= holdout < len(groups):
            raise ValueError(
                f"holdout must leave a train group ({len(groups)} available)"
            )
        held = (
            _diverse_groups(pairs.values(), groups, holdout, seed)
            if diverse
            else set(random.Random(seed).sample(groups, holdout))
        )
        self.train = []
        self.held = []
        for row in pairs.values():
            (self.held if row.group in held else self.train).append(row)
        self.counts.update(
            train=len(self.train),
            validation=len(self.held),
            groups=len(groups),
            holdout_groups=len(held),
        )

    def epoch(self, n):
        rows = self.train.copy()
        random.Random(self.seed + n).shuffle(rows)
        return iter(rows)

    def validation(self):
        return iter(self.held)
