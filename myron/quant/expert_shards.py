"""Partition one immutable EXL3 layer without changing numerical batch boundaries.

The controller provides the fingerprints of the source, plan, quantized-prefix
calibration and encoder. Workers may change count between retries. They cannot
change the groups of experts that enter one batched factorization together.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from .allocator import k_to_char
from .artifacts import FileIdentities, sha


def _canonical(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _hash(data):
    return hashlib.sha256(_canonical(data)).hexdigest()


def _check(value, message):
    if not value:
        raise ValueError(message)


def _unique(items):
    result = dict(items)
    _check(len(items) == len(result), "duplicate JSON key")
    return result


def _sync(path):
    with path.open("rb") as f:
        os.fsync(f.fileno())


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@dataclass(frozen=True)
class Batch:
    first: int
    end: int
    seed: int

    @property
    def name(self):
        return f"batch-{self.first:06d}-{self.end:06d}"


@dataclass(frozen=True)
class ExpertLayer:
    layer: int
    experts: int
    batch_size: int
    hidden: int
    intermediate: int
    k_gu: float
    k_down: float
    seed: int
    source_sha256: str
    plan_sha256: str
    calibration_sha256: str
    prefix_sha256: str
    encoder_sha256: str

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key.endswith("_sha256"):
                _check(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), f"invalid {key}")
            elif key in ("k_gu", "k_down"):
                k_to_char(value)
            else:
                _check(type(value) is int and value >= 0, f"invalid {key}")
        _check(1 <= self.batch_size <= self.experts, "invalid numerical batch size")
        _check(all(x and x % 128 == 0 for x in (self.hidden, self.intermediate)), "unaligned matrix")
        _check(self.seed + 3 * (self.layer + 1) * self.experts <= 2**64, "seed range")

    def batches(self, part="0/1"):
        """Contiguous ranges of whole numerical batches, in global expert order."""
        _check(isinstance(part, str) and re.fullmatch(r"(0|[1-9]\d*)/[1-9]\d*", part, re.ASCII), "expected P/N")
        rank, workers = map(int, part.split("/"))
        count = (self.experts + self.batch_size - 1) // self.batch_size
        _check(0 <= rank < workers <= count, "invalid part or more workers than batches")
        result = []
        for j in range(rank * count // workers, (rank + 1) * count // workers):
            first = j * self.batch_size
            seed = self.seed + 3 * (self.layer * self.experts + first)
            result.append(Batch(first, min(self.experts, first + self.batch_size), seed))
        return tuple(result)

    def layout(self, batch):
        """The portable layer shard uses global expert indices and w1/w3/w2."""
        result = {}
        for expert in range(batch.first, batch.end):
            for key in ("w1", "w3", "w2"):
                n, m, rate = self.hidden, self.intermediate, self.k_gu
                if key == "w2":
                    n, m, rate = m, n, self.k_down
                prefix = f"experts.{expert}.{key}."
                result[prefix + "trellis"] = "I16", [n // 16, m // 16, int(16 * rate)]
                result[prefix + "suh"] = "F16", [n]
                result[prefix + "svh"] = "F16", [m]
                result[prefix + "mul1"] = "I32", []
        return result


def _layout(path, expected):
    """Verify the exact safetensors index, offsets, scales and MUL1 markers."""
    with path.open("rb") as f:
        prefix = f.read(8)
        n = int.from_bytes(prefix, "little")
        _check(len(prefix) == 8 and 0 < n <= min(100_000_000, 512 * len(expected)), "header length")
        raw = f.read(n)
        _check(len(raw) == n, "truncated header")
        header = json.loads(raw, object_pairs_hook=_unique)
        _check(isinstance(header, dict) and header.keys() == expected.keys(), "incomplete expert tensor set")
        ranges = []
        for key, (dtype, shape) in expected.items():
            info = header[key]
            _check(isinstance(info, dict) and info.get("dtype") == dtype
                   and info.get("shape") == shape and all(type(v) is int for v in info["shape"]),
                   f"bad stored tensor: {key}")
            offsets = info.get("data_offsets")
            _check(isinstance(offsets, list) and len(offsets) == 2
                   and all(type(v) is int for v in offsets), "invalid offsets")
            ranges.append((*offsets, key))
        cursor = 0
        for start, end, key in sorted(ranges):
            dtype, shape = expected[key]
            _check(start == cursor and end - start == math.prod(shape) * (4 if dtype == "I32" else 2),
                   "missing, overlapping or mis-sized payload")
            if dtype != "I16":
                f.seek(8 + n + start)
                data = f.read(end - start)
                _check(len(data) == end - start, "short payload")
                if dtype == "I32":
                    _check(int.from_bytes(data, "little") == 0x83DCD12D, "wrong MUL1 marker")
                else:
                    _check(not any((v & 0x7c) == 0x7c for v in data[1::2]), "nonfinite EXL3 scale")
            cursor = end
        _check(8 + n + cursor == os.fstat(f.fileno()).st_size, "payload length")
    return cursor


@contextmanager
def _exclusive(path):
    with path.open("a+b") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _install(path, data):
    """Publish an immutable, complete small file without replacing another worker's."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".record-", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            try:
                os.link(tmp, path)
            except FileExistsError:
                _check(path.is_file() and not path.is_symlink() and path.read_bytes() == data,
                       f"incompatible or changed {path.name}")
            _sync_dir(path.parent)
        finally:
            tmp.unlink(missing_ok=True)


class LayerStore:
    """One directory per layer. Requires coherent flock, hard links and atomic directory rename."""

    def __init__(self, path, plan: ExpertLayer):
        self.root = Path(path)
        self.root.mkdir(parents=True, exist_ok=True)
        self.plan = plan
        self._config = _canonical({"format": "drinkme-exl3-layer-v1", **asdict(plan)})
        self.identity = hashlib.sha256(self._config).hexdigest()
        self._plan_path = self.root / "layer.json"
        _install(self._plan_path, self._config)

    def _check_plan(self):
        _check(not self._plan_path.is_symlink() and self._plan_path.read_bytes() == self._config, "layer changed")

    def _record(self, path, batch):
        payload = _layout(path, self.plan.layout(batch))
        return dict(layer_sha256=self.identity, **asdict(batch), payload_bytes=payload,
                    file_bytes=path.stat().st_size, sha256=sha(path))

    def _inspect(self, folder, batch, pinned):
        _check(folder.is_dir() and not folder.is_symlink()
               and {p.name for p in folder.iterdir()} == {"packed.safetensors", "receipt.json"},
               f"partial or unexpected batch: {batch.name}")
        path, meta = folder / "packed.safetensors", folder / "receipt.json"
        for p in (path, meta):
            _check(not p.is_symlink() and p.is_file(), "nonregular batch file")
            pinned.pin(p)
        raw = meta.read_bytes()
        record = self._record(path, batch)
        _check(raw == _canonical(record), f"batch digest or provenance mismatch: {batch.name}")
        return record

    def run(self, part, write_batch):
        """Call write_batch(Batch, path) only for absent shards; fail on a damaged commit."""
        self._check_plan()
        events = []
        for batch in self.plan.batches(part):
            folder = self.root / batch.name
            with _exclusive(self.root / f".{batch.name}.lock"):
                pinned = FileIdentities()
                if folder.exists() or folder.is_symlink():
                    record = self._inspect(folder, batch, pinned)
                    pinned.check_unchanged()
                    status = "reused"
                else:
                    _check(not (self.root / "sealed.json").exists(), "sealed layer is missing a batch")
                    temp = Path(tempfile.mkdtemp(dir=self.root, prefix=f".{batch.name}-"))
                    try:
                        path = temp / "packed.safetensors"
                        write_batch(batch, path)
                        _check(path.is_file() and not path.is_symlink()
                               and list(temp.iterdir()) == [path], "invalid batch output")
                        pinned.pin(path)
                        _sync(path)
                        record = self._record(path, batch)
                        meta = temp / "receipt.json"
                        meta.write_bytes(_canonical(record))
                        _sync(meta)
                        _sync_dir(temp)
                        pinned.check_unchanged()
                        self._check_plan()
                        temp.rename(folder)
                        _sync_dir(self.root)
                    finally:
                        if temp.exists():
                            shutil.rmtree(temp)
                    status = "encoded"
                events.append({"status": status, **record})
        self._check_plan()
        return events

    def _verified(self):
        batches = self.plan.batches()
        expected = {b.name for b in batches}
        pinned = FileIdentities()
        pinned.pin(self._plan_path)
        self._check_plan()
        _check({p.name for p in self.root.iterdir() if not p.name.startswith(".")} - {"layer.json", "sealed.json"}
               == expected, "missing or extra expert batches")
        records = [self._inspect(self.root / batch.name, batch, pinned) for batch in batches]
        pinned.check_unchanged()
        manifest = {"layer_sha256": self.identity, "ordered_sha256": _hash(records), "batches": records}
        _install(self.root / "sealed.json", _canonical(manifest))
        pinned.pin(self.root / "sealed.json")
        _check((self.root / "sealed.json").read_bytes() == _canonical(manifest), "seal changed")
        pinned.check_unchanged()
        return manifest, pinned

    def verify(self):
        """Require every numerical batch, and rehash the full layer in global expert order."""
        return self._verified()[0]

    def reload(self, load_batch):
        """Validate *all* shards before handing any to a caller; check again before returning."""
        manifest, pinned = self._verified()
        for batch in self.plan.batches():
            path = self.root / batch.name / "packed.safetensors"
            pinned.check_unchanged()
            load_batch(batch, path)
        pinned.check_unchanged()
        self._check_plan()
        return manifest


def encode_part(store, part, inputs, *, k4_search=None):
    """Encode resident batches from inputs(Batch) using a plan-bound seed and rates.

    The provider supplies one complete numerical batch (including the short
    final batch) and the same frozen calibration prefix for every worker.
    All weights are [batch, out, in]. No automatic batch-size fallback.
    """
    from safetensors.torch import save_file

    from .sauce_encoder import encode_swiglu_expert_batch_sauce

    def write(batch, path):
        data = inputs(batch)
        count = batch.end - batch.first
        plan = store.plan
        h, n = plan.hidden, plan.intermediate
        _check(data["W1"].shape == data["W3"].shape == (count, n, h)
               and data["W2"].shape == (count, h, n), "wrong input batch")
        for key in ("x_routed", "g_routed", "tok_weights"):
            _check((key == "tok_weights" and data[key] is None) or len(data[key]) == count, "wrong routed count")
        result = encode_swiglu_expert_batch_sauce(**data, k_gu=plan.k_gu, k_d=plan.k_down, seed=batch.seed,
                                                  k4_search=k4_search)
        tensors = {f"experts.{i}.{proj}.{k}": v.contiguous().cpu()
                   for i, expert in enumerate(result, batch.first)
                   for proj, params in expert.items() for k, v in params.items()}
        save_file(tensors, str(path))
    return store.run(part, write)
