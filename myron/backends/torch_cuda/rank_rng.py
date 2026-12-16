"""Checkpoint the default generators on each data-parallel worker.

One CPU or one local CUDA device per worker. Data iterators must have a
deterministic cursor. This does not capture DataLoader workers, private
generators or other devices. As elsewhere in this runner, load only trusted
checkpoints. The digest detects accidental state corruption.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from myron.backends.torch_cuda.dist import DistContext


def _bytes(state: torch.Tensor) -> str:
    return state.numpy().tobytes().hex()


def _generator_state(data: str, device: torch.device) -> torch.Tensor:
    raw = torch.frombuffer(bytearray.fromhex(data), dtype=torch.uint8)
    test = torch.Generator(device=device)
    if raw.shape != test.get_state().shape:
        raise ValueError("Unexpected Torch RNG state size")
    test.set_state(raw)
    return raw


def _capture(device: torch.device) -> dict:
    alg, keys, position, cached, gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [alg, keys.tolist(), position, cached, gaussian],
        "cpu": _bytes(torch.get_rng_state()),
        "cuda": _bytes(torch.cuda.get_rng_state(device))
        if device.type == "cuda"
        else None,
    }


def _validate(state: dict, device: torch.device) -> tuple:
    version, keys, gauss = state["python"]
    if (
        type(version) is not int
        or version != random.Random.VERSION
        or len(keys) != 625
        or (
            gauss is not None and (type(gauss) is not float or not math.isfinite(gauss))
        )
        or not all(type(key) is int and 0 <= key < 2**32 for key in keys)
        or keys[-1] > 624
    ):
        raise ValueError("Invalid Python RNG state")
    python_state = (version, tuple(keys), gauss)
    random.Random(0).setstate(python_state)
    alg, words, pos, flag, cached = state["numpy"]
    if (
        type(pos) is not int
        or type(flag) is not int
        or type(cached) is not float
        or not math.isfinite(cached)
        or alg != "MT19937"
        or len(words) != 624
        or not 0 <= pos <= 624
        or flag not in (0, 1)
        or not all(type(word) is int and 0 <= word < 2**32 for word in words)
    ):
        raise ValueError("Invalid NumPy RNG state")
    numpy_state = (alg, np.asarray(words, dtype=np.uint32), pos, flag, cached)
    np.random.RandomState(0).set_state(numpy_state)
    cpu = _generator_state(state["cpu"], torch.device("cpu"))
    if (state["cuda"] is None) != (device.type == "cpu"):
        raise ValueError("Incompatible CUDA RNG state")
    cuda = _generator_state(state["cuda"], device) if device.type == "cuda" else None
    return python_state, numpy_state, cpu, cuda


def _digest(records: list[bytes]) -> str:
    h = hashlib.sha256()
    for packet in records:
        h.update(len(packet).to_bytes(8, "big"))
        h.update(packet)
    return h.hexdigest()


class RankRng:
    def __init__(self, context: DistContext, signature: str):
        self.context = context
        self.signature = signature
        self.device = context.device
        self.pending: tuple | None = None

    def _identity(self, step: int, cursor: int, rank: int) -> list:
        return [
            1,
            self.signature,
            step,
            cursor,
            self.context.world_size,
            rank,
            self.device.type,
        ]

    def _packet(self, step: int, cursor: int) -> bytes:
        row = {
            "identity": self._identity(step, cursor, self.context.rank),
            "state": _capture(self.device),
        }
        return json.dumps(row, allow_nan=False, separators=(",", ":")).encode()

    def collect(self, step: int, cursor: int) -> dict:
        """Use tensor collectives even for the small variable-size metadata."""
        ctx = self.context
        error = None
        try:
            data = self._packet(step, cursor)
        except Exception as exc:
            if not ctx.is_distributed:
                raise
            error = exc
            data = b""
        records = [data]
        if ctx.is_distributed:
            size = torch.tensor([len(data)], device=self.device)
            sizes = [torch.empty_like(size) for _ in range(ctx.world_size)]
            dist.all_gather(sizes, size)
            lengths = torch.cat(sizes).tolist()
            if not all(lengths):
                raise ValueError("A worker failed to capture its RNG state") from error
            packet = torch.frombuffer(
                bytearray(data.ljust(max(lengths), b"\0")), dtype=torch.uint8
            ).to(self.device)
            buffers = [torch.empty_like(packet) for _ in lengths]
            dist.all_gather(buffers, packet)
            records = [
                buf[:n].cpu().numpy().tobytes()
                for buf, n in zip(buffers, lengths, strict=True)
            ]
            # Reject inconsistent save points on all workers before publication.
            for rank, record in enumerate(records):
                if json.loads(record)["identity"] != self._identity(step, cursor, rank):
                    raise ValueError("Ranks disagree on RNG checkpoint identity")
        return {"records": records, "sha256": _digest(records)}

    def _inspect(self, payload: dict) -> tuple[str, tuple]:
        part = payload["rank_rng"]
        rows = part["records"]
        if (
            type(payload["step"]) is not int
            or type(payload["batches_consumed"]) is not int
            or payload.get("resume_identity") != self.signature
            or type(rows) is not list
            or len(rows) != self.context.world_size
            or _digest(rows) != part["sha256"]
        ):
            raise ValueError("Rank RNG bundle or checkpoint settings changed")
        row = json.loads(rows[self.context.rank])
        if row["identity"] != self._identity(
            payload["step"], payload["batches_consumed"], self.context.rank
        ):
            raise ValueError("Rank RNG identity changed")
        return part["sha256"], _validate(row["state"], self.device)

    def read(self, path: Path) -> dict | None:
        """Agree on a readable, identical RNG bundle before loading any live state."""
        self.pending = None
        payload = state = key = error = None
        try:
            if path.exists():
                payload = torch.load(path, map_location="cpu", weights_only=False)
                key, state = self._inspect(payload)
        except Exception as exc:
            if not self.context.is_distributed:
                raise ValueError("Cannot resume rank RNG from checkpoint") from exc
            error = exc
        if self.context.is_distributed:
            expected = self.context.broadcast_object(key)
            mismatch = error is not None or key != expected
            if self.context.all_reduce_scalar(float(mismatch), self.device):
                raise ValueError(
                    "Ranks disagree or cannot resume rank RNG from checkpoint"
                ) from error
        self.pending = state
        return payload

    def restore(self) -> None:
        if self.pending is None:
            return
        python_state, numpy_state, cpu, cuda = self.pending
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state(cuda, self.device)
        self.pending = None
