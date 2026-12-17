"""Optional Torch restart contract for ordinary, unsharded tensor states.

Only parameters omitted from the checkpoint contribute value bytes to the
identity. Trainable values and persistent buffers must be restored. Recipes
still bind data, transforms, nonpersistent state and model behavior. This
checks consistency of trusted checkpoints, not the origin of serialized data.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn


_BLOCK_BYTES = 16 << 20


def _blocks(value: Tensor) -> Iterator[Tensor]:
    """Bound temporary copies, including for non-contiguous accelerator weights."""
    limit = _BLOCK_BYTES // value.element_size()
    if value.numel() > limit:
        if value.is_contiguous():
            yield from value.detach().view(-1).split(limit)
        else:
            # Split in logical order so a different physical stride hashes identically.
            axis = next(i for i, size in enumerate(value.shape) if size > 1)
            size = value.size(axis)
            step = max(1, limit // (value.numel() // size))
            for start in range(0, size, step):
                yield from _blocks(value.narrow(axis, start, min(step, size - start)))
    elif value.numel():
        yield value.detach()


def _digest(value: Tensor, name: str, *, checksum: bool) -> str | None:
    digest = hashlib.sha256() if checksum else None
    for block in _blocks(value):
        cpu = block.cpu().resolve_conj().resolve_neg()
        if (cpu.is_floating_point() or cpu.is_complex()) and not torch.isfinite(cpu).all():
            raise ValueError(f"Nonfinite checkpoint tensor: {name}")
        if digest is not None:
            # Avoid a dtype conversion (including bfloat16) and a full bytes copy.
            raw = cpu.contiguous().reshape(-1).unsqueeze(1).view(torch.uint8)
            digest.update(memoryview(raw.numpy()))
    return digest.hexdigest() if digest is not None else None


def _hash_workers() -> int:
    """Threads for per-tensor digests. hashlib and device copies release the GIL."""
    raw = os.environ.get("MYRON_HASH_WORKERS")
    workers = int(raw) if raw else min(8, os.cpu_count() or 1)
    if workers < 1:
        raise ValueError("MYRON_HASH_WORKERS must be at least 1")
    return workers


class _Digests:
    """Run per-tensor digests concurrently. Each value is still one sequential SHA-256 over the
    tensor's bytes in logical order, so identities match the serial path exactly."""

    def __init__(self) -> None:
        workers = _hash_workers()
        self.pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None

    def submit(self, value: Tensor, name: str) -> Future[str | None]:
        if self.pool is None:
            done: Future[str | None] = Future()
            done.set_result(_digest(value, name, checksum=True))
            return done
        return self.pool.submit(_digest, value, name, checksum=True)

    def close(self, *, cancel: bool) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=cancel)


def _quant_state_digest(qs: Any, name: str) -> dict[str, Any]:
    """Bind external quantization metadata (e.g. bitsandbytes NF4/FP4 QuantState + double-quant state2)."""
    absmax = getattr(qs, "absmax", None)
    code = getattr(qs, "code", None)
    if not isinstance(absmax, Tensor):
        raise TypeError(f"Malformed quant_state absmax on checkpoint tensor: {name}")
    payload: dict[str, Any] = {
        "quant_type": str(getattr(qs, "quant_type", "") or ""),
        "blocksize": int(getattr(qs, "blocksize", 0) or 0),
        "shape": [int(d) for d in (getattr(qs, "shape", None) or ())],
        "dtype": str(getattr(qs, "dtype", "") or ""),
        "absmax": _digest(absmax, f"{name}.absmax", checksum=True),
        "code": _digest(code, f"{name}.code", checksum=True) if isinstance(code, Tensor) else None,
    }
    offset = getattr(qs, "offset", None)
    if isinstance(offset, Tensor):
        payload["offset"] = _digest(offset, f"{name}.offset", checksum=True)
    elif offset is not None:
        payload["offset_val"] = float(offset)
    state2 = getattr(qs, "state2", None)
    if state2 is not None:
        payload["state2"] = _quant_state_digest(state2, f"{name}.state2")
    return payload


def _check_tensor(t: Any, name: str) -> None:
    if (
        not isinstance(t, Tensor)
        or torch.nn.parameter.is_lazy(t)
        or t.layout != torch.strided
        or t.is_quantized
        or t.is_meta
        or t.is_nested
    ):
        raise ValueError(f"Expected a materialized strided checkpoint tensor: {name}")


def _byte_span(value: Tensor, name: str, save: bool) -> int:
    """Bound a nonempty tensor, including holes in non-contiguous views."""
    span = 1
    for stride, size in sorted(zip(value.stride(), value.shape, strict=True)):
        if size > 1:
            # A broadcast/overlapping destination can fail midway through load.
            if stride < 0 or (save and stride < span):
                raise ValueError(f"Unsupported overlapping checkpoint destination: {name}")
            span += (size - 1) * stride
    return span * value.element_size()


def _check_ranges(ranges: list[tuple[int, int, bool, str]]) -> None:
    """Every restored tensor must be disjoint from every other logical tensor.

    cuDNN may flatten a whole LSTM into one allocation. Conversely, two
    storage objects can expose intersecting parts of a single host buffer.
    Compare half-open byte addresses on one device, allowing overlap only
    among omitted tensors. Interleaved strided views fail conservatively.
    """
    end = saved_end = 0
    for start, stop, save, name in sorted(ranges):
        if start < (end if save else saved_end):
            raise ValueError(f"Unsupported shared checkpoint storage: {name}")
        end = max(end, stop)
        if save:
            saved_end = stop


@dataclass(frozen=True)
class _Field:
    shape: tuple[int, ...]
    dtype: torch.dtype
    canonical: str


@dataclass(frozen=True)
class PartialResume:
    identity: str
    trainable_only: bool
    partial: bool
    fields: dict[str, _Field]

    @classmethod
    def capture(cls, model: nn.Module, trainable_only: bool) -> PartialResume:
        """Bind tensor roles, ties and the exact contents of the omitted base."""
        if type(trainable_only) is not bool:
            raise ValueError("save_trainable_only must be a bool")
        params = dict(model.named_parameters(remove_duplicate=False))
        buffers = dict(model.named_buffers(remove_duplicate=False))
        state = model.state_dict(keep_vars=True)
        if not params.keys() <= state.keys():
            raise ValueError("Checkpoint must expose all registered parameters")
        quant_owners = {
            f"{p_name}.": p_name
            for p_name, p_val in params.items()
            if not p_val.requires_grad and getattr(p_val, "quant_state", None) is not None
        }
        omitted = False
        fields = {}
        records = []
        canonical: dict[int, str] = {}
        ranges: dict[torch.device, list[tuple[int, int, bool, str]]] = {}
        seen: set[tuple[int, bool]] = set()
        digests = _Digests()
        pending: list[tuple[int, Future[str | None], Any, str]] = []
        try:
            records, omitted = cls._scan(
                state, params, buffers, quant_owners, trainable_only, records, fields,
                canonical, ranges, seen, digests, pending,
            )
            for index, future, qs, name in pending:
                raw_sum = future.result()
                if qs is not None:
                    q_meta = json.dumps(
                        (raw_sum, _quant_state_digest(qs, name)),
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode()
                    checksum = hashlib.sha256(q_meta).hexdigest()
                else:
                    checksum = raw_sum
                records[index] = (*records[index][:-1], checksum)
        except BaseException:
            digests.close(cancel=True)
            raise
        digests.close(cancel=False)
        for group in ranges.values():
            _check_ranges(group)
        raw = json.dumps((1, trainable_only, records), separators=(",", ":")).encode()
        return cls(hashlib.sha256(raw).hexdigest(), trainable_only, omitted, fields)

    @staticmethod
    def _scan(state, params, buffers, quant_owners, trainable_only, records, fields,
              canonical, ranges, seen, digests, pending):
        omitted = False
        for name in sorted(state):
            value = state[name]
            if name in params:
                kind = "trainable" if params[name].requires_grad else "frozen"
                registered = params[name]
            elif name in buffers:
                # Nonpersistent buffers do not have a state_dict entry.
                kind = "buffer"
                registered = buffers[name]
            elif trainable_only and any(name.startswith(pref) for pref in quant_owners):
                _check_tensor(value, name)
                omitted = True
                pending.append((len(records), digests.submit(value, name), None, name))
                records.append((name, "quant_meta", name, list(value.shape), str(value.dtype), None))
                continue
            else:
                raise ValueError(f"Unsupported checkpoint state: {name}")
            _check_tensor(value, name)
            if value is not registered:
                raise ValueError(f"Unsupported state_dict transformation: {name}")
            save = not trainable_only or kind != "frozen"
            leader = canonical.setdefault(id(value), name)
            # Visit tied registrations once per role. A saved alias of an
            # omitted tensor still has to collide with that tensor.
            key = (id(value), save)
            if value.numel() and key not in seen:
                seen.add(key)
                start = value.data_ptr()
                stop = start + _byte_span(value, name, save)
                ranges.setdefault(value.device, []).append((start, stop, save, name))
            checksum = None
            qs = getattr(value, "quant_state", None)
            if save:
                if qs is not None:
                    raise ValueError(
                        f"Quantized parameter with external quant_state cannot be saved as mutable state: {name}"
                    )
                fields[name] = _Field(tuple(value.shape), value.dtype, leader)
            else:
                omitted = True
                if name == leader:
                    pending.append((len(records), digests.submit(value, name), qs, name))
            records.append((name, kind, leader, list(value.shape), str(value.dtype), checksum))
        return records, omitted

    def check_live(self, model: nn.Module) -> None:
        if self.capture(model, self.trainable_only).identity != self.identity:
            raise ValueError("Frozen parameters or checkpoint layout changed during training")

    def validate(self, state: Any, is_partial: Any, *, fingerprint: bool = False) -> str | None:
        """Check the whole saved subset before PyTorch can copy a single weight."""
        if is_partial is not self.partial:
            raise ValueError("Invalid checkpoint is_partial flag")
        if not isinstance(state, dict) or state.keys() != self.fields.keys():
            raise ValueError("Invalid checkpoint model keys")
        tied = {f.canonical for n, f in self.fields.items() if n != f.canonical}
        checksums = {}
        for name, field in self.fields.items():
            tensor = state[name]
            _check_tensor(tensor, name)
            if tensor.shape != field.shape or tensor.dtype != field.dtype:
                raise ValueError(f"Invalid checkpoint tensor shape or dtype: {name}")
            checksum = _digest(tensor, name, checksum=fingerprint or field.canonical in tied)
            if checksums.setdefault(field.canonical, checksum) != checksum:
                raise ValueError(f"Inconsistent tied checkpoint tensors: {name}")

        if fingerprint:
            # The model signature already binds ordered names, aliases, dtypes and shapes.
            return hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()
        return None

    def export(self, model: nn.Module) -> tuple[dict[str, Tensor], bool]:
        self.check_live(model)
        state = model.state_dict()
        saved: dict[str, Tensor] = {}
        for name, field in self.fields.items():
            if field.canonical == name:
                saved[name] = state[name].detach().to(device="cpu", copy=True)
            else:
                saved[name] = saved[field.canonical]
        self.validate(saved, self.partial)
        return saved, self.partial
