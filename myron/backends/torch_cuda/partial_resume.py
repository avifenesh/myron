"""Optional Torch restart contract for ordinary, unsharded tensor states.

Only parameters omitted from the checkpoint contribute value bytes to the
identity. Trainable values and persistent buffers must be restored. Recipes
still bind data, transforms, nonpersistent state and model behavior. This
checks consistency of trusted checkpoints, not the origin of serialized data.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn


def _blocks(value: Tensor) -> Iterator[Tensor]:
    """Bound temporary copies, including for non-contiguous accelerator weights."""
    limit = (4 << 20) // value.element_size()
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


def _check_destination(value: Tensor, name: str) -> None:
    # A copy into a broadcast/overlapping destination can fail midway through load.
    span = 1
    for stride, size in sorted(zip(value.stride(), value.shape, strict=True)):
        if size > 1:
            if stride < span:
                raise ValueError(f"Unsupported overlapping checkpoint destination: {name}")
            span += (size - 1) * stride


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
        omitted = False
        fields = {}
        records = []
        canonical: dict[int, str] = {}
        storage: dict[tuple[torch.device, int], tuple[int, bool]] = {}
        for name in sorted(state):
            value = state[name]
            if name in params:
                kind = "trainable" if params[name].requires_grad else "frozen"
                registered = params[name]
            elif name in buffers:
                # Nonpersistent buffers do not have a state_dict entry.
                kind = "buffer"
                registered = buffers[name]
            else:
                raise ValueError(f"Unsupported checkpoint state: {name}")
            _check_tensor(value, name)
            if value is not registered:
                raise ValueError(f"Unsupported state_dict transformation: {name}")
            save = not trainable_only or kind != "frozen"
            leader = canonical.setdefault(id(value), name)
            if value.numel():
                if save:
                    _check_destination(value, name)
                key = (value.device, value.untyped_storage().data_ptr())
                owner, saved = storage.setdefault(key, (id(value), save))
                if saved != save or (save and owner != id(value)):
                    # Distinct views need overlap and load-order semantics.
                    raise ValueError(f"Unsupported shared checkpoint storage: {name}")
            checksum = None
            if save:
                fields[name] = _Field(tuple(value.shape), value.dtype, leader)
            else:
                omitted = True
                if name == leader:
                    checksum = _digest(value, name, checksum=True)
            records.append((name, kind, leader, list(value.shape), str(value.dtype), checksum))
        raw = json.dumps((1, trainable_only, records), separators=(",", ":")).encode()
        return cls(hashlib.sha256(raw).hexdigest(), trainable_only, omitted, fields)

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
