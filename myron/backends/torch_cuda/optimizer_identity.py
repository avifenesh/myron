"""Structural checks for positional PyTorch optimizer state.

A trusted checkpoint is required. This contract binds an optimizer to its
model's named parameters and static group options. It does not checksum
parameter values or moment tensors. The runner sets the current lr anew at
every update; lr_mult is part of the contract.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import torch
from torch import nn


def _option(x: Any) -> Any:
    """Canonical typed containers, without falling back to repr or tensor I/O."""
    if x is None or type(x) in (str, bool, int):
        return x
    if type(x) is float and math.isfinite(x):
        return x
    if type(x) in (list, tuple):
        return (type(x).__name__, [_option(v) for v in x])
    if type(x) is dict and all(type(k) is str for k in x):
        return ("dict", [(k, _option(x[k])) for k in sorted(x)])
    raise ValueError(
        "Strict optimizer options must be finite Python scalars or containers with string keys"
    )


def _options(group: dict[str, Any]) -> Any:
    for name in ("lr", "lr_mult"):
        value = group.get(name, 1.0 if name == "lr_mult" else None)
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(
                f"Strict optimizer group needs a finite nonnegative {name}"
            )
    return _option({k: v for k, v in group.items() if k not in ("params", "lr")})


def _encode(data: Any) -> bytes:
    return json.dumps(data, separators=(",", ":"), allow_nan=False).encode()


def optimizer_identity(model: nn.Module, optimizer: torch.optim.Optimizer) -> str:
    """Bind each group position to the live model, independent of device ordinal."""
    indices: dict[int, int] = {}
    aliases: list[list[str]] = []
    metadata = []
    for name, param in model.named_parameters(remove_duplicate=False):
        key = id(param)
        if key not in indices:
            indices[key] = len(metadata)
            aliases.append([])
            metadata.append((list(param.shape), str(param.dtype), param.requires_grad))
        aliases[indices[key]].append(name)

    groups = []
    used: set[int] = set()
    for group in optimizer.param_groups:
        names = group.get("param_names")
        if "param_names" in group and (
            type(names) not in (tuple, list) or len(names) != len(group["params"])
        ):
            raise ValueError("Strict optimizer param_names must align with parameters")
        members = []
        for pos, param in enumerate(group["params"]):
            key = id(param)
            if key not in indices or key in used:
                raise ValueError(
                    "Strict optimizer needs distinct parameters owned by the model"
                )
            used.add(key)
            idx = indices[key]
            if names is not None and (
                type(names[pos]) is not str or names[pos] not in aliases[idx]
            ):
                raise ValueError(
                    "Strict optimizer param_names differ from the live model"
                )
            members.append(idx)
        groups.append((members, _options(group)))
    cls = type(optimizer)
    contract = (1, cls.__module__, cls.__qualname__, metadata, aliases, groups)
    return hashlib.sha256(_encode(contract)).hexdigest()


def verify_optimizer_state(
    expected: str, model: nn.Module, optimizer: torch.optim.Optimizer, saved: Any
) -> None:
    """Check the packed group IDs and options before any state is restored.

    Only ordinary unsharded state_dict layouts are supported. Unused parameters
    may have no moments yet. Packed IDs start at zero in group order.
    """
    if optimizer_identity(model, optimizer) != expected:
        raise ValueError("Strict optimizer identity changed during training")
    if (
        not isinstance(saved, dict)
        or set(saved) != {"param_groups", "state"}
        or not isinstance(saved["state"], dict)
    ):
        raise ValueError("Invalid optimizer state dictionary")
    groups = saved.get("param_groups")
    if type(groups) is not list or len(groups) != len(optimizer.param_groups):
        raise ValueError("Invalid optimizer parameter group count")
    index = 0
    for packed, live in zip(groups, optimizer.param_groups, strict=True):
        if not isinstance(packed, dict) or type(packed.get("params")) is not list:
            raise ValueError("Invalid optimizer parameter group")
        ids = packed["params"]
        if len(ids) != len(live["params"]) or any(
            type(k) is not int or k != j for j, k in enumerate(ids, index)
        ):
            raise ValueError("Invalid optimizer parameter order")
        index += len(ids)
        if _encode(_options(packed)) != _encode(_options(live)):
            raise ValueError(
                "Saved optimizer group options differ from the current optimizer"
            )
    if any(type(k) is not int or not 0 <= k < index for k in saved["state"]):
        raise ValueError("Invalid optimizer state parameter ID")
