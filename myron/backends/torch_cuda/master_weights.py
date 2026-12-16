"""Explicit FP32 optimizer weights for dense, eager BF16 training."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor, nn


def _check_finite(tensors: list[Tensor]) -> None:
    if not torch.stack(
        [torch.isfinite(x.detach().bfloat16()).all() for x in tensors]
    ).all():
        raise ValueError("trainable weights must be finite in both FP32 and BF16")


def _check_mode(module: nn.Module) -> None:
    if getattr(module, "is_gradient_checkpointing", False):
        raise ValueError("place the activation checkpoint around the whole wrapper")


class Fp32Master(nn.Module):
    """Promote a fresh module's trainables in place and compute with BF16 views.

    Wrap *before* building an optimizer. The runner sees ordinary FP32 parameters,
    gradients and moments. Put all branches that should share rounded gradients
    in one forward. Each call casts each distinct trainable once. Supply the
    inputs, buffers and frozen weights in the compute dtypes the module expects.

    Use as the top-level training module. Runner checkpoints retain FP32 state
    with the ``module.`` prefix. For inference use compute_state_dict() on the
    restored wrapper. A partial checkpoint needs the same frozen base.

    Single-device eager execution only. As with torch.func.functional_call,
    do not mutate parameters in forward, access the module concurrently, or
    recompute inner blocks after the temporary parameter scope exits. Place any
    activation checkpoint around the wrapper. Standard train/eval behavior
    applies. No changes to optimizer, schedule, loss or autocast policy.
    """

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        _check_mode(module)
        if any(nn.utils.parametrize.is_parametrized(m) for m in module.modules()):
            raise ValueError("parametrized modules are unsupported")
        if torch.__future__.get_overwrite_module_params_on_conversion():
            raise ValueError("parameter conversion must preserve identity")
        unique = {
            id(p): name for name, p in module.named_parameters() if p.requires_grad
        }
        if not unique:
            raise ValueError("expected at least one trainable parameter")
        self._names = tuple(unique.values())
        self._aliases = {
            name: unique[id(p)]
            for name, p in module.named_parameters(remove_duplicate=False)
            if p.requires_grad
        }
        params = [p for p in module.parameters() if p.requires_grad]
        if any(
            type(p) is not nn.Parameter
            or p.layout != torch.strided
            or p.dtype not in (torch.float32, torch.bfloat16)
            for p in params
        ):
            raise TypeError("expected ordinary dense FP32 or BF16 trainables")
        if any(p.grad is not None for p in params):
            raise ValueError("wrap before accumulating gradients")
        if len({p.device for p in params}) != 1 or params[0].device.type not in (
            "cuda",
            "cpu",
        ):
            raise ValueError("use trainables on one CPU or CUDA device")
        # A tied parameter is one object. Two views into a storage are different:
        # converting one of them would silently untie the views.
        seen: dict[tuple[torch.device, int], bool] = {}
        for t in (*module.parameters(), *module.buffers()):
            if not t.numel() or t.layout != torch.strided or t.device.type == "meta":
                continue
            key = (t.device, t.untyped_storage().data_ptr())
            train = id(t) in unique
            if key in seen and (train or seen[key]):
                raise ValueError("multiple tensors sharing trainable storage")
            seen[key] = train
        _check_finite(params)
        # Module.float preserves the Parameters and converts only this selection.
        nn.ParameterList(params).float()
        self.module = module
        self.training = module.training
        self._masters()

    def _masters(self) -> dict[str, nn.Parameter]:
        current = {k: p for k, p in self.module.named_parameters() if p.requires_grad}
        if tuple(current) != self._names:
            raise ValueError("trainable parameter names or order changed")
        if any(p.dtype != torch.float32 for p in current.values()):
            raise ValueError("masters must stay FP32")
        tied = {id(p): name for name, p in current.items()}
        if self._aliases != {
            name: tied[id(p)]
            for name, p in self.module.named_parameters(remove_duplicate=False)
            if p.requires_grad
        }:
            raise ValueError("trainable alias structure changed")
        return current

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        _check_mode(self.module)
        cast = {id(p): p.bfloat16() for p in self._masters().values()}
        # Explicitly reuse the cast at every tied slot. Asking functional_call to
        # expand *paths* can swap one physical slot twice for a reused submodule
        # and leave a cast installed after return, including on an exception.
        slots = {}
        for prefix, layer in self.module.named_modules():
            for name, param in layer.named_parameters(
                recurse=False, remove_duplicate=False
            ):
                if param.requires_grad:
                    key = f"{prefix}.{name}" if prefix else name
                    slots[key] = cast[id(param)]
        return torch.func.functional_call(
            self.module, slots, args, kwargs, tie_weights=False
        )

    @torch.no_grad()
    def compute_state_dict(self, *, trainable_only: bool = False) -> dict[str, Tensor]:
        """Export detached CPU data with original names. Include all tied keys."""
        _check_finite(list(self._masters().values()))
        out = {}
        for name, value in self.module.state_dict().items():
            if name in self._aliases:
                out[name] = value.to(device="cpu", dtype=torch.bfloat16, copy=True)
            elif not trainable_only:
                out[name] = value.cpu().clone()
        return out

    def load_state_dict(
        self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False
    ) -> Any:
        """Reject incomplete masters, cast exports and inconsistent aliases before copying."""
        if assign:
            raise ValueError(
                "assign=True may break tied parameters and optimizer references"
            )
        expected = self.state_dict()
        present = set(state_dict)
        required = {"module." + name for name in self._masters()}
        if not required <= present <= set(expected) or (
            strict and present != set(expected)
        ):
            raise ValueError("expected a complete set of trainable FP32 masters")
        for key, value in state_dict.items():
            ref = expected[key]
            if not isinstance(value, Tensor) or (ref.dtype, ref.shape) != (
                value.dtype,
                value.shape,
            ):
                raise ValueError(f"wrong checkpoint shape or dtype for {key}")
        for alias, name in self._aliases.items():
            key = "module." + alias
            if (
                alias != name
                and key in state_dict
                and not torch.equal(state_dict[key], state_dict["module." + name])
            ):
                raise ValueError("inconsistent checkpoint values for tied parameters")
        _check_finite([state_dict[key] for key in required])
        return super().load_state_dict(state_dict, strict=strict)
