"""Host and device FP32 moving averages and uniform SWA checkpoint soup."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Mapping, Sequence

import torch
from torch import Tensor, nn

from myron.weight_ops.wise_ft import merge_lora_pairs


class _EmaSwap:
    shadow: dict[str, Tensor]
    num_updates: int

    @contextlib.contextmanager
    def swapped_into(self, module: nn.Module) -> Iterator[None]:
        """Temporarily swap EMA shadow weights into trainable parameters on-device and restore bit-exact."""
        if self.num_updates <= 0 or not self.shadow:
            yield
            return
        saved: list[tuple[nn.Parameter, Tensor]] = []
        try:
            with torch.no_grad():
                for name, param in module.named_parameters():
                    if name in self.shadow:
                        saved.append((param, param.detach().clone()))
                        param.copy_(self.shadow[name])
            yield
        finally:
            with torch.no_grad():
                for param, orig in saved:
                    param.copy_(orig)


class DeviceEmaTracker(_EmaSwap):
    """Dense FP32 EMA on the training device, using a one-based, decaying update weight.

    The first update copies the first optimized weights. Linear warmup weights
    recent iterates more heavily with 2 / (step + 1). Uniform warmup uses 1 / step.
    Both stop at update_floor. Only trainable parameters have
    shadows. They cost four bytes per scalar, plus a temporary copy during validation.
    """

    def __init__(
        self, module: nn.Module, *, update_floor: float, warmup: str = "linear"
    ) -> None:
        self.validate_floor(update_floor)
        self.validate_warmup(warmup)
        self.warmup = warmup
        self.update_floor = float(update_floor)
        self.num_updates = 0
        self.shadow = {
            name: p.detach().to(dtype=torch.float32, copy=True)
            for name, p in module.named_parameters()
            if p.requires_grad
        }
        if not self.shadow:
            raise ValueError("Device EMA needs trainable parameters")

    @staticmethod
    def validate_warmup(warmup: str) -> None:
        if type(warmup) is not str or warmup not in ("linear", "uniform"):
            raise ValueError("Device EMA warmup must be linear or uniform")

    @staticmethod
    def _kind(warmup: str) -> str:
        return "device_lerp_v1" if warmup == "linear" else "device_lerp_uniform_v1"

    @staticmethod
    def validate_floor(floor: float) -> None:
        if type(floor) not in (int, float) or not 0.0 <= floor <= 1.0:
            raise ValueError("Device EMA update floor must be a number in [0, 1]")

    @torch.no_grad()
    def update(self, module: nn.Module) -> None:
        current = {name: p for name, p in module.named_parameters() if p.requires_grad}
        if current.keys() != self.shadow.keys() or any(
            current[name].shape != value.shape or current[name].device != value.device
            for name, value in self.shadow.items()
        ):
            raise ValueError("Trainable parameters changed during device EMA")
        step = self.num_updates + 1
        weight = 1.0 / step if self.warmup == "uniform" else 2.0 / (step + 1)
        torch._foreach_lerp_(
            list(self.shadow.values()),
            [current[name].float() for name in self.shadow],
            max(self.update_floor, weight),
        )
        self.num_updates = step

    def state_dict(self) -> dict[str, object]:
        return {
            "kind": self._kind(self.warmup),
            "update_floor": self.update_floor,
            "num_updates": self.num_updates,
            "shadow": {
                name: v.to(device="cpu", copy=True) for name, v in self.shadow.items()
            },
        }

    @staticmethod
    def validated(
        state: object,
        reference: Mapping[str, Tensor],
        floor: float,
        expected_updates: int | None = None,
        *,
        warmup: str = "linear",
    ) -> tuple[int, dict[str, Tensor]]:
        """Validate on every worker before the runner mutates any model or optimizer."""
        DeviceEmaTracker.validate_warmup(warmup)
        if not isinstance(state, dict) or state.get("kind") != DeviceEmaTracker._kind(warmup):
            raise ValueError("Missing or incompatible device EMA checkpoint")
        if (
            type(state.get("update_floor")) is not float
            or state["update_floor"] != floor
        ):
            raise ValueError("Device EMA update floor changed")
        count = state.get("num_updates")
        if (
            type(count) is not int
            or count < 0
            or (expected_updates is not None and count != expected_updates)
        ):
            raise ValueError("Device EMA count must match completed optimizer steps")
        values = state.get("shadow")
        if not isinstance(values, dict) or values.keys() != reference.keys():
            raise ValueError("Device EMA parameters differ from the model")
        for name, param in reference.items():
            value = values[name]
            if (
                not isinstance(value, Tensor)
                or value.shape != param.shape
                or value.dtype != torch.float32
                or value.layout != torch.strided
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"Invalid device EMA tensor for {name}")
        return count, values

    @torch.no_grad()
    def load_state_dict(
        self, state: object, *, expected_updates: int | None = None
    ) -> None:
        count, values = self.validated(
            state, self.shadow, self.update_floor, expected_updates, warmup=self.warmup
        )
        for name, dest in self.shadow.items():
            dest.copy_(values[name])
        self.num_updates = count


class CpuEmaTracker(_EmaSwap):
    """Maintains fp32 EMA shadow weights on host RAM with zero GPU memory overhead."""

    def __init__(self, module: nn.Module, decay: float = 0.999) -> None:
        if not (0.0 < decay < 1.0):
            raise ValueError("EMA decay must be in (0, 1)")
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: dict[str, Tensor] = {
            name: param.detach().to(device="cpu", dtype=torch.float32).clone()
            for name, param in module.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def reset_shadow(self, module: nn.Module) -> None:
        """Reseed host FP32 shadow weights from current trainable parameters with num_updates=0."""
        self.num_updates = 0
        self.shadow = {
            name: param.detach().to(device="cpu", dtype=torch.float32).clone()
            for name, param in module.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, module: nn.Module) -> None:
        self.num_updates += 1
        # Fast warmup-adjusted decay so zero-initialized LoRA B matrices don't lag early training steps
        eff_decay = min(self.decay, (1.0 + self.num_updates) / (3.0 + self.num_updates))
        one_minus = 1.0 - eff_decay
        for name, param in module.named_parameters():
            if name in self.shadow:
                cpu_p = param.detach().to(device="cpu", dtype=torch.float32)
                self.shadow[name].mul_(eff_decay).add_(cpu_p, alpha=one_minus)

    def state_dict(self) -> dict[str, object]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": self.shadow,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        self.decay = float(state["decay"])  # type: ignore[arg-type]
        self.num_updates = int(state["num_updates"])  # type: ignore[arg-type]
        loaded = state["shadow"]  # type: ignore[assignment]
        self.shadow = {k: v.clone() for k, v in loaded.items()}  # type: ignore[union-attr]

    @torch.no_grad()
    def export_merged_state_dict(
        self, module: nn.Module, target_dtype: torch.dtype | None = None
    ) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {}
        for k, v in module.state_dict().items():
            if k in self.shadow:
                dt = target_dtype if target_dtype is not None else v.dtype
                out[k] = self.shadow[k].to(dtype=dt)
            else:
                out[k] = v.detach().cpu().clone()
        return out


@torch.no_grad()
def uniform_swa_soup(
    state_dicts: Sequence[Mapping[str, Tensor]],
    out_dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    """Average K checkpoint state_dicts in fp32 to form a uniform SWA checkpoint soup.

    LoRA factors average as the updates B @ A they stand for, at the rank of the adapters (see merge_lora_pairs).
    """
    if not state_dicts:
        raise ValueError("state_dicts must be non-empty")
    ref_keys = set(state_dicts[0].keys())
    acc: dict[str, Tensor] = {}
    for idx, sd in enumerate(state_dicts):
        if set(sd.keys()) != ref_keys:
            raise ValueError(f"Checkpoint {idx} keys do not match reference state_dict")
        for k, v in sd.items():
            if v.is_floating_point():
                vf = v.detach().to(device="cpu", dtype=torch.float32)
                if k not in acc:
                    acc[k] = vf.clone()
                else:
                    acc[k].add_(vf)
            elif idx == 0:
                acc[k] = v.detach().cpu().clone()

    inv_k = 1.0 / float(len(state_dicts))
    result: dict[str, Tensor] = {}
    for k, v in acc.items():
        if v.is_floating_point():
            v.mul_(inv_k)
            dt = out_dtype if out_dtype is not None else state_dicts[0][k].dtype
            result[k] = v.to(dtype=dt)
        else:
            result[k] = v
    if len(state_dicts) > 1:
        for k, factor in merge_lora_pairs(state_dicts, lambda _: [inv_k] * len(state_dicts)).items():
            result[k] = factor.to(dtype=result[k].dtype)
    return result
