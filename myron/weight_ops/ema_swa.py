"""Async CPU fp32 EMA shadow weights and uniform SWA checkpoint soup."""

from __future__ import annotations

import contextlib
from typing import Iterator, Mapping, Sequence

import torch
import torch.nn as nn
from torch import Tensor


class CpuEmaTracker:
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
        return {"decay": self.decay, "num_updates": self.num_updates, "shadow": self.shadow}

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

    @contextlib.contextmanager
    def swapped_into(self, module: nn.Module) -> Iterator[None]:
        """Temporarily swap EMA shadow weights into trainable parameters on-device and restore bit-exact."""
        if self.num_updates <= 0 or not self.shadow:
            yield
            return
        saved: list[tuple[nn.Parameter, Tensor]] = []
        with torch.no_grad():
            for name, param in module.named_parameters():
                if name in self.shadow:
                    saved.append((param, param.data.detach().clone()))
                    param.data.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for param, orig in saved:
                    param.data.copy_(orig)


@torch.no_grad()
def uniform_swa_soup(
    state_dicts: Sequence[Mapping[str, Tensor]],
    out_dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    """Average K checkpoint state_dicts in fp32 to form a uniform SWA checkpoint soup."""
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
    return result
