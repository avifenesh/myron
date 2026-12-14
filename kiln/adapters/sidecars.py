"""Zero-initialized gated DeltaSidecar adapter guaranteeing exact 0.0 step-0 residual."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class DeltaSidecar(nn.Module):
    """Stateful / token-gated bottleneck sidecar with exact zero-init output projection & gate."""

    def __init__(self, hidden_size: int, bottleneck: int = 64) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.bottleneck = bottleneck
        self.adapter_enabled = True

        # fp32 master parameters so tiny early gradient steps never underflow
        self.down = nn.Linear(hidden_size, bottleneck, bias=False, dtype=torch.float32)
        self.decay_proj = nn.Linear(hidden_size, bottleneck, bias=True, dtype=torch.float32)
        self.gate_proj = nn.Linear(hidden_size, bottleneck, bias=False, dtype=torch.float32)
        self.up = nn.Linear(bottleneck, hidden_size, bias=False, dtype=torch.float32)

        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.decay_proj.weight, a=math.sqrt(5))
        nn.init.constant_(self.decay_proj.bias, 1.5)  # ~0.82 initial retention
        nn.init.kaiming_uniform_(self.gate_proj.weight, a=math.sqrt(5))
        # Exact zero-init output projection guarantees step-0 parity == frozen base model identically
        nn.init.zeros_(self.up.weight)

    def forward(self, x: Tensor, init_state: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Accepts x of shape [B, T, D]; returns (x + sidecar_delta, final_state [B, R])."""
        bsz, seq_len, _ = x.shape
        st = (
            torch.zeros((bsz, self.bottleneck), device=x.device, dtype=torch.float32)
            if init_state is None
            else init_state.float()
        )
        if not self.adapter_enabled:
            return x, st

        xf = x.float()
        u = F.silu(self.down(xf))  # [B, T, R]
        decay = torch.sigmoid(self.decay_proj(xf))  # [B, T, R] in (0, 1)
        gate = torch.tanh(self.gate_proj(xf))  # [B, T, R]

        states = []
        for t in range(seq_len):
            st = decay[:, t] * st + (1.0 - decay[:, t]) * u[:, t]
            states.append(st * gate[:, t])
        h_seq = torch.stack(states, dim=1)  # [B, T, R]
        delta = self.up(h_seq).to(x.dtype)
        return x + delta, st
