"""Training-time execution plans for padding-independent signature backbones."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class SignatureBatching:
    """Optional backbone-only autocast and bounded right-padding reduction.

    Enable splitting only on independent, padding-invariant encoders. Dropout
    inside a backbone can consume a different RNG sequence after splitting.
    packed_qwen3 uses PyTorch variable-length causal attention on right-padded
    Qwen3Model inputs with no checkpointing or attention dropout.
    A row never moves to another loss, optimizer step, or distributed rank.
    """

    max_chunks: int = 1
    min_rows: int = 4
    alignment: int = 8
    min_saved_fraction: float = 0.15
    backbone_bf16: bool = False
    packed_qwen3: bool = False
    packed_varlen: bool = False

    def __post_init__(self) -> None:
        for key in ("max_chunks", "min_rows", "alignment"):
            n = getattr(self, key)
            if type(n) is not int or n < 1:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.backbone_bf16) is not bool:
            raise ValueError("backbone_bf16 must be a bool")
        if type(self.packed_qwen3) is not bool or (self.packed_qwen3 and self.max_chunks != 1):
            raise ValueError("packed_qwen3 must be boolean and requires max_chunks=1")
        if type(self.packed_varlen) is not bool or (
            self.packed_varlen and (self.max_chunks != 1 or self.packed_qwen3)
        ):
            raise ValueError("packed_varlen must be boolean and requires max_chunks=1 and packed_qwen3=False")
        s = self.min_saved_fraction
        if type(s) not in (float, int) or not 0 <= s < 1 or not math.isfinite(s):
            raise ValueError("min_saved_fraction must lie in [0, 1)")

    def identity(self) -> str:
        base = (
            f"signature-batching-v1/{self.max_chunks}/{self.min_rows}/{self.alignment}/"
            f"{float(self.min_saved_fraction).hex()}/{int(self.backbone_bf16)}/{int(self.packed_qwen3)}"
        )
        return f"{base}/pv1" if self.packed_varlen else base


@dataclass(frozen=True)
class BackboneChunk:
    rows: tuple[int, ...]
    width: int


def plan_signature_chunks(mask: Tensor, policy: SignatureBatching) -> tuple[BackboneChunk, ...]:
    """Find a minimum-padded-token partition of stably length-sorted rows.

    Empty tuple denotes the existing dense path. Fall back for left padding,
    holes, empty rows and nonbinary or otherwise nonstandard masks. A tile
    keeps at least four columns when the dense readout would drop token zero.
    """
    if policy.max_chunks == 1 or mask.ndim != 2:
        return ()
    n, width = mask.shape
    limit = min(policy.max_chunks, n // policy.min_rows)
    if limit < 2 or width <= 4:
        return ()
    # At most one host transfer regardless of the number of rows or chunks.
    m = mask.detach().cpu()
    lengths = (m != 0).sum(dim=1)
    if int(lengths.min()) == 0 or not torch.equal(
        m, torch.arange(width, device="cpu")[None, :] < lengths[:, None]
    ):
        return ()
    sizes = lengths.tolist()
    if min(sizes) == max(sizes):
        return ()
    order = sorted(range(n), key=sizes.__getitem__)
    a = policy.alignment
    ends = [min(width, max(4, ((sizes[i] + a - 1) // a) * a)) for i in order]
    minimum = policy.min_rows
    dense = n * width
    if sum(ends) >= dense or sum(ends) > dense * (1.0 - policy.min_saved_fraction):
        return ()

    # dp[k][b] covers the first b sorted rows with k nonempty chunks.
    inf = dense + 1
    dp = [[inf] * (n + 1) for _ in range(limit + 1)]
    cut = [[-1] * (n + 1) for _ in range(limit + 1)]
    dp[0][0] = 0
    for k in range(1, limit + 1):
        for b in range(k * minimum, n + 1):
            span = ends[b - 1]
            for start in range((k - 1) * minimum, b - minimum + 1):
                cost = dp[k - 1][start] + (b - start) * span
                if cost < dp[k][b]:
                    dp[k][b] = cost
                    cut[k][b] = start
    best = min(range(1, limit + 1), key=lambda k: dp[k][n])
    if best == 1 or dp[best][n] >= dense or dp[best][n] > dense * (1.0 - policy.min_saved_fraction):
        return ()
    chunks = []
    end = n
    for k in range(best, 0, -1):
        start = cut[k][end]
        chunks.append(BackboneChunk(tuple(order[start:end]), ends[end - 1]))
        end = start
    return tuple(reversed(chunks))
