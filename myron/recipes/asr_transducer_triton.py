"""Optional CUDA reductions for full-vocabulary transducer training.

The row reduction uses one program per valid position. The optional path
reduction uses one per utterance. Both support first-order differentiation.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice


@triton.jit
def _forward(X, Labels, Edge, Stats, blank, V: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    start = X + row * V
    label = tl.load(Labels + row)
    values = tl.load(start + col, col < V, other=-float("inf")).to(tl.float32)
    maximum = tl.max(values, axis=0)
    total = tl.sum(tl.exp(values - maximum), axis=0)
    log_total = tl.log(total)
    first = tl.load(start + blank).to(tl.float32)
    second = tl.load(start + label, (label >= 0) & (label < V), other=float("nan")).to(
        tl.float32
    )
    tl.store(Edge + 2 * row, (first - maximum) - log_total)
    tl.store(Edge + 2 * row + 1, (second - maximum) - log_total)
    tl.store(Stats + 2 * row, maximum)
    tl.store(Stats + 2 * row + 1, 1.0 / total)


@triton.jit
def _backward(X, Labels, Stats, Grad, Out, blank, V: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    idx = row * V + col
    x = tl.load(X + idx, col < V, other=-float("inf")).to(tl.float32)
    label = tl.load(Labels + row)
    maximum = tl.load(Stats + 2 * row)
    inverse = tl.load(Stats + 2 * row + 1)
    a = tl.load(Grad + 2 * row)
    b = tl.load(Grad + 2 * row + 1)
    # Both edges can be the same symbol at a terminal prefix.
    direct = tl.where(col == blank, a, 0.0) + tl.where(col == label, b, 0.0)
    dx = direct - (a + b) * inverse * tl.exp(x - maximum)
    tl.store(Out + idx, dx, col < V)


class _Transitions(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, labels, blank):
        rows, vocab = logits.shape
        block = max(32, triton.next_power_of_2(vocab))
        warps = 8 if block >= 8192 else 4
        edges = logits.new_empty((rows, 2), dtype=torch.float32)
        stats = torch.empty_like(edges)
        with torch.cuda.device(logits.device):
            _forward[(rows,)](
                logits, labels, edges, stats, blank, vocab, block, num_warps=warps
            )
        ctx.save_for_backward(logits, labels, stats)
        ctx.launch = (blank, vocab, block, warps)
        return edges

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        logits, labels, stats = ctx.saved_tensors
        blank, vocab, block, warps = ctx.launch
        dx = torch.empty_like(logits)
        with torch.cuda.device(logits.device):
            _backward[(logits.size(0),)](
                logits,
                labels,
                stats,
                grad.contiguous(),
                dx,
                blank,
                vocab,
                block,
                num_warps=warps,
            )
        return dx, None, None


def transitions(logits: torch.Tensor, labels: torch.Tensor, blank: int) -> torch.Tensor:
    """Return normalized blank and target log probabilities for a CUDA tile."""
    if (
        logits.ndim != 2
        or not logits.is_cuda
        or logits.layout != torch.strided
        or not 2 <= logits.size(1) <= 16_384
        or not 0 < logits.numel() < 2**31
        or labels.device != logits.device
        or labels.dtype not in (torch.int32, torch.int64)
        or labels.layout != torch.strided
        or labels.shape != (logits.size(0),)
        or type(blank) is not int
        or not 0 <= blank < logits.size(1)
    ):
        raise ValueError(
            "Expected CUDA rows, one integer target per row and a valid blank"
        )
    if logits.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("Triton transitions require FP16, BF16 or FP32 logits")
    return _Transitions.apply(logits.contiguous(), labels.contiguous(), blank)


@triton.jit
def _align_forward(Edges, Rank, Meta, Loss, Delta, BLOCK: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    start = tl.load(Meta + b * 3)
    frames = tl.load(Meta + b * 3 + 1)
    prefixes = tl.load(Meta + b * 3 + 2)
    u = tl.arange(0, BLOCK)
    left = (u - 1) & (BLOCK - 1)
    blank = tl.full((BLOCK,), -float("inf"), tl.float64)
    label = tl.full((BLOCK,), -float("inf"), tl.float64)
    # Each iteration reads only the preceding diagonal held by this program.
    for d in tl.range(0, frames + prefixes - 1, num_stages=1):
        t = d - u
        active = (t >= 0) & (t < frames) & (u < prefixes)
        i = tl.load(Rank + start + t * prefixes + u, active, other=0)
        a = blank
        c = tl.gather(label, left, axis=0)
        delta = c - a
        both = (t > 0) & (u > 0)
        score = tl.maximum(a, c) + libdevice.log1p(libdevice.exp(-tl.abs(delta)))
        score = tl.where((a == c) & (tl.abs(a) == float("inf")), a, score)
        # The upper and left boundaries have a single predecessor.
        score = tl.where(both, score, tl.where(t > 0, a, tl.where(u > 0, c, 0.0)))
        tl.store(Delta + i, tl.where(both, delta, 0.0), active)
        blank = score + tl.load(Edges + i * 2, active, other=0.0).to(tl.float64)
        label = score + tl.load(Edges + i * 2 + 1, active, other=0.0).to(tl.float64)
    final = tl.sum(tl.where(u == prefixes - 1, blank, 0.0), axis=0)
    tl.store(Loss + b, -final)


@triton.jit
def _align_backward(Delta, Rank, Meta, Grad, Out, BLOCK: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    start = tl.load(Meta + b * 3)
    frames = tl.load(Meta + b * 3 + 1)
    prefixes = tl.load(Meta + b * 3 + 2)
    seed = -tl.load(Grad + b).to(tl.float64)
    u = tl.arange(0, BLOCK)
    right = (u + 1) & (BLOCK - 1)
    blank = tl.full((BLOCK,), 0.0, tl.float64)
    label = tl.full((BLOCK,), 0.0, tl.float64)
    for k in tl.range(0, frames + prefixes - 1, num_stages=1):
        t = frames + prefixes - 2 - k - u
        active = (t >= 0) & (t < frames) & (u < prefixes)
        i = tl.load(Rank + start + t * prefixes + u, active, other=0)
        delta = tl.load(Delta + i, active, other=0.0)
        # Only the mandatory terminal blank exits the last diagonal.
        a = tl.where(t == frames - 1, tl.where(u == prefixes - 1, seed, 0.0), blank)
        c = tl.where(u + 1 < prefixes, tl.gather(label, right, axis=0), 0.0)
        tl.store(Out + 2 * i, a, active)
        tl.store(Out + 2 * i + 1, c, active)
        total = a + c
        # Differentiate both inputs of logaddexp directly in FP64 to
        # preserve tiny contributions when the path scores differ greatly.
        blank = tl.where(u > 0, total / (1.0 + libdevice.exp(delta)), total)
        label = tl.where(t > 0, total / (1.0 + libdevice.exp(-delta)), total)


class _Wavefront(torch.autograd.Function):
    """First-order path sum over a validated, internally built permutation."""

    @staticmethod
    def forward(ctx, edges, rank, metadata, prefixes):
        count = metadata.shape[0]
        loss = edges.new_empty((count,))
        delta = edges.new_empty((edges.shape[0],), dtype=torch.float64)
        block = max(32, triton.next_power_of_2(prefixes))
        warps = 1 if block <= 64 else 4
        with torch.cuda.device(edges.device):
            _align_forward[(count,)](
                edges, rank, metadata, loss, delta, block, num_warps=warps
            )
        ctx.save_for_backward(delta, rank, metadata)
        ctx.launch = block, warps
        return loss

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        delta, rank, metadata = ctx.saved_tensors
        block, warps = ctx.launch
        dx = grad.new_empty((delta.shape[0], 2))
        with torch.cuda.device(grad.device):
            _align_backward[(metadata.shape[0],)](
                delta, rank, metadata, grad.contiguous(), dx, block, num_warps=warps
            )
        return dx, None, None, None
