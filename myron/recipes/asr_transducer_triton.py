"""Optional fused row reduction for full-vocabulary transducer training.

Each CUDA program owns one valid alignment position. The wrapper invokes
this eager, first-order kernel only for validated feature and label tiles.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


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
