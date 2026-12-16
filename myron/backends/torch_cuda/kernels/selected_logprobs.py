"""Selected-token log probabilities and first-index argmax for inference tiles."""

import torch
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _score_part(logits, maxima, sums, first, vocab: tl.constexpr, parts: tl.constexpr, block: tl.constexpr):
        pid = tl.program_id(0)
        row = pid // parts
        cols = (pid % parts) * block + tl.arange(0, block)
        z = tl.load(logits + row * vocab + cols, cols < vocab, other=-float("inf")).to(tl.float32)
        hi = tl.max(z, 0)
        scale = tl.sum(tl.exp(z - hi), 0)
        top = tl.min(tl.where(z == hi, cols, vocab), 0)
        tl.store(maxima + pid, hi)
        tl.store(sums + pid, scale)
        tl.store(first + pid, top)

    @triton.jit
    def _score_finish(
        gold,
        maxima,
        sums,
        first,
        logp,
        best,
        vocab: tl.constexpr,
        parts: tl.constexpr,
        block: tl.constexpr,
    ):
        row = tl.program_id(0)
        j = tl.arange(0, block)
        offset = row * parts + j
        highs = tl.load(maxima + offset, j < parts, other=-float("inf"))
        sums_local = tl.load(sums + offset, j < parts, other=0.0)
        winners = tl.load(first + offset, j < parts, other=vocab)
        hi = tl.max(highs, 0)
        z = tl.sum(sums_local * tl.exp(highs - hi), 0)
        top = tl.min(tl.where(highs == hi, winners, vocab), 0)
        val = tl.load(gold + row).to(tl.float32)
        tl.store(logp + row, (val - hi) - tl.log(z))
        tl.store(best + row, top)


def selected_logprobs(
    logits: torch.Tensor,
    targets: torch.Tensor,
    block: int = 2048,
    *,
    backend: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Get stable FP32 log P(target) and int64 top-1 for each finite logits row.

    Float16, BF16 or FP32 inference with optional Triton. Auto keeps the torch
    implementation for small or unsupported tiles. PyTorch's gather validates
    target indices before either reduction. Missing dependencies never affect
    the portable path. Explicit Triton requests require a supported GPU.
    """
    if backend not in ("auto", "torch", "triton") or type(block) is not int or block not in (1024, 2048, 4096):
        raise ValueError("Unsupported reduction backend or tile size")
    if not (
        logits.ndim == 2
        and logits.shape[1] > 0
        and targets.device == logits.device
        and targets.shape == (len(logits),)
        and targets.dtype == torch.long
        and logits.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and not (logits.requires_grad and torch.is_grad_enabled())
    ):
        raise ValueError("Expected an inference logits matrix and one int64 target per row")
    n, v = logits.shape
    supported = (
        triton is not None
        and logits.is_cuda
        and torch.version.cuda is not None
        and 0 < logits.numel() < 2**31
        and v <= 262144
        and logits.is_contiguous()
        and torch.cuda.get_device_capability(logits.device)[0] >= 8
    )
    if backend == "triton" and not supported:
        raise RuntimeError("Triton selected log probabilities require a supported contiguous CUDA tile")
    if backend == "torch" or (backend == "auto" and (not supported or n < 64 or v < 32768)):
        lp = F.log_softmax(logits, dim=1, dtype=torch.float32).gather(1, targets[:, None])
        return lp.squeeze(1), logits.argmax(-1)
    gold = logits.gather(1, targets[:, None]).reshape(-1)
    parts = triton.cdiv(v, block)
    maxima = torch.empty(n * parts, device=logits.device, dtype=torch.float32)
    sums = torch.empty_like(maxima)
    first = torch.empty(n * parts, device=logits.device, dtype=torch.int32)
    best = torch.empty(n, device=logits.device, dtype=torch.long)
    lp = torch.empty(n, device=logits.device, dtype=torch.float32)
    with torch.cuda.device(logits.device):
        _score_part[(n * parts,)](logits, maxima, sums, first, v, parts, block, num_warps=4)
        _score_finish[(n,)](
            gold,
            maxima,
            sums,
            first,
            lp,
            best,
            v,
            parts,
            triton.next_power_of_2(parts),
            num_warps=1,
        )
    return lp, best
