"""Group-affine quantization, unpack and transposable CUDA products."""

import torch
import triton
import triton.language as tl


@triton.jit
def _encode(X, W, Grid, G: tl.constexpr, BITS: tl.constexpr, ROWS: tl.constexpr, REFIT: tl.constexpr):
    # One stored pair of FP16 coefficients per group. Evaluate candidates after
    # *both* grid storage and BF16 reconstruction; the nearest grid can change.
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    pos = row[:, None] * G + tl.arange(0, G)[None, :]
    x = tl.load(X + pos).to(tl.float32)
    steps: tl.constexpr = (1 << BITS) - 1
    low = tl.min(x, 1)
    scale = (tl.max(x, 1) - low) / steps
    best_err = tl.full((ROWS,), float("inf"), tl.float32)
    best_step = tl.full((ROWS,), 0, tl.float32)
    best_bias = tl.full((ROWS,), 0, tl.float32)
    code = tl.full((ROWS, G), 0, tl.int32)
    for _ in tl.static_range(1 + REFIT):
        bias = low.to(tl.float16).to(tl.float32)
        step = tl.maximum(scale, 5.960464477539063e-8).to(tl.float16).to(tl.float32)
        q = tl.minimum(tl.maximum((x - bias[:, None]) / step[:, None] + 0.5, 0.), steps).to(tl.int32)
        decoded = (q * step[:, None] + bias[:, None]).to(tl.bfloat16).to(tl.float32)
        err = tl.sum((decoded - x) * (decoded - x), 1)
        use = err < best_err
        code = tl.where(use[:, None], q, code)
        best_bias = tl.where(use, bias, best_bias)
        best_step = tl.where(use, step, best_step)
        best_err = tl.minimum(err, best_err)
        qm = tl.sum(q, 1) * (1.0 / G)
        xm = tl.sum(x, 1) * (1.0 / G)
        centered = q - qm[:, None]
        scale = tl.sum(centered * (x - xm[:, None]), 1) / tl.maximum(tl.sum(centered * centered, 1), 1.e-12)
        low = xm - qm * scale
    tl.store(Grid + 2 * row, best_step)
    tl.store(Grid + 2 * row + 1, best_bias)
    if BITS == 8:
        tl.store(W + pos, code)
    else:
        lo, hi = tl.split(tl.reshape(code, (ROWS, G // 2, 2)))
        tl.store(W + row[:, None] * (G // 2) + tl.arange(0, G // 2)[None, :], lo | (hi << 4))


def _check_range(x, bits, group):
    # _encode improves on the min/max grid of each group. Without a finite one it would keep its zero defaults,
    # or accept a refit, which can collapse the group. aminmax propagates NaN.
    low, high = (t.float() for t in x.unflatten(-1, (-1, group)).aminmax(dim=-1))
    lost = ~torch.stack((low, (high - low) / (2**bits - 1))).to(torch.float16).isfinite().all(0)
    if lost.any():
        raise ValueError(f"{lost.sum().item()} of {lost.numel()} weight groups hold NaN or infinity, or need a step "
                         f"or bias beyond FP16. The first is at {lost.nonzero()[0].tolist()}")


def encode(x, bits, group, refit=2):
    """Pack BF16 weights as codes and one FP16 (step, bias) pair per group.

    Raises ValueError when a group has no finite FP16 grid from its minimum to its maximum.
    """
    if (x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous()
            or bits not in (4, 8) or group not in (16, 32, 64, 128) or refit not in (0, 1, 2)
            or x.shape[-1] % group or x.numel() % 1024 or not 0 < x.numel() < 2**31):
        raise ValueError("Expected contiguous, aligned CUDA BF16 weights and a supported affine grid")
    _check_range(x, bits, group)
    packed = torch.empty((*x.shape[:-1], x.shape[-1] * bits // 8), device=x.device, dtype=torch.uint8)
    grid = torch.empty((*x.shape[:-1], x.shape[-1] // group, 2), device=x.device, dtype=torch.float16)
    with torch.cuda.device(x.device):
        _encode[(x.numel() // 1024,)](x, packed, grid, group, bits, 1024 // group, refit)
    return packed, grid


@triton.jit
def _unpack(W, idx, BITS: tl.constexpr):
    if BITS == 8:
        return tl.load(W + idx).to(tl.float32)
    return ((tl.load(W + idx // 2).to(tl.int32) >> (4 * (idx % 2))) & 15).to(tl.float32)


@triton.jit
def _decode(W, Grid, Y, G: tl.constexpr, BITS: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    idx = row[:, None] * G + tl.arange(0, G)[None, :]
    step = tl.load(Grid + row * 2).to(tl.float32)
    bias = tl.load(Grid + row * 2 + 1).to(tl.float32)
    tl.store(Y + idx, _unpack(W, idx, BITS) * step[:, None] + bias[:, None])


def _check_stored(w, grid):
    # The kernels read any dtype, and PEFT casts frozen parameters in place. FP32 holds every FP16 step and bias
    # exactly, but a grid rounded to BF16 decodes to other weights without an error. Codes that are no longer uint8
    # show that a cast went over every parameter, and then an FP32 grid may have been BF16 on the way.
    if w.dtype != torch.uint8 or grid.dtype not in (torch.float16, torch.float32):
        raise ValueError(f"Expected uint8 codes and an FP16 grid or its FP32 upcast, got {w.dtype} and {grid.dtype}")


def decode(w, grid, bits, group):
    """One temporary matrix for a cuBLAS call; never retained for backward."""
    _check_stored(w, grid)
    out = torch.empty((*w.shape[:-1], w.shape[-1] * (8 // bits)), device=w.device, dtype=torch.bfloat16)
    with torch.cuda.device(w.device):
        _decode[(out.numel() // 1024,)](w, grid, out, group, bits, 1024 // group)
    return out


@triton.jit
def _group_mm(X, W, Grid, Start, Tiles, Owners, Y, E: tl.constexpr, I: tl.constexpr, O: tl.constexpr,
              TRANSPOSE: tl.constexpr, BITS: tl.constexpr, G: tl.constexpr,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # The dispatch is sorted by expert. Grid dimension 0 is a conservative
    # upper bound so the GPU never has to send its route counts to the CPU.
    tile = tl.program_id(0)
    e = tl.load(Owners + tile)
    if e >= E:
        return
    begin = tl.load(Start + e)
    end = tl.load(Start + e + 1)
    rows = begin + (tile - tl.load(Tiles + e)) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    K: tl.constexpr = O if TRANSPOSE else I
    N: tl.constexpr = I if TRANSPOSE else O
    acc = tl.full((BM, BN), 0., tl.float32)
    for k in range(0, K, BK):
        red = k + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * K + red[None, :], rows[:, None] < end, other=0.)
        if TRANSPOSE:
            # dX = dY W. The scale varies down the reduction axis.
            base = (e * O + red) * I
            group = (base + tl.program_id(1) * BN) // G
            step = tl.load(Grid + 2 * group).to(tl.float32)
            bias = tl.load(Grid + 2 * group + 1).to(tl.float32)
            w = _unpack(W, base[:, None] + cols[None, :], BITS)
            w = (w * step[:, None] + bias[:, None]).to(tl.bfloat16)
            acc = tl.dot(x, w, acc)
        else:
            # Y = X W^T. One scale per output channel and reduction group.
            base = (e * O + cols) * I
            group = (base + k) // G
            step = tl.load(Grid + 2 * group).to(tl.float32)
            bias = tl.load(Grid + 2 * group + 1).to(tl.float32)
            w = _unpack(W, base[:, None] + red[None, :], BITS)
            w = (w * step[:, None] + bias[:, None]).to(tl.bfloat16)
            acc = tl.dot(x, tl.trans(w), acc)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, rows[:, None] < end)


def dispatch(ids, experts):
    """Sort assignments and prepare one shared forward and backward schedule."""
    order = torch.argsort(ids.flatten(), stable=True)
    count = torch.zeros(experts, dtype=torch.int32, device=ids.device)
    count.scatter_add_(0, ids.flatten(), torch.ones_like(order, dtype=torch.int32))
    bm = 32 if ids.numel() <= 8192 else 64
    start = torch.nn.functional.pad(count.cumsum(0, dtype=torch.int32), (1, 0))
    tiles = torch.nn.functional.pad(((count + bm - 1) // bm).cumsum(0, dtype=torch.int32), (1, 0))
    upper = triton.cdiv(ids.numel(), bm) + experts - 1
    owners = torch.searchsorted(tiles[1:], torch.arange(upper, dtype=torch.int32, device=ids.device),
                                right=True, out_int32=True)
    return order, (start, tiles, owners, bm)


def grouped(x, w, grid, bits, group, schedule, transpose=False):
    _check_stored(w, grid)
    experts, outputs, packed = w.shape
    inputs = packed * (8 // bits)
    if (group not in (64, 128) or inputs % 64 or outputs % 64 or x.dtype != torch.bfloat16
            or x.ndim != 2 or x.shape[0] * max(inputs, outputs) >= 2**31
            or x.shape[1] != (outputs if transpose else inputs)):
        raise ValueError("Unaligned or incompatible expert operands")
    start, tiles, owners, bm = schedule
    cols = inputs if transpose else outputs
    out = x.new_empty((x.shape[0], cols))
    with torch.cuda.device(x.device):
        _group_mm[(owners.numel(), cols // 64)](
            x.contiguous(), w, grid, start, tiles, owners, out,
            experts, inputs, outputs, transpose, bits, group, bm, 64, 64, num_stages=3,
        )
    return out
