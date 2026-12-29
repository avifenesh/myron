"""Separable two-sided block LDLQ feedback with a selectable tile search."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["diag", "first"])
def _feedback(W, LK, LN, E, R, T, diag, first, K: tl.constexpr, N: tl.constexpr):
    # One program per tile. R is E @ LN, stored in transposed tile order.
    # Before encoding (a,c), R[b,c] for b>a is final. R[a,c] is missing
    # only E[a,c], since the diagonal blocks of both LDL factors are I.
    # The int64 batch index makes every offset int64: LK holds 2 * experts *
    # hidden**2 elements, past int32 from 51 experts at hidden size 4608.
    i, batch = tl.program_id(0), tl.program_id(1).to(tl.int64)
    a = first + i
    c = diag - a
    row = tl.arange(0, 16)[:, None]
    col = tl.arange(0, 16)[None, :]
    ij = row * 16 + col
    right = tl.full((16, 16), 0., tl.float32)
    for d in range(c + 1, N):
        e = tl.load(E + ((batch * K + a) * N + d) * 256 + ij)
        ln = tl.load(LN + ((batch * N + c) * N + d) * 256 + ij)
        right = tl.dot(e, ln, right, input_precision="ieee")
    tl.store(R + ((batch * N + c) * K + a) * 256 + ij, right)
    acc = right
    for b in range(a + 1, K):
        lk = tl.load(LK + ((batch * K + a) * K + b) * 256 + ij)
        r = tl.load(R + ((batch * N + c) * K + b) * 256 + ij)
        acc = tl.dot(lk, r, acc, input_precision="ieee")
    w = tl.load(W + ((batch * K + a) * N + c) * 256 + ij)
    tl.store(T + (batch * tl.num_programs(0) + i) * 256 + ij, w + acc)


@triton.jit(do_not_specialize=["diag", "first"])
def _commit(W, Q, I, P, E, R, Enc, diag, first, K: tl.constexpr, N: tl.constexpr):
    i, batch = tl.program_id(0), tl.program_id(1).to(tl.int64)
    a = first + i
    c = diag - a
    j = tl.arange(0, 256)
    s = (batch * tl.num_programs(0) + i) * 256
    dst = ((batch * K + a) * N + c) * 256 + j
    rt = ((batch * N + c) * K + a) * 256 + j
    q = tl.load(Q + s + tl.load(P + j))
    e = tl.load(W + dst) - q
    tl.store(E + dst, e)
    tl.store(W + dst, q)
    tl.store(R + rt, tl.load(R + rt) + e)
    tl.store(Enc + dst, tl.load(I + s + j))


def wavefront(w, lk, ln, args, *, quantize_tiles=None):
    from exllamav3.modules.quant.exl3_lib import quantize as q

    if quantize_tiles is None:
        quantize_tiles = q.quantize_tiles

    def tiles(x):
        b, k, n = x.shape
        return x.reshape(b, k // 16, 16, n // 16, 16).transpose(2, 3)

    batch, k, n = w.shape
    K, N = k // 16, n // 16
    w = tiles(w).contiguous()
    lk = tiles(lk.mT).contiguous()
    ln = tiles(ln).transpose(1, 2).contiguous()
    err, right = torch.empty_like(w), torch.empty_like(w)
    enc = torch.empty_like(w, dtype=torch.short)
    perm, inv = q.tensor_core_perm(w.device), q.tensor_core_perm_i(w.device)
    for diag in reversed(range(K + N - 1)):
        first = max(0, diag + 1 - N)
        count = min(K, diag + 1) - first
        t = torch.empty((batch * count, 256), device=w.device, dtype=w.dtype)
        _feedback[count, batch, 1](w, lk, ln, err, right, t, diag, first, K, N, num_warps=1)
        values, codes = quantize_tiles(t[:, perm], args)
        _commit[count, batch, 1](w, values, codes, inv, err, right, enc, diag, first, K, N, num_warps=1)
    return w.transpose(2, 3).reshape(batch, k, n), enc.view(batch, K, N, 256)
