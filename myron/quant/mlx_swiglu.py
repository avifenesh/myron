"""Stored W8 grids for SwiGLU up projections with row-specific sensitivity."""

from __future__ import annotations

import mlx.core as mx

from .mlx_affine import _assign, _error, _neighbors, _refine_block


def up_importance(inputs, gate):
    """Diagonal up-weight loss for a fixed gate, normalized per output row.

    ``inputs`` are the actual linear inputs, ``gate`` is the corresponding
    projection BEFORE SiLU. This is a diagonal approximation to the loss on
    the SwiGLU intermediate. It omits correlations and the down projection.
    """
    if inputs.ndim != 2 or gate.ndim != 2 or len(inputs) != len(gate) or not inputs.size or not gate.size:
        raise ValueError("expected aligned nonempty [tokens, in] and [tokens, out] matrices")
    x, g = inputs.astype(mx.float32), gate.astype(mx.float32)
    if not mx.all(mx.isfinite(x)).item() or not mx.all(mx.isfinite(g)).item():
        raise ValueError("nonfinite SwiGLU inputs")
    # On Metal the FP32 matmul path can round the inputs to reduced
    # precision. Keep the calibration reduction in FP32 on the CPU.
    gram = mx.matmul(mx.square(g * mx.sigmoid(g)).T, mx.square(x), stream=mx.cpu)
    mean = mx.mean(gram, axis=1, keepdims=True)
    if not mx.all(mx.isfinite(gram) & (gram >= 0)).item() or not mx.all(mx.isfinite(mean)).item():
        raise ValueError("nonfinite SwiGLU moments")
    return gram / mx.where(mean > 0, mean, 1.0)


def _anchor(x, q, s, b, importance, dtype):
    """Test stored grids passing near the most sensitive weight in each group."""
    pivot = mx.take_along_axis(x, mx.argmax(importance, axis=1, keepdims=True), axis=1)
    lo, hi = x.min(axis=1, keepdims=True), x.max(axis=1, keepdims=True)
    best = mx.sum(importance * _error(x, q, s, b, dtype), axis=1, keepdims=True)
    for step in _neighbors((hi - lo) / 255, dtype, True):
        for scale, origin in ((step, lo), (-step, hi)):
            code = mx.clip(mx.round((pivot - origin) / mx.where(scale == 0, 1.0, scale)), 0, 255)
            bias = (pivot - code * scale).astype(dtype).astype(mx.float32)
            candidate, err = _assign(x, scale, bias, dtype)
            score = mx.sum(importance * err, axis=1, keepdims=True)
            take = ((step > 0) & mx.isfinite(step) & mx.isfinite(bias)
                    & mx.isfinite(score) & (score < best))
            q = mx.where(take, candidate, q)
            s, b = mx.where(take, scale, s), mx.where(take, bias, b)
            best = mx.where(take, score, best)
    return q, s, b


def refine_up8(weight, pack, inputs, gate, group_size=64, *, anchor=True, chunk_elements=2**21):
    """Refine an existing MLX affine 8-bit up projection using dense calibration.

    Supply one matrix and its (codes, scales, biases), with inputs and
    pre-activation gate rows from the same tokens. For a bank, use each
    expert's own routed rows. Reuse the original pack for an unseen expert.
    The full FP32 sensitivity matrix costs four bytes per source weight;
    chunk_elements limits the subsequent grid search. No runtime sidecar.
    """
    if weight.ndim != 2 or weight.dtype not in (mx.float16, mx.bfloat16) or not weight.size:
        raise ValueError("expected a nonempty BF16 or FP16 projection")
    out, width = weight.shape
    if type(group_size) is not int or group_size not in (32, 64, 128) or width % group_size:
        raise ValueError("expected group size 32, 64 or 128 dividing the input dimension")
    if type(chunk_elements) is not int or chunk_elements < group_size:
        raise ValueError("need at least one group per chunk")
    if inputs.ndim != 2 or inputs.shape[1] != width or gate.shape != (len(inputs), out):
        raise ValueError("expected [tokens, in] and [tokens, out] aligned with the projection")
    if len(pack) != 3:
        raise ValueError("expected codes, scales and biases")
    for value, dtype, divisor in zip(pack, (mx.uint32, weight.dtype, weight.dtype),
                                     (4, group_size, group_size), strict=True):
        if value.dtype != dtype or value.shape != (out, width // divisor):
            raise ValueError("incompatible MLX affine W8 pack")
    if not mx.all(mx.isfinite(weight)).item():
        raise ValueError("expected finite weights")
    imp = up_importance(inputs, gate).reshape(-1, group_size)
    groups = weight.reshape(-1, group_size)
    codes, scales, biases = [p.reshape(len(groups), -1) for p in pack]
    count = chunk_elements // group_size
    result = []
    for start in range(0, len(groups), count):
        sl = slice(start, start + count)
        w, h = groups[sl], imp[sl]
        x = w.astype(mx.float32)
        old = codes[sl], scales[sl], biases[sl]
        new = _refine_block(w, *old, group_size, True, h, True)

        def values(p):
            return p[0].view(mx.uint8).astype(mx.float32), p[1].astype(mx.float32), p[2].astype(mx.float32)

        def score(p, h=h, x=x):
            return mx.sum(h * _error(x, *p, weight.dtype), axis=1, keepdims=True)

        before, after = values(old), values(new)
        if anchor:
            after = _anchor(x, *after, h, weight.dtype)
        base, trial = score(before), score(after)
        if not mx.all(mx.isfinite(base) & mx.isfinite(trial)).item():
            raise ValueError("nonfinite pack or weighted reconstruction error")
        take = trial < base
        q, s, b = (mx.where(take, v, u) for u, v in zip(before, after, strict=True))
        packed = q.astype(mx.uint8).view(mx.uint32), s.astype(weight.dtype), b.astype(weight.dtype)
        mx.eval(*packed)
        result.append(packed)
    return tuple(mx.concatenate(v).reshape(src.shape) for v, src in zip(zip(*result, strict=True), pack, strict=True))
