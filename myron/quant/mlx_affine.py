"""Encoder-only refinement for MLX affine W8. No runtime kernel or sidecar."""

from __future__ import annotations

import mlx.core as mx


def _error(x, codes, scales, biases, dtype):
    # Round the reconstructed values as well as the stored grid parameters.
    restored = (codes * scales + biases).astype(dtype).astype(mx.float32)
    return mx.square(restored - x)


def _assign(x, scale, bias, dtype):
    # The closest real level need not be closest after the decoder cast.
    # Compare the two levels bracketing the input, including saturated tails.
    pos = mx.clip((x - bias) / mx.where(scale == 0, 1.0, scale), 0, 255)
    low = mx.floor(pos)
    high = mx.minimum(low + 1, 255)
    a = _error(x, low, scale, bias, dtype)
    b = _error(x, high, scale, bias, dtype)
    return mx.where(b < a, high, low), mx.minimum(a, b)


def _neighbors(value, dtype, adjacent):
    """Round once, then visit the adjacent stored magnitudes, including across zero."""
    stored = value.astype(dtype)
    yield stored.astype(mx.float32)
    if not adjacent:
        return
    bits = stored.view(mx.uint16).astype(mx.int32)
    for neighbor in (bits + 1, mx.where((bits & 0x7fff) == 0, bits ^ 0x8001, bits - 1)):
        yield neighbor.astype(mx.uint16).view(dtype).astype(mx.float32)


def _refit(x, q, s, b, best, dtype, importance, loss):
    """Propose weighted least-squares grids, accepting only decoded improvements."""
    def mean(v):
        if importance is None:
            return mx.mean(v, axis=-1, keepdims=True)
        return mx.sum(v * weights, axis=-1, keepdims=True)

    if importance is not None:
        # Normalize before summing so a large but finite channel cannot overflow the fit.
        peak = mx.max(importance, axis=-1, keepdims=True)
        weights = importance / mx.where(peak > 0, peak, 1.0)
        weights = weights / mx.maximum(weights.sum(axis=-1, keepdims=True), 1.0)
    center = mean(x)
    for adjacent in (False, False, True):
        avg = mean(q)
        delta = q - avg
        variance = mean(delta * delta)
        slope = mean(delta * (x - center)) / mx.where(variance > 0, variance, 1.0)
        # Reversing the codes gives the same real grid but rounds the other
        # intercept. Recenter the bias for EACH representable step, not the
        # continuous optimum. Spend the wider neighborhood on the last fit.
        for step, origin in ((slope, avg), (-slope, 255.0 - avg)):
            for scale in _neighbors(step, dtype, adjacent):
                for bias in _neighbors(center - scale * origin, dtype, adjacent):
                    candidate, err = _assign(x, scale, bias, dtype)
                    score = loss(err)
                    take = ((variance > 0) & (scale != 0) & mx.isfinite(scale)
                            & mx.isfinite(bias) & mx.isfinite(score) & (score < best))
                    q = mx.where(take, candidate, q)
                    s, b = mx.where(take, scale, s), mx.where(take, bias, b)
                    best = mx.where(take, score, best)
    return q, s, b


def _refine_block(w, codes, scales, biases, group_size, search, importance, refit):
    dtype = w.dtype
    x = w.reshape(-1, group_size).astype(mx.float32)
    q = codes.view(mx.uint8).reshape(x.shape).astype(mx.float32)
    s = scales.reshape(-1, 1).astype(mx.float32)
    b = biases.reshape(-1, 1).astype(mx.float32)
    incumbent = _error(x, q, s, b, dtype)
    reassigned, err = _assign(x, s, b, dtype)
    q = mx.where(err < incumbent, reassigned, q)
    if search:
        def loss(errors):
            if importance is not None:
                errors = errors * importance
            return mx.sum(errors, axis=-1, keepdims=True)

        best = loss(mx.minimum(err, incumbent))
        lo = mx.min(x, axis=-1, keepdims=True)
        hi = mx.max(x, axis=-1, keepdims=True)
        # Both orientations matter: the endpoint is exact, the step is not.
        step = (hi - lo) / 255.0
        for factor in (1.0, 0.996, 1.004, 1.008, 1.016, 1.032):
            mag = (step * factor).astype(dtype).astype(mx.float32)
            for scale, bias in ((mag, lo), (-mag, hi)):
                candidate, err = _assign(x, scale, bias, dtype)
                score = loss(err)
                take = (score < best) & (mag > 0) & mx.isfinite(mag)
                q = mx.where(take, candidate, q)
                s, b = mx.where(take, scale, s), mx.where(take, bias, b)
                best = mx.where(take, score, best)
        if refit:
            q, s, b = _refit(x, q, s, b, best, dtype, importance, loss)
    return (q.astype(mx.uint8).view(mx.uint32).reshape(codes.shape),
            s.astype(dtype).reshape(scales.shape), b.astype(dtype).reshape(biases.shape))


def quantize_affine8(weight, group_size=64, *, search=False, importance=None, refit=False, chunk_elements=2**21):
    """Pack a finite BF16/FP16 matrix or bank as MLX (uint32, scale, bias).

    With search=False only change the codes, keeping stock metadata bit-for-bit.
    With search=True minimize group error, optionally weighted by nonnegative
    input second moments. Supply shape [in] or [..., in] for [..., out, in]
    weights. Completely unobserved groups keep the code-only refinement.
    With search=True, refit=True also tests stored neighbors of a least-squares
    fit. Ties keep the incumbent; the objective is per-group reconstruction.
    Chunking bounds temporary storage independently of vocabulary or bank size.
    """
    if weight.ndim < 2 or weight.dtype not in (mx.bfloat16, mx.float16):
        raise ValueError("expected a BF16 or FP16 matrix or bank")
    if type(group_size) is not int or group_size not in (32, 64, 128) or weight.shape[-1] % group_size:
        raise ValueError("expected a last dimension divisible by group_size (32, 64 or 128)")
    if type(chunk_elements) is not int or chunk_elements < group_size or not weight.size:
        raise ValueError("need a nonempty weight and at least one group per chunk")
    if refit and not search:
        raise ValueError("refit requires search=True")
    if importance is not None:
        if not search:
            raise ValueError("importance requires search=True")
        if not isinstance(importance, mx.array):
            importance = mx.array(importance)
        if importance.shape not in ((weight.shape[-1],), weight.shape[:-2] + (weight.shape[-1],)):
            raise ValueError("expected one importance vector or one per matrix")
        importance = importance.astype(mx.float32)
        if not mx.all(mx.isfinite(importance) & (importance >= 0)).item():
            raise ValueError("importance must be finite and nonnegative")
        importance = importance.reshape(-1, group_size)
    per_row = weight.shape[-1] // group_size
    groups = weight.reshape(-1, group_size)
    limit = chunk_elements // group_size
    chunks = []
    valid = mx.array(True)
    for start in range(0, groups.shape[0], limit):
        w = groups[start:start + limit]
        imp = None
        if importance is not None:
            # Gather only this chunk, including chunks that cross matrix boundaries.
            ids = mx.arange(start, start + w.shape[0], dtype=mx.uint32)
            slots = ids % per_row
            if importance.shape[0] > per_row:
                slots = slots + (ids // (per_row * weight.shape[-2])) * per_row
            imp = importance[slots]
        packed = _refine_block(w, *mx.quantize(w, group_size, 8), group_size, search, imp, refit)
        valid = valid & mx.all(mx.isfinite(w)) & mx.all(mx.isfinite(packed[1])) & mx.all(mx.isfinite(packed[2]))
        mx.eval(*packed, valid)
        chunks.append(packed)
    if not valid.item():
        raise ValueError("weight and stored affine metadata must be finite")
    shape = weight.shape
    return tuple(mx.concatenate(parts, axis=0).reshape(*shape[:-1], shape[-1] // divisor)
                 for parts, divisor in zip(zip(*chunks), (4, group_size, group_size)))
