#!/usr/bin/env python3
"""Run the oMLX server with tracing on the attention entry points and write which function served each call.

usage: DISPATCH_TRACE_OUT=FILE serve_dispatch_trace.py serve [omlx serve arguments]

Starts the stock oMLX command line in this process after wrapping three lookups that the engine resolves at call
time: mx.fast.scaled_dot_product_attention, omlx.affine4._native_attention and the affine codec's
dequantize_rotated. No engine file is changed. Every call is recorded with the query rows, the layer's cache
class, the mask it got and the calling chain as file:line, counted per distinct record. The report also lists the
language-model forwards by token shape and cache classes, which shows the server's prefill chunk size.
Send the server one request (tools/quant/bench_chat.py), stop it, and read FILE.
The counts reach FILE on a new record, every 2,000 calls and when the server exits, so they are exact only after
a clean stop: a killed server can leave up to 1,999 calls uncounted.
"""
import collections
import json
import os
import re
import sys

import mlx.core as mx

OUT = os.environ["DISPATCH_TRACE_OUT"]
CALLS = collections.Counter()
FORWARDS = collections.Counter()
SEEN = {"calls": 0}
HERE = os.path.abspath(__file__)


def dump():
    report = {
        "attention": [dict(json.loads(key), count=n) for key, n in CALLS.items()],
        "forwards": [dict(json.loads(key), count=n) for key, n in FORWARDS.items()],
    }
    with open(OUT + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    os.replace(OUT + ".tmp", OUT)


def where(frame):
    """file:line:function with the path relative to the engine checkout or to site-packages."""
    code = frame.f_code
    name = re.sub(r"^.*/(site-packages|omlx-glimmer)/", "", code.co_filename)
    return f"{name}:{frame.f_lineno}:{code.co_name}"


def shape(x):
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    if isinstance(x, mx.array):
        return f"{str(x.dtype).split('.')[-1]}{list(x.shape)}"
    if hasattr(x, "_fields"):
        return {field: shape(getattr(x, field)) for field in x._fields}
    inner = getattr(x, "_state", None)
    return shape(inner) if inner is not None else f"{type(x).__module__}.{type(x).__name__}"


def tokens_free(value):
    """Replace counts of 3 or more digits by N, so that records of different cache lengths count together."""
    if value is None:
        return None
    return re.sub(r"\d{3,}", "N", value if isinstance(value, str) else json.dumps(value))


def record(fn, rows, extra):
    frame = sys._getframe(2)
    chain, info = [], {}
    for _ in range(14):
        if frame is None:
            break
        if os.path.abspath(frame.f_code.co_filename) != HERE:
            chain.append(where(frame))
        local = frame.f_locals
        if frame.f_code.co_name == "__call__" and "queries" in local and "cache" in local and "x" in local:
            cache = local["cache"]
            info["layer_cache"] = f"{type(cache).__module__}.{type(cache).__name__}"
            info["sliding_layer"] = bool(getattr(local.get("self"), "is_sliding", False))
            info["layer_mask"] = tokens_free(shape(local.get("mask")))
            rows = local["queries"].shape[-2]
            break
        frame = frame.f_back
    label = rows if rows in (1, 2048) else ("2-48" if 2 <= rows <= 48 else "other")
    info.update(extra, fn=fn, rows=label, chain=chain[:6])
    key = json.dumps(info, sort_keys=True, default=str)
    new = key not in CALLS
    CALLS[key] += 1
    SEEN["calls"] += 1
    if new or SEEN["calls"] % 2000 == 0:
        dump()


stock_sdpa = mx.fast.scaled_dot_product_attention


def traced_sdpa(queries, keys, values, *args, **kwargs):
    record("mx.fast.scaled_dot_product_attention", queries.shape[-2], {
        "queries": tokens_free(shape(queries)), "keys": tokens_free(shape(keys)),
        "options": {k: tokens_free(shape(v)) for k, v in kwargs.items() if k != "scale"}})
    return stock_sdpa(queries, keys, values, *args, **kwargs)


mx.fast.scaled_dot_product_attention = traced_sdpa

from omlx import affine4

stock_native = affine4._native_attention


def traced_native(cache, queries, keys_state, values_state, scale, mask, sinks=None):
    out = stock_native(cache, queries, keys_state, values_state, scale, mask, sinks)
    record("omlx.affine4._native_attention", queries.shape[-2], {
        "keys": tokens_free(shape(keys_state)), "kernel_mask": tokens_free(shape(mask)), "ran_int8_kernel": out is not None})
    return out


affine4._native_attention = traced_native
stock_dequantize = affine4.Affine4Codec.dequantize_rotated


def traced_dequantize(self, state, dtype=mx.float32):
    record("omlx.affine4.Affine4Codec.dequantize_rotated", 0, {"state": tokens_free(shape(state)), "to": str(dtype).split(".")[-1]})
    return stock_dequantize(self, state, dtype)


affine4.Affine4Codec.dequantize_rotated = traced_dequantize

from omlx.patches.mlx_vlm_muse_glimmer_compat import (
    apply_mlx_vlm_muse_glimmer_compat_patch,
)

apply_mlx_vlm_muse_glimmer_compat_patch()
from mlx_vlm.models.muse_glimmer import language

stock_stack = language.TextModel.__call__


def traced_stack(self, inputs, cache=None, inputs_embeds=None):
    tokens = inputs.shape if inputs is not None else inputs_embeds.shape
    frame, caller = sys._getframe(1), []
    for _ in range(6):
        if frame is None:
            break
        caller.append(where(frame))
        frame = frame.f_back
    kinds = collections.Counter(f"{type(c).__module__}.{type(c).__name__}" for c in cache or [])
    FORWARDS[json.dumps({"tokens": list(tokens[:2]), "caches": dict(kinds), "caller": caller}, sort_keys=True)] += 1
    return stock_stack(self, inputs, cache=cache, inputs_embeds=inputs_embeds)


language.TextModel.__call__ = traced_stack

from omlx.cli import main

sys.argv = ["omlx", *sys.argv[1:]]
try:
    sys.exit(main())
finally:
    dump()
