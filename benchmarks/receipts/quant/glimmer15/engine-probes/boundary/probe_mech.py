# Scratch probe: counts whole-batch cache copies in batched speculative decoding
# on the tiny Muse Glimmer test model (CPU stream), per cycle and per token.
import argparse
import json
import os
import random
import sys
from collections import Counter
from types import SimpleNamespace

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--kv", default="affine8")
ap.add_argument("--align", type=int, default=64)
ap.add_argument("--prompt", type=int, default=512)
ap.add_argument("--limit", type=int, default=256)
ap.add_argument("--rows", type=int, default=3)
ap.add_argument("--wrong", type=float, default=0.25)
ap.add_argument("--stagger", type=int, default=0, help="row r gets prompt + r*stagger tokens")
ap.add_argument("--limits", default="", help="comma list overriding --limit per row")
ap.add_argument("--verbose", action="store_true")
ap.add_argument("--no-script", action="store_true", help="keep the drafter's own drafts")
ap.add_argument("--clip-zero", action="store_true", help="experiment: clip a cycle to zero drafts when a row has none")
args = ap.parse_args()
sys.path.insert(0, args.root)
sys.path.insert(0, os.path.join(args.root, "tests"))

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

import test_mlx_lm_mtp_patch as T
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.patches.mlx_lm_mtp import drafter_target, fused_batch
from omlx.turboquant_kv import BatchTurboQuantKVCache
from mlx_vlm.models import cache as vlm_cache
import omlx

print("omlx from", omlx.__file__)

base_config = T._tiny_glimmer_config


def config():
    c = base_config()
    c.text_config.max_position_embeddings = 1 << 20
    return c


T._tiny_glimmer_config = config


def cache_bytes(c):
    total = 0
    state = getattr(c, "state", None)
    for _, a in tree_flatten(state):
        if isinstance(a, mx.array):
            total += a.nbytes
    return total


def data_ptr(a):
    view = np.asarray(a)
    ptr = view.__array_interface__["data"][0]
    del view
    return ptr


def affine_ptrs(cache):
    out = []
    for layer in cache:
        if isinstance(layer, BatchTurboQuantKVCache) and layer.keys is not None:
            out.append((data_ptr(layer.keys.indices), data_ptr(layer.values.indices)))
    return out


def plain_ptrs(cache):
    return [
        data_ptr(layer.keys)
        for layer in cache
        if type(layer) is vlm_cache.BatchKVCache and layer.keys is not None
    ]


def affine_caps(cache):
    return [
        int(layer.keys.indices.shape[2])
        for layer in cache
        if isinstance(layer, BatchTurboQuantKVCache) and layer.keys is not None
    ]


def affine_bank(cache):
    return sum(
        cache_bytes(layer) for layer in cache if isinstance(layer, BatchTurboQuantKVCache)
    )


def generate(model, prompts, limits, stream):
    bg.apply()
    T.cache_rollback.apply()
    gen = T.BatchGenerator(
        model,
        sampler=lambda lp: mx.argmax(lp, -1),
        prefill_batch_size=len(prompts),
        max_tokens=max(limits),
        stream=stream,
    )
    output, terminal = {}, {}
    try:
        for uid in gen.insert(prompts, max_tokens=limits):
            output[uid] = []
        for _ in range(100000):
            _, responses = gen.next()
            for response in responses:
                output[response.uid].append(response.token)
                if response.finish_reason:
                    terminal[response.uid] = response
            if len(terminal) == len(prompts):
                break
        assert len(terminal) == len(prompts)
        return output, terminal
    finally:
        gen.close()


rng = random.Random(7)
lens = [args.prompt + r * args.stagger for r in range(args.rows)]
prompts = [[rng.randrange(8, 60) for _ in range(n)] for n in lens]
limits = (
    [int(x) for x in args.limits.split(",")] if args.limits else [args.limit] * args.rows
)

stream = mx.new_thread_local_stream(mx.cpu)
mx.set_default_device(mx.cpu)
expected = {
    uid: generate(T._tiny_glimmer(0, args.kv), [p], [l], stream)[0][0]
    for uid, (p, l) in enumerate(zip(prompts, limits))
}
srng = random.Random(0)
scripted = {
    uid: [(t + (srng.random() < args.wrong)) % 64 for t in toks]
    for uid, toks in expected.items()
}

model = T._tiny_glimmer(0, args.kv)
model._omlx_mtp_commit_align = args.align
vlm, lm = model._vlm_model, model._language_model
drafter_target.apply(lm)
engine = T.VLMBatchedEngine.__new__(T.VLMBatchedEngine)
engine._vlm_model, engine._adapter = vlm, model
assert engine.prepare_dflash_target() is vlm
last = len(lm.model.layers) - 1
T._attach_tiny_dflash2(vlm, lm, hidden=16, layer_ids=[0, last], seed=1)
assert lm._omlx_mtp_multi_request is True
bg._batch_policy_for_next = lambda batch: None

if args.clip_zero:

    def clip(states):
        lengths = [
            int(s.drafts.shape[0])
            for s in states
            if s.chain and not s.queue and s.drafts is not None
        ]
        if len(set(lengths)) < 2:
            return
        for s in states:
            if s.chain and not s.queue and s.drafts is not None:
                bg._clip_block_drafts(s, min(lengths))

    bg._clip_to_shared_window = clip

counts = Counter()
bytes_ = Counter()
cycles = []
current = {}

orig_advance = fused_batch.advance
orig_group = fused_batch._advance_group
orig_replace = bg._replace_cache_rows
orig_merge = bg._merge_row_caches
orig_mat = bg._materialize_mtp_boundary_emit
orig_deepcopy = fused_batch.copy.deepcopy


def group(batch, depth, rows, replacements, *, cache=None):
    current.setdefault("groups", []).append(("whole" if cache is not None else "part", len(rows)))
    return orig_group(batch, depth, rows, replacements, cache=cache)


def replace(gen_batch, replacements):
    if replacements:
        counts["replace_cache_rows"] += 1
        current["replaced"] = current.get("replaced", 0) + len(replacements)
    return orig_replace(gen_batch, replacements)


def merge(row_caches):
    out = orig_merge(row_caches)
    if row_caches:
        counts["merge_calls"] += 1
        counts["merge_rows"] += len(row_caches)
        size = sum(cache_bytes(c) for c in out)
        heavy = sum(cache_bytes(c) for c in out if isinstance(c, BatchTurboQuantKVCache))
        bytes_["merge_all"] += size
        bytes_["merge_affine"] += heavy
        current["merge_affine"] = current.get("merge_affine", 0) + heavy
    return out


def materialize(row, state):
    counts["boundary_materialize"] += 1
    current["materialize"] = current.get("materialize", 0) + 1
    if getattr(row, "_omlx_boundary_step", None) is not None:
        counts["boundary_in_batch"] += 1
    return orig_mat(row, state)


def deepcopy(cache):
    counts["deepcopy"] += 1
    size = sum(cache_bytes(c) for c in cache if isinstance(c, BatchTurboQuantKVCache))
    bytes_["deepcopy_affine"] += size
    current["deepcopy_affine"] = current.get("deepcopy_affine", 0) + size
    return orig_deepcopy(cache)


def advance(batch, batch_state):
    for index, uid in enumerate(batch.uids):
        state = batch_state.states[uid]
        if state.drafts is not None and not state.queue and not args.no_script:
            start = batch._num_tokens[index]
            width = int(state.drafts.shape[0])
            block = (scripted[uid][start : start + width] + [0] * width)[:width]
            state.drafts = mx.array(block, dtype=mx.uint32)
    current.clear()
    current["widths"] = [
        None if batch_state.states[u].drafts is None else int(batch_state.states[u].drafts.shape[0])
        for u in batch.uids
    ]
    rows = len(batch.uids)
    before = affine_ptrs(batch.prompt_cache) if rows > 1 else None
    plain_before = plain_ptrs(batch.prompt_cache) if rows > 1 else None
    bank = affine_bank(batch.prompt_cache) if rows > 1 else 0
    caps = affine_caps(batch.prompt_cache) if rows > 1 else None
    result = orig_advance(batch, batch_state)
    if rows > 1:
        after = affine_ptrs(batch.prompt_cache)
        moved = sum(1 for a, b in zip(before, after) if a != b)
        counts["cycles_multi"] += 1
        if plain_before != plain_ptrs(batch.prompt_cache):
            counts["cycles_plain_buffer_replaced"] += 1
        if moved and caps != affine_caps(batch.prompt_cache) and not current.get("merge_affine"):
            counts["cycles_capacity_growth"] += 1
        if moved:
            counts["cycles_buffer_replaced"] += 1
            bytes_["buffer_replaced"] += bank
        cycles.append(
            dict(
                rows=rows,
                widths=current.get("widths"),
                groups=current.get("groups"),
                moved=moved,
                grew=caps != affine_caps(batch.prompt_cache),
                bank=bank,
                materialize=current.get("materialize", 0),
                replaced=current.get("replaced", 0),
                merge_affine=current.get("merge_affine", 0),
                deepcopy_affine=current.get("deepcopy_affine", 0),
                tokens=list(batch._num_tokens),
            )
        )
    else:
        counts["cycles_single"] += 1
    return result


for cls, name in ((BatchTurboQuantKVCache, "affine"), (vlm_cache.BatchRotatingKVCache, "rotating"), (vlm_cache.BatchKVCache, "plain")):
    for method in ("extract", "extend", "filter"):
        original = getattr(cls, method)

        def wrapped(self, *a, _orig=original, _key=f"{name}.{method}", **k):
            counts[_key] += 1
            if _key in ("affine.extend", "affine.filter"):
                bytes_[_key] += cache_bytes(self)
            return _orig(self, *a, **k)

        setattr(cls, method, wrapped)

fused_batch._advance_group = group
bg._replace_cache_rows = replace
bg._merge_row_caches = merge
bg._materialize_mtp_boundary_emit = materialize
fused_batch.copy = SimpleNamespace(deepcopy=deepcopy)
fused_batch.advance = advance

output, _ = generate(model, prompts, limits, stream)
exact = output == expected
tokens = sum(len(v) for v in output.values())
paths = Counter(
    "whole" if c["groups"] and all(g[0] == "whole" for g in c["groups"]) else "split"
    for c in cycles
)
bank = max((c["bank"] for c in cycles), default=0)
summary = dict(
    kv=args.kv,
    align=args.align,
    rows=args.rows,
    prompt_tokens=lens,
    limits=limits,
    exact=exact,
    generated_tokens=tokens,
    counts=dict(counts),
    paths=dict(paths),
    affine_bank_bytes=bank,
    bytes=dict(bytes_),
    per_token=dict(
        merge_affine_bytes=bytes_["merge_affine"] / max(tokens, 1),
        merge_affine_banks=bytes_["merge_affine"] / max(bank, 1) / max(tokens, 1),
        buffer_replaced_banks=bytes_["buffer_replaced"] / max(bank, 1) / max(tokens, 1),
        materialize=counts["boundary_materialize"] / max(tokens, 1),
    ),
)
if args.verbose:
    for i, c in enumerate(cycles):
        if c["moved"] or c["materialize"] or c["merge_affine"] or c["deepcopy_affine"] or len(set(c["widths"])) > 1:
            print(i, json.dumps(c))
print(json.dumps(summary, indent=1))
