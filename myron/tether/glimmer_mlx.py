"""MLX teacher and matched-prefix reference proposals for the Glimmer readout."""

import contextlib
import hashlib
import json
import statistics
import sys
import time
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from myron.tether.glimmer import (
    FEATURES,
    MAGIC,
    batches,
    overlap,
    prompts,
    resume,
    unpack,
    write_batch,
)


def load_target(path):
    from omlx.patches.mlx_vlm_muse_glimmer_compat import (
        apply_mlx_vlm_muse_glimmer_compat_patch,
    )

    apply_mlx_vlm_muse_glimmer_compat_patch()
    from mlx_vlm.utils import load
    from omlx.patches import qwen35_verify_qmm
    from omlx.patches.mlx_lm_mtp import cache_rollback, drafter_target
    from omlx.patches.turboquant_attention import apply_turboquant_attention_patch

    model, processor = load(str(path))
    if model.model_type != "muse_glimmer" or len(model.language_model.layers) != 52:
        raise ValueError("Expected the Glimmer 1.5 30B target")
    cache_rollback.apply()
    qwen35_verify_qmm.apply_verify_qmm_patch()
    drafter_target.apply(model.language_model)
    apply_turboquant_attention_patch()
    return model, processor.tokenizer


def support(logits, sampler):
    from omlx.patches.mlx_lm_mtp.batch_generator import _sparse_support

    batch = logits.shape[0]
    ids, logp = _sparse_support(logits, [64] * batch, [sampler] * batch, normalize=True)
    return ids[:, -1], logp[:, -1]


def capture(lm, ids, steps, sampler, draft, key, stops, probe=None):
    from mlx_vlm.models.cache import KVCache
    from omlx.affine4 import Affine8KVCache

    layers = [1, 13, 25, 37, 49] if draft else [25]
    if draft:
        draft.clear()
        if list(draft.target_layer_ids) != layers:
            raise ValueError("Unexpected assistant capture layout")
    cache = [Affine8KVCache.from_cache(c, bits=8.0) if isinstance(c, KVCache) else c for c in lm.make_cache()]
    if sum(isinstance(c, Affine8KVCache) for c in cache) != 13:
        raise ValueError("Missing affine8 global caches")
    batch = ids.shape[0]
    states = [SimpleNamespace(uid=i, depth_sizer=None) for i in range(batch)]
    x = ids
    values = []
    pending = {}
    for j in range(steps + 1):
        result = lm(x, cache=cache, return_hidden=True, capture_layer_ids=layers)
        hidden = result.hidden_states
        top, logp = support(result.logits[:, -1:], sampler)
        if j:
            record = {"target_ids": top, "target_p": mx.exp(logp),
                      "label": lm.model.norm(hidden[-1][:, -1])}
            record.update(pending)
            values.append(record)
            mx.eval(record)
        if j == steps:
            break
        key, sample_key = mx.random.split(key)
        choice = mx.random.categorical(logp, key=sample_key)
        x = mx.take_along_axis(top, choice[:, None], axis=1).astype(mx.int32)
        # The anchor has been sampled but not fed to the teacher yet.
        pending = {"anchor": x[:, 0], "prev": lm.model.norm(hidden[-1][:, -1]),
                   "mid": hidden[layers.index(25)][:, -1], "embed": lm.model.embed_norm(lm.model.embed_tokens(x))[:, 0]}
        if draft:
            context = mx.concatenate(hidden[:-1], axis=-1)
            if probe is not None:
                probe(j, context, x)
            entries = [(s, draft._row(i), context[i:i+1], x[i], sampler) for i, s in enumerate(states)]
            proposal = draft._draft_batched(entries)
            pending["draft_ids"] = mx.stack([q.ids[0] for _, q in proposal])
            pending["draft_p"] = mx.exp(mx.stack([q.logq[0] for _, q in proposal]))
        mx.eval(pending)
    data = {}
    for k in values[0]:
        array = mx.stack([v[k] for v in values], axis=1)
        if k in ("prev", "mid", "embed", "label"):
            array = array.astype(mx.bfloat16).view(mx.uint16)
        data[k] = np.array(array)
    valid = np.cumsum(np.isin(data["anchor"], stops), axis=1) == 0
    data = {k: v[valid] for k, v in data.items()}
    data["lengths"] = valid.sum(axis=1)
    if not len(data["anchor"]) or not np.allclose(data["target_p"].sum(-1), 1, atol=1e-4):
        raise ValueError("Invalid teacher probabilities or empty capture")
    return data


def encode_prompts(tokenizer, path, split, batch, groups, limit):
    template = (path / "chat_template.jinja").read_text()

    def encode(text):
        tokens = tokenizer.apply_chat_template([{"role": "user", "content": text}], chat_template=template,
                                               tokenize=True, add_generation_prompt=True, reasoning_effort="high",
                                               current_date="", return_dict=False)
        return list(tokens)

    selected = prompts(sys.stdin, encode, split, batch, groups, limit)
    for _ in sys.stdin:
        pass
    return selected


def harvest(args):
    from omlx.speculative.dflash import load_dflash_drafter
    from omlx.utils.sampling import make_sampler

    stream = sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):
        mx.set_cache_limit(512 * 1024**2)
        mx.random.seed(args.seed)
        model, tokenizer = load_target(args.target)
        draft = load_dflash_drafter(str(args.draft), model, tokenizer=tokenizer, quant_enabled=True) if args.draft else None
        sampler = make_sampler(temp=1.0, top_p=0.95, top_k=64)
        stops = json.loads((args.target / "generation_config.json").read_text())["eos_token_id"]
        groups = encode_prompts(tokenizer, args.target, args.split, args.batch, args.groups, args.max_prompt)
        meta = {"split": args.split, "groups": args.groups, "batch": args.batch, "steps": args.steps,
                "seed": args.seed, "target_config": hashlib.sha256((args.target / "config.json").read_bytes()).hexdigest(),
                "mlx": mx.__version__, "device": mx.device_info()["device_name"], "kv": "affine8",
                "top_k": 64, "top_p": 0.95, "temperature": 1.0}
        stream.write(MAGIC + json.dumps(meta).encode() + b"\n")
        stats = []
        if args.resume:
            with args.resume.open("rb") as previous:
                stats = resume(previous, stream, meta, groups)
            args.receipt.write_text(json.dumps({**meta, "batches": stats}, indent=1) + "\n")
        for i in range(len(stats), len(groups)):
            group = groups[i]
            start = time.monotonic()
            ids = mx.array([row for _, row in group], dtype=mx.int32)
            data = capture(model.language_model, ids, args.steps, sampler, draft, mx.random.key(args.seed + i), stops)
            data["prompts"] = np.array([digest for digest, _ in group])
            record = {"prompt_tokens": ids.shape[1], "rows": len(data["anchor"]),
                      "capped": int((data["lengths"] == args.steps).sum()),
                      "seconds": round(time.monotonic() - start, 3), "mlx_peak_bytes": mx.get_peak_memory()}
            if draft:
                agreement = overlap(data["target_ids"], data["target_p"], data["draft_ids"], data["draft_p"])
                record["dflash_overlap"] = float(agreement.mean())
            write_batch(stream, data)
            stream.flush()
            stats.append(record)
            print(i, record, flush=True)
            args.receipt.write_text(json.dumps({**meta, "batches": stats}, indent=1) + "\n")


def head(lm, h):
    logits = lm.lm_head(h) * lm.output_multiplier
    cap = lm.final_logit_softcapping
    return mx.tanh(logits / cap) * cap if cap else logits


def predict(lm, weight, previous, middle, anchor):
    embedding = lm.model.embed_norm(lm.model.embed_tokens(anchor))
    inputs = [mx.fast.rms_norm(x, None, 1e-6) for x in (previous, middle, embedding)]
    return mx.concatenate(inputs, axis=-1) @ weight


def score(args):
    from omlx.utils.sampling import make_sampler

    with np.load(args.weights, allow_pickle=False) as bundle:
        train = json.loads(str(bundle["metadata"]))
        weight = mx.array(bundle["weight"]).astype(mx.bfloat16)
    config = hashlib.sha256((args.target / "config.json").read_bytes()).hexdigest()
    if train["target_config"] != config or tuple(train["features"]) != FEATURES:
        raise ValueError("Target or feature layout mismatch")
    model, _ = load_target(args.target)
    lm = model.language_model
    if weight.shape != (len(FEATURES) * lm.args.hidden_size, lm.args.hidden_size):
        raise ValueError("Readout shape mismatch")
    sampler = make_sampler(temp=1.0, top_p=0.95, top_k=64)
    groups, reference, candidate, greedy, parity = [], [], [], [], []
    times = []
    for meta, data in batches(sys.stdin.buffer, "validation"):
        for k in ("target_config", "top_k", "temperature", "top_p", "kv"):
            if train[k] != meta[k]:
                raise ValueError(f"Training and validation disagree on {k}")
        prev, mid, labels = [mx.array(unpack(data[k])).astype(mx.bfloat16) for k in ("prev", "mid", "label")]
        anchor = mx.array(data["anchor"])
        emb = lm.model.embed_norm(lm.model.embed_tokens(anchor))
        if not np.array_equal(np.array(emb.astype(mx.bfloat16).view(mx.uint16)), data["embed"]):
            raise ValueError("Anchor embedding mismatch")
        target = data["target_ids"], data["target_p"]
        reference.append(overlap(*target, data["draft_ids"], data["draft_p"]))
        predicted = predict(lm, weight, prev, mid, anchor)
        mx.eval(predicted)
        # Recompute the target from its stored post-norm states to bound shape-dependent rounding.
        for x, results in [(labels, parity), (predicted, candidate)]:
            outputs = []
            for start in range(0, len(x), 32):
                logits = head(lm, x[start:start + 32, None, :])
                ids, logp = support(logits, sampler)
                outputs.append((np.array(ids), np.array(mx.exp(logp))))
            ids, probs = (np.concatenate(z) for z in zip(*outputs))
            results.append(overlap(*target, ids, probs))
            if results is candidate:
                greedy.append(ids[:, 0] == target[0][:, 0])
        groups.append({"rows": len(anchor), "dflash": float(reference[-1].mean()),
                       "readout": float(candidate[-1].mean()), "target_replay": float(parity[-1].mean())})
        if not times:
            b = meta["batch"]
            if len(anchor) < b:
                raise ValueError("Insufficient validation anchors for latency measurement")
            for i in range(36):
                mx.synchronize()
                start = time.perf_counter()
                h = predict(lm, weight, prev[:b], mid[:b], anchor[:b])
                ids, logp = support(head(lm, h[:, None]), sampler)
                pick = mx.random.categorical(logp)
                token = mx.take_along_axis(ids, pick[:, None], axis=-1)
                mx.eval(token, ids, logp)
                mx.synchronize()
                if i >= 6:
                    times.append(round((time.perf_counter() - start) * 1000, 4))
    if not groups:
        raise ValueError("Empty validation stream")
    result = {"groups": groups, "training_rows": train["training_rows"], "target_config": config,
              "validation_rows": sum(g["rows"] for g in groups), "batch": b,
              "dflash": float(np.concatenate(reference).mean()), "readout": float(np.concatenate(candidate).mean()),
              "readout_argmax": float(np.concatenate(greedy).mean()), "target_replay": float(np.concatenate(parity).mean()),
              "median_ms": statistics.median(times), "times_ms": times, "peak_bytes": mx.get_peak_memory()}
    args.receipt.write_text(json.dumps(result, indent=1) + "\n")
    print({k: v for k, v in result.items() if k not in ("times_ms", "groups")})


def windows(args):
    """Screen how much target context the pretrained draft trunk needs for its first proposal."""
    from omlx.speculative.dflash import load_dflash_drafter, selection
    from omlx.utils.sampling import make_sampler

    mx.set_cache_limit(512 * 1024**2)
    mx.random.seed(args.seed)
    model, tokenizer = load_target(args.target)
    draft = load_dflash_drafter(str(args.draft), model, tokenizer=tokenizer, quant_enabled=True)
    net = draft.model
    sampler = make_sampler(temp=1.0, top_p=0.95, top_k=64)
    groups = encode_prompts(tokenizer, args.target, "validation", 3, args.groups, 384)
    stops = json.loads((args.target / "generation_config.json").read_text())["eos_token_id"]
    widths = (1, 4, 16, 64)
    times = {width: [] for width in widths}
    scores = {width: [] for width in (*widths, "reference")}
    for i, group in enumerate(groups):
        ids = mx.array([row for _, row in group], dtype=mx.int32)
        history = None
        outputs = {width: [] for width in widths}

        def probe(step, context, x, outputs=outputs):
            nonlocal history
            history = context if history is None else mx.concatenate([history, context], axis=1)
            history = mx.contiguous(history[:, -max(widths):])
            if step % args.stride:
                return
            mx.eval(history, x)
            for width in widths:
                mx.synchronize()
                start = time.perf_counter()
                block = mx.concatenate([x, mx.full_like(x, net.config.mask_token_id)], axis=1)
                h = net._hidden(block, history[:, -width:], net.make_cache())[:, 1:]
                proposals = selection.select_fused(net.candidate_selector, h, net._logits(h), x[:, 0], [sampler] * 3)
                tok = mx.stack([t for t, _ in proposals])
                idx = mx.stack([q.ids[0] for _, q in proposals])
                probs = mx.exp(mx.stack([q.logq[0] for _, q in proposals]))
                mx.eval(tok, idx, probs)
                mx.synchronize()
                times[width].append(1000 * (time.perf_counter() - start))
                outputs[width].append((np.array(idx), np.array(probs)))

        data = capture(model.language_model, ids, args.steps, sampler, draft, mx.random.key(args.seed + i), stops, probe)
        pos = np.concatenate([np.arange(n) for n in data["lengths"]])
        use = pos % args.stride == 0
        target = data["target_ids"][use], data["target_p"][use]
        scores["reference"].extend(overlap(*target, data["draft_ids"][use], data["draft_p"][use]).tolist())
        for width in widths:
            valid = np.arange(0, args.steps, args.stride)[None] < data["lengths"][:, None]
            idx, prob = (np.stack(values, axis=1)[valid] for values in zip(*outputs[width]))
            scores[width].extend(overlap(*target, idx, prob).tolist())
    result = {"rows": len(scores["reference"]), "stride": args.stride, "batch": 3, "block": 2,
              "overlap": {k: statistics.mean(v) for k, v in scores.items()},
              "median_ms": {k: statistics.median(v[3:] or v) for k, v in times.items()}}
    args.receipt.write_text(json.dumps(result, indent=1) + "\n")
    print(result)
