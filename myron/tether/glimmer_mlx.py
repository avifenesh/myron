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
    copy_bound,
    cycle_screen,
    overlap,
    prompts,
    resume,
    token_digest,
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
    states = [SimpleNamespace(uid=i, depth_sizer=None, draft_sampler=None) for i in range(batch)]
    requests = [SimpleNamespace(tokens=[tokens], samplers=[sampler]) for tokens in ids.tolist()] if draft else []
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
            if probe is not None:
                probe(j, mx.concatenate(hidden[:-1], axis=-1), x)
            jobs = []
            for i, token in enumerate(x[:, 0].tolist()):
                requests[i].tokens[0].append(token)
                jobs.append((requests[i], states[i], [h[i:i+1] for h in hidden[:-1]], x[i], None))
            draft.draft(jobs)
            pending["draft_ids"] = mx.stack([s.draft_accept_lps.ids[0] for s in states])
            pending["draft_p"] = mx.exp(mx.stack([s.draft_accept_lps.logq[0] for s in states]))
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
        groups = encode_prompts(tokenizer, args.target, args.split, args.batch,
                                args.groups + args.skip_groups, args.max_prompt)[args.skip_groups:]
        meta = {"split": args.split, "groups": args.groups, "batch": args.batch, "steps": args.steps,
                "seed": args.seed, "target_config": hashlib.sha256((args.target / "config.json").read_bytes()).hexdigest(),
                "mlx": mx.__version__, "device": mx.device_info()["device_name"], "kv": "affine8",
                "top_k": 64, "top_p": 0.95, "temperature": 1.0}
        if args.skip_groups:
            meta["skip_groups"] = args.skip_groups
        if draft:
            meta["reference"] = "omlx.draft"
            meta["block"] = draft._next_block([SimpleNamespace(depth_sizer=None)] * args.batch)
            meta["draft_config"] = hashlib.sha256((args.draft / "config.json").read_bytes()).hexdigest()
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
            key = mx.random.key(args.seed + args.skip_groups + i)
            data = capture(model.language_model, ids, args.steps, sampler, draft, key, stops)
            data["prompts"] = np.array([digest for digest, _ in group])
            data["token_digest"] = np.array(token_digest(group))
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


def one_slot(weights, previous, embedding):
    """MLX equivalent of FlashTether.forward with exactly one slot."""
    from mlx import nn

    inputs = [mx.fast.rms_norm(x, None, 1e-6) for x in (previous, embedding)]
    h = mx.concatenate(inputs, axis=-1) @ weights["anchor.weight"].T
    gate, value = mx.split(h @ weights["gate.weight"].T, 2, axis=-1)
    h = h + nn.silu(gate) * value
    slot = (h @ weights["mix.weight"].T) + weights["slot"] + h
    refined = slot + nn.silu(slot) @ weights["refine.weight"].T
    return mx.fast.rms_norm(refined, None, 1e-6) @ weights["head.weight"].T


def load_slot(bundle):
    weights = {k: mx.array(bundle[k]) for k in ("anchor.weight", "gate.weight", "mix.weight", "slot",
                                               "refine.weight", "head.weight")}
    probe = mx.array(bundle["probe"])
    # Check the algebra in FP32 before measuring the reduced-precision Metal path.
    with mx.stream(mx.cpu):
        logits = one_slot(weights, probe[0], probe[1])
    expected = bundle["ref"]
    error = float(np.max(np.abs(np.asarray(logits) - expected)))
    if not error < 1e-3:
        raise ValueError(f"CPU and MLX readouts disagree: {error}")
    vocab = bundle["vocabulary"]
    if len(vocab) != logits.shape[-1] or not np.all(vocab[1:] > vocab[:-1]) or vocab[0] < 0:
        raise ValueError("Invalid shortlist")
    packed = {k: v.astype(mx.bfloat16) for k, v in weights.items()}
    actual = one_slot(packed, *probe.astype(mx.bfloat16)).astype(mx.float32)
    deployed_error = float(np.max(np.abs(np.asarray(actual) - expected)))
    if not np.isfinite(deployed_error):
        raise ValueError("Non-finite BF16 logits")
    return packed, mx.array(vocab, mx.int32), error, deployed_error


def score(args):
    from omlx.utils.sampling import make_sampler

    with np.load(args.weights, allow_pickle=False) as bundle:
        train = json.loads(str(bundle["metadata"]))
        soft = train.get("architecture") == "FlashTether"
        if soft:
            weights, vocab, error, deployed_error = load_slot(bundle)
        else:
            weight = mx.array(bundle["weight"]).astype(mx.bfloat16)
    config = hashlib.sha256((args.target / "config.json").read_bytes()).hexdigest()
    if train["target_config"] != config or (not soft and tuple(train["features"]) != FEATURES):
        raise ValueError("Target or feature layout mismatch")
    mx.set_cache_limit(512 * 1024**2)
    model, _ = load_target(args.target)
    lm = model.language_model
    if not soft and weight.shape != (len(FEATURES) * lm.args.hidden_size, lm.args.hidden_size):
        raise ValueError("Readout shape mismatch")
    if soft and int(vocab[-1]) >= lm.args.vocab_size:
        raise ValueError("Shortlist exceeds target vocabulary")
    sampler = make_sampler(temp=1.0, top_p=0.95, top_k=64)

    def propose(previous, middle, token):
        if soft:
            embedding = lm.model.embed_norm(lm.model.embed_tokens(token))
            logits = one_slot(weights, previous, embedding)
            ids, logp = support(logits[:, None], sampler)
            return mx.take(vocab, ids), logp
        h = predict(lm, weight, previous, middle, token)
        return support(head(lm, h[:, None]), sampler)

    groups, reference, candidate, greedy, parity = [], [], [], [], []
    retained, positions, prompts_scored, copy_ceiling = [], [], [], []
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
        if soft:
            retained.extend((np.isin(target[0], np.asarray(vocab)) * target[1]).sum(-1).tolist())
        reference.append(overlap(*target, data["draft_ids"], data["draft_p"]))
        # Recompute the target from its stored post-norm states to bound shape-dependent rounding.
        for results in (parity, candidate):
            outputs = []
            for start in range(0, len(anchor), meta["batch"]):
                ix = slice(start, start + meta["batch"])
                if results is parity:
                    ids, logp = support(head(lm, labels[ix, None]), sampler)
                else:
                    ids, logp = propose(prev[ix], mid[ix], anchor[ix])
                outputs.append((np.array(ids), np.array(mx.exp(logp))))
            ids, probs = (np.concatenate(z) for z in zip(*outputs))
            results.append(overlap(*target, ids, probs))
            if results is candidate:
                greedy.append(ids[:, 0] == target[0][:, 0])
                copy_ceiling.append(copy_bound(*target, ids, probs, data["anchor"], data["lengths"].tolist()))
        start = 0
        for length in data["lengths"].tolist():
            ix = slice(start, start + length)
            if length:
                prompts_scored.append({"rows": length, "dflash": float(reference[-1][ix].mean()),
                                       "readout": float(candidate[-1][ix].mean())})
                positions.extend(range(length))
            start += length
        groups.append({"rows": len(anchor), "dflash": float(reference[-1].mean()),
                       "readout": float(candidate[-1].mean()), "target_replay": float(parity[-1].mean())})
        if not times:
            b = meta["batch"]
            if len(anchor) < b:
                raise ValueError("Insufficient validation anchors for latency measurement")
            for i in range(36):
                mx.synchronize()
                start = time.perf_counter()
                ids, logp = propose(prev[:b], mid[:b], anchor[:b])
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
    if soft:
        result["export_max_error"] = error
        result["bf16_probe_max_error"] = deployed_error
        result["architecture"] = train["architecture"]
        result["shortlist_target_mass"] = statistics.mean(retained)
    result["validation"] = meta
    result["by_prompt"] = prompts_scored
    result["recent_64_mixture_upper_bound"] = float(np.concatenate(copy_ceiling).mean())
    result["prompt_wins"] = sum(p["readout"] > p["dflash"] for p in prompts_scored)
    after = np.array(positions) >= 3
    if after.any():
        result["after_first_three"] = {name: float(np.concatenate(v)[after].mean())
                                       for name, v in [("dflash", reference), ("readout", candidate)]}
    if args.stages:
        result["fixed_overlap_estimates"] = cycle_screen(json.loads(args.stages.read_text()), b, result["dflash"],
                                                         result["readout"], result["median_ms"])
    args.receipt.write_text(json.dumps(result, indent=1) + "\n")
    print({k: v for k, v in result.items() if k not in ("times_ms", "groups", "by_prompt")})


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
    block_size = draft._next_block([SimpleNamespace(depth_sizer=None)] * 3)
    widths = (1, 4, 16, 64, draft.ring_slots)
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
                masks = mx.full((3, block_size - 1), net.config.mask_token_id, dtype=mx.int32)
                block = mx.concatenate([x, masks], axis=1)
                h = net._hidden(block, history[:, -width:], net.make_cache())[:, 1:]
                logits = net.lm_head(h) * net.config.output_multiplier if draft.post_softcap else net._logits(h)
                proposals = selection.select_fused(net.candidate_selector, h, logits, x[:, 0], [sampler] * 3,
                                                    post_softcap=draft.post_softcap, valid_vocab_size=draft.valid_vocab_size)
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
    result = {"rows": len(scores["reference"]), "stride": args.stride, "batch": 3, "block": block_size,
              "groups": args.groups, "steps": args.steps, "seed": args.seed, "peak_bytes": mx.get_peak_memory(),
              "overlap": {k: statistics.mean(v) for k, v in scores.items()},
              "median_ms": {k: statistics.median(v[3:] or v) for k, v in times.items()}}
    args.receipt.write_text(json.dumps(result, indent=1) + "\n")
    print(result)
