"""Stream the pinned Flash checkpoint through replay conversations, then train Tether."""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from myron.quant.artifacts import sha, verify_file
from myron.quant.flash import REVISION, clamped_relu2, decode
from myron.quant.flash_eval import block, read, route_inputs, route_output, tokenizer
from myron.quant.flash_pack import (
    FORMAT, _layer_name, _write, check_memory, expert_index, limit_cuda, read_dense, read_expert,
)
from myron.quant.flash_probe import environment
from .flash import FlashTether, anchors, loss, prefix_yield

DOMAINS_SHA = "565216c71c8b0272245268da4e423cd25228bab006f3a320d8976706c170f428"
MERGED_SHA = "4c7c9d665f3c8c19a4cfb6d505e928ef11a019be3cd202c734dfcce3e0577b21"


def reserved_prompts(path):
    """Exclude every original test prompt, including duplicates before length filtering."""
    rows = []
    excluded = set()
    for part in ("pilot", "domains", "turns"):
        with gzip.open(path.with_name(part + ".jsonl.gz")) as stream:
            rows.extend(line.strip() for line in stream if line.strip())
        if part == "pilot":
            test = np.random.default_rng(42).permutation(len(rows))[:math.ceil(len(rows) * .02)]
            excluded.update(json.loads(rows[i])["prompt_sha256"] for i in test)
    random.Random(42).shuffle(rows)
    if hashlib.sha256(b"\n".join(rows) + b"\n").hexdigest() != MERGED_SHA:
        raise ValueError("original Tether replay order changed")
    test = np.random.default_rng(42).permutation(len(rows))[:math.ceil(len(rows) * .01)]
    excluded.update(json.loads(rows[i])["prompt_sha256"] for i in test)
    return excluded


def chat_replay(messages, encode, length, *, reasoning):
    """Render one text turn with the Flash template's settings, instruction and reasoning segments."""
    if len(messages) != 2 or [m["role"] for m in messages] != ["user", "assistant"]:
        return None
    question = encode(messages[0]["content"])
    if not question or len(question) > length // 3:
        return None
    reply = messages[1]
    text = reply.get("reasoning_content" if reasoning else "content") or ""
    answer = encode(text)
    if len(answer) < (length // 3 if reasoning else min(48, length // 3)):
        return None
    settings = json.dumps({"reasoning_effort": "high" if reasoning else "low"})
    prefix = [1, 36, *encode(settings), 37, 3, *question, 4]
    # The archive has partial generations. Never synthesize a terminal token for an incomplete reply.
    continuation = [34, *answer] if reasoning else answer
    if len(prefix) + 4 > length:
        return None
    ids = (prefix + continuation)[:length]
    mask = [len(prefix) <= i < len(ids) for i in range(length)]
    return ids + [0] * (length - len(ids)), mask, len(prefix) + len(continuation) > length


def examples(path, encode, per_domain, length):
    if sha(path) != DOMAINS_SHA:
        raise ValueError("expected the registered Nemotron Tether domains training archive")
    groups = collections.defaultdict(list)
    questions = set()
    seen = reserved_prompts(path)
    with gzip.open(path) as src:
        records = [json.loads(line) for line in src]
    random.Random(1220).shuffle(records)
    for rec in records:
        domain = rec["domain"]
        if len(groups[domain]) >= per_domain:
            continue
        prompt = rec["prompt_sha256"]
        msgs = rec["messages"]
        if prompt in seen:
            continue
        reasoning = len(groups[domain]) % 4 != 0
        row = chat_replay(msgs, encode, length, reasoning=reasoning)
        if row is None:
            continue
        question = tuple(encode(msgs[0]["content"]))
        if question in questions:
            continue
        seen.add(prompt)
        questions.add(question)
        ids, mask, truncated = row
        groups[domain].append((ids, mask, domain, prompt, reasoning, truncated))
    if len(groups) != 4 or min(map(len, groups.values())) != per_domain:
        raise ValueError("insufficient distinct replay examples")
    return [row for batch in zip(*groups.values()) for row in batch]


def split_sizes(per_domain):
    if per_domain < 3:
        raise ValueError("need training, development and verification examples in each domain")
    held = max(1, per_domain // 10) * 4
    return held, held, per_domain * 4 - 2 * held


def chunk_gdp(q, k, v, beta, decay):
    from fla.ops.gated_delta_product import chunk_gated_delta_product

    def expand(t):
        return t.transpose(2, 3).flatten(1, 2).contiguous()

    out, _ = chunk_gated_delta_product(q.contiguous(), expand(k), expand(v), decay.log().contiguous(),
                                       expand(beta), num_householder=3, use_qk_l2norm_in_kernel=True)
    return out


@torch.inference_mode()
def grouped_shortcut(streams, get, bank, *, sequences=32, max_rows=4096):
    """Dispatch one layer's independent shortcut routes together, preserving router-slot reduction order."""
    if sequences <= 0 or max_rows <= 0 or not len(streams) or not streams.shape[1]:
        raise ValueError("expected a nonempty batch and positive chunk capacities")
    if streams.shape[0] * streams.shape[1] > 196608:
        raise ValueError("Flash shortcut replay exceeds the 196608-token memory budget")
    chunks = streams.split(sequences)
    inputs = [route_inputs(chunk, get) for chunk in chunks]
    z, ids, weights = (torch.cat(parts) for parts in zip(*inputs))
    del inputs
    slots = z.new_empty((ids.numel(), z.shape[-1]))
    order = ids.flatten().argsort(stable=True)
    counts = ids.flatten().bincount().tolist()
    for expert, positions in enumerate(order.split(counts)):
        if not len(positions):
            continue
        up, su, down, sd, *groups = bank(expert)
        u = decode(up, su).to(z.dtype)
        d = decode(down, sd, *groups).to(z.dtype)
        for part in positions.split(max_rows):
            x = z.index_select(0, part // ids.shape[-1])
            y = clamped_relu2(x @ u.mT) @ d.mT
            slots.index_copy_(0, part, y)
        del u, d
    # Bound the FP32 expansion of the ten routes for each token.
    slots = slots.view(*ids.shape, z.shape[-1])
    step = sequences * streams.shape[1]
    result = torch.cat([route_output(v, w, get) for v, w in
                        zip(slots.split(step), weights.split(step), strict=True)])
    return result.view(*streams.shape[:2], -1), ids


@torch.inference_mode()
def harvest(pack, data, run, count, length):
    if count * 4 * length > 196608:
        raise ValueError("Flash harvest exceeds the 196608-token memory budget")
    limit_cuda(48)
    # Preserve FP32 partial sums across split-K tiles, as in the compact serving projections.
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    started = time.monotonic()
    manifest = json.loads((pack / "myron-flash.json").read_text())
    if manifest["format"] != FORMAT or manifest["revision"] != REVISION:
        raise ValueError("unexpected Flash checkpoint")
    rows = examples(data, tokenizer(pack / "tekken.json"), count, length)
    tokens = torch.tensor([r[0] for r in rows], device="cuda")
    mask = torch.tensor([r[1] for r in rows], device="cuda")
    ndev, ntest, ntrain = split_sizes(count)
    if len({r[3] for r in rows}) != len(rows):
        raise ValueError("overlapping training, development or verification prompts")
    pattern = json.loads((pack / "params.json").read_text())["hybrid_layer_pattern"]
    verify_file(pack / "dense.safetensors", manifest["files"]["dense.safetensors"])
    with safe_open(pack / "dense.safetensors", framework="pt", backend="pread") as dense:
        def get(name):
            return read_dense(dense, name, "cuda")

        embed = get("tok_embeddings.weight")[tokens]
        s = embed.unsqueeze(-2).expand(-1, -1, 3, -1).contiguous()
        for layer, kind in enumerate(pattern):
            if kind not in ("M", "*"):
                continue
            check_memory(f"teacher {layer}", report=True)
            keys = {k.partition("::")[0] for k in dense.keys()}
            prefix = f"layers.{layer}."
            parts = {k[len(prefix):]: get(k) for k in keys if k.startswith(prefix)}
            other = f"layers.{layer + 1}."
            plain = other + "ffn.ffn.w1.weight" in keys
            if plain:
                parts.update({k[len(other):]: get(k) for k in keys if k.startswith(other)})
            path = pack / _layer_name(layer)
            shortcut = None
            if path.name in manifest["files"]:
                verify_file(path, manifest["files"][path.name])
                with safe_open(path, framework="pt", backend="pread") as shard:
                    index = expert_index(shard)
                    shortcut, _ = grouped_shortcut(
                        s, parts.__getitem__, lambda i: read_expert(shard, i, device="cuda", index=index)
                    )
            for first in range(0, len(s), 32):
                chunk = s[first:first + 32]
                check_memory(f"teacher {layer}")
                y, _ = block(chunk, parts.__getitem__, None, kind == "M", plain, recurrent=chunk_gdp,
                             shortcut=None if shortcut is None else shortcut[first:first + 32])
                if not torch.isfinite(y).all():
                    raise ValueError(f"nonfinite feature at layer {layer}")
                chunk.copy_(y)
                del y, chunk
            del shortcut, parts
            print("teacher", layer, round(time.monotonic() - started, 1), torch.cuda.max_memory_allocated(), flush=True)
        h = read(s, get("wide_residual_readout.read_logit"), get("norm.weight"))
        del s
        head = get("output.weight")
        greedy, nll = [], []
        for hidden, gold in zip(h[:, :-1].flatten(0, 1).split(512), tokens[:, 1:].flatten().split(512)):
            logits = torch.nn.functional.linear(hidden, head).float()
            greedy.append(logits.argmax(-1))
            nll.append(torch.nn.functional.cross_entropy(logits, gold, reduction="none"))
        teacher = torch.zeros_like(tokens)
        teacher[:, :-1] = torch.cat(greedy).view_as(tokens[:, 1:])
        token_nll = torch.cat(nll).view_as(tokens[:, 1:])
        mean_nll = float(token_nll[mask[:, 1:]].mean())
        by_domain = {}
        for domain in sorted({r[2] for r in rows}):
            ix = torch.tensor([r[2] == domain for r in rows], device="cuda")
            scored = mask[ix, 1:]
            by_domain[domain] = dict(positions=int(scored.sum()), nll=float(token_nll[ix][scored].mean()),
                                     agreement=float((teacher[ix, :-1] == tokens[ix, 1:])[scored].float().mean()))
        if not 0 < mean_nll < 7 or not all(0 < entry["nll"] < 7 for entry in by_domain.values()):
            print("teacher domain metrics", by_domain, flush=True)
            raise ValueError(f"unusable teacher mean NLL: {mean_nll}")
        path = run / "features.safetensors"
        save_file(dict(tokens=tokens, mask=mask, teacher=teacher, hidden=h.contiguous(), embeddings=embed), path)
        report = dict(**environment(), source=sha(pack / "myron-flash.json"), domains=[r[2] for r in rows],
                      dev_rows=ndev, test_rows=ntest, train_rows=ntrain, feature_sha256=sha(path),
                      positions=int(mask.sum()), replay_nll=mean_nll, by_domain=by_domain,
                      reasoning_rows=sum(r[4] for r in rows), truncated_replies=sum(r[5] for r in rows),
                      truncated_questions=0, template="flash-tekken-single-turn",
                      bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                      peak_cuda_reserved=torch.cuda.max_memory_reserved(),
                      peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                      seconds=time.monotonic() - started, train_source_sha256=DOMAINS_SHA)
        _write(run / "harvest.json", report)
        print("teacher replay", mean_nll, report["positions"])


def train(run, epochs, width, slots, shortlist):
    torch.manual_seed(1220)
    started = time.monotonic()
    meta = json.loads((run / "harvest.json").read_text())
    path = run / "features.safetensors"
    if sha(path) != meta["feature_sha256"]:
        raise ValueError("changed replay features")
    features = load_file(path, device="cuda:0")
    rows, pos, targets, observed = anchors(features["tokens"], features["teacher"], features["mask"], slots)
    train_ids = (rows >= meta["dev_rows"] + meta["test_rows"]).nonzero().flatten()
    dev = (rows < meta["dev_rows"]).nonzero().flatten()
    ranks = targets[train_ids, 0].bincount(minlength=262144).argsort(descending=True, stable=True)
    vocab = ranks[:shortlist]
    inverse = torch.full_like(ranks, -1)
    inverse[vocab] = torch.arange(len(vocab), device="cuda")
    model = FlashTether(vocab, width=width, slots=slots).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0004, fused=True)
    initial = model.anchor.weight.detach().clone()
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * math.ceil(len(train_ids) / 384),
                                                        eta_min=3e-5)

    def predict(batch):
        r, p = rows[batch], pos[batch]
        with torch.autocast("cuda", torch.bfloat16):
            return model(features["hidden"][r, p].float(), features["embeddings"][r, p + 1].float())

    def metrics(ids):
        y = prefix_yield(ids, targets[dev], observed[dev]).float()
        name = meta["domains"]
        domain = [name[i] for i in rows[dev].tolist()]
        return {d: float(y[[k == d for k in domain]].mean()) for d in sorted(set(domain))}

    baseline = metrics(vocab[0].expand_as(targets[dev]))
    history, best = [], 0.
    for epoch in range(epochs):
        total = 0.
        for batch in train_ids[torch.randperm(len(train_ids), device="cuda")].split(384):
            optimizer.zero_grad(set_to_none=True)
            value = loss(predict(batch), targets[batch], observed[batch], inverse)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            total += value.detach() * len(batch)
        if torch.equal(model.anchor.weight, initial):
            raise ValueError("Tether did not update")
        with torch.no_grad():
            picks = torch.cat([vocab[predict(b).argmax(-1)] for b in dev.split(384)])
            scores = metrics(picks)
        score = sum(scores.values()) / len(scores)
        history.append(dict(epoch=epoch, train_loss=float(total / len(train_ids)), dev=scores))
        if score > best:
            best = score
            saved = {k: v.bfloat16() if v.is_floating_point() else v for k, v in model.state_dict().items()}
            tmp = run / "draft.partial"
            save_file(saved, tmp)
            tmp.replace(run / "draft.safetensors")
            _write(run / "draft.json", dict(model_type="mistral5_flash_tether", width=width, slots=slots,
                                            source=meta["source"], epoch=epoch, shortlist=shortlist,
                                            sha256=sha(run / "draft.safetensors")))
        print(history[-1], flush=True)
        _write(run / "train.json", dict(**environment(), history=history, frequency_control=baseline,
                                        dev_anchors=len(dev), train_anchors=len(train_ids),
                                        peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                                        seconds=time.monotonic() - started))


@torch.no_grad()
def verify(run):
    config = json.loads((run / "draft.json").read_text())
    meta = json.loads((run / "harvest.json").read_text())
    if config["source"] != meta["source"] or sha(run / "draft.safetensors") != config["sha256"]:
        raise ValueError("Tether model identity mismatch")
    path = run / "features.safetensors"
    if sha(path) != meta["feature_sha256"]:
        raise ValueError("Tether feature identity mismatch")
    weights = load_file(run / "draft.safetensors", device="cuda:0")
    model = FlashTether(weights["vocabulary"], width=config["width"], slots=config["slots"]).cuda().bfloat16()
    model.load_state_dict(weights)
    model.eval()
    start = meta["dev_rows"]
    n = meta["test_rows"]
    with safe_open(path, framework="pt") as src:
        f = {k: src.get_slice(k)[start:start + n].cuda() for k in src.keys()}
    rows, pos, targets, observed = anchors(f["tokens"], f["teacher"], f["mask"], config["slots"])
    ids = []
    for r, p in zip(rows.split(384), pos.split(384)):
        logits = model(f["hidden"][r, p], f["embeddings"][r, p + 1])
        if not torch.isfinite(logits).all():
            raise ValueError("invalid draft logits")
        ids.append(model.vocabulary[logits.argmax(-1)])
    predictions = torch.cat(ids)
    score = prefix_yield(predictions, targets, observed)
    control = prefix_yield(model.vocabulary[0].expand_as(targets), targets, observed)
    domains = meta["domains"][start:start + n]
    by_domain = {}
    for name in sorted(set(domains)):
        use = torch.tensor([d == name for d in domains], device=rows.device)[rows]
        by_domain[name] = dict(anchors=int(use.sum()), replay_yield=float(score[use].float().mean()),
                               frequency_yield=float(control[use].float().mean()))
    result = dict(sha256=config["sha256"], split="verification", by_domain=by_domain,
                  anchors=len(rows), first=float((predictions[:, 0] == targets[:, 0])
                                                                          .float().mean()),
                  replay_yield=float(score.float().mean()), frequency_yield=float(control.float().mean()),
                  passed=bool(score.sum() > control.sum()))
    _write(run / "verify.json", result)
    print(result)
    if not result["passed"]:
        raise ValueError("draft failed the replay control")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["harvest", "train", "verify"])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--per-domain", type=int, default=128)
    parser.add_argument("--length", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--slots", type=int, default=3)
    parser.add_argument("--shortlist", type=int, default=8192)
    args = parser.parse_args()
    args.run.mkdir(exist_ok=True, parents=True)
    if args.action == "harvest":
        if not args.pack or not args.data or args.per_domain < 3 or not 32 <= args.length <= 2048:
            parser.error("harvest needs a checkpoint, archive, >=3 rows/domain and 32 to 2048 tokens")
        harvest(args.pack, args.data, args.run, args.per_domain, args.length)
    elif args.action == "verify":
        verify(args.run)
    else:
        train(args.run, args.epochs, args.width, args.slots, args.shortlist)


if __name__ == "__main__":
    main()
