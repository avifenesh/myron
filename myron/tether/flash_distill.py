"""Distill the Flash sampling distribution from frozen readouts without re-running the backbone."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from myron.quant.artifacts import sha, verify_file
from myron.quant.flash_pack import _write, check_memory, limit_cuda, read_dense
from myron.quant.flash_probe import environment
from .flash import FlashTether, anchors, prefix_yield


def _filtered(logits, min_p):
    relative = (logits.float() - logits.amax(-1, keepdim=True).float()).exp_()
    relative.masked_fill_(relative < min_p, 0.)
    return relative, relative.sum(-1, keepdim=True)


def soft_targets(logits, keep=128, min_p=.005):
    """Keep top probabilities with the full min-p denominator, including mass outside the saved IDs."""
    if not 0 < min_p <= 1 or not 1 <= keep <= logits.shape[-1]:
        raise ValueError("invalid Flash probability cutoff or support")
    relative, mass = _filtered(logits, min_p)
    weights, ids = relative.topk(keep, dim=-1)
    return ids.int(), weights / mass


def shortlist_targets(ids, probabilities, inverse, size, saturated, complete):
    """Keep the exact teacher mass the draft can reach, without conditioning on shortlist membership."""
    mapping = inverse[ids.long()]
    # The last column absorbs all out-of-vocabulary entries and is never read.
    dense = probabilities.new_zeros((*ids.shape[:-1], size+1))
    dense.scatter_(-1, mapping.masked_fill(mapping < 0, size), probabilities.masked_fill(mapping < 0, 0.))
    dense = dense[..., :size]
    dense[saturated] = complete
    return dense


def _observed_mass(values, ids, observed, inverse):
    if ids is not None:
        return (values * (ids == observed[..., None])).sum(-1)
    index = inverse[observed]
    return values.gather(-1, index.clamp_min(0)[..., None]).squeeze(-1) * (index >= 0)


def overlap(logits, ids, probs, observed, inverse, *, serving=False):
    """Sum accepted mass on known prefixes. Other accepted histories receive no credit for later slots."""
    q = logits.float()
    if serving:
        # Ascending vocabulary IDs resolve ties at the 64-candidate boundary.
        order = q.argsort(dim=-1, descending=True, stable=True)[..., :64]
        top = q.gather(-1, order)
        weights = (top - top[..., :1]).exp()
        weights = torch.where(weights >= .005, weights, 0.)
        q = torch.zeros_like(q).scatter_(-1, order, weights / weights.sum(-1, keepdim=True))
    else:
        q = q.softmax(-1)
    if ids is None:
        common = torch.minimum(probs, q)
    else:
        labels = inverse[ids.long()]
        common = torch.minimum(probs, q.gather(-1, labels.clamp_min(0))) * (labels >= 0)
    alpha = common.sum(-1)
    step = _observed_mass(common, ids, observed, inverse)
    path = torch.cat((torch.ones_like(step[..., :1]), step[..., :-1].cumprod(-1)), -1)
    return alpha, 1 + (path * alpha).sum(-1)


def objective(logits, ids, probs, observed, inverse):
    """Use soft cross-entropy for missing support and reward overlap along observed branches."""
    logq = F.log_softmax(logits.float(), dim=-1)
    if ids is None:
        ce = -(logq * probs).sum(-1)
    else:
        labels = inverse[ids.long()]
        ce = -(logq.gather(-1, labels.clamp_min(0)) * probs * (labels >= 0)).sum(-1)
    mass = _observed_mass(probs, ids, observed, inverse) * (inverse[observed] >= 0)
    reach = torch.cat((torch.ones_like(mass[..., :1]), mass[..., :-1].cumprod(-1)), -1)
    _, progress = overlap(logits, ids, probs, observed, inverse)
    return (ce * reach).sum() / reach.sum() - (progress - 1).mean()


def _features(base):
    meta = json.loads((base / "harvest.json").read_text())
    path = base / "features.safetensors"
    if sha(path) != meta["feature_sha256"]:
        raise ValueError("changed Flash feature archive")
    data = load_file(path, device="cuda:0")
    sizes = [meta[k] for k in ("dev_rows", "test_rows", "train_rows")]
    if (any(n <= 0 for n in sizes) or sum(sizes) != len(meta["domains"]) or len(data["tokens"]) != sum(sizes)
            or int(data["mask"].sum()) != meta["positions"] or meta["truncated_questions"]):
        raise ValueError("inconsistent Flash replay splits or masks")
    return meta, data


@torch.no_grad()
def project(base, pack, out):
    start = time.monotonic()
    meta, data = _features(base)
    manifest = pack / "myron-flash.json"
    if sha(manifest) != meta["source"]:
        raise ValueError("teacher pack differs from the feature archive")
    dense = pack / "dense.safetensors"
    verify_file(dense, json.loads(manifest.read_text())["files"][dense.name])
    with safe_open(dense, framework="pt", backend="pread") as source:
        head = read_dense(source, "output.weight", "cuda")
    hidden = data["hidden"][:, :-1].flatten(0, 1)
    gold = data["teacher"][:, :-1].flatten()
    keep = data["mask"][:, 1:]
    ids, probs = [], []
    for pos in range(0, len(hidden), 512):
        logits = F.linear(hidden[pos:pos+512], head).float()
        if not torch.equal(logits.argmax(-1), gold[pos:pos+512]):
            raise ValueError(f"teacher mode changed at batch offset {pos}")
        i, p = soft_targets(logits)
        ids.append(i)
        probs.append(p)
        del logits
    scores = torch.cat(probs).view(*keep.shape, -1)
    indices = torch.cat(ids).view_as(scores)
    row_mass = scores.sum(-1)
    mass = row_mass[keep]
    if not (torch.isfinite(mass).all() and (mass > 0).all() and (mass <= 1.00001).all()):
        raise ValueError("invalid min-p target mass")
    path = out / "targets.partial"
    save_file({"ids": indices, "probabilities": scores}, path)
    by_domain = {}
    for domain in sorted(set(meta["domains"])):
        rows = torch.tensor([name == domain for name in meta["domains"]], device=keep.device)
        subset = row_mass[rows][keep[rows]]
        by_domain[domain] = dict(positions=len(subset), mean_retained=float(subset.mean()),
                                 below_99=int((subset < .99).sum()))
    report = dict(**environment(), source=meta["source"], features=meta["feature_sha256"], sha256=sha(path),
                  positions=len(mass), modes_checked=len(gold), support=scores.shape[-1], min_p=.005,
                  mean_retained=float(mass.mean()), min_retained=float(mass.min()),
                  below_99=int((mass < .99).sum()), peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                  by_domain=by_domain, truncated_replies=meta["truncated_replies"],
                  seconds=time.monotonic()-start)
    path.replace(out / "targets.safetensors")
    _write(out / "targets.json", report)
    print(report, flush=True)


@torch.no_grad()
def complete(base, pack, out):
    """Reproject only rows that filled the initial support. Preserve the original soft-label archive."""
    start = time.monotonic()
    meta, data = _features(base)
    info = json.loads((out / "targets.json").read_text())
    path = out / "targets.safetensors"
    config = json.loads((base / "draft.json").read_text())
    if (info["features"] != meta["feature_sha256"] or sha(path) != info["sha256"]
            or sha(pack / "myron-flash.json") != meta["source"] or config["source"] != meta["source"]
            or sha(base / "draft.safetensors") != config["sha256"]):
        raise ValueError("unexpected teacher or shortlist identity")
    targets = load_file(path, device="cuda:0")
    vocab = load_file(base / "draft.safetensors", device="cuda:0")["vocabulary"].sort().values
    mask = data["mask"][:, 1:]
    saturated = mask & (targets["probabilities"][..., -1] > 0)
    dense = pack / "dense.safetensors"
    verify_file(dense, json.loads((pack / "myron-flash.json").read_text())["files"][dense.name])
    with safe_open(dense, framework="pt", backend="pread") as src:
        head = read_dense(src, "output.weight", "cuda")
    selected = data["hidden"][:, :-1][saturated]
    parts = []
    for pos in range(0, len(selected), 512):
        batch = selected[pos:pos+512]
        logits = F.linear(F.pad(batch, (0, 0, 0, 512-len(batch))), head)[:len(batch)].float()
        if not torch.equal(logits.argmax(-1), data["teacher"][:, :-1][saturated][pos:pos+512]):
            raise ValueError("reprojected teacher mode differs")
        weights, mass = _filtered(logits, info["min_p"])
        saved_ids = targets["ids"][saturated][pos:pos+512]
        saved = targets["probabilities"][saturated][pos:pos+512]
        torch.testing.assert_close(weights.gather(1, saved_ids.long())/mass, saved, rtol=1.e-6, atol=1.e-8)
        parts.append(weights.index_select(1, vocab) / mass)
    full = torch.cat(parts) if parts else head.new_empty((0, len(vocab)), dtype=torch.float32)
    if not torch.isfinite(full).all() or (full.sum(-1) > 1.00001).any():
        raise ValueError("invalid shortlist mass")
    path = out / "complete.safetensors"
    save_file(dict(vocabulary=vocab, probabilities=full), path)
    report = dict(**environment(), targets=info["sha256"], parent=config["sha256"], sha256=sha(path),
                  recomputed=len(selected), positions=int(mask.sum()),
                  peak_cuda_bytes=torch.cuda.max_memory_allocated(), seconds=time.monotonic()-start)
    _write(out / "complete.json", report)
    print(report, flush=True)


def split_rows(rows, meta, split):
    dev = meta["dev_rows"]
    end = dev + meta["test_rows"]
    ranges = {"train": (end, end + meta["train_rows"]), "dev": (0, dev), "verify": (dev, end)}
    lo, hi = ranges[split]
    return ((rows >= lo) & (rows < hi)).nonzero().flatten()


@torch.no_grad()
def calibrate_head(model, evaluate, temperatures=(1., .9, .8, .7, .6, .5, .4, 1.1, 1.2, 1.4)):
    """Evaluate the stored BF16 head at each temperature, always restoring the source weight."""
    if not temperatures or temperatures[0] != 1. or any(not math.isfinite(t) or t <= 0 for t in temperatures):
        raise ValueError("start with the unscaled head and use finite positive temperatures")
    weight = model.head.weight
    if weight.dtype != torch.bfloat16:
        raise ValueError("calibration requires a BF16 head")
    original = weight.clone()
    trials = []
    try:
        for temperature in temperatures:
            weight.copy_(original.float() / temperature)
            if not weight.isfinite().all():
                raise ValueError("draft temperature produced a nonfinite weight")
            score = evaluate()
            if not all(math.isfinite(score[k]) for k in ("first_overlap", "prefix_mass")):
                raise ValueError("nonfinite draft calibration metric")
            trials.append(dict(temperature=temperature, **score))
    finally:
        weight.copy_(original)
    baseline = trials[0]
    best = max((r for r in trials if r["prefix_mass"] >= baseline["prefix_mass"]),
               key=lambda r: r["first_overlap"])
    return dict(trials=trials, selected=best["temperature"],
                passed=best["first_overlap"] - baseline["first_overlap"] >= .01)


def first_proposal_loss(logits, target, early):
    """Prioritize overlap on the first draw while preserving a gradient for missing support."""
    log_q = F.log_softmax(logits[:, 0].float(), dim=-1)
    p = target[:, 0]
    ce = -(p * log_q).sum(-1)
    common = torch.minimum(p, log_q.exp()).sum(-1)
    weights = 1 + early.float()
    return ((.25 * ce - common) * weights).sum() / weights.sum()


def eligible_first(score, baseline):
    return (score["first_overlap"] - baseline["first_overlap"] >= .01
            and score["early_overlap"] - baseline["early_overlap"] >= .01
            and score["prefix_mass"] >= baseline["prefix_mass"])


def fit(base, out, *, verify, epochs, calibrate=False, single_from=None):
    if calibrate and verify:
        raise ValueError("temperature selection is restricted to development prompts")
    if single_from is not None and (calibrate or out.resolve() in (single_from.resolve(), base.resolve())):
        raise ValueError("one-proposal training needs a separate output directory")
    start = time.monotonic()
    meta, data = _features(base)
    archive = out if single_from is None else single_from
    info = json.loads((archive / "targets.json").read_text())
    if (info["features"] != meta["feature_sha256"] or info["source"] != meta["source"]
            or info["sha256"] != sha(archive / "targets.safetensors") or info["mean_retained"] < .99):
        raise ValueError("mismatched or incomplete Flash distributions")
    targets = load_file(archive / "targets.safetensors", device="cuda:0")
    config = json.loads((base / "draft.json").read_text())
    if config["source"] != meta["source"] or sha(base / "draft.safetensors") != config["sha256"]:
        raise ValueError("baseline draft identity mismatch")
    state = load_file(base / "draft.safetensors", device="cuda:0")
    order = state["vocabulary"].argsort()
    for key in ("vocabulary", "head.weight"):
        state[key] = state[key][order]
    vocab = state["vocabulary"]
    inverse = torch.full((262144,), -1, dtype=torch.long, device="cuda")
    inverse[vocab] = torch.arange(len(vocab), device="cuda")
    supplement = json.loads((archive / "complete.json").read_text())
    path = archive / "complete.safetensors"
    if (supplement["targets"] != info["sha256"] or supplement["parent"] != config["sha256"]
            or supplement["sha256"] != sha(path)):
        raise ValueError("shortlist supplement does not match the target and draft")
    extra = load_file(path, device="cuda:0")
    saturated = data["mask"][:, 1:] & (targets["probabilities"][..., -1] > 0)
    if not torch.equal(vocab, extra["vocabulary"]) or int(saturated.sum()) != len(extra["probabilities"]):
        raise ValueError("inconsistent saturated rows or vocabulary")
    dense = shortlist_targets(targets["ids"], targets["probabilities"], inverse, len(vocab),
                              saturated, extra["probabilities"])
    del targets, extra
    slots = config["slots"]
    rows, pos, modes, observed = anchors(data["tokens"], data["teacher"], data["mask"], slots)
    if single_from is not None:
        parent = json.loads((archive / "draft.json").read_text())
        calibration = json.loads((archive / "calibrate.json").read_text())
        if (parent["parent"] != config["sha256"] or parent["source"] != config["source"]
                or parent["sha256"] != sha(archive / "draft.safetensors")
                or calibration["sha256"] != parent["sha256"] or calibration["split"] != "development"
                or not 0 < calibration["selected"] <= 2):
            raise ValueError("one-proposal parent or development calibration mismatch")
        state = load_file(archive / "draft.safetensors", device="cuda:0")
        if not torch.equal(state["vocabulary"], vocab):
            raise ValueError("one-proposal vocabulary changed")
        config = parent
        # A pending token at index p+1 proposes the next token. A 64-token
        # generation has at most 63 such draws, before any accepted skips.
        starts = data["mask"].int().argmax(1)
        early = pos + 1 - starts[rows] < 63
    offsets = torch.arange(1, slots+1, device="cuda")
    model = FlashTether(vocab, width=config["width"], slots=slots).cuda().bfloat16()
    model.load_state_dict(state)
    selected = split_rows(rows, meta, "verify" if verify else "dev")

    def batch(net, idx):
        r, p = rows[idx], pos[idx]
        logits = net(data["hidden"][r, p], data["embeddings"][r, p+1])
        where = (r[:, None], p[:, None] + offsets)
        return logits, None, dense[where], observed[idx], inverse

    @torch.no_grad()
    def evaluate():
        values = []
        for idx in selected.split(256):
            args = batch(model, idx)
            alpha, progress = overlap(*args, serving=True)
            predicted = vocab[args[0].argmax(-1)]
            greedy = prefix_yield(predicted, modes[idx], observed[idx])
            values.append(torch.stack((alpha[:, 0], progress, greedy.float()), -1))
        scores = torch.cat(values)
        if not torch.isfinite(scores).all():
            raise ValueError("invalid overlap metrics")
        def summarize(part):
            return dict(zip(("first_overlap", "prefix_mass", "replay_yield"), part.mean(0).tolist(), strict=True))
        result = summarize(scores)
        if single_from is not None:
            result["early_overlap"] = float(scores[early[selected], 0].mean())
            result["early_count"] = int(early[selected].sum())
            if not math.isfinite(result["early_overlap"]):
                raise ValueError("no early anchors")
        if verify:
            result["by_domain"] = {}
            for domain in sorted(set(meta["domains"])):
                take = torch.tensor([name == domain for name in meta["domains"]], device=rows.device)[rows[selected]]
                result["by_domain"][domain] = dict(anchors=int(take.sum()), **summarize(scores[take]))
        return result

    baseline = evaluate()
    if verify or calibrate:
        candidate = json.loads((out / "draft.json").read_text())
        if (candidate["parent"] != config["sha256"] or candidate["source"] != meta["source"]
                or candidate["sha256"] != sha(out / "draft.safetensors")):
            raise ValueError("distilled draft identity mismatch")
        saved = load_file(out / "draft.safetensors", device="cuda:0")
        if not torch.equal(saved["vocabulary"], vocab):
            raise ValueError("draft vocabulary changed")
        model.load_state_dict(saved)
        if calibrate:
            report = calibrate_head(model, evaluate)
            report.update(**environment(), split="development", sha256=candidate["sha256"],
                          anchors=len(selected), seconds=time.monotonic()-start,
                          peak_cuda_bytes=torch.cuda.max_memory_allocated())
            _write(out / "calibrate.json", report)
            print(report, flush=True)
            return
        result = evaluate()
        passed = all(result[k] > baseline[k] for k in ("first_overlap", "prefix_mass"))
        if single_from is not None:
            passed = passed and result["early_overlap"] > baseline["early_overlap"]
        report = dict(split="verification", sha256=candidate["sha256"], anchors=len(selected),
                      baseline=baseline, distilled=result, passed=passed)
        _write(out / "verify.json", report)
        print(report)
        if not passed:
            raise ValueError("distilled draft failed held-out overlap gate")
        return

    train = split_rows(rows, meta, "train")
    master = FlashTether(vocab, width=config["width"], slots=slots).cuda()
    master.load_state_dict(state)
    optimizer = torch.optim.AdamW(master.parameters(), lr=8e-5, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * math.ceil(len(train)/256), eta_min=8e-6)
    history = []
    best = baseline["prefix_mass"] if single_from is None else baseline["first_overlap"]
    selected_epoch = None
    for epoch in range(epochs):
        total = torch.zeros((), device="cuda")
        for idx in train[torch.randperm(len(train), device="cuda")].split(256):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                args = batch(master, idx)
            loss = objective(*args)
            if single_from is not None:
                loss = first_proposal_loss(args[0], args[2], early[idx]) + .20 * loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(master.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            total += loss.detach() * len(idx)
        temperatures = (1.,) if single_from is None else tuple(dict.fromkeys((1., calibration["selected"])))
        for temperature in temperatures:
            model.load_state_dict(master.state_dict())
            if temperature != 1.:
                with torch.no_grad():
                    model.head.weight.copy_(master.head.weight / temperature)
            score = evaluate()
            setting = {} if single_from is None else {"head_temperature": temperature}
            history.append(dict(epoch=epoch, train_loss=float(total/len(train)), **setting, **score))
            print(history[-1], flush=True)
            if single_from is None:
                eligible = score["first_overlap"] > baseline["first_overlap"]
                metric = score["prefix_mass"]
            else:
                eligible = eligible_first(score, baseline)
                metric = score["first_overlap"]
            if not eligible or metric <= best:
                continue
            best = metric
            selected_epoch = epoch
            tmp = out / "draft.partial"
            save_file(model.state_dict(), tmp)
            tmp.replace(out / "draft.safetensors")
            _write(out / "draft.json", {**config, **setting, "epoch": epoch, "parent": config["sha256"],
                                         "sha256": sha(out / "draft.safetensors")})
    _write(out / "train.json", dict(**environment(), baseline=baseline, history=history,
                                     train_anchors=len(train), dev_anchors=len(selected),
                                     peak_cuda_bytes=torch.cuda.max_memory_allocated(), seconds=time.monotonic()-start))
    if selected_epoch is None:
        raise ValueError("no epoch passed the development gate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("project", "complete", "train", "verify", "calibrate"))
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pack", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--single-from", type=Path, help="continue a distilled draft for fixed one-token serving")
    args = parser.parse_args()
    if args.epochs < 1 or args.out.resolve() == args.base.resolve():
        parser.error("use a distinct output directory and positive epoch count")
    if args.single_from is not None and args.action not in ("train", "verify"):
        parser.error("--single-from requires train or verify")
    if args.action in ("project", "complete") and not args.pack:
        parser.error("teacher projection requires --pack")
    # These two start a directory. The other steps add to one, and each writes its .json last.
    starts = args.action == "project" or (args.action == "train" and args.single_from is not None)
    if starts:
        # A write that was cut off leaves a .partial file, which the rerun replaces.
        if args.out.exists() and (not args.out.is_dir() or any(p.suffix != ".partial" for p in args.out.iterdir())):
            parser.error(f"--out must be a new or an empty directory, and {args.out} is not")
    elif (args.out / f"{args.action}.json").exists() or (
            args.action == "train" and (args.out / "draft.safetensors").exists()):
        parser.error("refusing to overwrite completed output")
    check_memory("Flash distillation")
    limit_cuda(24)
    torch.manual_seed(1220)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if starts:
        args.out.mkdir(parents=True, exist_ok=True)
    if args.action == "project":
        project(args.base, args.pack, args.out)
    elif args.action == "complete":
        complete(args.base, args.pack, args.out)
    else:
        fit(args.base, args.out, verify=args.action == "verify", epochs=args.epochs,
            calibrate=args.action == "calibrate", single_from=args.single_from)
