"""Measure held-out text-representation drift and optional vocabulary drift before training."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from drinkme.training.data import batch, read_rows
from drinkme.training.qwen import SOURCES, Shards, layer_weights, prepare, sha256, tokenizer


def select(value, sl, size):
    # Keep recursion outside forward: a self-referential local closure can
    # retain every block's complete input until cyclic GC runs.
    if isinstance(value, tuple):
        return tuple(select(v, sl, size) for v in value)
    if isinstance(value, torch.Tensor) and value.ndim > 1 and len(value) == size:
        return value[sl]
    return value


class Streamed(nn.Module):
    """Keep Transformers' forward, but materialize one full layer for all rows."""
    def __init__(self, layer, i, source, profile, micro, refit):
        super().__init__()
        self.layer, self.i, self.source = layer, i, source
        self.profile, self.micro, self.refit = profile, micro, refit

    def forward(self, x, **kwargs):
        if self.layer is None:
            raise RuntimeError("Single-use streamed layer")
        layer = layer_weights(self.source, self.layer, self.i, self.profile, refit=self.refit).eval()
        self.layer = None
        out = torch.empty_like(x)
        for start in range(0, x.shape[0], self.micro):
            sl = slice(start, start + self.micro)

            out[sl] = layer(x[sl], **{k: select(v, sl, len(x)) for k, v in kwargs.items()})
        layer.to("meta")
        if self.i % 8 == 7:
            print(self.profile, self.i + 1, round(torch.cuda.max_memory_allocated() / 2**30, 3), flush=True)
        return out


@torch.no_grad()
def extract(src, profile, data, micro, refit):
    base = prepare(src).eval()
    for i, layer in enumerate(base.layers):
        base.layers[i] = Streamed(layer, i, src, profile, micro, refit)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        output = base(input_ids=data["input_ids"], attention_mask=data["attention_mask"],
                      use_cache=False).last_hidden_state
    if not torch.isfinite(output).all():
        raise ValueError("Non-finite hidden states")
    return output.cpu()


def centered(x):
    return x - x.mean(0)


def geometry(x, y):
    x, y = x.double(), y.double()
    a, b = centered(x), centered(y)
    k, l = a @ a.T, b @ b.T
    return dict(cos=float(F.cosine_similarity(x, y).mean()),
                centered_cos=float(F.cosine_similarity(a, b).mean()),
                linear_cka=float((k * l).sum() / (k.norm() * l.norm())))


def centroid(train, labels, x):
    # A separate frozen-feature check, not the learned 18-way head.
    norms = F.normalize(centered(train))
    centers = torch.stack([norms[labels == i].mean(0) for i in range(18)])
    return F.normalize(x - train.mean(0)) @ F.normalize(centers).T


def representations(x, y, labels, split):
    report = {}
    for name, pool in [("mean", lambda h: h.float().mean(1)), ("last", lambda h: h[:, -1].float())]:
        a, b = pool(x), pool(y)
        base = centroid(a[:split], labels[:split], a[split:]).argmax(1)
        pred = centroid(b[:split], labels[:split], b[split:]).argmax(1)
        report[name] = dict(**geometry(a[split:], b[split:]), reference_correct=int((base == labels[split:]).sum()),
                            candidate_correct=int((pred == labels[split:]).sum()),
                            predictions_equal=int((pred == base).sum()))
    return report


@torch.no_grad()
def vocabulary(head, x, y):
    """Reference || packed, identical unquantized output head and complete vocabulary."""
    sums, overlaps = [], []
    for a, b in zip(x.flatten(0, 1).split(128), y.flatten(0, 1).split(128), strict=True):
        za, zb = [F.linear(t.cuda().float(), head) for t in (a, b)]
        p, q = [F.log_softmax(z, dim=-1) for z in (za, zb)]
        sums.append((p.exp() * (p - q)).double().sum(-1))
        # Define ties by ascending token ID. Sort logits before subtracting
        # any log normalizer that might round close predictions to equality.
        ia, ib = [torch.argsort(t, dim=-1, descending=True, stable=True)[:, :128].contiguous() for t in (za, zb)]
        hits = [ia[:, 0] == ib[:, 0]]
        for k in (5, 10, 128):
            hits.append((ia[:, :k, None] == ib[:, None, :k]).sum((1, 2)))
        overlaps.append(torch.stack(hits, -1))
    kl = torch.cat(sums).view(x.shape[:2]).cpu()
    hits = torch.cat(overlaps).view(*x.shape[:2], 4).cpu()

    def summary(v, h):
        n = v.numel()
        counts = h.flatten(0, 1).sum(0).tolist()
        return dict(positions=n, kl=v.mean().item(), hits=counts,
                    **{f"top{k}": count / (n * k) for count, k in zip(counts, (1, 5, 10, 128), strict=True)})
    return dict(**summary(kl, hits), after_first=summary(kl[:, 1:], hits[:, 1:]),
                rows=[summary(kl[i:i+1], hits[i:i+1]) for i in range(len(kl))])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=SOURCES)
    parser.add_argument("source", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--micro", type=int, default=2)
    parser.add_argument("--length", type=int, default=512)
    parser.add_argument("--profiles", nargs="+", choices=["a100", "l4", "a100-minmax", "l4-minmax"],
                        default=["a100", "l4"])
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--verified", action="store_true", help="Use shards just verified against the same lock")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    src = Shards(args.model, args.source, verify=not args.verified)
    tok = tokenizer(src.name, args.tokenizer or args.source)
    paths = [args.panel / (part + ".jsonl") for part in ("train", "test")]
    train, test = [read_rows(p, tok, args.length) for p in paths]
    split = len(train)
    if any(len(t) != args.length for t, _ in train + test) or set(y for _, y in train) != set(range(18)):
        raise ValueError("Expected complete equal-length examples from all 18 classes")
    if not {tuple(t) for t, _ in train}.isdisjoint({tuple(t) for t, _ in test}):
        raise ValueError("Overlapping train/test inputs")
    data = batch(train + test)
    meta = dict(model=src.name, revision=SOURCES[src.name].revision, device=torch.cuda.get_device_name(),
                torch=torch.__version__, micro=args.micro, train=split, test=len(test), length=args.length,
                panel_sha256=[sha256(p) for p in paths],
                input_sha256=hashlib.sha256(data["input_ids"].cpu().numpy().tobytes()).hexdigest())
    print(json.dumps(meta), flush=True)
    start = time.perf_counter()
    ref = extract(src, "bf16", data, args.micro, 0)
    for arm in args.profiles:
        profile = arm.split("-")[0]
        refit = 0 if arm.endswith("-minmax") else 2
        gc.collect()
        candidate = extract(src, profile, data, args.micro, refit)
        rep = representations(ref, candidate, data["labels"].cpu(), split)
        print(arm, rep, flush=True)
        head = src.tensor("lm_head.weight").to("cuda", torch.float32)
        scores = vocabulary(head, ref[split:], candidate[split:])
        del head
        report = dict(**meta, arm=arm, refit=refit, representations=rep, vocabulary=scores)
        (args.out / f"{arm}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(arm, {k: v for k, v in scores.items() if k != "rows"}, time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()
