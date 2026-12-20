"""Project held-out Flash readouts into private, token-aligned serving probes."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

from .artifacts import sha, verify_file
from .flash_native import validate_reference
from .flash_pack import limit_cuda, read_dense


@torch.no_grad()
def project_reference(hidden, tokens, mask, teacher, head, domains):
    """Use the hidden row immediately before each gold token, including the instruction boundary."""
    if (tokens.ndim != 2 or mask.shape != tokens.shape or mask.dtype != torch.bool
            or tokens.shape != teacher.shape or hidden.shape[:2] != tokens.shape
            or len(domains) != len(tokens) or not domains or head.shape[0] < 20):
        raise ValueError("expected aligned Flash verification rows")
    starts = mask.int().argmax(1)
    if (starts < 1).any() or (starts + 32 >= tokens.shape[1]).any():
        raise ValueError("verification prompt or reply is too short")
    rows = torch.arange(len(tokens), device=tokens.device)
    if not mask[rows[:, None], starts[:, None] + torch.arange(33, device=tokens.device)].all():
        raise ValueError("verification reply has an incomplete prefix")
    records = []
    for offset in (0, 16, 32):
        pos = starts + offset
        logits = torch.nn.functional.linear(hidden[rows, pos - 1], head).float()
        if not torch.equal(logits.argmax(-1), teacher[rows, pos - 1]):
            raise ValueError("verification reprojection changed a stored teacher mode")
        lp = logits.log_softmax(-1)
        values, ids = lp.topk(20, dim=-1)
        gold = tokens[rows, pos]
        gold_lp = lp[rows, gold]
        for i, end in enumerate(pos.tolist()):
            records.append(dict(row=i, domain=domains[i], offset=offset, prompt=tokens[i, :end].tolist(),
                                gold=int(gold[i]), gold_lp=float(gold_lp[i]), ids=ids[i].tolist(),
                                lps=values[i].tolist()))
    return records


def build_reference(base, pack):
    meta = json.loads((base / "harvest.json").read_text())
    features = base / "features.safetensors"
    manifest = pack / "myron-flash.json"
    if (meta["source"] != sha(manifest) or meta["feature_sha256"] != sha(features)
            or meta["truncated_questions"] or meta["template"] != "flash-tekken-single-turn"):
        raise ValueError("incompatible Flash harvest or checkpoint")
    first, count = meta["dev_rows"], meta["test_rows"]
    stop = first + count
    if min(first, count, meta["train_rows"]) <= 0 or stop + meta["train_rows"] != len(meta["domains"]):
        raise ValueError("invalid verification split")
    dense = pack / "dense.safetensors"
    verify_file(dense, json.loads(manifest.read_text())["files"][dense.name])
    with safe_open(dense, framework="pt", backend="pread") as f:
        head = read_dense(f, "output.weight", "cuda")
    with safe_open(features, framework="pt") as f:
        if f.get_slice("tokens").get_shape()[0] != len(meta["domains"]):
            raise ValueError("feature rows differ from the declared split")
        data = {k: f.get_slice(k)[first:stop].cuda() for k in ("hidden", "tokens", "mask", "teacher")}
    records = project_reference(**data, head=head, domains=meta["domains"][first:stop])
    reference = dict(source=meta["source"], feature=meta["feature_sha256"], held_out=True,
                     never_train=True, records=records)
    validate_reference(reference)
    return reference


def check_reference(actual, frozen):
    """Check modes, prefixes and likelihoods, allowing equivalent IDs tied at the top-20 cutoff."""
    if validate_reference(actual) != validate_reference(frozen):
        raise ValueError("verification segments changed")
    for key in ("source", "feature"):
        if actual[key] != frozen[key]:
            raise ValueError("verification source changed")
    peak = 0.
    tied = 0
    for a, b in zip(actual["records"], frozen["records"], strict=True):
        if any(a[k] != b[k] for k in ("row", "domain", "offset", "prompt", "gold")) or a["ids"][0] != b["ids"][0]:
            raise ValueError("verification input or top token changed")
        left, right = (dict(zip(x["ids"], x["lps"], strict=True)) for x in (a, b))
        peak = max(peak, abs(a["gold_lp"]-b["gold_lp"]), *(abs(x-y) for x,y in zip(a["lps"], b["lps"], strict=True)))
        for token in left.keys() | right.keys():
            peak = max(peak, abs(left.get(token, a["lps"][-1]) - right.get(token, b["lps"][-1])))
        tied += left.keys() != right.keys()
    if peak > 1e-5:
        raise ValueError(f"verification likelihoods changed by {peak}")
    return dict(positions=len(actual["records"]), max_logprob_error=peak, cutoff_tie_rows=tied)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("pack", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--check", type=Path)
    args = parser.parse_args()
    limit_cuda(10)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    result = build_reference(args.base, args.pack)
    if args.check:
        print(check_reference(result, json.loads(args.check.read_text())), sha(args.check))
    else:
        with os.fdopen(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as stream:
            json.dump(result, stream, allow_nan=False)
        print(len(result["records"]), sha(args.output))
