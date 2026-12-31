"""Compare the PyTorch reader against a separately captured MLX forward."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from .objective import ordered_topk
from .tree import corrected, grow
from .weights import _expand


def _paths(tokens, parents):
    """Ignore sibling storage order, retaining the complete predecessor chain."""
    paths = []
    for i, (token, parent) in enumerate(
        zip(tokens.tolist(), parents.tolist(), strict=True)
    ):
        if (i == 0 and parent != -1) or (i and not 0 <= parent < i):
            raise ValueError("tree parent is not an earlier node")
        paths.append((paths[parent] if i else ()) + (token,))
    return set(paths[1:])


def _similarity(x, y):
    # A large flattened BF16 activation can lose several digits in a
    # single-precision norm. This diagnostic runs once, off the hot path.
    x = x.double().flatten()
    y = y.flatten().to(x)
    if x.shape != y.shape or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("bad oracle output")
    return {
        "cosine": float(F.cosine_similarity(x, y, dim=0)),
        "relative_l2": float((x - y).norm() / y.norm().clamp_min(1e-10)),
    }


@torch.no_grad()
def parity(model, path, *, teacher=None):
    """Isolate the draft on identical hidden states before testing the teacher.

    Shortlist path replay fixes both candidate IDs and the prior token at each
    slot. End-to-end agreement is a separate serving gate.
    """
    snap = load_file(str(path))
    cfg = model.cfg
    if snap["layers"].tolist() != list(cfg.taps):
        raise ValueError("oracle and checkpoint capture different layers")
    base = model.fc.weight
    x = snap["ids"].long().to(base.device)
    context = snap["taps"].to(base)
    anchor = torch.tensor([len(x)], device=x.device)
    h = model.context(context)
    metrics = {"context": _similarity(h, snap["fused"])}
    report = {"prompt_tokens": len(x), "metrics": metrics, "blocks": {}}
    if teacher is not None:
        indices = torch.arange(len(x) - len(snap["final"]), len(x), device=x.device)
        ref = teacher.replay(x, start=0, end=len(x), positions=indices)
        for i, tap in enumerate(cfg.taps):
            sl = slice(i * cfg.hidden, (i + 1) * cfg.hidden)
            metrics[f"layer{tap}"] = _similarity(ref.taps[:, sl], context[:, sl])
        metrics["final"] = _similarity(ref.final, snap["final"])
        logits = teacher.logits(ref.final)
        metrics["teacher"] = _similarity(logits[-1], snap["teacher_logits"])
        report["teacher_top1"] = int(
            (logits.argmax(-1).cpu() == snap["teacher_top"]).sum()
        )
        report["teacher_rows"] = len(indices)
    for width in (8, 16):

        def get(key, width=width):
            return snap[f"w{width}.{key}"].to(x.device)

        emb = get("emb").to(base)
        states = model(h, emb[None], anchor)[0, 1:]
        metrics[f"hidden{width}"] = _similarity(states, get("h"))
        cand = get("candidates").long()
        prev = get("prev").long()
        if (
            not torch.equal(prev[1:], get("path")[:-1].long())
            or prev[0] != snap["anchor"].item()
        ):
            raise ValueError(
                "oracle path does not contain the anchor and chosen predecessors"
            )
        selected = get("head").to(base).reshape(*cand.shape, cfg.hidden)
        if teacher is not None:
            block = torch.full(
                (width,), cfg.mask_token, dtype=torch.long, device=x.device
            )
            block[0] = prev[0]
            torch.testing.assert_close(teacher.embed[block], emb, atol=0, rtol=0)
            torch.testing.assert_close(teacher.head[cand], selected, atol=0, rtol=0)
        if not (cand == get("path")[:, None].long()).any(-1).all():
            raise ValueError(
                "oracle selected a token absent from its own candidate list"
            )
        unary = (states[:, None].float() * selected.float()).sum(-1).to(states.dtype)
        sel = model.candidate_selector
        scores = corrected(sel, sel.hidden_projection(states), prev, cand, unary)
        actual = cand.gather(1, scores.argmax(-1, keepdim=True)).squeeze(1)
        metrics[f"unary{width}"] = _similarity(unary, get("unary"))
        metrics[f"score{width}"] = _similarity(scores, get("score"))
        reference = get("path").long()
        exact = corrected(
            sel, sel.hidden_projection(get("h").to(base)), prev, cand, get("unary")
        )
        exact_ids = cand.gather(1, exact.argmax(-1, keepdim=True)).squeeze(1)
        report["blocks"][width] = {
            "slots": len(cand),
            "selector_only": int((exact_ids == reference).sum()),
            "fixed_candidates": int((actual == reference).sum()),
        }
        block_report = report["blocks"][width]
        # The oracle records an unfiltered full-head forward. Keep the
        # fixed-candidate checks as isolation tests, then allow *any* row
        # of the training head to displace a recorded candidate.
        if teacher is not None:
            full_logits = (states @ teacher.head.T).float()
            full = ordered_topk(full_logits, cfg.top_k)
            raw = full_logits.gather(-1, full)
            projected = sel.hidden_projection(states)
            full_scores = corrected(sel, projected, prev, full, raw)
            chosen = full.gather(1, full_scores.argmax(-1, keepdim=True)).squeeze(1)
            # Only the oMLX tree capture uses an ordered top-k operation.
            # Standalone MLX partitions the same IDs into arbitrary columns.
            if f"w{width}.tree_tokens" in snap:
                block_report["full_topk"] = int((full == cand).all(-1).sum())
            block_report["full_membership"] = int(
                (full.sort(-1).values == cand.sort(-1).values).all(-1).sum()
            )
            block_report["full_choices"] = int((chosen == reference).sum())
            if f"w{width}.logits" in snap:
                metrics[f"full_logits{width}"] = _similarity(full_logits, get("logits"))
                direct = (get("h").to(base) @ teacher.head.T).float()
                metrics[f"same_hidden_head{width}"] = _similarity(direct, get("logits"))
                same = ordered_topk(direct, cfg.top_k)
                if f"w{width}.tree_tokens" in snap:
                    block_report["same_hidden_topk"] = int((same == cand).all(-1).sum())
                else:
                    block_report["same_hidden_membership"] = int(
                        (same.sort(-1).values == cand.sort(-1).values).all(-1).sum()
                    )
        if f"w{width}.tree_tokens" in snap:
            if f"w{width}.logits" in snap:
                top = ordered_topk(get("logits"), cfg.top_k)
                block_report["oracle_topk"] = int((top == cand).all(-1).sum())
                words = _expand(
                    get("packed"),
                    get("scales"),
                    get("biases"),
                    64,
                    base.device,
                    base.dtype,
                )
                torch.testing.assert_close(words, selected[0], atol=0, rtol=0)
            topology = get("tree_paths").cpu().tolist()
            parents = torch.tensor(
                [
                    (int(mask) ^ (1 << i)).bit_length() - 1
                    for i, mask in enumerate(topology)
                ],
                device=x.device,
            )
            cases = [
                ("tree_only", get("projected"), cand, get("unary")),
                (
                    "tree_fixed",
                    model.candidate_selector.hidden_projection(states),
                    cand,
                    unary,
                ),
            ]
            if teacher is not None:
                cases.append(("tree_full", projected, full, raw))
            reference_paths = _paths(get("tree_tokens"), parents)
            for label, gate, ids, u in cases:
                tree_ids, edges, reach = grow(
                    model.candidate_selector, gate[None], ids[None], u[None], prev[:1]
                )
                same = (tree_ids[0] == get("tree_tokens")) & (edges[0] == parents)
                report["blocks"][width][label] = int(same[1:].sum())
                block_report[label + "_paths"] = len(
                    reference_paths & _paths(tree_ids[0], edges[0])
                )
                metrics[f"{label}{width}"] = _similarity(reach[0], get("tree_reach"))
    report["same_input_match"] = all(
        all(
            b[key] == b["slots"]
            for key in ("selector_only", "tree_only", "oracle_topk")
            if key in b
        )
        for b in report["blocks"].values()
    )
    report["discrete_match"] = all(
        all(n == b["slots"] for n in b.values()) for b in report["blocks"].values()
    ) and (teacher is None or report["teacher_top1"] == report["teacher_rows"])
    return report
