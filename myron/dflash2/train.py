"""Fine-tune a DFlash2 drafter against Qwen4 as served (provider sampling), online.

Each step:
  1. The FP8 target (vLLM, in process) prefills a packed batch of regenerated conversations.
     Hooks keep the five tap features (input of attention at layer tap+1) and the final hidden.
  2. Teacher distributions come from the target head with the serving sampler applied
     (regen.SAMPLING): the presence penalty on tokens the response already holds (non-thinking
     1.5), temperature, top_k 20, top_p (thinking 1.0/0.95, non-thinking 0.7/0.8). That is the
     distribution memra's rejection test verifies against, so acceptance at a slot is
     sum_c min(p_serve(c), q(c)).
  3. The drafter runs blocks [anchor, MASK x 7] at up to --anchors anchors per sequence.
     Loss per slot i (weight exp(-(i-1)/gamma)):
       unary:    soft cross-entropy of p_serve against softmax(unary / T) over the vocabulary
       selector: soft cross-entropy of p_serve against the selector softmax over the unary
                 top-16 (predecessor = the sampled token before the slot, as in serving)
  4. Held-out metric: alpha_i = sum_c min(p_serve, q_serve) with q_serve the selector
     softmax at T and the 0.9 proposal nucleus (memra's MEMRA_Q4E_PROPOSAL_TOP_P), and the
     expected tokens per round tau, the mean over blocks of 1 + sum_k prod_{i<=k} alpha_i.
     The held-out rows are whole conversations (agent sessions, where the shard names them), and
     every domain gives its share. Each checkpoint keeps digests of its conversations in
     row_split.npz. A run that starts from it keeps its held-out rows and holds out none that it was
     trained on. A checkpoint from before 2026-12-31 has no such file. To write one, repeat the
     command that made it with --record-split and the number of training rows in its log. That works
     for a run from before 2026-12-30. The code of that day drew the held-out rows in another way.
     The same completes the record of a later run whose --init had no file then.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import time
from collections import Counter
from dataclasses import replace
from itertools import accumulate
from operator import mul
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from myron.contracts.leak_guard import row_is_held_out
from myron.contracts.library_bridge import training_blocked
from myron.contracts.row_split import (
    SPLIT_FILE,
    RowSplit,
    digest,
    hold_out,
    record_run,
    short_name,
    unfinished_records,
)

from .model import D2Config, DFlash2, export_state_dict, load_export, param_count
from .regen import SAMPLING

MIN_RESPONSE_TOKENS = 16


def conversation(prompt: list[int]) -> int:
    """Digest of the conversation a prompt belongs to: of its user turn before the first assistant turn.

    Each further call of an agent re-sends that turn as it was. The rest of the prompt is no safe key: the system
    prompt can carry a per-request value, and the history is rendered without its reasoning or with old tool results
    cleared, so one call's prompt need not be a prefix of the next. In the Qwen template the prompt's first token
    opens every turn and the prompt ends with an open assistant turn, whose first two tokens therefore mark the
    earlier ones. A prompt without such turns is its own key.
    """
    turns = [i for i, t in enumerate(prompt) if t == prompt[0]]
    header = prompt[turns[-1]:turns[-1] + 2]
    k = next(k for k, i in enumerate(turns) if prompt[i:i + 2] == header)
    return digest(np.array(prompt[turns[k - 1]:turns[k]] if k else prompt, dtype=np.int64).tobytes())


def load_rows(pattern: str, max_len: int, keep_length_cut: bool = False) -> tuple[list[dict], dict[str, int]]:
    """Load regen shards. Returns (rows, counts) where counts says what was cut or dropped and why.
    A row's "group" is its conversation. All calls of an agent session, where the shard names it, get the conversation
    that most of them belong to. The name itself says little: every agent run numbers its sessions from s0000.

    Rows longer than max_len keep the whole prompt and lose the end of the response. The teacher is
    causal, so every kept position has the same features and next-token target as in the full row,
    and seq_loss only places anchors and targets inside the row. A row is dropped when its prompt
    leaves fewer than MIN_RESPONSE_TOKENS response tokens inside max_len.

    A row whose generation stopped at the regen cap (finish == "length") is excluded unless
    keep_length_cut, but only when that cut falls inside the kept window; a longer one is truncated
    before the cut like any other long row.

    A shard below a NEVER-TRAIN marker, or a row marked as held out, raises PermissionError.
    """
    rows = []
    sessions: dict[tuple, Counter] = {}  # how many calls of a session belong to each conversation
    counts = {"read": 0, "kept": 0, "truncated": 0, "finish_length": 0, "dropped_length_cut": 0,
              "dropped_prompt_too_long": 0, "dropped_short": 0, "finish_missing": 0}
    for f in sorted(glob.glob(pattern)):
        if training_blocked(Path(f)):
            raise PermissionError(f"Training on {f} refused: it belongs to a NEVER-TRAIN, held-out or sealed asset")
        with open(f) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if row_is_held_out(r):
                    raise PermissionError(f"Training on {f} refused: it has a row marked as held out or never-train")
                counts["read"] += 1
                group = conversation(r["prompt_ids"])
                if r.get("session"):
                    calls = sessions.setdefault((f, r["session"]), Counter())
                    calls[group] += 1
                    group = (f, r["session"])
                finish = r.get("finish")
                if finish is None:
                    counts["finish_missing"] += 1
                cut = finish == "length"
                counts["finish_length"] += cut
                p0 = len(r["prompt_ids"])
                resp = r["response_ids"]
                if len(resp) < MIN_RESPONSE_TOKENS:
                    counts["dropped_short"] += 1
                    continue
                if max_len - p0 < MIN_RESPONSE_TOKENS:
                    counts["dropped_prompt_too_long"] += 1
                    continue
                truncated = p0 + len(resp) > max_len
                if cut and not truncated and not keep_length_cut:
                    counts["dropped_length_cut"] += 1
                    continue
                if truncated:
                    resp = resp[: max_len - p0]
                    counts["truncated"] += 1
                rows.append({"ids": r["prompt_ids"] + resp, "p0": p0, "thinking": bool(r["thinking"]),
                             "domain": r.get("domain"), "group": group, "truncated": truncated,
                             "length_cut": cut and not truncated})
    for r in rows:
        if calls := sessions.get(r["group"]):
            r["group"] = max(calls, key=lambda c: (calls[c], c))
    counts["kept"] = len(rows)
    counts["conversations"] = len({r["group"] for r in rows})
    if counts["read"] == 0:
        raise FileNotFoundError(f"no regen rows matched --data {pattern!r}")
    return rows, counts


def rows_of_earlier_run(rows: list[dict], trained: int, held: int, keep_length_cut: bool) -> list[dict]:
    """The rows of a run from before 2026-12-30 that trained on `trained` rows and held out `held`.

    `rows` are all rows that load_rows gives with keep_length_cut. Until 2026-12-26 it left out the rows over max_len and
    kept every row that stopped at the regen cap. One row more or less changes the whole draw.
    """
    later = [r for r in rows if keep_length_cut or not r["length_cut"]]
    earlier = [r for r in rows if not r["truncated"]]
    counts = f"{len(later) - held} training rows since 26 December and {len(earlier) - held} before"
    if trained + held not in (len(later), len(earlier)):
        raise ValueError(f"--record-split {trained}: with this data and these options a run had {counts}. It needs the "
                         "command of the run, its data and the number of rows in its log")
    if len(later) == len(earlier) and later != earlier:
        raise ValueError(f"--record-split {trained}: a run had {counts}. They are not the same rows, so both are possible "
                         "and nothing can be recorded")
    return later if len(later) == trained + held else earlier


def scores_in(path: Path) -> list[dict]:
    """The lines with a tau in a train.jsonl or a receipt.json."""
    return [r for r in map(json.loads, path.read_text().splitlines()) if "tau" in r] if path.is_file() else []


def runs_in(log: Path) -> tuple[int, list[list[dict]]]:
    """How many runs a train.jsonl has, and the scores of those that got to their first evaluation. The others left no
    checkpoint."""
    runs: list[list[dict]] = []
    for line in scores_in(log):
        if line["step"] == 0 or not runs:
            runs.append([])
        runs[-1].append(line)
    return len(runs), [run for run in runs if run[-1]["step"]]


def drew_by_domain(checkpoint: Path, out: Path) -> bool:
    """Whether `checkpoint` is from 30 or 31 December 2026, when the trainer drew the held-out rows by domain.

    The tau of such a run is a mean over blocks. An older one follows from the mean acceptance of each slot. best/ has
    its scores beside it. last/ is from the last run in the log of `out`.
    """
    runs = [scores_in(checkpoint / "receipt.json"), *runs_in(out / "train.jsonl")[1][-1:],
            *map(scores_in, sorted(out.glob("*/receipt.json")))]
    scores = next(filter(None, runs), None)
    if not scores:
        raise ValueError(f"{out} has no train.jsonl or receipt.json of the run. The tau in it tells in which way the run "
                         "drew its held-out rows")
    return not math.isclose(scores[-1]["tau"], 1 + sum(accumulate(scores[-1]["alpha"], mul)), rel_tol=1e-6)


def of_one_run(out: Path, unfinished: dict[Path, RowSplit | None], start: str) -> dict[Path, RowSplit | None]:
    """The checkpoints in `unfinished` that a run from `start` can have made. The others are left out, and it says why.

    A run that does not beat its start writes last/ alone, so best/ can be from an earlier one. A run that was stopped can
    leave best/ alone, so last/ can be from an earlier one too.
    """
    records = {d: old for d, old in unfinished.items() if old}
    records = {d: old for d, old in records.items() if old.start == start} or records
    before = all(old.both_sides for old in records.values())  # a run from before the change writes no record itself
    own: dict[Path, RowSplit | None] = {}
    for d, old in unfinished.items():
        if d in records or (before and not old):
            own[d] = old
        elif old:
            print(f"[d2] {d} is left out: the run that made it began {old.origin}")
        else:
            print(f"[d2] {d} is left out: it has no {SPLIT_FILE}, so it is from an earlier run. To record that one, move "
                  f"{' and '.join(map(str, records))} away and repeat its command")
    best, last, log = out / "best", out / "last", out / "train.jsonl"
    kept, (began, runs) = scores_in(best / "receipt.json"), runs_in(log)
    if {best, last} <= own.keys():
        why = hint = ""
        if own[best] and own[last]:  # a run writes the same one to both
            why = f"their {SPLIT_FILE} files differ" if own[best].to_bytes() != own[last].to_bytes() else ""
        elif kept and runs and kept[0]["tau_base"] != runs[-1][0]["tau"]:
            why = f"that of best/ began at tau {kept[0]['tau_base']}, and the last one in train.jsonl at {runs[-1][0]['tau']}"
            hint = ". If the last run in train.jsonl was stopped before it wrote last/, delete its lines instead"
        elif len(runs) > 1 and (last / "model.safetensors").stat().st_mtime < (best / "model.safetensors").stat().st_mtime:
            why = "last/ is older, and a run writes it at its end"
        if why:
            raise ValueError(f"{best} and {last} are of two runs: {why}. Move the one that this command did not make away and "
                             f"repeat it{hint}")
    if before and began != 1:
        print(f"[d2] {log} has the scores of {f'{began} runs' if began else 'no run'}. If another command than this one "
              f"made {' or '.join(map(str, own))}, delete the {SPLIT_FILE} there and repeat that one")
    return own


def split_held(rows: list[dict], n: int, rng: random.Random, start: RowSplit) -> tuple[list[dict], list[dict]]:
    """(held, train): whole conversations, from each domain its share of n rows. See `hold_out` for what the record of
    the start weights changes.

    By domain, because a draw over all conversations often misses the few agent sessions among thousands of single
    prompts.
    """
    seen = set(start.trained.tolist())
    held = hold_out([(r["group"], "", r["domain"]) for r in rows], {"": n}, set(start.validation.tolist()), seen)
    if n and not held:
        raise ValueError(f"--eval-rows {n}: none of the {len(rows)} rows can be held out: a domain needs a conversation to "
                         f"train on, and the --init weights were trained on {sum(r['group'] in seen for r in rows)} rows. "
                         "Add conversations, or pass --eval-rows 0")
    train = [r for r in rows if r["group"] not in held]
    rng.shuffle(train)
    return sorted((r for r in rows if r["group"] in held), key=lambda r: r["group"]), train


def pack(rows: list[dict], budget: int) -> list[list[dict]]:
    out, cur, n = [], [], 0
    for r in rows:
        if cur and n + len(r["ids"]) > budget:
            out.append(cur)
            cur, n = [], 0
        cur.append(r)
        n += len(r["ids"])
    if cur:
        out.append(cur)
    return out


class Teacher:
    def __init__(self, model_path: str, taps: tuple[int, ...], gpu_mem: float, budget: int, max_len: int):
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import LLM

        self.llm = LLM(
            model=model_path, trust_remote_code=True, gpu_memory_utilization=gpu_mem,
            # +1: rows now fill max_len exactly and run() samples one token after them.
            max_model_len=max_len + 1, max_num_batched_tokens=budget, max_num_seqs=256,
            enforce_eager=True, enable_prefix_caching=False,
        )
        runner = self.llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
        lm = runner.model.language_model
        self.backbone = lm.model
        self.embed = self.backbone.embed_tokens.weight.detach()
        self.head = lm.lm_head.weight.detach()
        self.taps = taps
        self.enabled = False
        self.feats: dict[int, list[torch.Tensor]] = {}
        self.final: list[torch.Tensor] = []
        self.ids: list[torch.Tensor] = []
        for i, t in enumerate(taps):
            layer = self.backbone.layers[t + 1]
            mod = getattr(layer, "linear_attn", None) or getattr(layer, "self_attn")
            mod.register_forward_pre_hook(self._tap_hook(i), with_kwargs=True)
        self.backbone.register_forward_hook(self._final_hook, with_kwargs=True)

    def _tap_hook(self, i: int):
        def hook(mod, args, kwargs):
            if self.enabled:
                x = kwargs.get("hidden_states", args[0] if args else None)
                self.feats.setdefault(i, []).append(x.detach().to(torch.bfloat16).clone())
        return hook

    def _final_hook(self, mod, args, kwargs, out):
        if self.enabled:
            o = out[0] if isinstance(out, tuple) else out
            self.final.append(o.detach().to(torch.bfloat16).clone())
            ids = args[0] if args else kwargs.get("input_ids")
            self.ids.append(ids.detach().clone())

    @torch.no_grad()
    def run(self, seqs: list[list[int]]):
        from vllm import SamplingParams, TokensPrompt

        self.feats, self.final, self.ids = {}, [], []
        self.enabled = True
        try:
            self.llm.generate([TokensPrompt(prompt_token_ids=s) for s in seqs],
                              SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False)
        finally:
            self.enabled = False
        ids = torch.cat(self.ids)
        taps = torch.cat([torch.cat(self.feats[i]) for i in range(len(self.taps))], -1)
        final = torch.cat(self.final)
        # The prefill rows hold each sequence contiguously, in some order: align by ids.
        n = ids.shape[0]
        flat = ids.tolist()
        used, out = set(), []
        for s in seqs:
            ln, found = len(s), -1
            for start in range(0, n - ln + 1):
                if start not in used and flat[start] == s[0] and flat[start:start + ln] == s:
                    found = start
                    break
            if found < 0:
                raise RuntimeError("could not align a sequence inside the prefill rows")
            used.add(found)
            out.append((taps[found:found + ln], final[found:found + ln]))
        return out


class MemraTeacher:
    """The served checkpoint as teacher: memra's qwen4exp_teacher prefills each sequence and
    writes the DFlash2 tap columns and the top-K logits per position (the reads and head a
    served round sees). Embedding and head for the drafter come from the BF16 tensors of the
    reference checkpoint (--target)."""

    # k = 32 is the list memra re-ranks under a presence penalty, and the most its teacher writes.
    def __init__(self, bin_path: str, ckpt: str, d2dir: str, ref: str, workdir: str, env: dict,
                 chunk: int = 1024, k: int = 32):
        import subprocess

        from safetensors import safe_open

        idx = json.loads((Path(ref) / "model.safetensors.index.json").read_text())["weight_map"]
        names = {"embed": "model.language_model.embed_tokens.weight", "head": "lm_head.weight"}
        for key, name in names.items():
            with safe_open(str(Path(ref) / idx[name]), "pt", device="cuda") as f:
                setattr(self, key, f.get_tensor(name).to(torch.bfloat16))
        self.dir = Path(workdir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.k = k
        self.proc = subprocess.Popen([bin_path, ckpt, d2dir, str(self.dir), str(chunk), str(k)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                     env={**os.environ, **env}, bufsize=1)
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("memra teacher exited during load")
            if line.startswith("{") and json.loads(line).get("kind") == "ready":
                break
        self.n = 0

    @torch.no_grad()
    def run(self, seqs: list[list[int]]):
        import numpy as np

        out = []
        for s in seqs:
            self.n += 1
            sid = f"s{self.n}"
            self.proc.stdin.write(json.dumps({"id": sid, "ids": s}) + "\n")
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    raise RuntimeError("memra teacher exited")
                if line.startswith("{"):
                    r = json.loads(line)
                    if r.get("id") == sid:
                        break
            t, w = r["rows"], r["width"]
            tp = self.dir / f"{sid}.taps"
            kp = self.dir / f"{sid}.topk"
            taps = torch.from_numpy(np.fromfile(tp, dtype=np.uint16).reshape(t, w).view(np.int16)).cuda().view(torch.bfloat16)
            kb = np.fromfile(kp, dtype=np.uint8)
            ids = torch.from_numpy(kb[: t * self.k * 4].view(np.uint32).astype(np.int64).reshape(t, self.k)).cuda()
            vals = torch.from_numpy(kb[t * self.k * 4:].view(np.float32).reshape(t, self.k).copy()).cuda()
            tp.unlink()
            kp.unlink()
            out.append((taps, (ids, vals)))
        return out


@torch.no_grad()
def serve_dist_topk(ids: torch.Tensor, vals: torch.Tensor, temp: float, top_p: float, top_k: int):
    """Serving sampler from the target's top-K logits (value-descending)."""
    v, i = vals[:, :top_k].float() / temp, ids[:, :top_k]
    p = v.softmax(-1)
    c = p.cumsum(-1)
    keep = (c - p) < top_p
    p = torch.where(keep, p, torch.zeros_like(p))
    return i, p / p.sum(-1, keepdim=True)


@torch.no_grad()
def serve_dist(logits: torch.Tensor, temp: float, top_p: float, top_k: int):
    """Serving sampler distribution: temperature, top-k, top-p. Returns (ids [N,k], probs [N,k])."""
    v, i = (logits.float() / temp).topk(top_k, -1)
    p = v.softmax(-1)
    c = p.cumsum(-1)
    keep = (c - p) < top_p
    p = torch.where(keep, p, torch.zeros_like(p))
    return i, p / p.sum(-1, keepdim=True)


@torch.no_grad()
def serving_target(final, head: torch.Tensor, ids: list[int], p0: int, pos: torch.Tensor, sampling: dict):
    """The served sampler's distribution over the token at each position pos of ids: (ids [N,k], probs [N,k]).

    Row t - 1 of final predicts token t: the target's hidden rows, or its top-K (ids, logits) per row. As in vLLM and
    memra, a presence penalty is subtracted from the logit of every token the response ids[p0:] holds before pos; the
    prompt does not count.
    """
    row, penalty = pos - 1, sampling["presence_penalty"]
    params = (sampling["temperature"], sampling["top_p"], sampling["top_k"])
    if penalty:
        # Where each token first appears in the response; it is penalised at every later position.
        seen: dict[int, int] = {}
        for t in range(p0, len(ids)):
            seen.setdefault(ids[t], t)
        said = torch.tensor(list(seen), device=pos.device)
        first = torch.full((head.shape[0],), len(ids), device=pos.device)
        first[said] = torch.tensor(list(seen.values()), device=pos.device)
    if isinstance(final, tuple):
        cand, logits = final[0][row], final[1][row].float()
        if penalty:
            logits, order = (logits - penalty * (first[cand] < pos[:, None])).sort(-1, descending=True)
            cand = cand.gather(-1, order)
        return serve_dist_topk(cand, logits, *params)
    logits = (final[row] @ head.T).float()
    if penalty:
        logits[:, said] -= penalty * (first[said] < pos[:, None])
    return serve_dist(logits, *params)


def nucleus(q: torch.Tensor, top_p: float) -> torch.Tensor:
    s, idx = q.sort(-1, descending=True)
    keep = (s.cumsum(-1) - s) < top_p
    s = torch.where(keep, s, torch.zeros_like(s))
    out = torch.zeros_like(q).scatter(-1, idx, s)
    return out / out.sum(-1, keepdim=True)


def slot_terms(model, head, h, prev, t_ids, t_p, gold, temp, k, q_top_p, hard, sel_loss="ce"):
    """Unary + selector losses and acceptance for rows h [N,H] (one temperature).
    hard: SpecForge's objective (cross-entropy on the sampled token, selector CE on its
    index among the candidates); else soft targets from the serving distribution."""
    logits = (h.to(head.dtype) @ head.T).float() / temp
    logp = logits.log_softmax(-1)
    if hard:
        unary = -logp.gather(-1, gold[:, None])[:, 0]
    else:
        unary = -(t_p * logp.gather(-1, t_ids)).sum(-1)
    with torch.no_grad():
        cand = logits.topk(k, -1).indices
    sc = model.candidate_selector.scores(h.float(), prev, cand, logits.gather(-1, cand) * temp) / temp
    lq = sc.log_softmax(-1)
    # p_serve restricted to the candidates (mass outside the set is a constant in the loss).
    match = (cand[:, :, None] == t_ids[:, None, :]).float()
    p_c = (match * t_p[:, None, :]).sum(-1)
    if hard:
        hit = cand == gold[:, None]
        sel = -(hit.float() * lq).sum(-1)
    elif sel_loss == "tv":
        # acceptance itself: the rejection test keeps sum_c min(p, q) of the proposal
        sel = -torch.minimum(p_c, lq.exp()).sum(-1)
    elif sel_loss == "tvce":
        sel = -torch.minimum(p_c, lq.exp()).sum(-1) - 0.1 * (p_c * lq).sum(-1)
    else:
        sel = -(p_c * lq).sum(-1)
    with torch.no_grad():
        q = nucleus(lq.exp(), q_top_p)
        alpha = torch.minimum(p_c, q).sum(-1)
        # unary-only proposal over the full vocabulary (no selector), for diagnosis
        qu = logp.gather(-1, t_ids).exp()
        alpha_u = torch.minimum(t_p, qu).sum(-1)
    return unary, sel, torch.stack((alpha, alpha_u, unary.detach(), sel.detach()), -1)


def seq_loss(model, cfg, teacher, taps, final, ids, p0, thinking, anchors_n, gamma, rng, sel_coef,
             q_top_p, train: bool, hard: bool = False, unary_coef: float = 1.0, sel_loss: str = "ce",
             chunk: int = 2048):
    dev = taps.device
    L = len(ids)
    b = cfg.block
    lo = max(p0 - 1, 1)
    cand = list(range(lo, L - 1))
    if not cand:
        return None
    anchors = sorted(rng.sample(cand, min(anchors_n, len(cand))))
    a = torch.tensor(anchors, device=dev)
    sampling = SAMPLING[bool(thinking)]
    temp = sampling["temperature"]
    ids_t = torch.tensor(ids, device=dev)
    blk = torch.full((len(anchors), b), cfg.mask_token, device=dev, dtype=torch.long)
    blk[:, 0] = ids_t[a]
    # The drafter sees at most the last `window` context rows before each block query.
    c0 = max(0, int(a.min()) - cfg.window)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ctx = model.context(taps[c0:int(a.max())])
        out = model(ctx, teacher.embed[blk].to(torch.bfloat16), a, c0)  # [M, b, H]
    slot = torch.arange(1, b, device=dev)
    tgt = a[:, None] + slot[None, :]  # token positions predicted by slots 1..b-1
    valid = tgt < L
    tgt_c = tgt.clamp(max=L - 1)
    h = out[:, 1:].reshape(-1, out.shape[-1])
    prev = ids_t[(tgt_c - 1).reshape(-1)]
    gold = ids_t[tgt_c.reshape(-1)]
    t_ids, t_p = serving_target(final, teacher.head, ids, p0, tgt_c.reshape(-1), sampling)
    w = torch.exp(-(slot.float() - 1) / gamma)[None, :].expand_as(tgt).reshape(-1)
    vm = valid.reshape(-1).float()
    us, ss, al = [], [], []
    for s in range(0, h.shape[0], chunk):
        sl = slice(s, s + chunk)
        args = (h[sl], prev[sl], t_ids[sl], t_p[sl], gold[sl])
        f = lambda hh, pp, ti, tp, gg: slot_terms(model, teacher.head, hh, pp, ti, tp, gg, temp, cfg.top_k, q_top_p, hard, sel_loss)
        u, se, alp = checkpoint(f, *args, use_reentrant=False) if train else f(*args)
        us.append(u); ss.append(se); al.append(alp)
    u, se, alp = torch.cat(us), torch.cat(ss), torch.cat(al)
    denom = (w * vm).sum()
    loss = ((unary_coef * u + sel_coef * se) * w * vm).sum() / denom
    alpha = (alp[:, 0] * vm).reshape(len(anchors), b - 1)
    extra = (alp[:, 1:] * vm[:, None]).sum(0)  # alpha_unary, unary loss, selector loss (sums)
    return loss, alpha.detach(), valid, extra.detach(), vm.sum()


def tau_from(alpha_sum: torch.Tensor, reach_sum: torch.Tensor, n: torch.Tensor) -> tuple[list[float], float]:
    """Mean acceptance per slot, and the mean number of tokens a block commits.

    reach_sum adds up prod_{i<=k} alpha_i of each block, the chance that slot k is reached and accepted. The slots of
    a block are easy or hard together, so the product of the per-slot means is lower and can rank drafters wrongly.
    """
    n = n.clamp(min=1)
    return (alpha_sum / n).tolist(), 1.0 + float((reach_sum / n).sum())


def evaluate(model, cfg, teacher, batches, args):
    model.eval()
    rng = random.Random(7)
    asum = torch.zeros(cfg.block - 1, device="cuda")
    reach = torch.zeros(cfg.block - 1, device="cuda")
    n = torch.zeros(cfg.block - 1, device="cuda")
    lsum, lcount = 0.0, 0
    ex = torch.zeros(3, device="cuda")
    en = torch.zeros((), device="cuda")
    with torch.no_grad():
        for batch in batches:
            feats = teacher.run([r["ids"] for r in batch])
            for r, (taps, final) in zip(batch, feats):
                res = seq_loss(model, cfg, teacher, taps, final, r["ids"], r["p0"], r["thinking"],
                               args.anchors, args.gamma, rng, args.sel_coef, args.q_top_p, False, args.hard, args.unary_coef, args.sel_loss)
                if res is None:
                    continue
                loss, alpha, valid, extra, nv = res
                ex += extra
                en += nv
                lsum += float(loss)
                lcount += 1
                asum += alpha.sum(0)
                reach += alpha.cumprod(-1).sum(0)  # alpha is 0 past the end of the row
                n += valid.float().sum(0)
    model.train()
    if not lcount:  # no rows measure nothing, which is not a tau of 1
        return [math.nan] * (cfg.block - 1), math.nan, math.nan
    a, tau = tau_from(asum, reach, n)
    e = (ex / en.clamp(min=1)).tolist()
    print(f"[d2]   diag alpha_unary {e[0]:.4f} unary_ce {e[1]:.4f} sel_ce {e[2]:.4f}", flush=True)
    return a, tau, lsum / max(lcount, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--init", required=True, help="DFlash2 export dir (config.json + model.safetensors)")
    ap.add_argument("--data", required=True, help="glob of regen shards")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--budget", type=int, default=32768)
    ap.add_argument("--max-len", type=int, default=8192,
                    help="rows longer than this keep the prompt and are cut at max-len (counted as truncated)")
    ap.add_argument("--keep-length-cut", action="store_true",
                    help="train on regen rows that stopped at the output cap (finish=length) inside max-len; "
                         "excluded by default")
    ap.add_argument("--anchors", type=int, default=512)
    ap.add_argument("--gamma", type=float, default=7.0)
    ap.add_argument("--sel-coef", type=float, default=1.0)
    ap.add_argument("--sel-loss", choices=["ce", "tv", "tvce"], default="ce")
    ap.add_argument("--unary-coef", type=float, default=1.0,
                    help="weight of the full-vocabulary unary loss; the proposal is the selector softmax")
    ap.add_argument("--q-top-p", type=float, default=0.9)
    ap.add_argument("--eval-rows", type=int, default=160,
                    help="held-out rows for tau, from each domain in proportion; whole conversations are held out, so a "
                         "domain can give up to one session more, and there are fewer rows when --init was trained on the "
                         "rest")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--gpu-mem", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--hard", action="store_true", help="SpecForge hard-label objective instead of soft serving targets")
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--memra-bin", default="", help="memra qwen4exp_teacher: use the served checkpoint as teacher")
    ap.add_argument("--memra-ckpt", default="")
    ap.add_argument("--memra-env", default="", help="space-separated KEY=VALUE serving env for the teacher")
    ap.add_argument("--memra-dir", default="/dev/shm/d2teacher")
    ap.add_argument("--record-split", type=int, metavar="ROWS",
                    help=f"repeat the command of a run with this flag to write {SPLIT_FILE} into the checkpoints in its "
                         "--out that have none, or one with a gap; nothing is trained. ROWS is the number of training rows "
                         "in its log: 1840 for \"[d2] rows 1840 held 160\"")
    args = ap.parse_args()
    recording = args.record_split is not None

    from safetensors.torch import load_file, save_file

    out = Path(args.out)
    if not recording:
        cfg = D2Config.from_json(Path(args.init) / "config.json")
        if not getattr(cfg, "causal", True):
            raise ValueError("This Qwen4 teacher uses causal drafts. Use 'myron dflash2 glimmer' for Glimmer.")
        out.mkdir(parents=True, exist_ok=True)
    elif not (unfinished := unfinished_records(out, ("best", "last"))):
        return
    rows, row_counts = load_rows(args.data, args.max_len, args.keep_length_cut or recording)
    print(f"[d2] data {json.dumps(row_counts)} (max_len {args.max_len}, keep_length_cut {args.keep_length_cut})",
          flush=True)
    rng = random.Random(args.seed)
    if recording:
        unfinished = of_one_run(out, unfinished, short_name(args.init))
    start = RowSplit.of_checkpoint(args.init, unfinished if recording else None)
    if recording:
        made, run = next(((d, old) for d, old in unfinished.items() if old), (out, None))
        if run and not run.both_sides:  # a run of today, whose record has a gap
            own = set(run.validation.tolist())
            rows = [r for r in rows if args.keep_length_cut or not r["length_cut"]]
            held, rows = [r for r in rows if r["group"] in own], [r for r in rows if r["group"] not in own]
            if len(rows) != args.record_split:
                raise ValueError(f"--record-split {args.record_split}: with this data and these options the run that made "
                                 f"{made} had {len(rows)} training rows. It needs the command of that run, its data and the "
                                 "number of rows in its log")
        else:
            if any(drew_by_domain(d, out) for d, old in unfinished.items() if not old):  # one with a record was checked then
                raise ValueError(f"{out} is from 30 or 31 December 2026, when the trainer drew the held-out rows in "
                                 "another way: nothing can be recorded. If only the last lines of train.jsonl are, from a "
                                 "run that was stopped, delete them and repeat this command")
            drawn = rows_of_earlier_run(rows, args.record_split, args.eval_rows, args.keep_length_cut)
            rng.shuffle(drawn)
            held, rows = drawn[: args.eval_rows], drawn[args.eval_rows :]
            start = replace(start, both_sides=True)  # it drew rows, not conversations
        trained = {r["group"] for r in rows}
        record_run(unfinished, start.with_run((r["group"] for r in held), trained), trained)
        return
    if start.gap:
        print(f"[d2] Warning: the held-out rows can be rows that the --init weights were trained on, and tau is then too "
              f"high: {start.missing}", flush=True)
    seen = set(start.trained.tolist())
    n_seen = sum(r["group"] in seen for r in rows)
    held, rows = split_held(rows, args.eval_rows, rng, start)
    if len(held) < args.eval_rows:
        why = (f"the --init weights were trained on {n_seen} of the rows, and most of the new ones are for training" if n_seen
               else "every domain keeps a conversation to train on")
        print(f"[d2] {len(held)} held-out rows instead of {args.eval_rows}: {why}", flush=True)
    if held and (missing := {str(r["domain"]) for r in rows} - {str(r["domain"]) for r in held}):
        print(f"[d2] Warning: no held-out rows from {', '.join(sorted(missing))}", flush=True)
    split = start.with_run((r["group"] for r in held), (r["group"] for r in rows))
    eval_batches = pack(held, args.budget)
    if args.memra_bin:
        env = dict(kv.split("=", 1) for kv in args.memra_env.split())
        teacher = MemraTeacher(args.memra_bin, args.memra_ckpt, args.init, args.target, args.memra_dir, env)
    else:
        teacher = Teacher(args.target, cfg.taps, args.gpu_mem, args.budget, args.max_len)
    torch.manual_seed(args.seed)
    model = DFlash2(cfg).cuda().float()
    load_export(model, load_file(str(Path(args.init) / "model.safetensors")))
    print(f"[d2] rows {len(rows)} held {len(held)} params {param_count(model)/1e6:.1f}M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, args.beta2), weight_decay=0.0)
    batches = pack(rows, args.budget)
    total = int(len(batches) * args.epochs)
    if args.max_steps:
        total = min(total, args.max_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))

    log = open(out / "train.jsonl", "a")
    alpha0, tau0, l0 = evaluate(model, cfg, teacher, eval_batches, args)
    print(f"[d2] baseline tau {tau0:.3f} loss {l0:.4f} alpha {[round(x, 3) for x in alpha0]}", flush=True)
    log.write(json.dumps({"step": 0, "tau": tau0, "alpha": alpha0}) + "\n"); log.flush()
    best = tau0
    step, t0 = 0, time.time()
    t_teacher = 0.0
    while step < total:
        rng.shuffle(batches)
        for batch in batches:
            if step >= total:
                break
            tt0 = time.time()
            feats = teacher.run([r["ids"] for r in batch])
            t_teacher += time.time() - tt0
            opt.zero_grad(set_to_none=True)
            lsum, nseq = 0.0, 0
            for r, (taps, final) in zip(batch, feats):
                res = seq_loss(model, cfg, teacher, taps, final, r["ids"], r["p0"], r["thinking"],
                               args.anchors, args.gamma, rng, args.sel_coef, args.q_top_p, True, args.hard, args.unary_coef, args.sel_loss)
                if res is None:
                    continue
                res[0].backward()
                lsum += float(res[0])
                nseq += 1
            if nseq:
                # Mean over the sequences that produced a loss; skipped ones (res None) do not dilute it.
                # Which sequences count is known only after seq_loss, so scale the summed grads here.
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.div_(nseq)
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            else:
                gn = torch.zeros(())
                print(f"[d2] step {step + 1}: no sequence in the batch produced a loss; update skipped", flush=True)
            sched.step()
            step += 1
            if step % 10 == 0:
                print(f"[d2] step {step}/{total} loss {lsum/max(nseq,1):.4f} gn {float(gn):.3f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {(time.time()-t0)/step:.2f}s/step (teacher {t_teacher/step:.2f})", flush=True)
                log.write(json.dumps({"step": step, "loss": lsum / max(nseq, 1), "gn": float(gn)}) + "\n"); log.flush()
            if step % args.eval_every == 0 or step == total:
                alpha, tau, lv = evaluate(model, cfg, teacher, eval_batches, args)
                print(f"[d2] eval step {step} tau {tau:.3f} (base {tau0:.3f}) loss {lv:.4f} (base {l0:.4f}) "
                      f"alpha {[round(x, 3) for x in alpha]}", flush=True)
                log.write(json.dumps({"step": step, "tau": tau, "alpha": alpha}) + "\n"); log.flush()
                if tau > best:
                    best = tau
                    d = out / "best"
                    d.mkdir(exist_ok=True)
                    save_file(export_state_dict(model), str(d / "model.safetensors.tmp"))
                    os.replace(d / "model.safetensors.tmp", d / "model.safetensors")
                    split.save(d)
                    (d / "config.json").write_text((Path(args.init) / "config.json").read_text())
                    (d / "receipt.json").write_text(json.dumps({"step": step, "tau": tau, "alpha": alpha,
                                                                 "tau_base": tau0, "alpha_base": alpha0}))
    d = out / "last"
    d.mkdir(exist_ok=True)
    save_file(export_state_dict(model), str(d / "model.safetensors.tmp"))
    os.replace(d / "model.safetensors.tmp", d / "model.safetensors")
    split.save(d)
    (d / "config.json").write_text((Path(args.init) / "config.json").read_text())
    print(f"[d2] done best tau {best:.3f} base {tau0:.3f}", flush=True)


if __name__ == "__main__":
    main()
