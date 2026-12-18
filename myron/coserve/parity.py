"""Does the server run the base the trainer trained on? Compare per-token log-probs on the same tokens."""

import json
import urllib.request

import numpy as np
import torch

from myron.adapters.lora import disable_adapters


def served_logprobs(endpoint, model, ids, timeout=120.0):
    """vLLM's log-prob of each actual prompt token after the first (completions with prompt_logprobs)."""
    body = json.dumps({"model": model, "prompt": ids, "max_tokens": 1, "temperature": 0.0,
                       "prompt_logprobs": 1}).encode()
    req = urllib.request.Request(endpoint.rstrip("/") + "/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        choice = json.loads(r.read().decode())["choices"][0]
    rows = choice.get("prompt_logprobs") or []
    if len(rows) != len(ids):
        raise ValueError(f"Expected {len(ids)} prompt log-prob rows, got {len(rows)}")
    out = []
    for tid, row in zip(ids[1:], rows[1:]):
        entry = row.get(str(tid)) if row else None
        if entry is None:
            raise ValueError(f"Token {tid} missing from a prompt log-prob row")
        out.append(entry["logprob"] if isinstance(entry, dict) else float(entry))
    return np.asarray(out, dtype=np.float64)


@torch.no_grad()
def local_logprobs(model, ids, device="cuda"):
    x = torch.tensor([ids], device=device)
    logits = model(input_ids=x[:, :-1]).logits.float()
    lp = torch.log_softmax(logits, dim=-1).gather(-1, x[:, 1:, None]).squeeze(-1)
    return lp[0].double().cpu().numpy()


def stats(a, b):
    d = np.abs(np.concatenate(a) - np.concatenate(b))
    return dict(mean=float(d.mean()), p99=float(np.quantile(d, 0.99)), max=float(d.max()), positions=int(d.size))


def parity(model, windows, endpoint, served_base, served_adapter, device="cuda"):
    """Adapter on: trainer vs server. Adapter off: trainer base vs server base. And the adapter's own effect."""
    mine_on = [local_logprobs(model, w, device) for w in windows]
    with disable_adapters(model):
        mine_off = [local_logprobs(model, w, device) for w in windows]
    srv_on = [served_logprobs(endpoint, served_adapter, w) for w in windows]
    srv_off = [served_logprobs(endpoint, served_base, w) for w in windows]
    return dict(adapter_on=stats(mine_on, srv_on), adapter_off=stats(mine_off, srv_off),
                adapter_effect_served=stats(srv_on, srv_off), adapter_effect_trainer=stats(mine_on, mine_off),
                note="absolute differences of the actual token's log-prob; parity holds when trainer-vs-server "
                     "differences are well below the adapter's own effect")
