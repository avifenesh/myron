"""Short-context paired replay. One device, independent routes, no serving-engine dependency.

The reference uses the Mistral preview's GDP update order and BF16 KV.
With <=2048 positions every causal key is selected. This does not test sparse
retrieval, FP8 KV, incremental decode, chat formatting or speculative tokens.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from .artifacts import sha, verify_file
from .flash import REVISION, project
from .flash_pack import (
    FORMAT, Source, _layer_name, _write, check_memory, expert_index, limit_cuda, read_dense, read_expert,
)
from .flash_probe import environment

TEXTS = {
    "code": "def binary_search(values, key):\n    lo, hi = 0, len(values)\n    while lo < hi:\n"
            "        mid = (lo + hi) // 2\n        if values[mid] < key:\n            lo = mid + 1\n"
            "        else:\n            hi = mid\n    return lo\n",
    "math": "The sum of the first n positive integers is n(n+1)/2. For example, the sum of the "
            "first ten positive integers is 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10 = 55.",
    "hebrew": "בסוף השבוע יצאנו לטיול בהרי ירושלים. הגשם הפסיק בשעה שמונה בבוקר, "
              "אבל השביל עדיין היה רטוב. לפני שחזרנו הביתה עצרנו ליד המעיין ומילאנו את בקבוקי המים.",
    "json": '{"items":[{"id":1,"name":"red","count":12},{"id":2,"name":"green","count":8},'
            '{"id":3,"name":"blue","count":15}],"total":35,"has_more":false}',
    "prose": "The old station clock had stopped at a quarter past six. Every morning the caretaker "
             "climbed the narrow staircase, opened the glass door and moved the minute hand forward by one minute.",
}


def tokenizer(path):
    import tiktoken
    data = json.loads(path.read_text())
    cfg = data["config"]
    offset = cfg["default_num_special_tokens"]
    ranks = {base64.b64decode(v["token_bytes"]): v["rank"] for v in data["vocab"]
             if v["rank"] < cfg["default_vocab_size"] - offset}
    enc = tiktoken.Encoding(name="flash-v15", pat_str=cfg["pattern"], mergeable_ranks=ranks, special_tokens={})
    return lambda text: [i + offset for i in enc.encode_ordinary(text)]


def tokenize(path):
    encode = tokenizer(path)
    rows = [[1] + encode(text) for text in TEXTS.values()]
    if not 2 <= max(map(len, rows)) <= 2048:
        raise ValueError("unsupported evaluation length")
    return rows


def rms(x, w):
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-5) * w.float()).to(x.dtype)


def read(streams, factors, norm):
    weights = factors.float().sigmoid().to(streams.dtype)
    return rms(weights @ streams, norm)


def write(streams, delta, get):
    retain = 1 - 0.1 * (-get("discount.retention_logit").float()).sigmoid()
    mix = 2 * get("write_logit").float().sigmoid()
    return torch.addcmul(streams.float() * retain[:, None], delta.float().unsqueeze(-2),
                         mix[:, None]).to(streams.dtype)


def recurrence(q, k, v, beta, decay):
    batch, length, heads, dim = q.shape
    q = q.float()
    k = k.float()
    q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) / math.sqrt(dim)
    k = k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-6)
    state = q.new_zeros(batch, heads, dim, v.shape[-1])
    result = []
    for t in range(length):
        state = state * decay[:, t, :, None, None]
        for j in range(k.shape[-2]):
            key = k[:, t, :, j, None, :]
            error = v[:, t, :, j, None, :].float() - key @ state
            state = state + key.mT * (error * beta[:, t, :, j, None, None])
        result.append((q[:, t, :, None, :] @ state).squeeze(-2))
    return torch.stack(result, 1)


def attention(x, get, gdp, *, recurrent=recurrence):
    b, t, _ = x.shape

    def linear(name):
        return F.linear(x, get("w" + name + ".weight"))

    def conv(name):
        w = get(name + "_conv1d.weight")
        a = linear(name).transpose(1, 2)
        y = F.conv1d(F.pad(a, (3, 0)), w.unsqueeze(1), groups=w.shape[0])
        return F.silu(y.transpose(1, 2))

    if gdp:
        decay = -get("decay.A_log").float().exp() * F.softplus(linear("_decay").float() + get("decay.dt_bias"))
        h = recurrent(conv("q").reshape(b, t, 40, 128), conv("k").reshape(b, t, 40, 3, 128),
                      conv("v").reshape(b, t, 40, 3, 64), linear("_beta").float().sigmoid().view(b, t, 40, 3),
                      decay.clamp_min(-20).exp())
        gated = h.to(x.dtype).float() * F.silu(linear("o_gate").float().view_as(h))
        out = rms(gated, get("o_norm.weight").view(40, 64)).to(x.dtype).flatten(2)
    else:
        q, k, v = (linear(name).view(b, t, -1, 256).transpose(1, 2) for name in "qkv")
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).flatten(2)
    return F.linear(out, get("wo.weight"))


def route(logits, bias):
    ids = (logits.float() + bias.float()).topk(10, dim=-1).indices
    scores = logits.float().gather(-1, ids).sigmoid()
    return ids, scores / scores.sum(-1, keepdim=True) * 3.16


def route_inputs(streams, get):
    shortcut = read(streams, get("shortcut_moe_reader.read_logit"), get("shortcut_moe_pre_norm.weight"))
    flat = shortcut.flatten(0, 1)
    ids, weights = route(F.linear(flat.float(), get("gate.weight").float()), get("router_biases"))
    z = F.linear(flat, get("routed_expert_down_proj.weight"))
    return z, ids, weights


def route_output(slots, weights, get):
    out = (slots.float() * weights[..., None]).sum(1).to(slots.dtype)
    out = rms(out, get("routed_expert_norm.weight"))
    return F.linear(out, get("routed_expert_up_proj.weight"))


def routed(streams, get, bank):
    z, ids, weights = route_inputs(streams, get)
    slots = z.new_empty((*ids.shape, z.shape[-1]))
    ordered = ids.flatten().argsort(stable=True)
    counts = ids.flatten().bincount(minlength=512).tolist()
    for i, positions in enumerate(ordered.split(counts)):
        if len(positions):
            rows = positions // 10
            slots[rows, positions % 10] = project(z[rows], bank(i))
    return route_output(slots, weights, get).view(*streams.shape[:2], -1), ids


def block(s, get, bank, gdp, dense, *, recurrent=recurrence, shortcut=None):
    if shortcut is not None and (bank is not None or dense or shortcut.shape != s.shape[:2] + s.shape[-1:]):
        raise ValueError("precomputed shortcut must match a single routed layer")
    h = read(s, get("attention_connection.reader.read_logit"), get("attention_norm.weight"))
    update = attention(h, lambda k: get("attention." + k), gdp, recurrent=recurrent)
    mid = write(s, update, lambda k: get("attention_connection.writer." + k))
    if bank is None and shortcut is None and not dense:
        return mid, None
    h = read(mid, get("ffn_connection.reader.read_logit"), get("ffn_norm.weight"))
    ffn = "ffn.ffn." if dense else "shared_experts."
    up = F.linear(h, get(ffn + "w1.weight"))
    act = (16 * (up.float() / 16).tanh()).relu().square().to(up.dtype)
    delta = F.linear(act, get(ffn + "w2.weight"))
    ids = None
    if bank is not None:
        shortcut, ids = routed(s, get, bank)
    if shortcut is not None:
        delta = delta.float() + shortcut.float()
    return write(mid, delta, lambda k: get("ffn_connection.writer." + k)), ids


def compare(a, b, targets):
    p, q = a.float().log_softmax(-1), b.float().log_softmax(-1)
    kl = (p.exp() * (p - q)).sum(-1)
    return dict(tokens=len(targets), mean_kl=float(kl.mean()), max_kl=float(kl.max()),
                top1=float((a.argmax(-1) == b.argmax(-1)).float().mean()),
                native_nll=float(F.nll_loss(p, targets)), packed_nll=float(F.nll_loss(q, targets)))


@torch.inference_mode()
def evaluate(native: Path, pack: Path, receipt: Path):
    limit_cuda(20)
    torch.set_float32_matmul_precision("highest")
    start = time.monotonic()
    manifest = json.loads((pack / "myron-flash.json").read_text())
    if manifest["format"] != FORMAT or manifest["revision"] != REVISION:
        raise ValueError("unexpected Flash format")
    for name, info in manifest["files"].items():
        if Path(name).name != name:
            raise ValueError("invalid shard name")
        verify_file(pack / name, info)
    with contextlib.ExitStack() as stack:
        source = Source(native, stack)
        dense = stack.enter_context(safe_open(pack / "dense.safetensors", framework="pt", backend="pread"))

        def get(key):
            tensor = read_dense(dense, key, "cuda")
            if not torch.equal(source.get(key).cuda(), tensor):
                raise ValueError(f"dense mismatch: {key}")
            return tensor

        rows = tokenize(native / "tekken.json")
        tokens = torch.nn.utils.rnn.pad_sequence([torch.tensor(row) for row in rows], batch_first=True).cuda()
        emb = get("tok_embeddings.weight")[tokens]
        states = [emb.unsqueeze(-2).expand(-1, -1, 3, -1).contiguous()] * 2
        routing = {}
        for layer, kind in enumerate(json.loads((native / "params.json").read_text())["hybrid_layer_pattern"]):
            if kind not in ("M", "*"):
                continue
            check_memory(f"replay {layer}", report=True)
            prefix = f"layers.{layer}."
            has_dense = f"layers.{layer + 1}.ffn.ffn.w1.weight" in source.mapping
            parts = {k[len(prefix):]: get(k) for k in source.mapping if k.startswith(prefix) and ".experts." not in k}
            if has_dense:
                other = f"layers.{layer + 1}."
                parts.update({k[len(other):]: get(k) for k in source.mapping if k.startswith(other)})
            with contextlib.ExitStack() as ctx:
                banks = [None, None]
                if layer in source.layers:
                    shard = ctx.enter_context(safe_open(pack / _layer_name(layer), framework="pt", backend="pread"))
                    index = expert_index(shard)
                    banks = [lambda i, n=layer: source.bank(n, i),
                             lambda i, sh=shard, ix=index: read_expert(sh, i, device="cuda", index=ix)]
                results = [block(s, parts.__getitem__, bank, kind == "M", has_dense)
                           for s, bank in zip(states, banks)]
                states = [r[0] for r in results]
                if not all(torch.isfinite(s).all() for s in states):
                    raise ValueError(f"nonfinite layer {layer}")
                if banks[0]:
                    a, b = [r[1] for r in results]
                    routing[layer] = float((a[:, :, None] == b[:, None, :]).any(-1).float().mean())
                print("replay", layer, routing.get(layer), flush=True)
        head = get("output.weight")
        factors, norm = get("wide_residual_readout.read_logit"), get("norm.weight")
        features = [read(s, factors, norm) for s in states]
        scores = {}
        for i, (key, ids) in enumerate(zip(TEXTS, rows)):
            logits = [F.linear(h[i, :len(ids) - 1], head) for h in features]
            scores[key] = compare(*logits, tokens[i, 1:len(ids)])
        source.pins.check_unchanged()
        ok = all(r["native_nll"] < 8 and r["mean_kl"] < .005 for r in scores.values())
        result = dict(**environment(), manifest_sha256=sha(pack / "myron-flash.json"),
                      reference="paired short-context BF16 KV, no sparse truncation, independent routing",
                      scores=scores, route_overlap_including_padding=routing, passed=ok,
                      peak_cuda_allocated=torch.cuda.max_memory_allocated(), elapsed_seconds=time.monotonic() - start)
        _write(receipt, result)
        print(scores, flush=True)
        if not ok:
            raise ValueError("native NLL or compression KL outside the short-context gate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    evaluate(args.native, args.pack, args.receipt)
