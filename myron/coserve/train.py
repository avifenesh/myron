"""QLoRA on the served base: yields to the server between micro-steps and pushes gated adapters into it."""

import json
import random
import time
import urllib.request
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

RUNNING, WAITING = "vllm:num_requests_running", "vllm:num_requests_waiting"
MODES = ("greedy", "polite", "idle")


def parse_metrics(text):
    """(running, waiting) request counts summed over every engine in a Prometheus scrape."""
    out = {RUNNING: 0.0, WAITING: 0.0}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in out:
            out[name] += float(line.rsplit(" ", 1)[1])
    return out[RUNNING], out[WAITING]


class Governor:
    """When the trainer may launch its next micro-step.

    greedy: always. polite: not while requests wait (their prefill goes first).
    idle: only when no request is running at all.
    """

    def __init__(self, mode, metrics_url=None, poll_s=0.005):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode != "greedy" and not metrics_url:
            raise ValueError(f"{mode} needs the server's /metrics URL")
        self.mode, self.url, self.poll_s = mode, metrics_url, poll_s

    def clear(self, running, waiting):
        return self.mode == "greedy" or (waiting == 0 and (self.mode == "polite" or running == 0))

    def wait(self, stop=lambda: False):
        if self.mode == "greedy":
            return 0.0
        t0 = time.perf_counter()
        while not stop():
            with urllib.request.urlopen(self.url, timeout=2.0) as r:
                if self.clear(*parse_metrics(r.read().decode())):
                    break
            time.sleep(self.poll_s)
        return time.perf_counter() - t0


def token_windows(tokenizer, texts, length, limit=None):
    """Consecutive windows of length + 1 tokens over the texts joined with EOS."""
    eos = tokenizer.eos_token_id
    stream, out = [], []
    for t in texts:
        stream.extend(tokenizer(t, add_special_tokens=False)["input_ids"] + [eos])
        while len(stream) >= length + 1:
            out.append(stream[: length + 1])
            stream = stream[length + 1:]
            if limit and len(out) >= limit:
                return out
    return out


def _chunk_ce(head, h, y):
    return F.cross_entropy(head(h).float().flatten(0, 1), y.flatten(), reduction="sum")


def lm_loss(model, ids, chunk=256):
    """Mean next-token loss with the vocabulary projection recomputed per chunk in backward."""
    x, y = ids[:, :-1], ids[:, 1:]
    h = model.model(input_ids=x).last_hidden_state
    total = 0.0
    for s in range(0, x.shape[1], chunk):
        total = total + checkpoint(_chunk_ce, model.lm_head, h[:, s:s + chunk], y[:, s:s + chunk], use_reentrant=False)
    return total / y.numel()


@torch.no_grad()
def heldout_loss(model, windows, device, batch=4):
    total, n = 0.0, 0
    for i in range(0, len(windows), batch):
        ids = torch.tensor(windows[i:i + batch], device=device)
        total += lm_loss(model, ids).item() * ids[:, 1:].numel()
        n += ids[:, 1:].numel()
    return total / n


def push(endpoint, name, path, timeout=60.0):
    """Hot-swap the adapter under the same name; returns milliseconds until vLLM answered."""
    body = json.dumps({"lora_name": name, "lora_path": str(path), "load_inplace": True}).encode()
    req = urllib.request.Request(endpoint.rstrip("/") + "/v1/load_lora_adapter", data=body,
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if r.status >= 300:
            raise RuntimeError(f"load_lora_adapter: HTTP {r.status}")
    return 1000 * (time.perf_counter() - t0)


def read_jsonl_texts(path, field="text"):
    with open(path, encoding="utf-8") as rows:
        return [json.loads(line)[field] for line in rows if line.strip()]


def init_adapter(base, out, targets, rank, alpha, served_name):
    """A zero-effect adapter (B = 0) with the trainer's exact layout, for the server to start with."""
    from myron.hf import save_peft_pretrained

    from .base import inject, load_base
    model, _ = load_base(base, device="cpu")
    inject(model, targets, rank, alpha)
    return save_peft_pretrained(model, out, base_model_name_or_path=served_name)


def train(args):
    from myron.contracts.data_governance import assert_trainable_input
    assert_trainable_input(args.train)

    from transformers import AutoTokenizer

    from myron.hf import save_peft_pretrained

    from .base import inject, load_base
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    t_load = time.perf_counter()
    model, info = load_base(args.base, device=device)
    n_lora = inject(model, args.targets.split(","), args.rank, args.alpha)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    tok = AutoTokenizer.from_pretrained(args.base)
    train_w = token_windows(tok, read_jsonl_texts(args.train), args.seq, limit=args.train_windows)
    held_w = token_windows(tok, read_jsonl_texts(args.heldout), args.seq, limit=args.heldout_windows)
    if not train_w or not held_w:
        raise ValueError("Not enough text for one training and one held-out window")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    gov = Governor(args.governor, args.metrics_url)
    stop_file = Path(args.stop_file) if args.stop_file else None
    t_end = time.perf_counter() + args.duration if args.duration else None

    def stop():
        return (stop_file is not None and stop_file.exists()) or (t_end is not None and time.perf_counter() > t_end)

    pushes, best = [], None
    if args.push_every:
        model.eval()
        best = base_loss = heldout_loss(model, held_w, device)
        model.train()
    load_s = time.perf_counter() - t_load
    torch.cuda.reset_peak_memory_stats()
    log = (out / "steps.jsonl").open("w")
    order = list(range(len(train_w)))
    random.shuffle(order)
    step = tokens = cursor = 0
    paused = 0.0
    t0 = time.perf_counter()
    while not stop() and (not args.max_steps or step < args.max_steps):
        loss_sum, micro = 0.0, []
        for _ in range(args.accum):
            paused += gov.wait(stop)
            begun = time.perf_counter()
            idx = [order[(cursor + i) % len(order)] for i in range(args.batch)]
            cursor += args.batch
            ids = torch.tensor([train_w[i] for i in idx], device=device)
            loss = lm_loss(model, ids) / args.accum
            loss.backward()
            loss_sum += loss.item()
            n = ids[:, 1:].numel()
            tokens += n
            # item() waited for the GPU, so the work is done. perf_counter is system-wide: a load generator on this
            # host stamps its requests on the same clock.
            micro.append((round(begun, 6), round(time.perf_counter(), 6), n))
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        now = time.perf_counter() - t0
        log.write(json.dumps(dict(t=round(now, 3), step=step, loss=round(loss_sum, 5), tokens=tokens,
                                  paused_s=round(paused, 3), micro=micro)) + "\n")
        log.flush()
        if step == 1 and args.ready_file:
            Path(args.ready_file).write_text("ready")
        if args.push_every and step % args.push_every == 0:
            model.eval()
            t_gate = time.perf_counter()
            held = heldout_loss(model, held_w, device)
            gate_ms = 1000 * (time.perf_counter() - t_gate)
            model.train()
            rec = dict(step=step, t=round(now, 3), heldout_loss=held, best_before=best, gate_ms=round(gate_ms, 1),
                       accepted=held <= best * (1 + args.gate_tolerance))
            if rec["accepted"]:
                best = min(best, held)
                path = save_peft_pretrained(model, out / "adapters" / f"v{step}",
                                            base_model_name_or_path=args.served_name)
                rec.update(path=str(path), push_ms=round(push(args.endpoint, args.adapter_name, path), 1)
                           if args.endpoint else None)
            pushes.append(rec)
    elapsed = time.perf_counter() - t0
    log.close()
    summary = dict(governor=args.governor, base=info, lora_modules=n_lora, rank=args.rank, seq=args.seq,
                   batch=args.batch, accum=args.accum, load_s=round(load_s, 1), elapsed_s=round(elapsed, 2),
                   steps=step, tokens=tokens, paused_s=round(paused, 2),
                   tokens_per_s_lifetime=tokens / elapsed if elapsed else 0.0,
                   tokens_per_s_lifetime_unpaused=tokens / max(elapsed - paused, 1e-9),
                   peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                   base_heldout_loss=base_loss if args.push_every else None, pushes=pushes)
    (out / "trainer.json").write_text(json.dumps(summary, indent=2))
    return summary
