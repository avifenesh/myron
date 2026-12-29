"""Opt-in checks on real optimizer steps and a separate-process replay of saved logits."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from math import isclose
from pathlib import Path

import torch

from myron.backends.torch_cuda.partial_resume import PartialResume
from myron.backends.torch_cuda.runner import cosine_lr
from .data import read_rows
from .model import configure_attention
from .train import evaluate, scores_for


def _timed(fn, *args):
    start = time.perf_counter()
    return fn(*args), time.perf_counter() - start


HOST_DIGEST_CHUNK = 64 << 20


def _other_items(model):
    """Buffers and unregistered host tables, which PartialResume does not cover."""
    from myron.quant.affine.qwen import HostNGrams, HostWords
    for name, value in model.named_buffers():
        yield name, value
    for name, module in model.named_modules():
        if isinstance(module, HostWords):
            yield name, module.weight
        elif isinstance(module, HostNGrams):
            for index, part in enumerate(module.parts):
                yield f"{name}.{index}", part


def _raw(name, value):
    if value.requires_grad:
        raise ValueError(f"Trainable buffer or host table: {name}")
    return value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)


def _header(name, value):
    return f"{name}:{value.dtype}:{tuple(value.shape)}\n".encode()


def _digest_v1(items):
    """One SHA-256 stream over every header and byte, as in receipts before 2026-12-17."""
    digest = hashlib.sha256()
    size = 0
    for name, value in items:
        raw = _raw(name, value)
        digest.update(_header(name, value))
        digest.update(memoryview(raw.numpy()))
        size += raw.numel()
    return digest.hexdigest(), size


def _digest_v2(items, workers, chunk=HOST_DIGEST_CHUNK):
    """SHA-256 of each fixed-size chunk, computed in parallel, then one SHA-256 over the headers and
    chunk digests in order. A different value from v1 for the same bytes; the format is recorded."""
    size = 0
    pending = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name, value in items:
            raw = _raw(name, value)
            view = memoryview(raw.numpy())
            parts = [pool.submit(lambda v: hashlib.sha256(v).digest(), view[start:start + chunk])
                     for start in range(0, len(view), chunk)]
            pending.append((_header(name, value) + f"{len(view)}\n".encode(), parts))
            size += len(view)
        digest = hashlib.sha256(f"myron-host-digest-v2 chunk={chunk}\n".encode())
        for header, parts in pending:
            digest.update(header)
            for part in parts:
                digest.update(part.result())
    return digest.hexdigest(), size


def _host_key(form):
    return "host_and_buffers_sha256" if form == "v1" else "host_and_buffers_sha256_v2"


def _other_frozen_state(model):
    """Digest of frozen buffers and host tables. MYRON_HOST_DIGEST=v1 reproduces older receipts."""
    from myron.backends.torch_cuda.partial_resume import _hash_workers
    form = os.environ.get("MYRON_HOST_DIGEST", "v2")
    if form == "v1":
        return (*_digest_v1(_other_items(model)), "v1")
    if form != "v2":
        raise ValueError("MYRON_HOST_DIGEST must be v1 or v2")
    return (*_digest_v2(_other_items(model), _hash_workers()), "v2")


class UpdateAudit:
    """Measure a fixed training probe and verify that the optimizer changes only the intended tensors."""

    def __init__(self, model, rows, lr, head_lr):
        self.params = {k: p for k, p in model.named_parameters() if p.requires_grad}
        self.groups = {
            "lora_A": [k for k in self.params if ".lora_A." in k],
            "lora_B": [k for k in self.params if ".lora_B." in k],
            "head": ["head.weight", "head.bias"],
        }
        if (not self.groups["lora_A"] or len(self.groups["lora_A"]) != len(self.groups["lora_B"])
                or set(sum(self.groups.values(), [])) != self.params.keys()
                or any(p.dtype != torch.float32 for p in self.params.values())):
            raise ValueError("Expected only FP32 LoRA pairs and the classifier head")
        self.initial = {k: v.detach().cpu().clone() for k, v in self.params.items()}
        self.rates = (lr, head_lr)
        self.cfg = None  # The schedule, from watch(). Without it both rates must stay constant.
        self.steps = 0
        self.gradients = None
        # Use the first example of each represented class, never the validation set.
        by_label = {}
        for row in rows:
            by_label.setdefault(row[1], row)
        self.probe = list(by_label.values())
        # The host-table digest is one sequential SHA-256 stream. Run it beside the probe pass and the
        # per-tensor digests; hashlib releases the GIL, and none of these steps writes frozen state.
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=1) as side:
            other = side.submit(_timed, _other_frozen_state, model)
            self.baseline = evaluate(model, self.probe, 1)["cross_entropy"]
            probe_done = time.perf_counter()
            self.frozen = PartialResume.capture(model, trainable_only=True)
            frozen_done = time.perf_counter()
            self.other, host_seconds = other.result()
        self.hash_seconds = dict(probe_before=probe_done - start, frozen_before=frozen_done - probe_done,
                                 host_before=host_seconds, wall_before=time.perf_counter() - start)
        print(f"Frozen base recorded. Training probe CE: {self.baseline:.6f}", flush=True)

    def watch(self, optimizer, cfg):
        """Check every optimizer step of a run whose schedule in cfg scales both learning rates."""
        self.cfg = cfg
        optimizer.register_step_pre_hook(self.before_step)

    def before_step(self, optimizer, args, kwargs):
        # The same factor the runner applies: cosine_lr takes the number of completed steps.
        scale = 1. if self.cfg is None else cosine_lr(self.steps, self.cfg) / self.cfg.lr
        self.steps += 1
        groups = optimizer.param_groups
        for group, rate, names in zip(groups, self.rates,
                                      (self.groups["lora_A"] + self.groups["lora_B"], self.groups["head"]),
                                      strict=True):
            actual = [id(p) for p in group["params"]]
            if len(actual) != len(names) or set(actual) != {id(self.params[k]) for k in names}:
                raise ValueError("Wrong optimizer parameters")
            if not isclose(group["lr"], rate * scale):
                raise ValueError(f"Wrong learning rate at step {self.steps}: {group['lr']:g}, expected {rate * scale:g}")
        if self.steps == 2:
            # At step one B starts at zero, so the gradient for A can legitimately be zero.
            if any(p.grad is None for p in self.params.values()):
                raise ValueError("Disconnected trainable tensor")
            norms = torch.stack([p.grad.norm() for p in self.params.values()])
            if not (norms.isfinite() & (norms > 0)).all():
                raise ValueError("Nonfinite or zero gradient on step two")
            self.gradients = dict(count=len(norms), minimum=norms.min().item(), maximum=norms.max().item())
            print(f"Step two: {len(norms)} finite nonzero gradients", flush=True)

    def finish(self, model, steps):
        if self.steps != steps or self.gradients is None:
            raise ValueError("Missing optimizer steps")
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=1) as side:
            other = side.submit(_timed, _other_frozen_state, model)
            try:
                result = self._finish(model, steps)
            except BaseException:
                other.result()
                raise
            checks_done = time.perf_counter()
            after_other, host_seconds = other.result()
        if after_other != self.other:
            raise ValueError("Host table or frozen buffer changed")
        self.hash_seconds.update(host_after=host_seconds, checks_after=checks_done - start,
                                 wall_after=time.perf_counter() - start)
        print("Hash seconds: " + json.dumps({k: round(v, 1) for k, v in self.hash_seconds.items()}), flush=True)
        result["hash_seconds"] = self.hash_seconds
        return result

    def _finish(self, model, steps):
        changed = {}
        for group, names in self.groups.items():
            norms = torch.stack([(self.params[k].detach().cpu() - self.initial[k]).norm() for k in names])
            if not (norms.isfinite() & (norms > 0)).all():
                raise ValueError(f"Missing or nonfinite update in {group}")
            changed[group] = dict(count=len(norms), minimum_l2=norms.min().item(), maximum_l2=norms.max().item())
        after, targets = scores_for(model, self.probe, 1)
        with model.backbone.disable_adapter():
            off, _ = scores_for(model, self.probe, 1)
        if torch.equal(after, off):
            raise ValueError("Disabling the trained adapter has no effect")
        start = time.perf_counter()
        self.frozen.check_live(model)
        self.hash_seconds["frozen_after"] = time.perf_counter() - start
        return dict(steps=steps, adapter_lr=self.rates[0], head_lr=self.rates[1],
                    step_two_gradient_norms=self.gradients, updates=changed,
                    frozen_identity=self.frozen.identity, **{_host_key(self.other[2]): self.other[0]},
                    host_digest_format=self.other[2], host_and_buffers_bytes=self.other[1], frozen_unchanged=True,
                    probe_examples=len(targets), probe_ce_before=self.baseline,
                    probe_ce_after=torch.nn.functional.cross_entropy(after, targets).item(),
                    probe_ce_adapter_off=torch.nn.functional.cross_entropy(off, targets).item(),
                    adapter_max_logit_delta=(after - off).abs().max().item())


def main():
    from myron.quant.affine import checkpoint
    from myron.quant.affine.qwen import sha256, tokenizer
    from . import adapter
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    args = parser.parse_args()
    history = json.loads((args.run / "history.json").read_bytes())
    audit = history["verification"]
    if (sha256(args.validation) != audit["validation_sha256"]
            or sha256(args.source / "drinkme.json") != history["manifest_sha256"]):
        raise ValueError("Different validation data or frozen pack")
    path = args.run / "adapter"
    config = json.loads((path / "style.json").read_bytes())
    name, profile = config["model"], config["profile"]
    configure_attention(name)
    base = checkpoint.load(args.source, name, profile)
    model, labels = adapter.load(base, path, name=name, profile=profile)
    if labels != audit["label_names"]:
        raise ValueError("Label order changed")
    rows = read_rows(args.validation, tokenizer(name, args.source), history["length"], len(labels))
    actual = evaluate(model, rows, audit["micro"])
    if actual != history["validation"]:
        raise ValueError(f"Restored classifier differs: {actual['logits_sha256']}")
    result = dict(model=name, manifest_sha256=history["manifest_sha256"], validation_rows=len(rows),
                  logits_sha256=actual["logits_sha256"], exact_reload=True)
    (args.run / "replay.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
