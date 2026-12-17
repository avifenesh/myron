"""Opt-in checks on real optimizer steps and a separate-process replay of saved logits."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from math import isclose
from pathlib import Path

import torch

from myron.backends.torch_cuda.partial_resume import PartialResume
from .data import read_rows
from .model import configure_attention
from .train import evaluate, scores_for


def _timed(fn, *args):
    start = time.perf_counter()
    return fn(*args), time.perf_counter() - start


def _other_frozen_state(model):
    """PartialResume hashes omitted parameters. Also cover buffers and unregistered host tables."""
    from drinkme.affine.qwen import HostNGrams, HostWords
    digest = hashlib.sha256()
    size = 0

    def add(name, value):
        nonlocal size
        if value.requires_grad:
            raise ValueError(f"Trainable buffer or host table: {name}")
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}\n".encode())
        digest.update(memoryview(raw.numpy()))
        size += raw.numel()

    for name, value in model.named_buffers():
        add(name, value)
    for name, module in model.named_modules():
        if isinstance(module, HostWords):
            add(name, module.weight)
        elif isinstance(module, HostNGrams):
            for index, part in enumerate(module.parts):
                add(f"{name}.{index}", part)
    return digest.hexdigest(), size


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

    def before_step(self, optimizer, args, kwargs):
        self.steps += 1
        groups = optimizer.param_groups
        for group, rate, names in zip(groups, self.rates,
                                      (self.groups["lora_A"] + self.groups["lora_B"], self.groups["head"]),
                                      strict=True):
            actual = [id(p) for p in group["params"]]
            if (len(actual) != len(names) or set(actual) != {id(self.params[k]) for k in names}
                    or not isclose(group["lr"], rate)):
                raise ValueError("Wrong optimizer parameters or learning rate")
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
                    frozen_identity=self.frozen.identity, host_and_buffers_sha256=self.other[0],
                    host_and_buffers_bytes=self.other[1], frozen_unchanged=True,
                    probe_examples=len(targets), probe_ce_before=self.baseline,
                    probe_ce_after=torch.nn.functional.cross_entropy(after, targets).item(),
                    probe_ce_adapter_off=torch.nn.functional.cross_entropy(off, targets).item(),
                    adapter_max_logit_delta=(after - off).abs().max().item())


def main():
    from drinkme.affine import checkpoint
    from drinkme.affine.qwen import sha256, tokenizer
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
