"""Cost and numerical parity of one backward pass on generated inputs."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F

from myron.backends.torch_cuda.backward_probe import probe_backward
from myron.backends.torch_cuda.runner import TorchTrainState

SHAPE = (24, 96, 192)
CLASSES = 1024
ACCUM = 3
ORDER = ("direct", "probe", "probe", "direct", "probe", "direct", "direct", "probe")


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.front = nn.Linear(SHAPE[-1], SHAPE[-1]).requires_grad_(False).eval()
        self.hidden = nn.Linear(SHAPE[-1], SHAPE[-1])
        self.drop = nn.Dropout(0.15)
        self.head = nn.Linear(SHAPE[-1], CLASSES)
        self.unused = nn.Parameter(torch.zeros(4))
        self.register_buffer("scale", torch.tensor(0.75))

    def forward(self, x):
        y = self.hidden(self.front(x))
        return self.head(self.drop(F.gelu(y))) * self.scale


class Step:
    def __init__(self, bf16):
        self.bf16 = bf16

    def forward_and_loss(self, state, batch):
        x, y = batch
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            scores = state.model(x)
            if scores.dtype != (torch.bfloat16 if self.bf16 else torch.float32):
                raise AssertionError("Unexpected precision")
            loss = F.cross_entropy(scores.flatten(0, 1), y.flatten())
        return loss, {"tokens": float(y.numel())}


def measure(device, step, state, batch, kind):
    cuda = device.type == "cuda"
    model = state.model
    model.zero_grad(set_to_none=True)
    torch.manual_seed(7659)
    rng = torch.get_rng_state()
    gpu_rng = torch.cuda.get_rng_state(device) if cuda else None
    if cuda:
        torch.cuda.synchronize(device)
        start_bytes = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    if kind == "direct":
        loss, metrics = step.forward_and_loss(state, batch)
        (loss / float(ACCUM)).backward()
        raw = loss.detach().item()
        grads = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
        unused = tuple(
            k for k, p in model.named_parameters() if p.requires_grad and p.grad is None
        )
    else:
        out = probe_backward(
            step, state, batch, grad_accum=ACCUM, measure_cuda_peak=cuda
        )
        raw, metrics, grads, unused = out.loss, out.metrics, out.gradients, out.unused
    if cuda:
        torch.cuda.synchronize(device)
    ms = (time.perf_counter() - start) * 1000
    peak = torch.cuda.max_memory_allocated(device) if cuda else None
    extra = peak - start_bytes if cuda else None
    if ms <= 0 or (cuda and not 0 < extra < 1024**3):
        raise AssertionError("Invalid resource measurement")
    if kind == "probe":
        if cuda and (
            peak != out.cuda_peak_bytes or start_bytes != out.cuda_baseline_bytes
        ):
            raise AssertionError("Allocator receipt mismatch")
        if any(p.grad is not None for p in model.parameters()):
            raise AssertionError("Unexpected retained gradient")
        if not torch.equal(torch.get_rng_state(), rng) or (
            cuda and not torch.equal(torch.cuda.get_rng_state(device), gpu_rng)
        ):
            raise AssertionError("Generator changed")
    if unused != ("unused",) or metrics != {"tokens": float(SHAPE[0] * SHAPE[1])}:
        raise AssertionError("Batch accounting mismatch")
    values = {k: g.detach().cpu().clone() for k, g in grads.items()}
    model.zero_grad(set_to_none=True)
    return {"elapsed_ms": ms, "extra_peak_bytes": extra}, (raw, values)


def trial(device, bf16):
    torch.manual_seed(731)
    state = TorchTrainState(Classifier().to(device))
    model = state.model
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    step = Step(bf16)
    batch = (
        torch.randn(*SHAPE).to(device),
        torch.randint(CLASSES, SHAPE[:2]).to(device),
    )
    records = {"direct": [], "probe": []}
    _, (loss, expected) = measure(device, step, state, batch, "direct")
    if len(expected) != 4:
        raise AssertionError("Wrong number of active tensors")
    for i, name in enumerate(("probe", *ORDER)):
        receipt, (observed, grads) = measure(device, step, state, batch, name)
        if loss != observed or expected.keys() != grads.keys():
            raise AssertionError("Loss or parameter names differ")
        for k, g in grads.items():
            if g.dtype != expected[k].dtype or not torch.equal(
                g.contiguous().view(torch.uint8),
                expected[k].contiguous().view(torch.uint8),
            ):
                raise AssertionError(f"Gradient bytes differ for {k}")
        if i:
            records[name].append(receipt)
    if (
        not model.training
        or model.front.training
        or any(
            not torch.equal(initial[k], x.cpu()) for k, x in model.state_dict().items()
        )
    ):
        raise AssertionError("State changed")
    medians = {
        k: {
            "elapsed_ms": statistics.median(r["elapsed_ms"] for r in rows),
            "extra_peak_bytes": statistics.median(r["extra_peak_bytes"] for r in rows)
            if device.type == "cuda"
            else None,
        }
        for k, rows in records.items()
    }
    return {
        "loss": loss,
        "measurements": records,
        "median": medians,
        "exact_gradients": {k: v.numel() for k, v in expected.items()},
        "unused": ["unused"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cuda = device.type == "cuda"
    if cuda:
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("Requires BF16")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    results = {"fp32": trial(device, False)}
    if cuda:
        results["bf16"] = trial(device, True)
    print(
        json.dumps(
            {
                "device": args.device,
                "hardware": torch.cuda.get_device_name(device)
                if cuda
                else platform.machine(),
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda if cuda else None,
                "shape": SHAPE,
                "classes": CLASSES,
                "grad_accum": ACCUM,
                "optimizer_steps": 0,
                "order": ORDER,
                "results": results,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
