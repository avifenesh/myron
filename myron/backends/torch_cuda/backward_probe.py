"""Run one prepared recipe batch without an optimizer or a run directory."""

from __future__ import annotations

import math
import random
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from myron.backends.torch_cuda.runner import TorchTrainState
from myron.protocol import TaskRecipe


@dataclass(frozen=True)
class BackwardProbe:
    """Raw scalar loss, metrics and detached gradients of loss / grad_accum.

    Names use named_parameters() order and deduplicate tied parameters.
    Unused names have no gradient. CUDA byte counts are absolute allocator
    readings, or None when peak measurement was off or the model was on CPU.
    """

    loss: float
    metrics: dict[str, float]
    grad_accum: int
    gradients: dict[str, torch.Tensor]
    unused: tuple[str, ...]
    cuda_baseline_bytes: int | None
    cuda_peak_bytes: int | None


@contextmanager
def _generators(device: torch.device, preserve: bool) -> Iterator[None]:
    if not preserve:
        yield
        return
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    devices = [device.index] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


@contextmanager
def _isolate(model: nn.Module, params: dict[str, nn.Parameter]) -> Iterator[None]:
    # Keep gradient objects by reference. A pre-existing accumulation is off
    # limits even if the recipe fails midway through backward.
    grads = [(p, p.grad) for p in params.values()]
    flags = [(m, m.training) for m in model.modules()]
    versions = {name: (p._version, p.requires_grad) for name, p in params.items()}
    originals = []
    copies: dict[int, torch.Tensor] = {}
    try:
        for p, _ in grads:
            p.grad = None
        # Includes nonpersistent buffers. Avoid incrementing the original
        # version counters by running against private copies of running stats.
        for path, buf in list(model.named_buffers(remove_duplicate=False)):
            parent, _, name = path.rpartition(".")
            module = model.get_submodule(parent)
            originals.append((module, name, buf))
            if id(buf) not in copies:
                copies[id(buf)] = buf.detach().clone().requires_grad_(buf.requires_grad)
            setattr(module, name, copies[id(buf)])
        yield
        after = dict(model.named_parameters())
        if params.keys() != after.keys() or any(
            p is not after[name] or (p._version, p.requires_grad) != versions[name]
            for name, p in params.items()
        ):
            raise ValueError("Recipe changed model parameters during the probe")
    finally:
        for p, previous in grads:
            p.grad = previous
        for m, flag in flags:
            m.training = flag
        for module, name, original in reversed(originals):
            setattr(module, name, original)


def _metrics(values: Mapping[str, float]) -> dict[str, float]:
    if not isinstance(values, Mapping):
        raise TypeError("Expected a metric mapping")
    result = {}
    for key, value in values.items():
        if not isinstance(key, str):
            raise TypeError("Expected string metric names")
        if isinstance(value, torch.Tensor):
            value = value.detach()
        try:
            scalar = float(value)
        except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
            raise ValueError("Expected scalar metric values") from exc
        if not math.isfinite(scalar):
            raise ValueError("Nonfinite metric")
        result[key] = scalar
    return result


def _check_gradients(gradients: dict[str, torch.Tensor]) -> None:
    if not gradients:
        raise ValueError("Loss is disconnected from all trainable parameters")
    values = []
    for tensor in gradients.values():
        if tensor.is_sparse:
            tensor = tensor.coalesce().values()
        if tensor.numel():
            values.append(tensor)
    if not values:
        return

    # On real CUDA tensors a maximum magnitude avoids materializing a mask
    # for every element. A sum or Euclidean norm can overflow on finite data.
    total_norm = getattr(nn.utils, "get_total_norm", None)
    real = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    if (
        values[0].is_cuda
        and total_norm is not None
        and all(t.dtype in real for t in values)
    ):
        finite = torch.isfinite(total_norm(values, norm_type=math.inf))
    else:
        finite = torch.stack([torch.isfinite(t).all() for t in values]).all()
    if not finite:
        raise ValueError("Nonfinite gradient")


def probe_backward(
    recipe: TaskRecipe[TorchTrainState, Any],
    state: TorchTrainState,
    batch: Any,
    *,
    grad_accum: int = 1,
    preserve_rng: bool = True,
    measure_cuda_peak: bool = False,
) -> BackwardProbe:
    """Inspect one eager, single-device forward_and_loss and backward.

    Supply an optimizer-free state in the intended train/eval modes. The
    probe owns exclusive use of that model and the default generators for
    this call. It retains the returned gradients on their original device.
    It builds no state, consumes no iterator, and performs no clipping,
    optimizer update or persistence.

    Use a trusted forward-only recipe. Weights, batch, extra state, hooks
    and module structure must be read-only. Parameters are not copied.
    Ordinary parameter writes are detected but cannot be rolled back.
    Registered running statistics are isolated. Custom generators, callbacks
    and external side effects remain the caller's responsibility.

    Default Python, NumPy, CPU and selected CUDA RNG states are restored
    unless preserve_rng=False. The optional CUDA measurement synchronizes
    and resets the device-wide allocator peak, which cannot be restored.
    """
    if type(grad_accum) is not int or grad_accum < 1:
        raise ValueError("grad_accum must be a positive integer")
    if type(preserve_rng) is not bool or type(measure_cuda_peak) is not bool:
        raise ValueError("preserve_rng and measure_cuda_peak must be bool")
    if torch.is_inference_mode_enabled():
        raise ValueError("Backward cannot run in inference mode")
    if state.optimizer is not None:
        raise ValueError("Expected state without an optimizer")
    model = state.model
    params = dict(model.named_parameters())
    active = {k: p for k, p in params.items() if p.requires_grad}
    if not active:
        raise ValueError("No trainable parameters")
    device = next(iter(active.values())).device
    if device.type not in ("cpu", "cuda") or any(
        p.device != device for p in (*params.values(), *model.buffers())
    ):
        raise ValueError("Expected one CPU or CUDA device")
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        raise ValueError("Distributed probes are unsupported")

    measure = measure_cuda_peak and device.type == "cuda"
    baseline = peak = None
    if measure:
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)

    with (
        _generators(device, preserve_rng),
        _isolate(model, params),
        torch.enable_grad(),
    ):
        loss, raw_metrics = recipe.forward_and_loss(state, batch)
        if any(p.grad is not None for p in params.values()):
            raise ValueError("Recipe wrote gradients before backward")
        if not (
            isinstance(loss, torch.Tensor)
            and loss.ndim == 0
            and loss.device == device
            and loss.is_floating_point()
            and loss.requires_grad
            and loss.isfinite()
        ):
            raise ValueError(
                "Expected a finite differentiable scalar loss on the model device"
            )
        metrics = _metrics(raw_metrics)
        scaled_loss = loss / float(grad_accum)
        scaled_loss.backward(inputs=tuple(active.values()))
        gradients = {
            k: p.grad.detach() for k, p in active.items() if p.grad is not None
        }
        _check_gradients(gradients)
        unused = tuple(k for k in active if k not in gradients)
        value = loss.detach().item()

    if measure:
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device)
    return BackwardProbe(value, metrics, grad_accum, gradients, unused, baseline, peak)
