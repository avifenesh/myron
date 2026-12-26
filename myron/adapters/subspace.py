"""Principal input-subspace projection for LoRA (Liu et al., arXiv 2612.02912).

Forgetting tracks the size of the update along the directions that general-text inputs occupy.
Keeping each LoRA A orthogonal to the top-energy eigenvectors P of its layer's general-text input
covariance (A <- A - A P P^T before training and after every optimizer step) makes Delta W P = 0.
Modules that read the same input tensor (q/k/v, gate/up) share one covariance and one projector.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor, nn

from myron.adapters.lora import LoRALinear


@dataclass
class SubspaceProjectors:
    """Per input group: the orthonormal basis P [d, k] that every member module's A is kept orthogonal to."""

    group_of: dict[str, str]
    bases: dict[str, Tensor]
    energy: float | None

    def ranks(self) -> dict[str, int]:
        return {g: int(p.shape[1]) for g, p in self.bases.items()}


def lora_modules(model: nn.Module) -> dict[str, LoRALinear]:
    return {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}


@torch.no_grad()
def collect_input_covariances(
    model: nn.Module,
    batches: Iterable[Tensor],
    modules: Mapping[str, LoRALinear],
    forward: Callable[[Tensor], Any] | None = None,
) -> tuple[dict[str, str], dict[str, Tensor]]:
    """Accumulate E[x x^T] of every LoRA module's input over `batches` of token ids, in fp32.

    Returns (group_of, covariances): modules that received the same input tensor in a forward pass
    share the group named after the first of them. `forward` replaces `model(input_ids=ids)`, for example
    with a backbone pass that skips the head.
    """
    group_of: dict[str, str] = {}
    sums: dict[str, Tensor] = {}
    counts: dict[str, int] = {}
    seen_this_pass: dict[int, str] = {}
    # Inputs stay referenced for the whole pass so a freed tensor's id cannot be reused by another input.
    alive: list[Tensor] = []

    def make_hook(name: str):
        def hook(_mod: nn.Module, args: tuple) -> None:
            x = args[0]
            alive.append(x)
            key = id(x)
            if name not in group_of:
                group_of[name] = seen_this_pass.get(key, name)
            group = group_of[name]
            seen_this_pass.setdefault(key, group)
            if group != name:
                return
            x2 = x.reshape(-1, x.shape[-1]).float()
            if group not in sums:
                sums[group] = torch.zeros(x2.shape[1], x2.shape[1], device=x2.device, dtype=torch.float32)
                counts[group] = 0
            sums[group].addmm_(x2.t(), x2)
            counts[group] += x2.shape[0]

        return hook

    handles = [m.register_forward_pre_hook(make_hook(n)) for n, m in modules.items()]
    was_training = model.training
    model.eval()
    try:
        for ids in batches:
            seen_this_pass.clear()
            forward(ids) if forward is not None else model(input_ids=ids)
            alive.clear()
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
    return group_of, {g: s / float(counts[g]) for g, s in sums.items()}


@torch.no_grad()
def principal_projectors(
    group_of: dict[str, str], covariances: Mapping[str, Tensor], energy: float
) -> SubspaceProjectors:
    """Top eigenvectors of each covariance covering `energy` of its trace (smallest such k)."""
    if not 0.0 < energy < 1.0:
        raise ValueError("energy must be in (0, 1)")
    bases: dict[str, Tensor] = {}
    for g, cov in covariances.items():
        # fp32 on the covariance's device: fp64 eigh is very slow on GPUs with a low fp64 rate (GB10), and the
        # energy cutoff only needs the leading spectrum.
        evals, evecs = torch.linalg.eigh(cov.float())
        evals = evals.flip(0).clamp(min=0.0)
        evecs = evecs.flip(1)
        frac = evals.cumsum(0) / evals.sum()
        k = int(torch.searchsorted(frac, torch.tensor(energy, dtype=frac.dtype, device=frac.device)).item()) + 1
        bases[g] = evecs[:, :k].float().contiguous()
    return SubspaceProjectors(group_of=group_of, bases=bases, energy=energy)


@torch.no_grad()
def random_projectors(reference: SubspaceProjectors, seed: int) -> SubspaceProjectors:
    """Control: a uniformly random orthonormal basis of the same size per group."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bases = {}
    for g, p in reference.bases.items():
        d, k = p.shape
        q, _ = torch.linalg.qr(torch.randn(d, k, generator=gen, dtype=torch.float64))
        bases[g] = q.float().to(p.device).contiguous()
    return SubspaceProjectors(group_of=dict(reference.group_of), bases=bases, energy=None)


@torch.no_grad()
def project_lora_a_(modules: Mapping[str, LoRALinear], projectors: SubspaceProjectors) -> None:
    """A <- A - (A P) P^T for every module, in place."""
    for name, mod in modules.items():
        p = projectors.bases[projectors.group_of[name]]
        a = mod.lora_a
        a.sub_((a @ p.to(a.dtype)) @ p.t().to(a.dtype))


GUARD_ATTR = "_myron_subspace_guard"


@dataclass
class SubspaceGuard:
    """Keeps every LoRA A orthogonal to its basis. The CUDA runner calls it after each optimizer step."""

    modules: dict[str, LoRALinear]
    projectors: SubspaceProjectors
    tokens: int
    identity: str  # the general text and the energy: a checkpoint resumes only under the same guard

    def project_(self) -> None:
        project_lora_a_(self.modules, self.projectors)

    def summary(self) -> dict[str, float | int | None]:
        ranks = list(self.projectors.ranks().values())
        dims = [int(p.shape[0]) for p in self.projectors.bases.values()]
        return {
            "energy": self.projectors.energy,
            "calibration_tokens": self.tokens,
            "input_groups": len(ranks),
            "mean_protected_share": sum(k / d for k, d in zip(ranks, dims)) / len(ranks),
            "bases_gib": sum(p.numel() * p.element_size() for p in self.projectors.bases.values()) / 2**30,
        }


def general_text_chunks(tokenizer: Any, path: str | Path, n_chunks: int = 16, chunk_tokens: int = 256) -> Tensor:
    """First n_chunks * chunk_tokens token ids of a UTF-8 text file, as [n_chunks, chunk_tokens]."""
    need = n_chunks * chunk_tokens
    # 64 bytes a token is far above any real tokenizer's average, so a huge corpus file is not read whole.
    with open(path, encoding="utf-8", errors="ignore") as f:
        text = f.read(need * 64)
    ids = tokenizer.encode(text, add_special_tokens=False)[:need]
    if len(ids) < need:
        raise ValueError(f"{path} holds {len(ids)} tokens; the subspace guard needs {need} tokens of general text")
    return torch.tensor(ids, dtype=torch.long).view(n_chunks, chunk_tokens)


@torch.no_grad()
def attach_subspace_guard(
    model: nn.Module,
    chunks: Tensor,
    *,
    energy: float = 0.90,
    forward: Callable[[Tensor], Any] | None = None,
    batch_size: int = 16,
) -> SubspaceGuard:
    """Build the bases from general text, project every A once and mark the model for the runner.

    Call it on fresh adapters (B = 0), before any checkpoint is loaded: the covariances are the base model's
    own, so a resumed run rebuilds the same bases.
    """
    modules = lora_modules(model)
    if not modules:
        raise ValueError("the subspace guard needs LoRA modules")
    if any(m.use_dora for m in modules.values()):
        raise ValueError("the subspace guard does not cover DoRA: its magnitude also changes the output on protected inputs")
    if any(bool(m.lora_b.any()) for m in modules.values()):
        raise ValueError("the subspace guard needs fresh adapters (B = 0)")
    device = next(iter(modules.values())).lora_a.device
    group_of, covs = collect_input_covariances(model, chunks.to(device).split(batch_size), modules, forward)
    missed = sorted(set(modules) - set(group_of))
    if missed:
        raise ValueError(f"the general text never reached {len(missed)} LoRA modules, first: {missed[0]}")
    projectors = principal_projectors(group_of, covs, energy)
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        _share_bases(projectors)
    digest = hashlib.sha256(chunks.cpu().numpy().tobytes()).hexdigest()[:16]
    guard = SubspaceGuard(modules, projectors, tokens=int(chunks.numel()), identity=f"{energy}:{digest}")
    guard.project_()
    setattr(model, GUARD_ATTR, guard)
    return guard


def _share_bases(projectors: SubspaceProjectors) -> None:
    """Every rank takes rank 0's bases: eigh may differ between GPUs, and the replicas must stay identical."""
    names = sorted(projectors.bases)
    ranks = [[projectors.bases[n].shape[1] for n in names]]
    dist.broadcast_object_list(ranks, src=0)
    for n, k in zip(names, ranks[0]):
        own = projectors.bases[n]
        p = own if own.shape[1] == k else own.new_empty(own.shape[0], k)
        dist.broadcast(p, src=0)
        projectors.bases[n] = p
