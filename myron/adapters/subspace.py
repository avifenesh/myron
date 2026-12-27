"""Principal input-subspace projection for LoRA (Liu et al., arXiv 2612.02912).

Forgetting tracks the size of the update along the directions that general-text inputs occupy.
Keeping each LoRA A orthogonal to the top-energy eigenvectors P of its layer's general-text input
covariance (A <- A - A P P^T before training and after every optimizer step) makes Delta W P = 0.
Modules that read the same input tensor (q/k/v, gate/up) share one covariance and one projector.
"""

from __future__ import annotations

import bisect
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


def _input_key(x: Tensor) -> tuple[int, int]:
    """Identity of an input's content within one forward pass: an in-place change gives a new version."""
    return id(x), 0 if x.is_inference() else x._version


@torch.no_grad()
def collect_input_covariances(
    model: nn.Module,
    batches: Iterable[Tensor],
    modules: Mapping[str, LoRALinear],
    forward: Callable[[Tensor], Any] | None = None,
) -> tuple[dict[str, str], dict[str, Tensor]]:
    """Accumulate E[x x^T] of every LoRA module's input over `batches` of token ids, in fp32.

    Returns (group_of, covariances): modules that read the same input tensors in every forward pass share the
    group named after the first of them. A module that received no token is in neither. The first sweep over
    `batches` finds the groups, the second accumulates. `forward` replaces `model(input_ids=ids)`, for example
    with a backbone pass that skips the head.
    """
    batches = list(batches)
    reads: dict[str, list[tuple[int, int, int]]] = {}
    group_of: dict[str, str] = {}
    sums: dict[str, Tensor] = {}
    counts: dict[str, int] = {}
    # Inputs stay referenced for the whole pass so a freed tensor's id cannot be reused by another input.
    alive: list[Tensor] = []

    def record(name: str, x: Tensor, step: int) -> None:
        alive.append(x)
        reads.setdefault(name, []).append((step, *_input_key(x)))

    def accumulate(name: str, x: Tensor, _step: int) -> None:
        if group_of[name] != name:
            return
        x2 = x.reshape(-1, x.shape[-1]).float()
        if name not in sums:
            sums[name] = torch.zeros(x2.shape[1], x2.shape[1], device=x2.device, dtype=torch.float32)
            counts[name] = 0
        sums[name].addmm_(x2.t(), x2)
        counts[name] += x2.shape[0]

    def sweep(visit: Callable[[str, Tensor, int], None]) -> None:
        step = 0

        def make_hook(name: str):
            # An expert that no token was routed to is still called, with an empty input.
            return lambda _mod, args: visit(name, args[0], step) if args[0].numel() else None

        handles = [m.register_forward_pre_hook(make_hook(n)) for n, m in modules.items()]
        try:
            for step, ids in enumerate(batches):
                forward(ids) if forward is not None else model(input_ids=ids)
                alive.clear()
        finally:
            for h in handles:
                h.remove()

    was_training = model.training
    model.eval()
    try:
        sweep(record)
        first: dict[tuple[tuple[int, int, int], ...], str] = {}
        for name, seen in reads.items():
            group_of[name] = first.setdefault(tuple(seen), name)
        sweep(accumulate)
    finally:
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
        if not float(evals.sum()) > 0.0:
            raise ValueError(f"the general text gives {g} an all-zero or non-finite input")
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
DEFAULT_ENERGY = 0.90  # the value the study in experiments/lora_subspace_1226 measured


@dataclass
class SubspaceGuard:
    """Keeps every LoRA A orthogonal to its basis. The CUDA runner calls it after each optimizer step."""

    modules: dict[str, LoRALinear]
    projectors: SubspaceProjectors
    tokens: int
    identity: str  # the general text and the energy: a checkpoint resumes only under the same guard

    def project_(self) -> None:
        project_lora_a_(self.modules, self.projectors)

    def check(self, model: nn.Module, optimizer: torch.optim.Optimizer | None = None) -> None:
        """Raise when training could move the model along a protected direction without the guard seeing it."""
        guarded = {id(p) for m in self.modules.values() for p in (m.lora_a, m.lora_b)}
        loose = [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in guarded]
        if loose:
            raise ValueError(
                f"the subspace guard covers LoRA A and B only, but {len(loose)} other parameters train, first: {loose[0]}"
            )
        if optimizer is not None:
            stepped = {id(p) for group in optimizer.param_groups for p in group["params"]}
            missed = [n for n, m in self.modules.items() if m.lora_a.requires_grad and id(m.lora_a) not in stepped]
            if missed:
                raise ValueError(f"the optimizer does not hold {len(missed)} guarded LoRA A weights, first: {missed[0]}")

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


def find_subspace_guard(model: nn.Module) -> SubspaceGuard | None:
    """The guard attached to the model or to a module inside it (a recipe may wrap the guarded model)."""
    found = {id(g): g for m in model.modules() if (g := m.__dict__.get(GUARD_ATTR)) is not None}
    if len(found) > 1:
        raise ValueError("one model holds several subspace guards")
    return next(iter(found.values()), None)


CALIBRATION_CHUNKS, CHUNK_TOKENS = 16, 256


def read_general_text(
    tokenizer: Any, path: str | Path, n_chunks: int = CALIBRATION_CHUNKS, chunk_tokens: int = CHUNK_TOKENS
) -> tuple[Tensor, str]:
    """The first n_chunks * chunk_tokens token ids of a plain UTF-8 text file, as [n_chunks, chunk_tokens], and the
    text they came from. The file is opened once, so a pipe works."""
    need = n_chunks * chunk_tokens
    if Path(path).suffix.lower() in (".json", ".jsonl"):
        raise ValueError(f"{path} is JSON; the subspace guard reads plain text, and JSON syntax is not general text")
    # 64 bytes a token is far above any real tokenizer's average, so a huge corpus file is not read whole.
    with open(path, "rb") as f:
        raw = f.read(need * 64)
    # Only text before the first undecodable or NUL byte counts. Skipping such bytes would calibrate on the noise a
    # compressed or UTF-16 file decodes to; a file cut inside its last character loses only that character.
    flaw = ""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        text, flaw = raw[: exc.start].decode("utf-8"), f" before byte {exc.start}, where it stops being UTF-8"
    if "\0" in text:
        text, flaw = text[: text.index("\0")], " before its first NUL character"
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    def encode(chars: int) -> list[int]:
        return tokenizer.encode(text[:chars], add_special_tokens=False)

    ids = encode(len(text))
    if len(ids) < need:
        raise ValueError(f"{path} holds {len(ids)} tokens{flaw}; the subspace guard needs {need} tokens of general text")
    used = bisect.bisect_left(range(len(text)), need, key=lambda chars: len(encode(chars)))
    return torch.tensor(ids[:need], dtype=torch.long).view(n_chunks, chunk_tokens), text[:used]


def general_text_chunks(
    tokenizer: Any, path: str | Path, n_chunks: int = CALIBRATION_CHUNKS, chunk_tokens: int = CHUNK_TOKENS
) -> Tensor:
    return read_general_text(tokenizer, path, n_chunks, chunk_tokens)[0]


@torch.no_grad()
def attach_subspace_guard(
    model: nn.Module,
    chunks: Tensor,
    *,
    energy: float = DEFAULT_ENERGY,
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
    guard.check(model)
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
