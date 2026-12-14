"""Live LoRA & DeltaSidecar weight delta broadcaster for vLLM, SGLang, and split-GPU workers."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol, Sequence

import torch
import torch.nn as nn
from safetensors.torch import save_file
from torch import Tensor

from myron.adapters.lora import LoRALinear
from myron.adapters.sidecars import DeltaSidecar


@dataclass(frozen=True)
class AdapterDeltaPayload:
    version: int
    adapter_name: str
    tensors: Mapping[str, Tensor]
    total_bytes: int
    sha256_digest: str
    staging_dir: Path | None = None


@dataclass(frozen=True)
class SyncReceipt:
    version: int
    target_count: int
    payload_bytes: int
    sha256_digest: str
    elapsed_ms: float
    parity_max_logprob_err: float | None = None


class RolloutWeightTransport(Protocol):
    def push_delta(self, payload: AdapterDeltaPayload) -> None: ...


def extract_trainable_delta(
    model: nn.Module,
    version: int,
    adapter_name: str = "myron_rl_actor",
) -> AdapterDeltaPayload:
    """Extract only trainable adapter/sidecar tensors (MiBs instead of 60-240 GiB base weights)."""
    tensors: dict[str, Tensor] = {}
    total_bytes = 0
    hasher = hashlib.sha256()

    for name, param in sorted(model.named_parameters()):
        if not param.requires_grad:
            continue
        detached = param.detach().contiguous()
        tensors[name] = detached
        cpu_bytes = detached.to(device="cpu", dtype=torch.float32).numpy().tobytes()
        total_bytes += detached.numel() * detached.element_size()
        hasher.update(name.encode("utf-8"))
        hasher.update(cpu_bytes)

    if not tensors:
        raise ValueError("extract_trainable_delta found 0 trainable parameters")

    return AdapterDeltaPayload(
        version=version,
        adapter_name=adapter_name,
        tensors=tensors,
        total_bytes=total_bytes,
        sha256_digest=hasher.hexdigest(),
    )


def export_peft_staging_dir(
    model: nn.Module,
    payload: AdapterDeltaPayload,
    staging_root: Path,
) -> Path:
    """Atomically write PEFT-compatible adapter_model.safetensors + adapter_config.json for vLLM/SGLang."""
    staging_root.mkdir(parents=True, exist_ok=True)
    final_dir = staging_root / f"{payload.adapter_name}_v{payload.version}"
    tmp_dir = staging_root / f".tmp_{payload.adapter_name}_v{payload.version}_{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    cpu_tensors = {k: v.detach().to("cpu") for k, v in payload.tensors.items()}
    save_file(cpu_tensors, str(tmp_dir / "adapter_model.safetensors"))

    rank = 16
    alpha = 32.0
    targets: list[str] = []
    use_rslora = False
    use_dora = False
    for mod_name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            rank = mod.rank
            alpha = mod.alpha
            use_rslora = mod.use_rslora
            use_dora = mod.use_dora
            leaf = mod_name.split(".")[-1]
            if leaf not in targets:
                targets.append(leaf)
        elif isinstance(mod, DeltaSidecar):
            leaf = mod_name.split(".")[-1]
            if leaf not in targets:
                targets.append(leaf)

    adapter_cfg = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": alpha,
        "target_modules": targets,
        "use_rslora": use_rslora,
        "use_dora": use_dora,
        "bias": "none",
        "myron_version": payload.version,
        "sha256": payload.sha256_digest,
    }
    (tmp_dir / "adapter_config.json").write_text(
        json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8"
    )
    if final_dir.exists():
        shutil.rmtree(final_dir)
    tmp_dir.rename(final_dir)
    return final_dir


class InProcessRolloutTransport:
    """Sub-millisecond direct GPU/CPU tensor delta copy into colocated or split-GPU replicas."""

    def __init__(self, replica_models: Sequence[nn.Module] | list[nn.Module]) -> None:
        self.replicas = list(replica_models)

    @torch.no_grad()
    def push_delta(self, payload: AdapterDeltaPayload) -> None:
        for rep in self.replicas:
            rep_params = dict(rep.named_parameters())
            for name, src in payload.tensors.items():
                if name not in rep_params:
                    raise KeyError(f"Replica missing trainable parameter '{name}'")
                dst = rep_params[name]
                dst.copy_(src.to(device=dst.device, dtype=dst.dtype))


class VllmRuntimeLoraTransport:
    """vLLM live hot-reload transport (`VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`, `load_inplace=True`)."""

    def __init__(self, endpoints: list[str], timeout_s: float = 15.0) -> None:
        self.endpoints = [e.rstrip("/") for e in endpoints]
        self.timeout_s = timeout_s

    def push_delta(self, payload: AdapterDeltaPayload) -> None:
        if payload.staging_dir is None:
            raise ValueError("VllmRuntimeLoraTransport requires payload.staging_dir")
        body = json.dumps(
            {
                "lora_name": payload.adapter_name,
                "lora_path": str(payload.staging_dir),
                "load_inplace": True,
            }
        ).encode("utf-8")
        for ep in self.endpoints:
            req = urllib.request.Request(
                f"{ep}/v1/load_lora_adapter",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                if resp.status >= 300:
                    raise RuntimeError(f"vLLM load_lora_adapter failed at {ep}: HTTP {resp.status}")


class SglangWeightSyncTransport:
    """SGLang live refit transport (`POST /update_weights_from_disk`)."""

    def __init__(self, endpoints: list[str], timeout_s: float = 15.0) -> None:
        self.endpoints = [e.rstrip("/") for e in endpoints]
        self.timeout_s = timeout_s

    def push_delta(self, payload: AdapterDeltaPayload) -> None:
        if payload.staging_dir is None:
            raise ValueError("SglangWeightSyncTransport requires payload.staging_dir")
        body = json.dumps({"model_path": str(payload.staging_dir)}).encode("utf-8")
        for ep in self.endpoints:
            req = urllib.request.Request(
                f"{ep}/update_weights_from_disk",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                if resp.status >= 300:
                    raise RuntimeError(f"SGLang weight sync failed at {ep}: HTTP {resp.status}")


class AdapterDeltaSyncManager:
    """Coordinates versioned adapter extraction, optional PEFT disk staging, and rollout sync."""

    def __init__(
        self,
        transports: list[RolloutWeightTransport],
        staging_root: Path | None = None,
        adapter_name: str = "myron_rl_actor",
    ) -> None:
        self.transports = transports
        self.staging_root = staging_root
        self.adapter_name = adapter_name
        self.version = 0

    def sync(self, model: nn.Module) -> SyncReceipt:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.version += 1
        payload = extract_trainable_delta(model, version=self.version, adapter_name=self.adapter_name)

        if self.staging_root is not None:
            staged = export_peft_staging_dir(model, payload, self.staging_root)
            payload = AdapterDeltaPayload(
                version=payload.version,
                adapter_name=payload.adapter_name,
                tensors=payload.tensors,
                total_bytes=payload.total_bytes,
                sha256_digest=payload.sha256_digest,
                staging_dir=staged,
            )

        for tr in self.transports:
            tr.push_delta(payload)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return SyncReceipt(
            version=self.version,
            target_count=len(self.transports),
            payload_bytes=payload.total_bytes,
            sha256_digest=payload.sha256_digest,
            elapsed_ms=round(dt_ms, 4),
        )
