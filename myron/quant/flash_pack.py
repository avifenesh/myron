"""Streaming Mistral 5 Flash conversion. A manifest is written only after readback."""
from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import re
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .artifacts import FileIdentities, sha, verify_file
from .flash import (
    EXPERTS,
    LATENT,
    MODEL,
    PARTS,
    REVISION,
    WIDTH,
    allocate,
    compact,
    curve,
    decode,
    decode_bf16,
    encode_bf16,
    encode_expert,
    energy,
    load_expert,
    project,
    select,
    split,
)
from .flash_probe import environment

GIB = 1 << 30
FORMAT = "myron.flash.mxfp4.1"
SOURCE = Path(__file__).with_name("flash_source.json")
INDEX = "consolidated.safetensors.index.json"
ROUTED = re.compile(r"layers\.(\d+)\.experts\.(\d+)\.(.+)")


def check_memory(stage, *, reserve=20 * GIB, meminfo=Path("/proc/meminfo"), report=False):
    """GB10 shares host RAM with CUDA. A cgroup limit alone misses driver allocations."""
    available = next(int(line.split()[1]) * 1024 for line in meminfo.read_text().splitlines()
                     if line.startswith("MemAvailable:"))
    if available < reserve:
        raise MemoryError(f"{stage}: only {available / GIB:.2f} GiB available; require {reserve / GIB:g} GiB")
    if report:
        print("memory", stage, "available", available, "CUDA reserved", torch.cuda.memory_reserved(),
              "peak", torch.cuda.max_memory_reserved(), flush=True)
    return available


def limit_cuda(gib):
    check_memory("startup", reserve=(20 + gib) * GIB)
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., gib * GIB / total), device=0)


def _write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


_RUN_FIELDS = frozenset({
    "gpu", "torch", "cuda", "arch", "python", "driver", "elapsed_seconds",
    "peak_cuda_allocated", "peak_cuda_reserved",
})


def _copy_metadata(src: Path, dst: Path) -> dict:
    """Replace missing or damaged metadata without writing through a hard link."""
    record = {"sha256": sha(src), "file_bytes": src.stat().st_size}
    if not dst.is_file() or sha(dst) != record["sha256"]:
        tmp = dst.with_suffix(".partial")
        shutil.copyfile(src, tmp)
        verify_file(tmp, record)
        tmp.replace(dst)
    return record


def _completed(path: Path, **options) -> dict | None:
    """Refuse a changed conversion before writing any plan or rebuilding shards."""
    if not path.exists():
        return None
    previous = json.loads(path.read_text())
    if any(k not in previous or previous[k] != v for k, v in options.items()):
        raise ValueError(f"different manifest options: {path.name}")
    for name, record in previous["files"].items():
        if name.endswith(".safetensors"):
            sidecar = (path.parent / name).with_suffix(".json")
            if not sidecar.exists() or json.loads(sidecar.read_text()) != record:
                raise ValueError(f"shard record differs from manifest: {name}")
    return previous


def _publish_manifest(path: Path, report: dict, previous: dict | None) -> dict:
    """The manifest digest identifies the pack to readers and dependent exports."""
    if previous is None:
        _write(path, report)
        return report

    def stable(obj):
        return {k: v for k, v in obj.items() if k not in _RUN_FIELDS}

    if stable(previous) != stable(report):
        raise ValueError(f"conversion differs from finished manifest: {path.name}")
    print("pack already complete, keeping", path.name, flush=True)
    return previous


def _resume(path, identity):
    record = path.with_suffix(".json")
    if not record.exists():
        return None
    data = json.loads(record.read_text())
    if data["identity"] != identity:
        raise ValueError(f"conversion changed: {path.name}")
    verify_file(path, data)
    return data


def _commit(path, data, identity, **stats):
    tmp = path.with_suffix(".partial")
    save_file(data, tmp, metadata={"format": FORMAT})
    with safe_open(tmp, framework="pt", backend="pread") as reread:
        if set(reread.keys()) != data.keys() or any(not torch.equal(reread.get_tensor(k), v) for k, v in data.items()):
            raise ValueError(f"shard readback failed: {path}")
    digest = sha(tmp)
    tmp.replace(path)
    result = dict(identity=identity, sha256=digest, file_bytes=path.stat().st_size,
                  payload_bytes=sum(t.nbytes for t in data.values()), **stats)
    _write(path.with_suffix(".json"), result)
    return result


def _layer_name(layer):
    return f"experts-{layer:02d}.safetensors"


def expert_index(shard):
    """Index a layer once instead of enumerating thousands of fields for every route."""
    keys = {}
    names = shard.keys()
    for name in names:
        prefix, sep, field = name.partition(".")
        if sep and prefix.isdecimal():
            keys.setdefault(int(prefix), {})[field] = name
    return keys


def read_expert(shard, expert, rank=None, device="cpu", *, index=None):
    """Open a verified layer with safe_open, then request one resident expert or its TP2 half."""
    fields = (expert_index(shard) if index is None else index)[expert]
    data = {k: shard.get_tensor(name).to(device) for k, name in fields.items()}
    bank = load_expert(data)
    return bank if rank is None else split(bank, rank)


def read_dense(shard, key, device="cpu"):
    """Return the exact native tensor for one dense projection or control tensor."""
    names = shard.keys()
    if key in names:
        return shard.get_tensor(key).to(device)
    prefix = key + "::"
    fields = {k[len(prefix):]: shard.get_tensor(k).to(device) for k in names if k.startswith(prefix)}
    if not fields:
        raise KeyError(key)
    return decode_bf16(fields)


class Source:
    def __init__(self, path, stack):
        self.pins = FileIdentities()
        self.handles = {}
        for name, digest in json.loads(SOURCE.read_text()).items():
            file = path / name
            self.pins.pin(file)
            verify_file(file, {"sha256": digest})
            if name.endswith(".safetensors"):
                self.handles[name] = stack.enter_context(safe_open(file, framework="pt", backend="pread"))
            print("verified", name, flush=True)
        self.mapping = json.loads((path / INDEX).read_text())["weight_map"]
        self.layers = sorted({int(m[1]) for k in self.mapping if (m := ROUTED.fullmatch(k))})
        shard_keys = {name: handle.keys() for name, handle in self.handles.items()}
        actual = {k: name for name, keys in shard_keys.items() for k in keys}
        if len(self.layers) != 36 or actual != self.mapping or len(actual) != 77432:
            raise ValueError("unexpected Flash index")

    def get(self, key):
        return self.handles[self.mapping[key]].get_tensor(key)

    def bank(self, layer, expert):
        bank = tuple(self.get(f"layers.{layer}.experts.{expert}.{s}").cuda() for s in PARTS)
        if bank[0].shape != (WIDTH, LATENT // 2):
            raise ValueError("incorrect latent dimensions")
        return bank


def _scan(source, out, identity):
    losses, sizes = [], []
    for layer in source.layers:
        path = out / "curves" / _layer_name(layer)
        if not _resume(path, identity):
            rows = []
            for first in range(0, EXPERTS, 8):
                check_memory(f"scan {layer}:{first}", report=first == 0)
                batch = [source.bank(layer, e) for e in range(first, first + 8)]
                rows.append(curve(tuple(torch.stack(part) for part in zip(*batch))))
                del batch
            loss, size = [torch.cat(t).cpu() for t in zip(*rows)]
            _commit(path, {"loss": loss, "size": size}, identity)
        profile = load_file(path)
        losses.append(profile["loss"])
        sizes.append(profile["size"])
        print("profiled", layer, "experts", len(losses) * EXPERTS, flush=True)
    return torch.cat(losses), torch.cat(sizes)


def _backbone(source, out, identity):
    """Preserve all BF16 bits. MTP and vision are separately loadable at native precision."""
    result = {}
    for name in ("dense", "mtp", "vision"):
        path = out / f"{name}.safetensors"
        info = _resume(path, identity)
        if not info:
            data, native_bytes, count = {}, 0, 0
            for key in source.mapping:
                if ROUTED.fullmatch(key):
                    continue
                group = "mtp" if key.startswith("mtp") else (
                    "vision" if key.startswith(("vision", "patch")) else "dense")
                if group == name:
                    check_memory(key, report=count % 256 == 0)
                    tensor = source.get(key)
                    native_bytes += tensor.nbytes
                    count += 1
                    if (name == "dense" and tensor.dtype == torch.bfloat16 and tensor.ndim == 2
                            and tensor.numel() >= 2**20 and tensor.shape[1] % 2 == 0):
                        native = tensor.cuda()
                        packed = encode_bf16(native)
                        if not torch.equal(decode_bf16(packed).view(torch.int16), native.view(torch.int16)):
                            raise ValueError(f"dense reconstruction mismatch: {key}")
                        data.update({key + "::" + k: v.contiguous().cpu() for k, v in packed.items()})
                        del packed, native
                    else:
                        data[key] = tensor
            torch.cuda.empty_cache()
            check_memory(name, report=True)
            info = _commit(path, data, identity, tensors=count, native_bytes=native_bytes)
            del data
        result[path.name] = info
    return result


def _expert(bank, width, x):
    """Independent exact comparison of every retained entry, then test a latent batch."""
    if width == WIDTH:
        candidate = bank
        ids = None
    else:
        ids = select(energy(bank), width)
        candidate = compact(bank, ids)
    stored = encode_expert(candidate)
    restored = load_expert(stored)
    if not all(torch.equal(a, b) for a, b in zip(candidate, restored, strict=True)):
        raise ValueError("scale encoding changed a projection")
    if ids is not None and (
        not torch.equal(decode(*restored[:2]), decode(*bank[:2])[ids])
        or not torch.equal(decode(*restored[2:]), decode(*bank[2:])[:, ids])
    ):
        raise ValueError("retained channel changed")
    error = 0.
    if x is not None:
        ref = project(x, bank)
        y = sum(project(x, split(restored, r)) for r in (0, 1))
        error = float((ref - y).norm() / ref.norm().clamp_min(1e-30))
        if not error <= 0.002:
            raise ValueError(f"TP2 relative L2 error {error}")
    extra = sum(v.nbytes for k, v in stored.items() if k.startswith("w2.") and k != "w2.weight") if (
        ids is not None) else 0
    return stored, extra, error


def _pack_layer(source, layer, widths, path, identity):
    existing = _resume(path, identity)
    if existing:
        return existing
    rng = torch.Generator(device="cuda").manual_seed(1220 + layer)
    x = torch.randn((64, LATENT), device="cuda", generator=rng)
    x[32:] *= 4
    overhead = 0
    worst = 0.
    tensors = {}
    for e, width in enumerate(widths):
        if e % 16 == 0:
            check_memory(f"pack {layer}:{e}", report=e == 0)
        stored, extra, error = _expert(source.bank(layer, e), width, x)
        overhead += extra
        worst = max(worst, error)
        tensors.update({f"{e}.{k}": v.contiguous().cpu() for k, v in stored.items()})
    return _commit(path, tensors, identity, extra_tp2_bytes=overhead, max_tp2_relative_l2=worst,
                   experts=len(widths), kept=sum(widths), min_width=min(widths), max_width=max(widths))


@torch.inference_mode()
def convert(source_path: Path, out: Path, text_gib: float):
    if not math.isfinite(text_gib) or not 1 <= text_gib <= 240:
        raise ValueError("invalid text budget")
    if out.resolve() == source_path.resolve():
        raise ValueError("choose a separate output directory")
    out.mkdir(parents=True, exist_ok=True)
    (out / "curves").mkdir(exist_ok=True)
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    torch.set_float32_matmul_precision("highest")
    limit_cuda(16)
    start = time.monotonic()
    with contextlib.ExitStack() as stack:
        lock = stack.enter_context((out / ".lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = Source(source_path, stack)
        base = {
            "format": FORMAT, "revision": REVISION, "source_sha256": sha(SOURCE),
            "codec": sha(Path(__file__).with_name("flash.py")), "converter": sha(Path(__file__)),
        }
        budget = int(text_gib * GIB)
        manifest = out / "myron-flash.json"
        previous = _completed(manifest, **base, model=MODEL, text_limit_bytes=budget)
        files = _backbone(source, out, base)
        dense = files["dense.safetensors"]["payload_bytes"]
        loss, sizes = _scan(source, out, base)
        limits = {}
        for tol in (0., 1e-16, 1e-14, 1e-12, 1e-10, 1e-8):
            required = sizes.masked_fill(loss > tol, torch.iinfo(torch.int64).max).min(-1).values.sum()
            limits[str(tol)] = int(required) + dense
        print("minimum TP2 text bytes by tail limit", limits, flush=True)
        chosen, tolerance = allocate(loss, sizes, budget - dense)
        indexes = chosen[:, None] // 256 - 1
        prices = sizes.gather(1, indexes).view(-1, EXPERTS).sum(1)
        plan = dict(zip(map(str, source.layers), chosen.view(-1, EXPERTS).tolist()))
        plan_path = out / "widths.json"
        if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
            raise ValueError("different plan: use a fresh output directory")
        _write(out / "frontier.json", limits)
        _write(plan_path, plan)
        identity = dict(**base, widths_sha256=sha(plan_path))
        for layer, expected in zip(source.layers, prices.tolist(), strict=True):
            name = _layer_name(layer)
            info = _pack_layer(source, layer, plan[str(layer)], out / name, identity)
            if info["payload_bytes"] + info["extra_tp2_bytes"] != expected:
                raise ValueError(f"layer {layer} exceeds or differs from its exact ledger")
            files[name] = info
            print("packed", layer, info["payload_bytes"], info["max_tp2_relative_l2"], flush=True)
        source.pins.check_unchanged()
        for name in ("params.json", "tekken.json", "LICENSE.md"):
            files[name] = _copy_metadata(source_path / name, out / name)
        for name, record in files.items():
            verify_file(out / name, record)
        report = dict(**identity, **environment(), model=MODEL, files=files, text_limit_bytes=budget,
                      tp2_text_payload_bytes=dense + int(prices.sum()), worst_energy_fraction=tolerance,
                      expanded_dense_extra_bytes=files["dense.safetensors"]["native_bytes"] - dense,
                      max_tp2_relative_l2=max(r.get("max_tp2_relative_l2", 0) for r in files.values()),
                       elapsed_seconds=time.monotonic() - start, peak_cuda_allocated=torch.cuda.max_memory_allocated(),
                       peak_cuda_reserved=torch.cuda.max_memory_reserved(),
                      validation="64 Gaussian latent vectors per expert; language evaluation pending")
        source.pins.check_unchanged()
        _publish_manifest(manifest, report, previous)
        print("verified", report["tp2_text_payload_bytes"], flush=True)
