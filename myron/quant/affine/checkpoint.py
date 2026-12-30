"""Export and validate a text-only group-affine safetensors checkpoint."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import mmap
import os
from pathlib import Path
import shutil
import sys

from safetensors.torch import load_file, save_file
import torch

from .qwen import (SOURCES, TABLE, HostNGrams, HostWords, Shards, install, layer_weights,
                   matrix_layout, prepare, sha256, skeleton, tokenizer, tokenizer_path)
from .weights import Packed


FORMAT = "drinkme-affine-text-v1"


def filenames(name):
    yield "source_config.json"
    yield "tokenizer.json"
    yield "text.safetensors"
    if name == "q4":
        for i in range(16):
            yield f"ngram-{i:02d}.safetensors"
    for i in range(SOURCES[name].layers):
        yield f"layer-{i:02d}.safetensors"


def load_layer(layer, name, profile, state, device):
    packed, keep = {}, {}
    for key, dest in layer.state_dict().items():
        layout = matrix_layout(name, profile, key)
        if layout:
            prefix = key.removesuffix(".weight")
            codes, grid = (state.pop(prefix + suffix) for suffix in (".codes", ".grid"))
            weight = Packed(codes.to(device), grid.to(device), *layout)
            if (*codes.shape[:-1], weight.in_features) != tuple(dest.shape):
                raise ValueError(f"Bad packed shape for {key}")
            packed[key] = weight
        else:
            tensor = state.pop(key)
            expected = torch.bfloat16 if dest.is_floating_point() else dest.dtype
            if tensor.dtype != expected or tensor.shape != dest.shape:
                raise ValueError(f"Bad unquantized tensor {key}")
            keep[key] = tensor.to(device)
    if state:
        raise ValueError(f"Extra tensors: {list(state)[:3]}")
    return install(layer, packed, keep)


def _tail(name):
    return "hyper_connection_mixer" if name == "q4" else "norm"


_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64,
           "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2, "I64": torch.int64,
           "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8, "BOOL": torch.bool}
_CHUNK = 64 << 20


_IN_MEMORY_FS = (0x01021994, 0x858458F6)  # TMPFS_MAGIC, RAMFS_MAGIC


def _in_memory_fs(path):
    """True when `path` sits on tmpfs or ramfs (Linux statfs f_type), whose pages are already RAM."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        buf = ctypes.create_string_buffer(256)
        if ctypes.CDLL(None, use_errno=True).statfs(os.fsencode(str(path)), buf) != 0:
            return False
    except (OSError, AttributeError):
        return False
    # f_type is the first member of struct statfs (__fsword_t)
    return ctypes.c_ulong.from_buffer(buf).value & 0xFFFFFFFF in _IN_MEMORY_FS


def _read_verified(path, row):
    # The exact bytes hashed here are also the ones deserialized, read once, and every tensor is
    # a view of one buffer. By default that buffer is private memory filled by read(): one copy
    # on disk, where the page cache stays reclaimable, and on uncached remote filesystems (9p),
    # where page faults through a mapping are much slower than large reads. A file on tmpfs or
    # ramfs is already in RAM, so it is mapped copy-on-write instead and its pages are shared,
    # not copied. A private mapping still shows later writes to pages it has not touched, so on
    # that path the hash binds the bytes only for a pack that nobody rewrites during the load.
    size = row["bytes"]
    if _in_memory_fs(path):
        with open(path, "rb") as f:
            if size == 0 or os.fstat(f.fileno()).st_size != size:
                raise ValueError(f"Corrupt checkpoint file: {path.name}")
            mapped = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
        view = memoryview(mapped)
        digest = hashlib.sha256()
        for done in range(0, size, _CHUNK):
            digest.update(view[done:done + _CHUNK])
        if digest.hexdigest() != row["sha256"]:
            raise ValueError(f"Corrupt checkpoint file: {path.name}")
        buf = torch.frombuffer(mapped, dtype=torch.uint8)
    else:
        buf = torch.empty(size, dtype=torch.uint8)
        view = memoryview(buf.numpy())
        digest = hashlib.sha256()
        with open(path, "rb", buffering=0) as f:
            done = 0
            while done < size:
                n = f.readinto(view[done:min(size, done + _CHUNK)])
                if not n:
                    break
                digest.update(view[done:done + n])
                done += n
            extra = f.read(1)
        if done != size or extra or digest.hexdigest() != row["sha256"]:
            raise ValueError(f"Corrupt checkpoint file: {path.name}")
    head = int.from_bytes(view[:8], "little")
    base = 8 + head
    out = {}
    for key, info in json.loads(bytes(view[8:base])).items():
        if key == "__metadata__":
            continue
        start, end = info["data_offsets"]
        dtype = _DTYPES[info["dtype"]]
        raw = buf[base + start:base + end]
        if (base + start) % dtype.itemsize:
            raw = raw.clone()
        out[key] = raw.view(dtype).reshape(info["shape"])
    return out


def _prefetch_layers(root, files, count, workers):
    """Bound the number of live layer reads even with Python < 3.14."""
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(count):
            key = f"layer-{i:02d}.safetensors"
            pending.append(pool.submit(_read_verified, root / key, files[key]))
            if len(pending) == workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def export(src, profile, out, tok_root=None):
    """Write a pack to a new directory. A failed export removes it, so that a corrected run can use the same path."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    if profile not in ("a100", "l4"):
        raise ValueError("Unknown profile")
    tok_root = Path(tok_root or src.root)
    tokenizer(src.name, tok_root)
    out.mkdir(parents=True)
    try:
        shutil.copyfile(tokenizer_path(src.name, tok_root), out / "tokenizer.json")
        return _write_pack(src, profile, out)
    except BaseException:
        shutil.rmtree(out)
        raise


def _write_pack(src, profile, out):
    """Limit peak encoding memory to one layer, including a strict read-back."""
    name = src.name
    model = prepare(src)
    reload_model = skeleton(name, src.config)
    if name == "q4":
        reload_model.set_submodule(TABLE, model.get_submodule(TABLE))
    shutil.copyfile(src.root / "config.json", out / "source_config.json")
    text = {k: v.cpu() for k, v in model.state_dict().items() if k.startswith(_tail(name) + ".")}
    text["embed_tokens.weight"] = model.embed_tokens.weight
    gpu_bytes = sum(t.nbytes for k, t in text.items() if k != "embed_tokens.weight")
    save_file(text, out / "text.safetensors")
    if name == "q4":
        for j in range(16):
            tensors = {str(i): model.get_submodule(TABLE).parts[i] for i in range(8 * j, 8 * (j + 1))}
            save_file(tensors, out / f"ngram-{j:02d}.safetensors")
    for i, layer in enumerate(model.layers):
        layer_weights(src, layer, i, profile)
        path = out / f"layer-{i:02d}.safetensors"
        state = layer.state_dict()
        gpu_bytes += sum(t.nbytes for t in state.values())
        save_file({k: v.cpu() for k, v in state.items()}, path)
        restored = load_layer(reload_model.layers[i], name, profile, load_file(path), "cuda")
        other = restored.state_dict()
        if state.keys() != other.keys() or not all(torch.equal(t, other[k]) for k, t in state.items()):
            raise ValueError(f"Layer {i} changed after reloading")
        del state, other
        layer.to("meta")
        restored.to("meta")
        print(f"Verified layer {i + 1}/{len(model.layers)}", flush=True)
    files = {key: {"bytes": (out / key).stat().st_size, "sha256": sha256(out / key)} for key in filenames(name)}
    info = dict(format=FORMAT, model=name, profile=profile, revision=SOURCES[name].revision,
                device_weight_bytes=gpu_bytes, files=files)
    (out / "drinkme.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def load(root, name, profile, device="cuda", *, verify=True):
    root = Path(root)
    src = SOURCES[name]
    workers = int(os.environ.get("DRINKME_AFFINE_READ_WORKERS", "0")) if verify else 0
    if not 0 <= workers <= 4:
        raise ValueError("DRINKME_AFFINE_READ_WORKERS must be between 0 and 4")
    lock = json.loads((root / "drinkme.json").read_bytes())
    if (profile not in ("a100", "l4") or lock["format"] != FORMAT
            or lock["model"] != name or lock["revision"] != src.revision
            or lock["profile"] != profile or set(lock["files"]) != set(filenames(name))):
        raise ValueError("Checkpoint inventory, source or profile mismatch")
    # With read workers, every safetensors file is hashed from the bytes that are then
    # deserialized: the text head and the n-gram shards in parallel up front, the layers in the
    # bounded prefetch below. Only the small JSON files are hashed on their own.
    early = [key for key in lock["files"] if key.endswith(".safetensors") and not key.startswith("layer-")]
    for key, row in lock["files"].items():
        path = root / key
        check_now = verify and not (workers and key.endswith(".safetensors"))
        if path.stat().st_size != row["bytes"] or (check_now and sha256(path) != row["sha256"]):
            raise ValueError(f"Corrupt checkpoint file: {key}")
    cfg = root / "source_config.json"
    if sha256(cfg) != src.config:
        raise ValueError("Source configuration mismatch")
    tokenizer(name, root)
    if workers:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            verified = dict(zip(early, pool.map(lambda key: _read_verified(root / key, lock["files"][key]), early)))
    else:
        verified = {}

    def read(key):
        return verified.pop(key) if key in verified else load_file(root / key)

    base = skeleton(name, json.loads(cfg.read_bytes())["text_config"])
    base.rotary_emb.to(device)
    text = read("text.safetensors")
    word = text.pop("embed_tokens.weight")
    if word.shape != base.embed_tokens.weight.shape or word.dtype != torch.bfloat16:
        raise ValueError("Wrong embedding shape or dtype")
    base.embed_tokens = HostWords(word)
    tail = _tail(name)
    final = base.get_submodule(tail)
    if set(text) != {tail + "." + key for key in final.state_dict()} or not all(
        t.dtype == torch.bfloat16 for t in text.values()
    ):
        raise ValueError("Wrong final projection inventory")
    final.load_state_dict({k.removeprefix(tail + "."): t.to(device) for k, t in text.items()},
                          strict=True, assign=True)
    if name == "q4":
        parts = []
        for i in range(16):
            block = read(f"ngram-{i:02d}.safetensors")
            parts.extend(block.pop(str(j)) for j in range(i * 8, (i + 1) * 8))
            if block:
                raise ValueError("Unexpected n-gram tensors")
        base.set_submodule(TABLE, HostNGrams(parts))
    states = (_prefetch_layers(root, lock["files"], len(base.layers), workers) if workers
              else (load_file(root / f"layer-{i:02d}.safetensors") for i in range(len(base.layers))))
    for layer, state in zip(base.layers, states, strict=True):
        load_layer(layer, name, profile, state, device)
    if (any(t.is_meta for t in (*base.parameters(), *base.buffers()))
            or sum(t.nbytes for t in base.state_dict().values()) != lock["device_weight_bytes"]):
        raise ValueError("Incomplete device state")
    base.drinkme_manifest_sha256 = sha256(root / "drinkme.json")
    return base


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=SOURCES)
    p.add_argument("profile", choices=["a100", "l4"])
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--tokenizer", type=Path,
                   help="Original model or pack directory that holds the pinned tokenizer (default: source)")
    args = p.parse_args()
    src = Shards(args.model, args.source)
    result = export(src, args.profile, args.out, args.tokenizer)
    print("Device weights:", result["device_weight_bytes"], "bytes")
    print("Manifest SHA-256:", sha256(args.out / "drinkme.json"))


if __name__ == "__main__":
    main()
