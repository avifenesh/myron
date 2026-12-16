"""Export and validate a text-only group-affine safetensors checkpoint."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil

from safetensors.torch import load as load_bytes, load_file, save_file
import torch

from .qwen import (SOURCES, TABLE, HostNGrams, HostWords, Shards, install, layer_weights,
                   matrix_layout, prepare, sha256, skeleton, tokenizer)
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


def _read_verified_layer(path, row):
    # The exact bytes hashed here are also the ones deserialized. On remote
    # filesystems a separate hash pass followed by mmap faults can be costly.
    data = path.read_bytes()
    if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Corrupt checkpoint file: {path.name}")
    return load_bytes(data)


def _prefetch_layers(root, files, count, workers):
    """Bound the number of live layer reads even with Python < 3.14."""
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(count):
            key = f"layer-{i:02d}.safetensors"
            pending.append(pool.submit(_read_verified_layer, root / key, files[key]))
            if len(pending) == workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def export(src, profile, out, tok_root=None):
    """Limit peak encoding memory to one layer, including a strict read-back."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    name = src.name
    if profile not in ("a100", "l4"):
        raise ValueError("Unknown profile")
    tok_root = Path(tok_root or src.root)
    tokenizer(name, tok_root)
    shutil.copyfile(tok_root / ("tokenizer-compat/tokenizer.json" if name == "q4" else "tokenizer.json"),
                    out / "tokenizer.json")
    shutil.copyfile(src.root / "config.json", out / "source_config.json")
    model = prepare(src)
    reload_model = skeleton(name, src.config)
    if name == "q4":
        reload_model.set_submodule(TABLE, model.get_submodule(TABLE))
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
    for key, row in lock["files"].items():
        path = root / key
        check_now = verify and not (workers and key.startswith("layer-"))
        if path.stat().st_size != row["bytes"] or (check_now and sha256(path) != row["sha256"]):
            raise ValueError(f"Corrupt checkpoint file: {key}")
    cfg = root / "source_config.json"
    if sha256(cfg) != src.config:
        raise ValueError("Source configuration mismatch")
    tokenizer(name, root)
    base = skeleton(name, json.loads(cfg.read_bytes())["text_config"])
    base.rotary_emb.to(device)
    text = load_file(root / "text.safetensors")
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
            block = load_file(root / f"ngram-{i:02d}.safetensors")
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
    p.add_argument("--tokenizer", type=Path)
    args = p.parse_args()
    src = Shards(args.model, args.source)
    result = export(src, args.profile, args.out, args.tokenizer)
    print("Device weights:", result["device_weight_bytes"], "bytes")
    print("Manifest SHA-256:", sha256(args.out / "drinkme.json"))


if __name__ == "__main__":
    main()
