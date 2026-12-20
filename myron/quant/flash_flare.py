"""Materialize rank-contiguous Flash expert banks for Flare preparation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

import torch
from safetensors import safe_open

from .artifacts import sha, verify_file
from .flash import EXPERTS, LATENT, REVISION, WIDTH, split
from .flash_pack import (
    FORMAT, _commit, _layer_name, _resume, _write, check_memory, expert_index, read_dense, read_expert,
)


def rank_bank(banks, rank):
    """Group down codes in 128-channel tiles, retaining the original 32-column scale index."""
    offsets = [0]
    pieces = {k: [] for k in ("up", "up_scale", "down", "down_scale", "groups")}
    for bank in banks:
        full = len(bank) == 4
        up, su, down, _, *mapping = split(bank, rank)
        local = up.shape[0]
        groups = (torch.arange(local, device=up.device) // 32 + rank * (local // 32)).byte() if full else mapping[0]
        pieces["up"].append(up)
        pieces["up_scale"].append(su)
        pieces["down"].append(down.unflatten(-1, (-1, 64)).transpose(0, 1))
        # The selected channels are sorted. Index each source group once per rank,
        # including a group split across the boundary between the two ranks.
        source, local_ids = torch.unique_consecutive(groups, return_inverse=True)
        if len(source) > WIDTH // 32 or not torch.equal(source[local_ids], groups):
            raise ValueError("invalid Flash scale group map")
        pieces["down_scale"].append(bank[3].mT.index_select(0, source.long()))
        pieces["groups"].append(local_ids.byte())
        offsets.append(offsets[-1] + local)
    scales = torch.nn.utils.rnn.pad_sequence(pieces.pop("down_scale"), batch_first=True, padding_value=127)
    return {"offsets": torch.tensor(offsets, dtype=torch.int32), "down_scale": scales,
            **{k: torch.cat(v).contiguous() for k, v in pieces.items()}}


def paired_banks(banks):
    ranks = [rank_bank(banks, rank) for rank in (0, 1)]
    groups = max(r["down_scale"].shape[1] for r in ranks)
    for rank in ranks:
        scales = rank["down_scale"]
        if scales.shape[1] < groups:
            rank["down_scale"] = torch.nn.functional.pad(scales, (0, 0, 0, groups - scales.shape[1]), value=127)
    return ranks


def layer_data(shard, layer, widths):
    index = expert_index(shard)
    banks = [read_expert(shard, i, index=index) for i in range(EXPERTS)]
    if any(b[0].shape != (w, LATENT // 2) for b, w in zip(banks, widths, strict=True)):
        raise ValueError(f"layer {layer} width mismatch")
    if min(widths) == WIDTH:
        names = ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")
        return {f"layers.{layer}.experts.{i}.{name}": v.contiguous()
                for i, bank in enumerate(banks) for name, v in zip(names, bank, strict=True)}
    return {f"layers.{layer}.compact.{rank}.{name}": value
            for rank, tensors in enumerate(paired_banks(banks)) for name, value in tensors.items()}


def attach_draft(out, draft, params, index, total):
    config = json.loads((draft / "draft.json").read_text())
    check = json.loads((draft / "verify.json").read_text())
    if (config["source"] != params["myron_tp2"]["manifest"] or not check["passed"]
            or check["sha256"] != config["sha256"]):
        raise ValueError("draft lacks a passing replay for this target")
    verify_file(draft / "draft.safetensors", config)
    params["myron_tp2"]["tether"] = config
    shutil.copyfile(draft / "draft.safetensors", out / "draft.safetensors")
    verify_file(out / "draft.safetensors", config)
    with safe_open(out / "draft.safetensors", framework="pt") as shard:
        for key in shard.keys():
            if key in index:
                raise ValueError(f"duplicate draft key: {key}")
            index[key] = "draft.safetensors"
            total += shard.get_tensor(key).nbytes
    return total


def fork_with_draft(base, out, draft):
    """Hard-link immutable target files. Keep both indexes and preparation identities independent."""
    name = "consolidated.safetensors.index.json"
    params = json.loads((base / "params.json").read_text())
    if "tether" in params["myron_tp2"]:
        raise ValueError("the base export must have the original MTP")
    catalog = json.loads((base / name).read_text())
    index = catalog["weight_map"]
    files = set(index.values()) | {"config.json", "LICENSE.md", "tekken.json"}
    if any(Path(f).name != f or (base / f).is_symlink() for f in files):
        raise ValueError("expected flat regular checkpoint files")
    out.mkdir(parents=True)
    for file in files:
        os.link(base / file, out / file)
    metadata = catalog["metadata"]
    metadata["total_size"] = attach_draft(out, draft, params, index, metadata["total_size"])
    _write(out / "params.json", params)
    _write(out / name, catalog)


def export(pack: Path, out: Path, draft: Path | None):
    torch.set_num_threads(6)
    manifest = json.loads((pack / "myron-flash.json").read_text())
    if manifest["revision"] != REVISION or manifest["format"] != FORMAT:
        raise ValueError("expected Mistral 5 Flash preview")
    identity = dict(manifest=sha(pack / "myron-flash.json"), layout=sha(Path(__file__)))
    if sha(pack / "widths.json") != manifest["widths_sha256"]:
        raise ValueError("width plan changed")
    widths = json.loads((pack / "widths.json").read_text())
    out.mkdir(exist_ok=True, parents=True)
    if out.resolve() == pack.resolve() or (out / "consolidated.safetensors.index.json").exists():
        raise ValueError("use an unpublished output directory")
    params = json.loads((pack / "params.json").read_text())
    params["myron_tp2"] = {"format": FORMAT, "manifest": identity["manifest"], "scale_groups": {},
                           "widths": {k: v for k, v in widths.items() if min(v) != WIDTH}}
    index, total = {}, 0

    def add(name):
        nonlocal total
        with safe_open(out / name, framework="pt") as shard:
            for k in shard.keys():
                if k in index:
                    raise ValueError(f"duplicate {k}")
                index[k] = name
                tensor = shard.get_slice(k)
                if k.endswith(".compact.0.down_scale"):
                    params["myron_tp2"]["scale_groups"][k.split(".")[1]] = tensor.get_shape()[1]
                total += shard.get_tensor(k).nbytes

    for name in ("tekken.json", "LICENSE.md", "params.json", "mtp.safetensors", "vision.safetensors"):
        verify_file(pack / name, manifest["files"][name])
        if name == "params.json":
            continue
        shutil.copyfile(pack / name, out / name)
        if name.endswith(".safetensors"):
            add(name)
    for layer in [None, *sorted(map(int, widths))]:
        name = "dense.safetensors" if layer is None else _layer_name(layer)
        path = out / name
        if not _resume(path, identity):
            check_memory(name, reserve=(60 if layer is None else 40) * 2**30)
            verify_file(pack / name, manifest["files"][name])
            with safe_open(pack / name, framework="pt", backend="pread") as shard:
                if layer is None:
                    keys = sorted({k.partition("::")[0] for k in shard.keys()})
                    data = {k: read_dense(shard, k) for k in keys}
                else:
                    data = layer_data(shard, layer, widths[str(layer)])
                _commit(path, data, identity)
                del data
        add(name)
        print("Flare layout", name, total, flush=True)
    if draft is not None:
        total = attach_draft(out, draft, params, index, total)
    _write(out / "params.json", params)
    _write(out / "config.json", {"architectures": ["Mistral5ForConditionalGeneration"]})
    _write(out / "consolidated.safetensors.index.json", {"metadata": {"total_size": total}, "weight_map": index})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--from-flare", action="store_true", help="share target files with an existing Flare export")
    args = parser.parse_args()
    if args.from_flare:
        if args.draft is None:
            parser.error("--from-flare requires --draft")
        fork_with_draft(args.pack, args.out, args.draft)
    else:
        export(args.pack, args.out, args.draft)
