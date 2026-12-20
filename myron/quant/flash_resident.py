"""Build unequal Flash TP2 banks from a verified Myron pack and share the dense Flare files."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

import torch
from safetensors import safe_open

from .artifacts import FileIdentities, sha, verify_file
from .flash import EXPERTS, LATENT, REVISION, WIDTH, _pack, _unpack
from .flash_pack import FORMAT, _commit, _layer_name, _resume, _write, check_memory, expert_index, read_expert


def encode_rows(scales, group):
    """One base byte and two four-bit exponent deltas per byte, or the original bytes on overflow."""
    rows = scales.reshape(-1, group)
    base = rows.amin(-1, keepdim=True)
    delta = rows - base
    if delta.amax() > 15:
        return scales
    if group == 128:
        # Pair rows 64 apart so a warp still reads contiguous four-row scale vectors.
        low, high = delta.chunk(2, -1)
        packed = low | (high << 4)
        check = torch.cat((packed & 15, packed >> 4), -1)
        encoded = torch.cat((packed.view(len(scales.flatten(0, -2)), -1), base.view(-1, scales.shape[-1] // 128)), -1)
    else:
        encoded = torch.cat((_pack(delta), base), -1)
        check = _unpack(encoded[:, :-1])
    if not torch.equal(check + base, rows):
        raise ValueError("exponent round-trip failed")
    return encoded.view(*scales.shape[:-1], -1)


def trim(bank):
    """Remove only columns with all-zero E2M1 magnitudes in the down projection."""
    up, su, down, sd, *mapping = bank
    groups = mapping[0] if mapping else (torch.arange(len(up)) // 32).byte()
    active = torch.stack(((down & 7).amax(0), (down & 112).amax(0)), -1).flatten() != 0
    count = int(active.sum())
    if count == 0:
        raise ValueError("expert has no active columns")
    width = max(256, (count + 127) // 128 * 128)
    if width == len(up):
        return up, su, down, sd, groups
    keep = active.clone()
    keep[(~active).nonzero().flatten()[:width - count]] = True
    ids = keep.nonzero().flatten()
    raw = _unpack(down)
    if (raw[:, ~keep] & 7).any():
        raise ValueError("nonzero expert column discarded")
    selected = raw.index_select(1, ids)
    codes = _pack(selected)
    if not torch.equal(_unpack(codes), selected):
        raise ValueError("down code round-trip failed")
    return up[ids], su[ids], codes, sd, groups[ids]


def partition(banks, percent):
    """Round the cumulative rank-zero share to 128-channel tiles and bound each local span."""
    if not 50 <= percent <= 56:
        raise ValueError("rank-zero share must be 50 to 56 percent")
    parts = [[], []]
    total = assigned = 0
    for bank in banks:
        up, su, down, sd, groups = trim(bank)
        n = len(up)
        total += n
        boundary = ((total * percent + 6400) // 12800) * 128 - assigned
        boundary = min(n - 128, 4096, max(128, n - 3584, boundary))
        assigned += boundary
        for rank, (a, b) in enumerate(((0, boundary), (boundary, n))):
            source, ids = torch.unique_consecutive(groups[a:b], return_inverse=True)
            scale = sd.mT.index_select(0, source.long())
            if not torch.equal(source[ids], groups[a:b]) or len(source) > WIDTH // 32:
                raise ValueError("expert scale map changed")
            codes = down[:, a // 2:b // 2].unflatten(-1, (-1, 64)).transpose(0, 1)
            parts[rank].append((up[a:b], su[a:b], codes, scale, ids.byte()))
    result = []
    for pieces in parts:
        up, su, down, sd, ids = zip(*pieces, strict=True)
        offsets = torch.tensor([0, *map(len, up)]).cumsum(0).int()
        scales = torch.nn.utils.rnn.pad_sequence(sd, batch_first=True, padding_value=127)
        result.append(dict(offsets=offsets, up=torch.cat(up), up_scale=encode_rows(torch.cat(su), 48),
                           down=torch.cat(down), down_scale=encode_rows(scales, 128), groups=torch.cat(ids)))
    return result


def describe(data):
    return [dict(widths=b["offsets"].diff().tolist(), groups=b["down_scale"].shape[1],
                 up_bytes=b["up_scale"].shape[-1], down_bytes=b["down_scale"].shape[-1],
                 payload=sum(v.nbytes for v in b.values())) for b in data]


def export(pack: Path, base: Path, out: Path, percent: int):
    torch.set_num_threads(4)
    identity = dict(manifest=sha(pack / "myron-flash.json"), layout=sha(Path(__file__)), percent=percent)
    manifest = json.loads((pack / "myron-flash.json").read_text())
    if manifest["format"] != FORMAT or manifest["revision"] != REVISION:
        raise ValueError("unexpected Flash checkpoint")
    if sha(pack / "widths.json") != manifest["widths_sha256"]:
        raise ValueError("changed Flash width plan")
    widths = json.loads((pack / "widths.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    index_name = "consolidated.safetensors.index.json"
    if out.resolve() in {base.resolve(), pack.resolve()} or (out / index_name).exists():
        raise ValueError("use a separate unfinished output")
    files = FileIdentities()
    ranks = [0, 0]
    layout = dict(format=FORMAT, manifest=identity["manifest"], widths={}, partitions={})
    index = {}
    for layer in sorted(widths, key=int):
        name = _layer_name(int(layer))
        path = out / name
        info = _resume(path, identity)
        if info is None:
            check_memory(name, reserve=40 << 30)
            if shutil.disk_usage(out).free < 80 << 30:
                raise OSError("resident export requires an 80 GiB free space reserve")
            files.pin(pack / name)
            verify_file(pack / name, manifest["files"][name])
            with safe_open(pack / name, framework="pt", backend="pread") as shard:
                fields = expert_index(shard)
                if set(fields) != set(range(EXPERTS)):
                    raise ValueError("incomplete expert bank")

                def experts():
                    for i, width in enumerate(widths[layer]):
                        bank = read_expert(shard, i, index=fields)
                        if bank[0].shape != (width, LATENT // 2):
                            raise ValueError("unexpected expert width")
                        yield bank

                banks = partition(experts(), percent)
                tensors = {f"layers.{layer}.compact.{r}.{k}": v for r, b in enumerate(banks) for k, v in b.items()}
                info = _commit(path, tensors, identity, partitions=describe(banks))
                del banks, tensors
        parts = info["partitions"]
        for rank, part in enumerate(parts):
            ranks[rank] += part["payload"]
        layout["partitions"][layer] = parts
        layout["widths"][layer] = [a + b for a, b in zip(*(p["widths"] for p in parts), strict=True)]
        with safe_open(path, framework="pt") as shard:
            index.update(dict.fromkeys(shard.keys(), name))
        print("resident", layer, ranks, flush=True)
    params = json.loads((base / "params.json").read_text())
    if params["myron_tp2"]["manifest"] != identity["manifest"] or "tether" in params["myron_tp2"]:
        raise ValueError("expected corresponding TP2 base with native MTP")
    params["myron_tp2"] = layout
    total = sum(ranks)
    for name in ("dense.safetensors", "mtp.safetensors", "vision.safetensors", "LICENSE.md", "tekken.json"):
        record = (json.loads((base / "dense.json").read_text()) if name == "dense.safetensors"
                  else manifest["files"][name])
        if name == "dense.safetensors" and record["identity"]["manifest"] != identity["manifest"]:
            raise ValueError("dense checkpoint differs from the expert source")
        verify_file(base / name, record)
        if not (out / name).exists():
            os.link(base / name, out / name)
        if not (out / name).samefile(base / name):
            raise ValueError("unexpected shared base file")
        if name.endswith(".safetensors"):
            with safe_open(out / name, framework="pt") as shard:
                for key in shard.keys():
                    if key in index:
                        raise ValueError(f"duplicate {key}")
                    index[key] = name
                    total += shard.get_tensor(key).nbytes
    files.check_unchanged()
    _write(out / "params.json", params)
    _write(out / "config.json", {"architectures": ["Mistral5ForConditionalGeneration"]})
    _write(out / index_name, dict(metadata=dict(total_size=total), weight_map=index))
    print("resident total", total, "routed", ranks, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("pack", "base", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--percent", type=int, default=55)
    args = parser.parse_args()
    export(args.pack, args.base, args.out, args.percent)
