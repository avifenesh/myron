"""Import Meta's trained fractional_q4 checkpoints into MLX affine tensors without re-rounding.

Muse Glimmer 1.5 INT4 stores 4-bit codes with one FP16 scale and one fractional zero point per 256
weights; its vision encoder stores 4-bit and 8-bit groups of 32. MLX affine kernels read groups of
32, 64 or 128. A coarse group equals finer groups that share one scale, so the codes are copied
byte for byte and each scale and bias is repeated. Only the stored scale and bias can then move a
weight. `refit` picks, per group, the representable pair closest to the trained BF16 values.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

FORMAT = "myron-glimmer-affine-v1"
GROUPS = (32, 64, 128)
STORE = {"bf16": "BF16", "fp16": "F16", "fp32": "F32"}
_NP = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}
_COPY = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json",
         "processor_config.json", "preprocessor_config.json", "special_tokens_map.json", "LICENSE",
         "USAGE_POLICY.md")
_VISION = ("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.",
           "model.perception_emb_norm.")
# How far a stored scale or bias may sit from its exact value, as a fraction of itself: one and a
# half units of the stored type, since the refit may move it to a neighbour. FP32 pays only
# float32 arithmetic. Near zero the limit is one and a half of the type's smallest step.
_SLACK = {"fp32": 2.0 ** -22, "fp16": 3 * 2.0 ** -11, "bf16": 3 * 2.0 ** -8}
_FLOOR = {"fp32": 1.5 * 2.0 ** -149, "fp16": 1.5 * 2.0 ** -24, "bf16": 1.5 * 2.0 ** -133}


def bf16_bits(x):
    """Round float32 to bfloat16 (nearest, ties to even) and return the 16 stored bits."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def bf16_value(bits):
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _stored(x, dtype):
    """float32 values -> the array written to disk."""
    if dtype == "bf16":
        return bf16_bits(x)
    return np.asarray(x, dtype=np.float32).astype(_NP[STORE[dtype]])


def _value(stored, dtype):
    return bf16_value(stored) if dtype == "bf16" else np.asarray(stored).astype(np.float32)


def _adjacent(stored, dtype):
    """The stored value and its two neighbours in magnitude, crossing zero."""
    yield stored
    if dtype == "fp32":
        return
    bits = np.ascontiguousarray(stored).view(np.uint16).astype(np.int32)
    for other in (bits + 1, np.where((bits & 0x7FFF) == 0, bits ^ 0x8001, bits - 1)):
        yield other.astype(np.uint16).view(np.asarray(stored).dtype)


class Checkpoint:
    """Tensor table of a safetensors directory. Arrays are views of one memory map per file."""

    def __init__(self, root):
        self.root = Path(root)
        self.tensors = {}
        self._maps = {}
        for path in sorted(self.root.glob("*.safetensors")):
            with open(path, "rb") as fh:
                size = struct.unpack("<Q", fh.read(8))[0]
                header = json.loads(fh.read(size))
            header.pop("__metadata__", None)
            for name, row in header.items():
                if name in self.tensors:
                    raise ValueError(f"{name} appears in two files")
                begin, end = row["data_offsets"]
                self.tensors[name] = (path, row["dtype"], tuple(row["shape"]), 8 + size + begin, end - begin)
        if not self.tensors:
            raise ValueError(f"no safetensors tensors under {self.root}")

    def raw(self, name):
        path, _, _, offset, size = self.tensors[name]
        if path not in self._maps:
            self._maps[path] = np.memmap(path, dtype=np.uint8, mode="r")
        return self._maps[path][offset:offset + size]

    def array(self, name, dtype):
        _, _, shape, _, size = self.tensors[name]
        if size != int(np.prod(shape, dtype=np.int64)) * np.dtype(dtype).itemsize:
            raise ValueError(f"{name}: {size} bytes do not match shape {shape} as {np.dtype(dtype)}")
        return self.raw(name).view(dtype).reshape(shape)

    def dtype(self, name):
        return self.tensors[name][1]

    def shape(self, name):
        return self.tensors[name][2]


def write_safetensors(path, tensors):
    """Write (name, dtype, shape, array) rows. Arrays hold the little-endian bytes."""
    header, offset = {}, 0
    for name, dtype, shape, data in tensors:
        if name in header:
            raise ValueError(f"duplicate tensor {name}")
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + data.nbytes]}
        offset += data.nbytes
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
        for *_, data in tensors:
            flat = np.ascontiguousarray(data).reshape(-1).view(np.uint8)
            fh.writelines(flat[start:start + (1 << 28)] for start in range(0, flat.size, 1 << 28))


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def unpack4(packed):
    """[N, K/2] bytes -> [N, K] codes, first code in the low nibble."""
    codes = np.empty((packed.shape[0], packed.shape[1] * 2), np.uint8)
    codes[:, 0::2] = packed & 0x0F
    codes[:, 1::2] = packed >> 4
    return codes


def _grouped(codes, group):
    return codes.reshape(codes.shape[0], -1, group)


class _Module:
    """One quantized matrix of the source: how to read its codes and what it was trained to equal."""

    def __init__(self, ck, stem, kind):
        self.stem, self.kind = stem, kind
        self.scale = ck.array(stem + ".weight_scale", np.float16)
        if kind == "int8":
            self.codes = ck.array(stem + ".weight", np.int8)
            self.bits, self.columns = 8, self.codes.shape[1]
            self.grid = None
        else:
            self.codes = ck.array(stem + ".weight_packed", np.uint8)
            self.bits, self.columns = 4, self.codes.shape[1] * 2
            self.grid = ck.array(stem + (".weight_offset" if kind == "q4" else ".weight_min"), np.float16)
            if self.grid.shape != self.scale.shape:
                raise ValueError(f"{stem}: scale and grid shapes differ")
        self.rows = self.codes.shape[0]
        if self.scale.ndim != 2 or self.scale.shape[0] != self.rows or self.columns % self.scale.shape[1]:
            raise ValueError(f"{stem}: scale shape {self.scale.shape} does not divide {self.rows}x{self.columns}")
        self.group = self.columns // self.scale.shape[1]

    def out_group(self, group):
        """Language groups split into the requested size; groups MLX already reads stay."""
        if self.kind != "q4":
            if self.group not in GROUPS:
                raise ValueError(f"{self.stem}: MLX has no affine group of {self.group}")
            return self.group
        if self.group % group or self.columns % group:
            raise ValueError(f"{self.stem}: a group of {self.group} cannot split into groups of {group}")
        return group

    def rows_of(self, lo, hi):
        """codes [n, K] in 0..2^bits-1, exact scale and bias per source group, trained float32 values."""
        s = np.asarray(self.scale[lo:hi], dtype=np.float32)
        if self.kind == "int8":
            signed = np.asarray(self.codes[lo:hi])
            codes = (signed.astype(np.int16) + 128).astype(np.uint8)
            exact = _grouped(signed, self.group).astype(np.float32) * s[..., None]
            bias = -128.0 * s
        else:
            codes = unpack4(np.asarray(self.codes[lo:hi]))
            g = np.asarray(self.grid[lo:hi], dtype=np.float32)
            q = _grouped(codes, self.group).astype(np.float32)
            if self.kind == "q4":  # (q + offset) * scale, as the release computes it
                exact, bias = (q + g[..., None]) * s[..., None], s * g
            else:  # q * scale + min
                exact, bias = q * s[..., None] + g[..., None], g
        trained = bf16_value(bf16_bits(exact)).reshape(codes.shape)
        return codes, s, bias.astype(np.float32), trained

    def stored_codes(self, lo=None, hi=None):
        """Bytes MLX reads as the packed weight: the source bytes, or the int8 codes shifted to unsigned."""
        if self.kind == "int8":
            return (np.asarray(self.codes[lo:hi]).astype(np.int16) + 128).astype(np.uint8)
        return self.codes[lo:hi]


def fit(codes, scale, bias, trained, group, dtype, refit=True):
    """Choose the stored scale and bias of each group.

    codes [n, K]; scale and bias [n, K / group] are the exact float32 grid; trained [n, K] is what
    the weights must equal. Returns stored scales, stored biases and the squared error per group
    for the nearest pair and for the chosen pair.
    """
    q = _grouped(codes, group)
    t = _grouped(trained, group)
    sq = q.sum(-1, dtype=np.int64).astype(np.float64)
    sqq = np.square(q.astype(np.uint16)).sum(-1, dtype=np.int64).astype(np.float64)
    st = t.sum(-1, dtype=np.float64)
    sqt = (q * t).sum(-1, dtype=np.float64)  # 8-bit code times a BF16 value is exact in float32
    stt = np.square(t).sum(-1, dtype=np.float64)

    def loss(s, b):
        s, b = _value(s, dtype).astype(np.float64), _value(b, dtype).astype(np.float64)
        return np.maximum(s * s * sqq + 2 * s * b * sq + group * b * b - 2 * s * sqt - 2 * b * st + stt, 0.0)

    best_s, best_b = _stored(scale, dtype), _stored(bias, dtype)
    nearest = best = loss(best_s, best_b)
    if refit and dtype != "fp32":
        start_s, start_b = best_s, best_b
        for s in _adjacent(start_s, dtype):
            for b in _adjacent(start_b, dtype):
                if s is start_s and b is start_b:
                    continue
                err = loss(s, b)
                better = np.isfinite(err) & (err < best)
                if better.any():
                    best_s, best_b, best = np.where(better, s, best_s), np.where(better, b, best_b), np.where(better, err, best)
    return best_s, best_b, nearest, best


def _chunks(rows, columns, elements=1 << 22):
    step = max(1, elements // columns)
    return [(lo, min(rows, lo + step)) for lo in range(0, rows, step)]


def _convert(module, group, dtype, refit, pool):
    out_group = module.out_group(group)
    repeat = module.group // out_group

    def work(span):
        codes, scale, bias, trained = module.rows_of(*span)
        s, b, nearest, best = fit(codes, np.repeat(scale, repeat, 1), np.repeat(bias, repeat, 1), trained,
                                  out_group, dtype, refit)
        step2 = np.square(np.repeat(scale, repeat, 1).astype(np.float64))
        return s, b, float((nearest / step2).sum()), float((best / step2).sum())

    parts = list(pool.map(work, _chunks(module.rows, module.columns)))
    scales = np.concatenate([p[0] for p in parts])
    biases = np.concatenate([p[1] for p in parts])
    return out_group, scales, biases, sum(p[2] for p in parts), sum(p[3] for p in parts)


def mlx_name(name, model_type):
    """The rename mlx-vlm's muse_glimmer sanitize applies to Hugging Face names."""
    if model_type != "muse_glimmer":
        return name
    if name.startswith("model.language_model."):
        return "language_model.model." + name[len("model.language_model."):]
    if name.startswith(_VISION):
        return name[len("model."):]
    if name.startswith("model.") or name.split(".")[0] == "lm_head":
        return "language_model." + name
    return name


def modules(ck):
    """Quantized matrices of a release checkpoint, by stem, and the tensor names they own."""
    found, owned = {}, set()
    for name in ck.tensors:
        if name.endswith(".weight_packed"):
            stem = name[:-len(".weight_packed")]
            grid = [s for s in (".weight_offset", ".weight_min") if stem + s in ck.tensors]
            if len(grid) != 1 or stem + ".weight_scale" not in ck.tensors:
                raise ValueError(f"{stem}: packed weight without exactly one scale and one offset or min")
            found[stem] = "q4" if grid[0] == ".weight_offset" else "affine4"
            owned |= {name, stem + ".weight_scale", stem + grid[0]}
        elif name.endswith(".weight_scale"):
            stem = name[:-len(".weight_scale")]
            if stem + ".weight_packed" in ck.tensors:
                continue
            if ck.tensors.get(stem + ".weight", (None, None))[1] != "I8":
                raise ValueError(f"{stem}: scale without packed or int8 weight")
            found[stem] = "int8"
            owned |= {name, stem + ".weight"}
    for stem in found:
        for suffix, dtype in ((".weight_packed", "U8"), (".weight_scale", "F16"), (".weight_offset", "F16"),
                              (".weight_min", "F16")):
            if stem + suffix in owned and ck.dtype(stem + suffix) != dtype:
                raise ValueError(f"{stem}{suffix}: expected {dtype}, found {ck.dtype(stem + suffix)}")
    return found, owned


def _source_files(src):
    return {p.name: {"bytes": p.stat().st_size, "sha256": _sha256(p)}
            for p in sorted(Path(src).iterdir()) if p.suffix in (".safetensors", ".json")}


def import_checkpoint(src, out, *, group=128, dtype="bf16", refit=True, workers=8, revision=None):
    """Write an MLX affine checkpoint from a fractional_q4 release directory. Returns the receipt."""
    src, out = Path(src), Path(out)
    if group not in GROUPS or dtype not in STORE:
        raise ValueError(f"group must be one of {GROUPS} and dtype one of {tuple(STORE)}")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty")
    config = json.loads((src / "config.json").read_text())
    marker = config.get("quantization_config") or {}
    if marker.get("quant_method") != "fractional_q4":
        raise ValueError("config.json does not mark a fractional_q4 checkpoint")
    ck = Checkpoint(src)
    found, owned = modules(ck)
    if not found:
        raise ValueError("no packed modules in the checkpoint")
    needed = sum(size for *_, size in ck.tensors.values())
    out.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out).free < 1.1 * needed:
        raise OSError(f"{out}: less than {1.1 * needed / 2**30:.1f} GiB free")
    model_type = config.get("model_type", "")
    by_file = {}
    for name, row in ck.tensors.items():
        by_file.setdefault(row[0].name, []).append(name)
    quant = {"group_size": group, "bits": 4, "mode": "affine"}
    kinds, weight_map = {}, {}
    names = sorted(by_file)
    with ThreadPoolExecutor(workers) as pool:
        for index, source in enumerate(names):
            rows = []
            for name in by_file[source]:
                if name in owned:
                    continue
                dst = mlx_name(name, model_type)
                rows.append((dst, ck.dtype(name), ck.shape(name), ck.raw(name)))
            for stem in sorted(s for s in found if ck.tensors[s + ".weight_scale"][0].name == source):
                module = _Module(ck, stem, found[stem])
                if ck.tensors[stem + (".weight" if module.kind == "int8" else ".weight_packed")][0].name != source:
                    raise ValueError(f"{stem}: codes and scales live in different files")
                out_group, scales, biases, nearest, best = _convert(module, group, dtype, refit, pool)
                dst = mlx_name(stem, model_type)
                words = module.columns * module.bits // 32
                rows.append((dst + ".weight", "U32", (module.rows, words), module.stored_codes()))
                rows.append((dst + ".scales", STORE[dtype], scales.shape, scales))
                rows.append((dst + ".biases", STORE[dtype], biases.shape, biases))
                if (out_group, module.bits) != (group, 4):
                    quant[dst] = {"group_size": out_group, "bits": module.bits}
                stat = kinds.setdefault(f"{module.kind}:g{module.group}->g{out_group}", {
                    "modules": 0, "weights": 0, "bits": module.bits, "bytes": 0, "sq_steps_nearest": 0.0,
                    "sq_steps": 0.0})
                stat["modules"] += 1
                stat["bytes"] += module.rows * words * 4 + scales.nbytes + biases.nbytes
                stat["weights"] += module.rows * module.columns
                stat["sq_steps_nearest"] += nearest
                stat["sq_steps"] += best
            target = f"model-{index + 1:05d}-of-{len(names):05d}.safetensors"
            write_safetensors(out / target, rows)
            weight_map.update({row[0]: target for row in rows})
    for stat in kinds.values():
        stat["rms_steps_nearest"] = (stat.pop("sq_steps_nearest") / stat["weights"]) ** 0.5
        stat["rms_steps"] = (stat.pop("sq_steps") / stat["weights"]) ** 0.5
    config.pop("quantization_config", None)
    config["quantization"] = quant
    config["quantization_config"] = quant
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"format": "mlx", "source_format": "fractional_q4"}, "weight_map": dict(sorted(weight_map.items()))},
        indent=2) + "\n")
    for name in _COPY:
        if (src / name).is_file():
            shutil.copyfile(src / name, out / name)
    weights = sum(s["weights"] for s in kinds.values())
    receipt = {
        "format": FORMAT,
        "source": {"path": str(src), "revision": revision, "files": _source_files(src)},
        "group_size": group, "scale_dtype": dtype, "refit": bool(refit) and dtype != "fp32",
        "quantized_weights": weights,
        "bits_per_quantized_weight": 8 * sum(s["bytes"] for s in kinds.values()) / weights,
        "kinds": kinds,
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": _sha256(p)}
                  for p in sorted(out.iterdir()) if p.suffix == ".safetensors"},
    }
    (out / "myron-import.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def verify(src, out, *, workers=8):
    """Re-read both checkpoints and check the written one. Raises on a mismatch.

    The codes are unpacked here from the written weight bytes the way MLX reads them (little-endian
    32-bit words, first code in the low bits), compared with the source codes and decoded with the
    written scales and biases. Every restored weight must sit within rounding of the trained BF16
    weight: half a BF16 unit of the weight plus one and a half units of each stored term. Every
    other tensor must be a byte copy, and the config must describe the tensors.

    Two things are shared with the importer and are not checked here: the decode of the source into
    trained weights (_Module.rows_of) and the output names (mlx_name). The tests check both
    against a quantizer and names of their own.
    """
    src, out = Path(src), Path(out)
    config = json.loads((out / "config.json").read_text())
    quant = config["quantization"]
    dtype = {v: k for k, v in STORE.items()}
    ck, got = Checkpoint(src), Checkpoint(out)
    found, owned = modules(ck)
    model_type = config.get("model_type", "")
    seen, kinds = set(), {}

    def copy_equal(a, b):
        return a.size == b.size and all(np.array_equal(a[i:i + (1 << 26)], b[i:i + (1 << 26)])
                                        for i in range(0, a.size, 1 << 26))

    for name in ck.tensors:
        if name in owned:
            continue
        dst = mlx_name(name, model_type)
        if dst not in got.tensors or got.dtype(dst) != ck.dtype(name) or got.shape(dst) != ck.shape(name) \
                or not copy_equal(ck.raw(name), got.raw(dst)):
            raise ValueError(f"{dst}: not a byte copy of {name}")
        seen.add(dst)
    with ThreadPoolExecutor(workers) as pool:
        for stem, kind in sorted(found.items()):
            module = _Module(ck, stem, kind)
            dst = mlx_name(stem, model_type)
            names = [dst + s for s in (".weight", ".scales", ".biases")]
            if any(n not in got.tensors for n in names):
                raise ValueError(f"{dst}: missing weight, scales or biases")
            seen.update(names)
            store = got.dtype(names[1])
            if store not in dtype or got.dtype(names[2]) != store or got.dtype(names[0]) != "U32":
                raise ValueError(f"{dst}: unexpected tensor dtypes")
            scales = got.array(names[1], _NP[store])
            biases = got.array(names[2], _NP[store])
            group = module.columns // scales.shape[1]
            want = quant.get(dst, quant)
            if (group, module.bits) != (want["group_size"], want["bits"]) or module.group % group:
                raise ValueError(f"{dst}: config says {want}, tensors hold group {group} at {module.bits} bits")
            if got.shape(names[0]) != (module.rows, module.columns * module.bits // 32) \
                    or scales.shape != (module.rows, module.columns // group) or biases.shape != scales.shape:
                raise ValueError(f"{dst}: unexpected shapes")
            words = got.array(names[0], "<u4")
            repeat = module.group // group

            def work(span, module=module, words=words, scales=scales, biases=biases, store=dtype[store],
                     group=group, repeat=repeat):
                lo, hi = span
                shifts = np.arange(0, 32, module.bits, dtype=np.uint32)
                codes = ((np.asarray(words[lo:hi])[..., None] >> shifts) & np.uint32((1 << module.bits) - 1)) \
                    .astype(np.uint8).reshape(hi - lo, -1)
                source = np.asarray(module.codes[lo:hi])
                if module.bits == 8:  # signed source codes, stored 128 higher
                    same = np.array_equal(codes.astype(np.int16) - 128, source)
                else:  # two codes per source byte, the first in the low half
                    same = np.array_equal(codes[:, 0::2] | (codes[:, 1::2] << 4), source)
                if not same:
                    return "codes differ from the source"
                _, scale, _, trained = module.rows_of(lo, hi)
                with np.errstate(invalid="ignore"):
                    s = _value(np.asarray(scales[lo:hi]), store)[..., None]
                    b = _value(np.asarray(biases[lo:hi]), store)[..., None]
                if not (np.isfinite(s).all() and np.isfinite(b).all()):
                    return "a scale or bias is not finite"
                q = _grouped(codes, group).astype(np.float32)
                error = q * s + b - _grouped(trained, group)
                allowed = 1.01 * (2.0 ** -8 * np.abs(_grouped(trained, group))
                                  + q * np.maximum(_SLACK[store] * np.abs(s), _FLOOR[store])
                                  + np.maximum(_SLACK[store] * np.abs(b), _FLOOR[store]))
                if not (np.abs(error) <= allowed).all():
                    return f"a restored weight is farther from the trained weight than {store} rounding allows"
                used = np.divide(np.abs(error), allowed, out=np.zeros_like(error), where=allowed > 0)
                step = np.repeat(scale, repeat, 1)
                live = step != 0  # a group with a zero step has no error in steps: counted, not scored
                steps = error[live] / step[live][:, None]
                return (float(np.square(steps, dtype=np.float64).sum()), float(np.abs(steps).max(initial=0.0)),
                        float(used.max()), int((~live).sum()))

            parts = list(pool.map(work, _chunks(module.rows, module.columns)))
            failed = [p for p in parts if isinstance(p, str)]
            if failed:
                raise ValueError(f"{dst}: {failed[0]}")
            stat = kinds.setdefault(f"{kind}:g{module.group}->g{group}:{dtype[store]}", {
                "modules": 0, "weights": 0, "zero_step_groups": 0, "scored": 0, "sq": 0.0, "max_steps": 0.0,
                "bound_used": 0.0})
            zero = sum(p[3] for p in parts)
            stat["modules"] += 1
            stat["weights"] += module.rows * module.columns
            stat["zero_step_groups"] += zero
            stat["scored"] += module.rows * module.columns - zero * group
            stat["sq"] += sum(p[0] for p in parts)
            stat["max_steps"] = max(stat["max_steps"], max(p[1] for p in parts))
            stat["bound_used"] = max(stat["bound_used"], max(p[2] for p in parts))
    extra = set(got.tensors) - seen
    if extra:
        raise ValueError(f"tensors with no source: {sorted(extra)[:5]}")
    for stat in kinds.values():
        stat["rms_steps"] = (stat.pop("sq") / max(stat.pop("scored"), 1)) ** 0.5
    return {"codes_identical": True, "copied_tensors": len(ck.tensors) - len(owned),
            "quantized_modules": len(found), "kinds": kinds}
