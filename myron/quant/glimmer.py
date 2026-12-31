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
import math
import os
import re
import shutil
import struct
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

FORMAT = "myron-glimmer-affine-v1"
GROUPS = (32, 64, 128)
STORE = {"bf16": "BF16", "fp16": "F16", "fp32": "F32"}
_NP = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}
_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "U16": 2, "I16": 2, "F16": 2, "BF16": 2, "U32": 4, "I32": 4, "F32": 4,
          "U64": 8, "I64": 8, "F64": 8}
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


def _read_header(path):
    """The tensor rows of a safetensors file and the byte where its data starts. Every tensor must lie in the file."""
    total = path.stat().st_size
    with open(path, "rb") as fh:
        start = 8 + int.from_bytes(fh.read(8), "little")
        if start > total:
            raise ValueError(f"{path}: {total} bytes, too few for its header. Is the download complete?")
        header = json.loads(fh.read(start - 8))
    header.pop("__metadata__", None)
    for name, row in header.items():
        (begin, end), dtype, shape = row["data_offsets"], row["dtype"], row["shape"]
        if not 0 <= begin <= end or start + end > total:
            raise ValueError(f"{path}: {name} is at bytes {start + begin} to {start + end} of {total}. "
                             "Is the download complete?")
        # A type that is not in the table is only ever copied.
        if dtype in _BYTES and end - begin != math.prod(shape) * _BYTES[dtype]:
            raise ValueError(f"{path}: {name} has {end - begin} bytes, which is not {dtype} {shape}")
    return header, start


class Checkpoint:
    """Tensor table of a safetensors directory. Arrays are views of one memory map per file."""

    def __init__(self, root):
        self.root = Path(root)
        self.tensors = {}
        self._maps = {}
        for path in sorted(self.root.glob("*.safetensors")):
            header, start = _read_header(path)
            for name, row in header.items():
                if name in self.tensors:
                    raise ValueError(f"{name} appears in two files")
                begin, end = row["data_offsets"]
                self.tensors[name] = (path, row["dtype"], tuple(row["shape"]), start + begin, end - begin)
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


def _require_every_shard(ck):
    """Refuse a directory that a stopped download left without some of its shards.

    The other files tell: model-00001-of-00003 is one of three. The index can be missing too, because it comes after them.
    """
    names = {path.name for path in ck.root.glob("*.safetensors")}
    for name in sorted(names):
        if part := re.fullmatch(r"(.*?)(\d+)(-of-(\d+)\.safetensors)", name):
            head, number, tail, total = part.groups()
            shards = [f"{head}{i:0{len(number)}d}{tail}" for i in range(int(total) + 1)]
            shards = shards[:-1] if shards[0] in names else shards[1:]  # a few releases count from zero
            if missing := [shard for shard in shards if shard not in names]:
                raise ValueError(f"{ck.root}: {len(missing)} of {int(total)} shards are missing, the first is {missing[0]}. "
                                 "Is the download complete?")


def _header(rows):
    """The bytes before the data of a safetensors file that holds (name, dtype, shape, bytes) rows."""
    header, offset = {}, 0
    for name, dtype, shape, size in rows:
        if name in header:
            raise ValueError(f"duplicate tensor {name}")
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 8)
    return struct.pack("<Q", len(blob)) + blob


def write_safetensors(path, tensors):
    """Write (name, dtype, shape, array) rows. Arrays hold the little-endian bytes."""
    with open(path, "wb") as fh:
        fh.write(_header([(name, dtype, shape, data.nbytes) for name, dtype, shape, data in tensors]))
        for *_, data in tensors:
            flat = np.ascontiguousarray(data).reshape(-1).view(np.uint8)
            fh.writelines(flat[start:start + (1 << 28)] for start in range(0, flat.size, 1 << 28))


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def _same_bytes(a, b, step=1 << 26):
    """Whether two byte arrays are equal, a block at a time: one comparison of two memory maps allocates their size."""
    return a.size == b.size and all(np.array_equal(a[i:i + step], b[i:i + step]) for i in range(0, a.size, step))


def _require_space(out, needed, what):
    """Refuse a write of `needed` bytes when the disk that will hold `out` has less free."""
    base = Path(os.path.abspath(out))
    while not base.exists():
        base = base.parent
    free = shutil.disk_usage(base).free
    if free < needed:
        raise OSError(f"{out}: the {what} needs {needed / 2**30:.2f} GiB, {free / 2**30:.2f} GiB are free")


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
        live = step2 > 0  # a group with a zero step has no error in steps: counted, not scored
        return (s, b, float((nearest[live] / step2[live]).sum()), float((best[live] / step2[live]).sum()),
                int((~live).sum()))

    parts = list(pool.map(work, _chunks(module.rows, module.columns)))
    scales = np.concatenate([p[0] for p in parts])
    biases = np.concatenate([p[1] for p in parts])
    return scales, biases, sum(p[2] for p in parts), sum(p[3] for p in parts), sum(p[4] for p in parts)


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


def receipt_path(path):
    """How a receipt names a directory: ~/... under the home directory, the bare name elsewhere."""
    full = Path(os.path.abspath(Path(path).expanduser()))
    for a, b in ((full, Path.home()), (full.resolve(), Path.home().resolve())):
        if a.is_relative_to(b):
            return (Path("~") / a.relative_to(b)).as_posix()
    return full.name


def import_checkpoint(src, out, *, group=128, dtype="bf16", refit=True, workers=8, revision=None, source_id=None,
                      check=True):
    """Write an MLX affine checkpoint from a fractional_q4 release directory. Returns the receipt.

    Every layout check and the free-space check run before the first write. The files go to a
    temporary directory next to `out`. It becomes `out` only after `verify` passed (skipped when
    check is False) and the receipt is written. A failure leaves nothing behind.
    """
    src, out = Path(src), Path(out)
    if group not in GROUPS or dtype not in STORE:
        raise ValueError(f"group must be one of {GROUPS} and dtype one of {tuple(STORE)}")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"{out} is not empty")
    config = json.loads((src / "config.json").read_text())
    marker = config.get("quantization_config") or {}
    if marker.get("quant_method") != "fractional_q4":
        raise ValueError("config.json does not mark a fractional_q4 checkpoint")
    ck = Checkpoint(src)
    _require_every_shard(ck)
    found, owned = modules(ck)
    if not found:
        raise ValueError("no packed modules in the checkpoint")
    model_type = config.get("model_type", "")
    store = STORE[dtype]
    width = np.dtype(_NP[store]).itemsize
    quant = {"group_size": group, "bits": 4, "mode": "affine"}
    # The plan, per source shard: the copied tensors, the modules, and the size of every output tensor.
    copied, held, layout = {}, {}, {}
    for name, row in ck.tensors.items():
        if name not in owned:
            copied.setdefault(row[0].name, []).append((mlx_name(name, model_type), row[1], row[2], ck.raw(name)))
    for source, rows in copied.items():
        layout[source] = [(name, kind, shape, data.nbytes) for name, kind, shape, data in rows]
    for stem in sorted(found):
        module = _Module(ck, stem, found[stem])
        out_group, dst = module.out_group(group), mlx_name(stem, model_type)
        if (out_group, module.bits) != (group, 4):
            quant[dst] = {"group_size": out_group, "bits": module.bits}
        # A module goes to the shard that holds its codes. Its scales may live in another file.
        source = ck.tensors[stem + (".weight" if module.kind == "int8" else ".weight_packed")][0].name
        held.setdefault(source, []).append((module, out_group, dst))
        grid = (module.rows, module.columns // out_group)
        layout.setdefault(source, []).extend([
            (dst + ".weight", "U32", (module.rows, module.columns * module.bits // 32), module.codes.nbytes),
            (dst + ".scales", store, grid, grid[0] * grid[1] * width),
            (dst + ".biases", store, grid, grid[0] * grid[1] * width)])
    taken = [row[0] for rows in layout.values() for row in rows]
    if len(set(taken)) != len(taken):
        raise ValueError("two source tensors map to one output name")
    names = sorted(layout)
    target = {source: f"model-{index + 1:05d}-of-{len(names):05d}.safetensors" for index, source in enumerate(names)}
    config.pop("quantization_config", None)
    config["quantization"] = quant
    config["quantization_config"] = quant
    weight_map = {row[0]: target[source] for source in names for row in layout[source]}
    texts = {"config.json": json.dumps(config, indent=2) + "\n",
             "model.safetensors.index.json": json.dumps(
                 {"metadata": {"format": "mlx", "source_format": "fractional_q4"},
                  "weight_map": dict(sorted(weight_map.items()))}, indent=2) + "\n"}
    copies = [src / name for name in _COPY if (src / name).is_file()]
    # The exact bytes of every file written, except the receipt of a few kB.
    needed = (sum(len(_header(rows)) + sum(row[3] for row in rows) for rows in layout.values())
              + sum(len(text.encode()) for text in texts.values()) + sum(path.stat().st_size for path in copies))
    _require_space(out, needed, "import")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=out.name + ".", suffix=".partial", dir=out.parent))
    try:
        kinds = {}
        with ThreadPoolExecutor(workers) as pool:
            for source in names:
                rows = list(copied.get(source, ()))
                for module, out_group, dst in held.get(source, ()):
                    scales, biases, nearest, best, zero = _convert(module, group, dtype, refit, pool)
                    words = module.columns * module.bits // 32
                    rows.append((dst + ".weight", "U32", (module.rows, words), module.stored_codes()))
                    rows.append((dst + ".scales", store, scales.shape, scales))
                    rows.append((dst + ".biases", store, biases.shape, biases))
                    stat = kinds.setdefault(f"{module.kind}:g{module.group}->g{out_group}", {
                        "modules": 0, "weights": 0, "bits": module.bits, "bytes": 0, "zero_step_groups": 0,
                        "scored": 0, "sq_steps_nearest": 0.0, "sq_steps": 0.0})
                    stat["modules"] += 1
                    stat["bytes"] += module.rows * words * 4 + scales.nbytes + biases.nbytes
                    stat["weights"] += module.rows * module.columns
                    stat["zero_step_groups"] += zero
                    stat["scored"] += module.rows * module.columns - zero * out_group
                    stat["sq_steps_nearest"] += nearest
                    stat["sq_steps"] += best
                write_safetensors(tmp / target[source], rows)
        for stat in kinds.values():
            scored = max(stat.pop("scored"), 1)
            stat["rms_steps_nearest"] = (stat.pop("sq_steps_nearest") / scored) ** 0.5
            stat["rms_steps"] = (stat.pop("sq_steps") / scored) ** 0.5
        for name, text in texts.items():
            (tmp / name).write_text(text)
        for path in copies:
            shutil.copyfile(path, tmp / path.name)
        weights = sum(s["weights"] for s in kinds.values())
        receipt = {
            "format": FORMAT,
            "source": {"path": receipt_path(src), "id": source_id, "revision": revision, "files": _source_files(src)},
            "group_size": group, "scale_dtype": dtype, "refit": bool(refit) and dtype != "fp32",
            "quantized_weights": weights,
            "bits_per_quantized_weight": 8 * sum(s["bytes"] for s in kinds.values()) / weights,
            "kinds": kinds,
            "files": {p.name: {"bytes": p.stat().st_size, "sha256": _sha256(p)}
                      for p in sorted(tmp.iterdir()) if p.suffix == ".safetensors"},
        }
        if check:
            receipt["verify"] = verify(src, tmp, workers=workers)
        (tmp / "myron-import.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        out.mkdir(exist_ok=True)
        shutil.copymode(out, tmp)
        os.replace(tmp, out)  # an empty directory gives way to the rename
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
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
    _require_every_shard(ck)
    found, owned = modules(ck)
    model_type = config.get("model_type", "")
    seen, kinds = set(), {}

    for name in ck.tensors:
        if name in owned:
            continue
        dst = mlx_name(name, model_type)
        if dst not in got.tensors or got.dtype(dst) != ck.dtype(name) or got.shape(dst) != ck.shape(name) \
                or not _same_bytes(ck.raw(name), got.raw(dst)):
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


VISION_PREFIXES = ("vision_tower.", "vision_adapter.", "vision_projection.")
_PROCESSOR = ("processor_config.json", "preprocessor_config.json")


def _is_vision(name):
    return name.startswith(VISION_PREFIXES)


def _quantization(config):
    """The table MLX loaders read. `quantization_config` is its copy under the Hugging Face name."""
    return config.get("quantization") or config.get("quantization_config") or {}


def _entry(table, module):
    """What a loader applies to a module: its own entry, else the build's default (as verify reads it)."""
    entry = table.get(module)
    if not isinstance(entry, dict):
        entry = table
    return {key: entry[key] for key in ("group_size", "bits", "mode") if key in entry}


def _vision_layout(ck, table, build):
    """Kind and shape of every vision matrix of a build, and the entry of each quantized vision module.

    A quantized module counts once, under its weight name, as "packed" with the shape it had before
    packing: the packed width times 32 over the bits of its entry. Its scales and biases must have
    the shape that entry's group size gives, so the entry is checked against the tensors. A module
    without an entry of its own gets the build's default written out.
    """
    layout, entries = {}, {}
    for name in ck.tensors:
        if not _is_vision(name):
            continue
        stem, _, leaf = name.rpartition(".")
        packed = stem + ".scales" in ck.tensors and stem + ".weight" in ck.tensors
        if not packed or leaf not in ("weight", "scales", "biases"):
            layout[name] = (ck.dtype(name), ck.shape(name))
        if not packed or leaf != "weight":
            continue
        entry, shape = _entry(table, stem), ck.shape(name)
        bits, group = entry.get("bits"), entry.get("group_size")
        if not (isinstance(bits, int) and isinstance(group, int) and bits > 0 and group > 0 and shape):
            raise ValueError(f"{build}: {stem} is quantized and the config gives it no group size and bits")
        columns, rest = divmod(shape[-1] * 32, bits)
        grid = shape[:-1] + (columns // group,)
        if ck.dtype(name) != "U32" or rest or columns % group or ck.shape(stem + ".scales") != grid \
                or (stem + ".biases" in ck.tensors and ck.shape(stem + ".biases") != grid):
            raise ValueError(f"{build}: the tensors of {stem} do not hold groups of {group} at {bits} bits, "
                             "as its config says")
        if entry.get("mode", "affine") == "affine" and stem + ".biases" not in ck.tensors:
            raise ValueError(f"{build}: {stem} has no biases. Is a shard missing? Finish the download first")
        layout[name] = ("packed", shape[:-1] + (columns,))
        own = table.get(stem)
        entries[stem] = dict(own) if isinstance(own, dict) else entry
    return layout, entries


def graft_vision(language, vision, out, *, shard_bytes=5 << 30, language_id=None, vision_id=None):
    """Write an MLX checkpoint with the language tensors of one build and the vision tensors of another.

    A build quantized from BF16 keeps a BF16 vision tower. This gives it the quantized tower of an
    imported release. Every tensor is a byte copy. The tensors under the three vision prefixes come
    from the vision build. Everything else comes from the language build, `perception_emb_norm.*`
    included when a build has it.

    Every quantized vision module gets an entry of its own in the output config, with the group size
    and bits it has in the vision build, so none falls back to the language build's default. The
    language build's own vision entries are dropped.

    The two builds must hold the same vision matrices with the same shapes, the same dtypes where
    neither side is quantized, the same vision config and the same processor files. Of the other side
    files the language build's copy is taken, and the vision build's where the language build has none.

    Every check, the free-space check included, runs before the first write. The files go to a
    temporary directory next to `out`. It becomes `out` after the written tensors and config were
    read back and checked. A failure leaves nothing behind. Returns the receipt, which is also
    written as myron-graft.json: both inputs by path, repo id and file hashes, and the written shards.
    """
    language, vision, out = Path(language), Path(vision), Path(out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"{out} is not an empty directory")
    base, donor = Checkpoint(language), Checkpoint(vision)
    _require_every_shard(base)  # of the other build, only the vision tensors are used, and they are compared below
    config = json.loads((language / "config.json").read_text())
    other = json.loads((vision / "config.json").read_text())
    ours, _ = _vision_layout(base, _quantization(config), "language build")
    theirs, entries = _vision_layout(donor, _quantization(other), "vision build")
    if set(ours) != set(theirs) or not theirs:
        raise ValueError("the two builds do not hold the same vision tensors")
    for name, (kind, shape) in theirs.items():
        mine = ours[name]
        if mine[1] != shape or ("packed" not in (kind, mine[0]) and mine[0] != kind):
            raise ValueError(f"{name}: {mine[0]} {list(mine[1])} in the language build, "
                             f"{kind} {list(shape)} in the vision build")
    if config.get("vision_config") != other.get("vision_config"):
        raise ValueError("the two builds have different vision configs")
    for name in _PROCESSOR:
        pair = [json.loads((root / name).read_text()) for root in (language, vision) if (root / name).is_file()]
        if len(pair) == 2 and pair[0] != pair[1]:
            raise ValueError(f"the two builds have different {name}")
    merged = dict(config)
    for key in ("quantization", "quantization_config"):
        if key in config or key in other:
            # A table the language build lacks starts from its other one, so the default is never missing.
            table = config.get(key) or _quantization(config) \
                or {k: v for k, v in _quantization(other).items() if not isinstance(v, dict)}
            merged[key] = {k: v for k, v in table.items() if not (isinstance(v, dict) and _is_vision(k + "."))}
            merged[key].update(entries)
    rows = [(n, base, base.tensors[n]) for n in base.tensors if not _is_vision(n)]
    rows += [(n, donor, donor.tensors[n]) for n in donor.tensors if _is_vision(n)]
    shards, size = [[]], 0
    for name, ck, (_, dtype, shape, _, nbytes) in rows:
        if shards[-1] and size + nbytes > shard_bytes:
            shards.append([])
            size = 0
        shards[-1].append((name, dtype, shape, ck.raw(name)))
        size += nbytes
    files = [f"model-{index:05d}-of-{len(shards):05d}.safetensors" for index in range(1, len(shards) + 1)]
    weight_map = {name: file for file, shard in zip(files, shards) for name, *_ in shard}
    texts = {"model.safetensors.index.json": json.dumps({"metadata": {"format": "mlx"}, "weight_map": weight_map},
                                                        indent=2) + "\n",
             "config.json": json.dumps(merged, indent=2) + "\n"}
    skip = {"config.json", "model.safetensors.index.json", "README.md"}
    copies = {}
    for source in (language, vision):
        for path in sorted(source.iterdir()):
            keep = path.is_file() and path.suffix != ".safetensors" and path.name not in skip
            if keep and not path.name.startswith("myron-"):
                copies.setdefault(path.name, path)
    # The exact bytes of every file written, except the receipt of a few kB.
    needed = (sum(len(_header([(n, d, s, data.nbytes) for n, d, s, data in shard])) + sum(row[3].nbytes for row in shard)
                  for shard in shards)
              + sum(len(text.encode()) for text in texts.values()) + sum(path.stat().st_size for path in copies.values()))
    _require_space(out, needed, "graft")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=out.name + ".", suffix=".partial", dir=out.parent))
    try:
        for file, shard in zip(files, shards):
            write_safetensors(tmp / file, shard)
        for name, text in texts.items():
            (tmp / name).write_text(text)
        for name, path in copies.items():
            shutil.copyfile(path, tmp / name)
        written = Checkpoint(tmp)
        for name, ck, _ in rows:
            if written.tensors[name][1:3] != ck.tensors[name][1:3] or not _same_bytes(written.raw(name), ck.raw(name)):
                raise ValueError(f"{name} was not copied byte for byte")
        # The written config must give every quantized module what its own build gave it.
        table = _quantization(json.loads((tmp / "config.json").read_text()))
        for name in written.tensors:
            stem, _, leaf = name.rpartition(".")
            source = other if _is_vision(name) else config
            if leaf == "scales" and _entry(table, stem) != _entry(_quantization(source), stem):
                raise ValueError(f"{stem}: the written config does not give it the quantization of its build")
        receipt = {
            "format": "myron-glimmer-graft-v2",
            "language": {"path": receipt_path(language), "id": language_id, "files": _source_files(language)},
            "vision": {"path": receipt_path(vision), "id": vision_id, "files": _source_files(vision)},
            "language_tensors": sum(1 for n, ck, _ in rows if ck is base),
            "vision_tensors": sum(1 for n, ck, _ in rows if ck is donor),
            "bytes": {"language": sum(r[2][4] for r in rows if r[1] is base),
                      "vision": sum(r[2][4] for r in rows if r[1] is donor)},
            "files": {q.name: {"bytes": q.stat().st_size, "sha256": _sha256(q)}
                      for q in sorted(tmp.iterdir()) if q.suffix == ".safetensors"},
        }
        (tmp / "myron-graft.json").write_text(json.dumps(receipt, indent=2) + "\n")
        out.mkdir(exist_ok=True)
        shutil.copymode(out, tmp)
        os.replace(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return receipt
