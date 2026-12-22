"""Requantize vision modules of an MLX Muse Glimmer build to MLX affine codes from the BF16 release.

The 24 GB build carries Meta's quantized vision tower: q, k, proj and fc1 at 4 bits and v and fc2
at 8 bits, groups of 32. This rewrites chosen modules from the BF16 weights at another width and
group size, by round to nearest (rtn) or by GPTQ against the input second moments of each module
on calibration images (gptq). Everything else is a byte copy of the base build. The written config
gives every rewritten module an entry of its own.

The numerics here are numpy only, so they are tested without a GPU. The calibration passes that
produce the second moments run the serving engine's tower (glimmer_vision_mlx).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .glimmer import (Checkpoint, _header, _quantization, _require_space, _same_bytes, _sha256, _source_files,
                      _vision_layout, bf16_bits, bf16_value, receipt_path, write_safetensors)

FORMAT = "myron-glimmer-vision-requant-v1"
LEAVES = ("q_proj", "k_proj", "v_proj", "proj", "fc1", "fc2")
_STEM = re.compile(r"^vision_tower\.layers\.(\d+)\.(attn|mlp)\.(q_proj|k_proj|v_proj|proj|fc1|fc2)$")


def layer_of(stem):
    match = _STEM.match(stem)
    if not match:
        raise ValueError(f"{stem} is not a vision-tower linear module")
    return int(match.group(1)), match.group(3)


def select(table, stems, spec):
    """Vision modules named by `spec`: comma-separated tokens, each "all", "Nbit" (modules the build holds at N
    bits) or a leaf name (q_proj, k_proj, v_proj, proj, fc1, fc2), optionally with its own layer range as
    "fc2@0-39". A "layers=A-B" token limits every token without a range. A token prefixed with "-" removes what it
    names, so "all,-fc2@40-47" is every module but the fc2 of layers 40 to 47."""
    chosen, dropped, lo, hi = set(), set(), 0, 1 << 30
    tokens = [t.strip() for t in spec.split(",") if t.strip()]
    for token in tokens:
        if token.startswith("layers="):
            a, _, b = token[len("layers="):].partition("-")
            lo, hi = int(a), int(b or a)

    def span(text):
        a, _, b = text.partition("-")
        return int(a), int(b or a)

    for token in tokens:
        if token.startswith("layers="):
            continue
        into = dropped if token.startswith("-") else chosen
        name, _, rng = token.lstrip("-").partition("@")
        a, b = span(rng) if rng else (lo, hi)
        bits = name.endswith("bit") and name[:-3].isdigit()
        if name != "all" and name not in LEAVES and not bits:
            raise ValueError(f"unknown module token {token!r}")
        for stem in stems:
            layer, leaf = layer_of(stem)
            entry = table.get(stem) if isinstance(table.get(stem), dict) else table
            if (name == "all" or name == leaf or (bits and entry.get("bits") == int(name[:-3]))) and a <= layer <= b:
                into.add(stem)
    return sorted(chosen - dropped, key=lambda s: (layer_of(s)[0], LEAVES.index(layer_of(s)[1])))


def _round_stored(x, dtype):
    return bf16_value(bf16_bits(x)) if dtype == "bf16" else np.asarray(x, np.float32)


def affine_params(w, bits, dtype="bf16"):
    """Scale and bias of each row of `w` [..., group]: the group's range over 2^bits - 1 steps from its minimum,
    rounded to the stored type. A constant group gets scale 0 and the constant as bias."""
    w = np.asarray(w, np.float32)
    lo, hi = w.min(-1), w.max(-1)
    scale = _round_stored((hi - lo) / ((1 << bits) - 1), dtype)
    bias = _round_stored(lo, dtype)
    return scale, bias


def affine_codes(w, scale, bias, bits):
    """Nearest code of each weight of [..., group] under the stored scale and bias of its group."""
    w = np.asarray(w, np.float32)
    s, b = scale[..., None], bias[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(s > 0, np.rint((w - b) / np.where(s > 0, s, 1)), 0)
    return np.clip(q, 0, (1 << bits) - 1).astype(np.uint8)


def dequantize(codes, scales, biases, group):
    rows, cols = codes.shape
    q = codes.reshape(rows, cols // group, group).astype(np.float32)
    return (q * scales[..., None] + biases[..., None]).reshape(rows, cols)


def rtn(w, bits, group, dtype="bf16"):
    """Round to nearest: codes [rows, cols] and the stored scales and biases [rows, cols/group]."""
    rows, cols = w.shape
    if cols % group:
        raise ValueError(f"{cols} columns do not split into groups of {group}")
    g = np.asarray(w, np.float32).reshape(rows, cols // group, group)
    scale, bias = affine_params(g, bits, dtype)
    return affine_codes(g, scale, bias, bits).reshape(rows, cols), scale, bias


def inverse_cholesky_upper(h):
    """Upper triangular U with U^T U = h^-1, in float32.

    With J the reversal, h = J L L^T J for the lower Cholesky factor L of J h J, so h^-1 = (J L^-1 J)^T (J L^-1 J)
    and U = J L^-1 J is upper triangular: one Cholesky and one triangular inverse, no general inverse. MLX's CPU
    LAPACK does both when it is installed (several times faster than numpy's at 8960 columns); numpy otherwise.
    """
    flipped = np.ascontiguousarray(np.asarray(h, np.float32)[::-1, ::-1])
    try:
        import mlx.core as mx
    except ImportError:
        lower = np.linalg.cholesky(flipped.astype(np.float64))
        inv = np.linalg.inv(lower)
    else:
        lower = mx.linalg.cholesky(mx.array(flipped), stream=mx.cpu)
        inv = mx.linalg.tri_inv(lower, upper=False, stream=mx.cpu)
        mx.eval(inv)
        inv = np.array(inv)
    return np.ascontiguousarray(np.tril(inv)[::-1, ::-1]).astype(np.float32)


def gptq(w, hessian, bits, group, dtype="bf16", damp=0.01, block=128):
    """GPTQ (Frantar et al. 2022) with MLX affine groups and no reordering.

    w [rows, cols] is the BF16 weight, hessian [cols, cols] the sum of x x^T over calibration inputs. Columns are
    quantized left to right; each column's rounding error is spread over the columns not yet quantized through the
    upper Cholesky factor of the damped inverse. A group's scale and bias are fixed from the updated weights when
    its first column is reached. Returns codes, scales and biases as rtn does.
    """
    rows, cols = w.shape
    if cols % group or block % group:
        raise ValueError(f"{cols} columns and blocks of {block} must split into groups of {group}")
    W = np.array(w, dtype=np.float32)
    H = np.array(hessian, dtype=np.float64)
    if H.shape != (cols, cols):
        raise ValueError(f"hessian {H.shape} does not match {cols} columns")
    dead = np.diag(H) <= 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    H[np.diag_indices(cols)] += damp * float(np.mean(np.diag(H)))
    U = inverse_cholesky_upper(H)
    codes = np.zeros((rows, cols), np.uint8)
    scales = np.zeros((rows, cols // group), np.float32)
    biases = np.zeros((rows, cols // group), np.float32)
    for i1 in range(0, cols, block):
        i2 = min(i1 + block, cols)
        W1 = W[:, i1:i2].copy()
        E1 = np.zeros_like(W1)
        U1 = U[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if col % group == 0:
                s, b = affine_params(W1[:, i:i + group], bits, dtype)
                scales[:, col // group], biases[:, col // group] = s, b
            s, b = scales[:, col // group], biases[:, col // group]
            q = affine_codes(W1[:, i:i + 1], s, b, bits)[:, 0]
            codes[:, col] = q
            err = (W1[:, i] - (q * s + b)) / U1[i, i]
            W1[:, i:] -= np.outer(err, U1[i, i:])
            E1[:, i] = err
        W[:, i2:] -= E1 @ U[i1:i2, i2:]
    return codes, scales, biases


def output_error(w, dq, hessian):
    """tr((W - Q) H (W - Q)^T) / tr(W H W^T): the relative output energy of the weight error on the calibration
    inputs. Without a hessian, the relative Frobenius error squared."""
    d = np.asarray(w, np.float64) - np.asarray(dq, np.float64)
    if hessian is None:
        return float(np.sum(d * d) / np.sum(np.asarray(w, np.float64) ** 2))
    H = np.asarray(hessian, np.float32)
    d32, w32 = d.astype(np.float32), np.asarray(w, np.float32)
    return float(np.sum((d32 @ H).astype(np.float64) * d) / np.sum((w32 @ H).astype(np.float64) * w32))


def pack(codes, bits):
    """[rows, cols] codes -> [rows, cols * bits / 32] little-endian words, first code in the low bits (MLX)."""
    rows, cols = codes.shape
    per = 32 // bits
    if 32 % bits or cols % per:
        raise ValueError(f"{cols} codes of {bits} bits do not fill whole words")
    q = codes.astype(np.uint32).reshape(rows, cols // per, per)
    shifts = np.arange(0, 32, bits, dtype=np.uint32)
    return np.bitwise_or.reduce(q << shifts, axis=-1).astype("<u4")


def unpack(words, bits):
    shifts = np.arange(0, 32, bits, dtype=np.uint32)
    q = (np.asarray(words, np.uint32)[..., None] >> shifts) & np.uint32((1 << bits) - 1)
    return q.astype(np.uint8).reshape(words.shape[0], -1)


def bf16_weight(ck, name):
    if ck.dtype(name) != "BF16":
        raise ValueError(f"{name}: expected BF16, found {ck.dtype(name)}")
    return bf16_value(np.asarray(ck.array(name, np.uint16)))


class Plan:
    """The base build, the BF16 release and the modules to rewrite."""

    def __init__(self, base, bf16, spec, *, bits=4, group=64, dtype="bf16"):
        if dtype != "bf16":
            raise ValueError("the vision builds store bf16 scales and biases")
        self.base, self.bf16 = Path(base), Path(bf16)
        self.config = json.loads((self.base / "config.json").read_text())
        self.table = _quantization(self.config)
        self.ck = Checkpoint(self.base)
        self.dense = Checkpoint(self.bf16)
        _, entries = _vision_layout(self.ck, self.table, "base build")
        stems = [s for s in entries if s.startswith("vision_tower.layers.")]
        self.before = {s: entries[s] for s in stems}
        self.stems = select(self.table, stems, spec)
        if not self.stems:
            raise ValueError(f"{spec!r} selects no vision module")
        self.spec, self.bits, self.group, self.dtype = spec, bits, group, dtype

    def source(self, stem):
        return "model." + stem + ".weight"

    def weight(self, stem):
        w = bf16_weight(self.dense, self.source(stem))
        if w.shape[1] % self.group:
            raise ValueError(f"{stem}: {w.shape[1]} columns do not split into groups of {self.group}")
        return w

    def quantize(self, stem, hessian=None, method="rtn", damp=0.01):
        """Codes, scales and biases of one module, and its error against the BF16 weight."""
        w = self.weight(stem)
        if method == "rtn":
            codes, s, b = rtn(w, self.bits, self.group, self.dtype)
        elif method == "gptq":
            if hessian is None:
                raise ValueError(f"{stem}: gptq needs a hessian")
            codes, s, b = gptq(w, hessian, self.bits, self.group, self.dtype, damp=damp)
        else:
            raise ValueError(f"unknown method {method}")
        dq = dequantize(codes, s, b, self.group)
        stat = {"method": method, "rel_weight_mse": output_error(w, dq, None)}
        if hessian is not None:
            stat["rel_output_mse"] = output_error(w, dq, hessian)
            stat["rel_output_mse_rtn"] = output_error(w, dequantize(*rtn(w, self.bits, self.group, self.dtype),
                                                                    self.group), hessian) if method != "rtn" \
                else stat["rel_output_mse"]
        return {"weight": pack(codes, self.bits), "scales": bf16_bits(s), "biases": bf16_bits(b), "stat": stat}

    def write(self, results, out, *, vision_only=False, base_id=None, bf16_id=None, calibration=None):
        """Write the build: every tensor of the base (vision ones only with vision_only), rewritten modules in place.

        Checks run before the first write; files go to a temporary directory next to `out` that becomes `out`
        after the written tensors and config were read back and checked. Returns the receipt (myron-vision-requant.json).
        """
        out = Path(out)
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise FileExistsError(f"{out} is not an empty directory")
        missing = set(self.stems) - set(results)
        if missing:
            raise ValueError(f"no result for {sorted(missing)[:3]}")
        entry = {"group_size": self.group, "bits": self.bits}
        replaced = {}
        for stem in self.stems:
            rows = self.ck.shape(stem + ".weight")[0]
            cols = self.dense.shape(self.source(stem))[1]
            r = results[stem]
            if r["weight"].shape != (rows, cols * self.bits // 32) or r["scales"].shape != (rows, cols // self.group):
                raise ValueError(f"{stem}: result shapes do not match the module")
            replaced[stem + ".weight"] = ("U32", r["weight"].shape, r["weight"])
            replaced[stem + ".scales"] = ("BF16", r["scales"].shape, r["scales"])
            replaced[stem + ".biases"] = ("BF16", r["biases"].shape, r["biases"])
        vision = lambda n: n.startswith(("vision_tower.", "vision_adapter.", "vision_projection.",
                                         "perception_emb_norm."))
        shards = {}
        for name, (path, dtype, shape, _, _) in self.ck.tensors.items():
            if vision_only and not vision(name):
                continue
            shard = "model-vision.safetensors" if vision_only else path.name
            if name in replaced:
                kind, shape, data = replaced[name]
                shards.setdefault(shard, []).append((name, kind, tuple(shape), data))
            else:
                shards.setdefault(shard, []).append((name, dtype, shape, self.ck.raw(name)))
        config = json.loads(json.dumps(self.config))
        for key in ("quantization", "quantization_config"):
            if key in config:
                for stem in self.stems:
                    config[key][stem] = dict(entry)
        texts = {"config.json": json.dumps(config, indent=2) + "\n",
                 "model.safetensors.index.json": json.dumps(
                     {"metadata": {"format": "mlx"},
                      "weight_map": {n: f for f, rows in sorted(shards.items()) for n, *_ in rows}}, indent=2) + "\n"}
        skip = {"config.json", "model.safetensors.index.json"}
        copies = [p for p in sorted(self.base.iterdir()) if p.is_file() and p.suffix != ".safetensors"
                  and p.name not in skip and not p.name.startswith("myron-") and not p.name.endswith(".json.bak")]
        needed = sum(len(_header([(n, d, s, a.nbytes) for n, d, s, a in rows])) + sum(a.nbytes for *_, a in rows)
                     for rows in shards.values()) + sum(p.stat().st_size for p in copies)
        _require_space(out, needed, "vision requant")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=out.name + ".", suffix=".partial", dir=out.parent))
        try:
            for shard, rows in sorted(shards.items()):
                write_safetensors(tmp / shard, rows)
            for name, text in texts.items():
                (tmp / name).write_text(text)
            for path in copies:
                shutil.copyfile(path, tmp / path.name)
            self._check(tmp, replaced, vision_only)
            stats = {s: results[s]["stat"] for s in self.stems}
            receipt = {
                "format": FORMAT,
                "base": {"path": receipt_path(self.base), "id": base_id, "files": _source_files(self.base)},
                "bf16": {"path": receipt_path(self.bf16), "id": bf16_id,
                         "files": {n: v for n, v in _source_files(self.bf16).items()
                                   if n.endswith(".json") or n in {self.dense.tensors[self.source(s)][0].name
                                                                   for s in self.stems}}},
                "spec": self.spec, "bits": self.bits, "group_size": self.group, "scale_dtype": self.dtype,
                "vision_only": vision_only, "modules": len(self.stems),
                "before": _census(self.before, self.stems),
                "bytes": {"vision_before": _vision_bytes(self.ck), "vision_after": _vision_bytes(Checkpoint(tmp))},
                "calibration": calibration,
                "error": _summary(stats),
                "per_module": stats,
                "files": {p.name: {"bytes": p.stat().st_size, "sha256": _sha256(p)}
                          for p in sorted(tmp.iterdir()) if p.suffix == ".safetensors"},
            }
            (tmp / "myron-vision-requant.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
            out.mkdir(exist_ok=True)
            shutil.copymode(out, tmp)
            os.replace(tmp, out)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return receipt

    def _check(self, root, replaced, vision_only):
        """Read the written build back: copies are byte copies, rewritten modules hold what was written and the
        config entry of each quantized vision module matches its tensors."""
        got = Checkpoint(root)
        table = _quantization(json.loads((root / "config.json").read_text()))
        _vision_layout(got, table, "written build")
        for name in self.ck.tensors:
            if vision_only and not name.startswith(("vision_", "perception_")):
                continue
            if name in replaced:
                kind, shape, data = replaced[name]
                if got.dtype(name) != kind or got.shape(name) != tuple(shape) or \
                        not _same_bytes(got.raw(name), np.ascontiguousarray(data).reshape(-1).view(np.uint8)):
                    raise ValueError(f"{name} was not written as computed")
            elif got.tensors[name][1:3] != self.ck.tensors[name][1:3] or not _same_bytes(got.raw(name),
                                                                                        self.ck.raw(name)):
                raise ValueError(f"{name} is not a byte copy of the base")
        for stem in self.stems:
            want = {"group_size": self.group, "bits": self.bits}
            if {k: table[stem][k] for k in want} != want:
                raise ValueError(f"{stem}: the written config entry is {table[stem]}")


def _census(entries, stems):
    out = {}
    for stem in stems:
        e = entries[stem]
        key = f"{e.get('bits')}bit-g{e.get('group_size')}"
        out[key] = out.get(key, 0) + 1
    return out


def _vision_bytes(ck):
    """Bytes of the vision tensors by kind: quantized modules (weight, scales, biases) by bits, and dense."""
    table = None
    out = {"dense": 0, "quantized": 0}
    for name, (_, dtype, _, _, size) in ck.tensors.items():
        if not name.startswith(("vision_", "perception_")):
            continue
        stem = name.rsplit(".", 1)[0]
        quantized = stem + ".scales" in ck.tensors and name.rsplit(".", 1)[1] in ("weight", "scales", "biases")
        out["quantized" if quantized else "dense"] += size
    out["total"] = out["dense"] + out["quantized"]
    return out


def _summary(stats):
    """Mean relative errors per module kind (leaf name); output errors only where a hessian was given."""
    by = {}
    for stem, s in stats.items():
        row = by.setdefault(layer_of(stem)[1], {"modules": 0})
        row["modules"] += 1
        for key, value in s.items():
            if key.startswith("rel_"):
                row[key] = row.get(key, 0.0) + value
    for row in by.values():
        for key in [k for k in row if k.startswith("rel_")]:
            row[key] /= row["modules"]
    return by
