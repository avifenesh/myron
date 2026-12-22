"""Run oMLX's oQ quantizer from Myron and record what it produced.

oQ is oMLX's mixed-precision MLX affine quantizer (levels 2 to 8, "e" adds an imatrix-weighted
calibration). It runs in the engine's own Python environment, which carries MLX and oMLX; Myron
only drives it and writes `myron-oq.json`: the level, the source and output digests, the engine
commit and the stored bits per weight, counted from the output's own tensors.
"""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import time
from pathlib import Path

_RUN = r"""
import json, sys
from omlx.oq import quantize_oq_streaming
args = json.loads(sys.argv[1])
quantize_oq_streaming(**args)
"""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _header(path: Path) -> dict:
    with path.open("rb") as fh:
        size = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(size))


def census(model: Path) -> dict:
    """Stored bits per weight of the language model, from tensor shapes and dtypes.

    A quantized linear stores uint32 words of packed codes plus a scale and a bias per group; its
    weight count comes from the packed width and the module's bits. Unquantized tensors count at
    their dtype width. Vision tensors are reported apart.
    """
    config = json.loads((model / "config.json").read_text())
    quant = config.get("quantization", {})
    default_bits = quant.get("bits")
    width = {"BF16": 16, "F16": 16, "F32": 32, "U32": 32, "U8": 8, "I8": 8}
    stored = {"language": 0, "vision": 0}
    weights = {"language": 0, "vision": 0}
    for shard in sorted(model.glob("*.safetensors")):
        for name, meta in _header(shard).items():
            if name == "__metadata__":
                continue
            part = "vision" if "vision" in name or "perception" in name else "language"
            count = 1
            for d in meta["shape"]:
                count *= d
            bits = count * width.get(meta["dtype"], 16)
            stored[part] += bits
            if name.endswith(".weight") and meta["dtype"] == "U32":
                module = name[: -len(".weight")]
                spec = quant.get(module) or quant.get(module.replace("language_model.", "", 1))
                b = spec.get("bits") if isinstance(spec, dict) else default_bits
                weights[part] += count * 32 // int(b)
            elif not name.endswith((".scales", ".biases")):
                weights[part] += count
    return {part: {"gib": stored[part] / 8 / 2**30,
                   "bpw": stored[part] / weights[part] if weights[part] else None}
            for part in stored}


def run(source: Path, out: Path, *, level: float, engine_python: Path, enhanced: bool,
        imatrix: Path | None, group_size: int, text_only: bool, target_bpw: float | None,
        hard_cap_bpw: float | None) -> dict:
    if out.exists():
        raise SystemExit(f"{out} exists")
    args = {"model_path": str(source), "output_path": str(out), "oq_level": level,
            "group_size": group_size, "text_only": text_only, "enhanced": enhanced,
            "target_bpw": target_bpw, "hard_cap_bpw": hard_cap_bpw}
    if imatrix is not None:
        args["imatrix_cache_path"] = str(imatrix)
    # The venv's python is a symlink into the base interpreter; resolving it would leave the
    # engine checkout and record some other repository's commit.
    engine = engine_python.absolute().parents[2]
    commit = subprocess.run(["git", "-C", str(engine), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    started = time.time()
    subprocess.run([str(engine_python), "-c", _RUN, json.dumps(args)], check=True)
    receipt = {
        "format": "myron-oq/1",
        "level": level, "enhanced": enhanced, "group_size": group_size, "text_only": text_only,
        "target_bpw": target_bpw, "hard_cap_bpw": hard_cap_bpw,
        "source": str(source), "source_index_sha256": _sha256(source / "model.safetensors.index.json"),
        "imatrix": str(imatrix) if imatrix else None,
        "imatrix_sha256": _sha256(imatrix) if imatrix else None,
        "engine": str(engine), "engine_commit": commit,
        "seconds": round(time.time() - started, 1),
        "census": census(out),
        "shards": {p.name: _sha256(p) for p in sorted(out.glob("*.safetensors"))},
    }
    report_path = out / "oq_imatrix_report.json"
    if imatrix is not None and report_path.exists():
        report = json.loads(report_path.read_text())
        receipt["imatrix_applied"] = len(report.get("applied", []))
        receipt["imatrix_missing"] = len(report.get("missing", []))
    (out / "myron-oq.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if imatrix is not None and receipt.get("imatrix_applied") == 0:
        # oQ quantizes a tensor without importance weights when its imatrix entry is not found,
        # so a naming mismatch gives a plain quant under an "e" label.
        raise SystemExit(f"{out}: the imatrix matched none of the quantized tensors "
                         f"({receipt['imatrix_missing']} missing)")
    return receipt
