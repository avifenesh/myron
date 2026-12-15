"""Independently re-read retained EXL3 files and bind their hashes to the handoff.

Run ``python -m drinkme.inkling2_verify`` after packing to repeat the audit.
No source weights, model load or GPU memory needed.
"""

import hashlib
import json
import time
from pathlib import Path

from safetensors import safe_open

from .inkling2_stream import DRIVE, KD_TAG, OUT, RAW, RECEIPT, ROOT, SPEC, atomic, sha

AUDIT = RECEIPT.with_name("inkling2_small_artifact_verification.json")
MIX_FALLBACK = {
    "implementation": "ExLlama PyTorch _mix, eight saved blocks plus running state",
    "cuda_max_sources": 8,
    "sources": 9,
    "attention_layers": list(range(43, 48)),
    "mlp_layers": list(range(42, 48)),
    "output_collapse": True,
}


def verify_file(path, record):
    before = path.stat()
    digest = sha(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Changed during read: {path}")
    if digest != record["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return {
        "file": str(path),
        "sha256": digest,
        "file_bytes": after.st_size,
        "mtime_ns": after.st_mtime_ns,
    }


def verify_layer(i):
    path = ROOT / f"quant-{i}.json"
    q = json.loads(path.read_text())
    if q["layer"] != i or q["kd_teacher"] != KD_TAG:
        raise ValueError(f"Unexpected layer or teacher: {path}")
    j = 0
    files = []
    for r in q["batches"]:
        if not j == r["first"] < r["end"] <= SPEC.num_routed_experts:
            raise ValueError(f"Expert coverage: {i}:{j}")
        dst = DRIVE / "packed" / f"exl-{i}-{j}.safetensors"
        info = verify_file(dst, r)
        with safe_open(dst, framework="pt") as f:
            expected = {
                f"model.llm.layers.{i}.mlp.experts.{expert}.{proj}_proj.{key}"
                for expert in range(j, r["end"])
                for proj in ("gate", "up", "down")
                for key in ("trellis", "suh", "svh", "mul1")
            }
            if set(f.keys()) != expected:
                raise ValueError(f"Unexpected EXL3 tensor map: {dst}")
        files.append(info)
        j = r["end"]
    if j != SPEC.num_routed_experts:
        raise ValueError(f"Incomplete layer {i}")
    return {
        "layer": i,
        "quant_record_sha256": sha(path),
        "batches": files,
        "ordered_batch_digest_sha256": hashlib.sha256(
            b"".join(bytes.fromhex(r["sha256"]) for r in files)
        ).hexdigest(),
        "verified_utc": time.strftime("%FT%TZ", time.gmtime()),
    }


def finalize_audit(layers):
    done = json.loads((OUT / "DONE.json").read_text())
    receipt = json.loads(RECEIPT.read_text())
    manifest = OUT / "shard_manifest.json"
    m = json.loads(manifest.read_text())
    if not (
        sha(RECEIPT) == done["receipt_sha256"] == m["teacher_metadata"]["receipt_sha256"]
        and sha(manifest) == done["manifest_sha256"]
        and m["teacher_metadata"]["source"] == receipt["kd_teacher"] == KD_TAG
        and receipt["revision"] == m["teacher_metadata"]["revision"] == SPEC.revision
        and receipt["source_index_sha256"] == sha(RAW / "model.safetensors.index.json")
        and len(layers) == len(receipt["layers"]) == SPEC.num_layers
    ):
        raise ValueError("Handoff provenance mismatch")
    for i, (verified, q) in enumerate(zip(layers, receipt["layers"], strict=True)):
        if not (
            verified["layer"] == q["layer"] == i
            and verified["quant_record_sha256"] == sha(ROOT / f"quant-{i}.json")
            and verified["ordered_batch_digest_sha256"] == q["ordered_batch_digest_sha256"]
        ):
            raise ValueError(f"Layer binding: {i}")
        for r, ref in zip(verified["batches"], q["batches"], strict=True):
            st = Path(r["file"]).stat()
            if not (
                r["file"] == ref["file"] and r["sha256"] == ref["sha256"]
                and st.st_size == r["file_bytes"] and st.st_mtime_ns == r["mtime_ns"]
            ):
                raise ValueError(f"Retained artifact changed: {r['file']}")
    positions = targets = 0
    for r in m["batches"]:
        with safe_open(OUT / r["file"], framework="numpy") as f:
            mask = f.get_tensor("asst_mask")
            positions += mask.size
            targets += int(mask.sum())
    if (positions, targets) != (receipt["inputs"]["kd_tokens"], receipt["inputs"]["kd_targets"]):
        raise ValueError("KD mask counts mismatch")
    files = [r for layer in layers for r in layer["batches"]]
    audit = {
        "receipt_sha256": done["receipt_sha256"],
        "manifest_sha256": done["manifest_sha256"],
        "revision": SPEC.revision,
        "source_index_sha256": receipt["source_index_sha256"],
        "kd_teacher": KD_TAG,
        "kd_shifted_positions": positions,
        "kd_assistant_targets": targets,
        "mix_fallback": MIX_FALLBACK,
        "verified_files": len(files),
        "verified_file_bytes": sum(r["file_bytes"] for r in files),
        "layers": layers,
        "verified_utc": time.strftime("%FT%TZ", time.gmtime()),
    }
    atomic(AUDIT, audit)
    if json.loads(AUDIT.read_text()) != audit:
        raise OSError(f"Audit read-back: {AUDIT}")
    print(AUDIT, sha(AUDIT), len(files), positions, targets, flush=True)


if __name__ == "__main__":
    finalize_audit([verify_layer(i) for i in range(SPEC.num_layers)])
