"""Independently re-read retained EXL3 files and Top-K shards and bind their hashes to the handoff.

Run ``python -m myron.quant.inkling2_verify`` after packing to repeat the audit.
No source weights, model load or GPU memory needed.
"""

import hashlib
import json
import time
import warnings
from pathlib import Path

from safetensors import safe_open

from myron.contracts.data_governance import verify_topk_shard_dir

from .artifacts import sha, verify_file
from .inkling2_stream import DONE, DRIVE, KD_TAG, OUT, RAW, RECEIPT, ROOT, SPEC, atomic

AUDIT = RECEIPT.with_name("inkling2_small_artifact_verification.json")
MIX_FALLBACK = {
    "implementation": "ExLlama PyTorch _mix, eight saved blocks plus running state",
    "cuda_max_sources": 8,
    "sources": 9,
    "attention_layers": list(range(43, 48)),
    "mlp_layers": list(range(42, 48)),
    "output_collapse": True,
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


def shards_digest(manifest):
    """Digest of the shard hashes, the teacher and its logits. `myron data mark` rewrites the manifest around them."""
    keys = ("file", "bytes", "sha256", "meta_file", "meta_bytes", "meta_sha256")
    shards = [[r.get(k) for k in keys] for r in manifest["batches"]]
    teacher = [manifest.get(k) for k in ("teacher_metadata", "top_k", "vocab_size", "logit_softcap")]
    return hashlib.sha256(json.dumps([shards, teacher], sort_keys=True).encode()).hexdigest()


def before_mark(manifest):
    """The text of a manifest as an older export wrote it, without what `myron data mark` has added since."""
    added = {
        "sidecar_files", "total_verified_bytes", "sha256_stamped", "teacher_model", "teacher_revision",
        "teacher_quantization", "source_dataset_sha256", "thinking", "bytes", "sha256", "meta_bytes", "meta_sha256",
    }
    batches = [{k: v for k, v in r.items() if k not in added} for r in manifest["batches"]]
    return json.dumps({k: v for k, v in dict(manifest, batches=batches).items() if k not in added}, indent=2) + "\n"


def verify_shards(done, m):
    """Re-read the shards against the hashes of the handoff. Returns how many files had one."""
    if "shards_sha256" in done:
        if shards_digest(m) != done["shards_sha256"]:
            raise ValueError("Handoff provenance mismatch: the manifest names other shards or another teacher")
        ok, errors = verify_topk_shard_dir(OUT)
        if not ok:
            raise ValueError(f"Shards changed after the handoff: {'; '.join(errors[:5])}")
        return 2 * len(m["batches"])
    # Older exports pinned the manifest file itself.
    texts = ((OUT / "shard_manifest.json").read_bytes(), before_mark(m).encode())
    if done["manifest_sha256"] not in (hashlib.sha256(text).hexdigest() for text in texts):
        raise ValueError("Handoff provenance mismatch: the manifest is not the one of the handoff")
    # It had no hashes of the shards. The pack records in the work directory have them.
    hashes = {}
    for r in m["batches"]:
        path = ROOT / f"packed-{r['batch_index']}.json"
        record = json.loads(path.read_text()) if path.exists() else {}
        if record.get("receipt_sha256") == done["receipt_sha256"]:
            hashes.update(record["hashes"])
    for name, digest in hashes.items():
        verify_file(OUT / name, {"sha256": digest})
    if unknown := 2 * len(m["batches"]) - len(hashes):
        warnings.warn(
            f"{unknown} shard files have no recorded hash: this older export kept them in {ROOT}/packed-*.json. "
            "Their contents were not checked",
            stacklevel=2,
        )
    return len(hashes)


def finalize_audit(layers):
    inside = OUT / "DONE.json"  # where older exports have it
    done = json.loads((inside if inside.exists() and not DONE.exists() else DONE).read_text())
    receipt = json.loads(RECEIPT.read_text())
    manifest = OUT / "shard_manifest.json"
    m = json.loads(manifest.read_text())
    if not (
        sha(RECEIPT) == done["receipt_sha256"] == m["teacher_metadata"]["receipt_sha256"]
        and m["teacher_metadata"]["source"] == receipt["kd_teacher"] == KD_TAG
        and receipt["revision"] == m["teacher_metadata"]["revision"] == SPEC.revision
        and receipt["source_index_sha256"] == sha(RAW / "model.safetensors.index.json")
        and len(layers) == len(receipt["layers"]) == SPEC.num_layers
    ):
        raise ValueError("Handoff provenance mismatch")
    shard_files = verify_shards(done, m)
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
        "manifest_sha256": sha(manifest),
        "shards_sha256": done.get("shards_sha256"),
        "revision": SPEC.revision,
        "source_index_sha256": receipt["source_index_sha256"],
        "kd_teacher": KD_TAG,
        "kd_shifted_positions": positions,
        "kd_assistant_targets": targets,
        "mix_fallback": MIX_FALLBACK,
        "verified_files": len(files),
        "verified_file_bytes": sum(r["file_bytes"] for r in files),
        "verified_shard_files": shard_files,
        "layers": layers,
        "verified_utc": time.strftime("%FT%TZ", time.gmtime()),
    }
    atomic(AUDIT, audit)
    if json.loads(AUDIT.read_text()) != audit:
        raise OSError(f"Audit read-back: {AUDIT}")
    print(AUDIT, sha(AUDIT), len(files), positions, targets, flush=True)


if __name__ == "__main__":
    finalize_audit([verify_layer(i) for i in range(SPEC.num_layers)])
