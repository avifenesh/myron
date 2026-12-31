"""Strict data governance for Myron: marking (thinking, temporary distillation, held-out),
SHA-256 verification, Google Drive / remote sealing (`SEALED_ON_DRIVE.txt`), low-space disk
ceiling relief, and post-use cleanup of ephemeral distillation shards.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import filecmp
import fnmatch
import functools
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from myron.contracts import leak_guard
from myron.contracts.library_bridge import (
    build_sha256_manifest,
    sha256_file,
    training_blocked,
    verify_sha256_manifest,
)

NEVER_TRAIN_MARKER = "NEVER-TRAIN.txt"
SEALED_MARKER = "SEALED_ON_DRIVE.txt"
EPHEMERAL_DISTILL_MARKER = "EPHEMERAL-DISTILL.txt"
PURGE_RECEIPT = "PURGED_EPHEMERAL_RECEIPT.json"
METADATA_STUB_ZST = "METADATA.tar.zst"
METADATA_STUB_GZ = "METADATA.tar.gz"

CANONICAL_KIND_MAP: dict[str, str] = {
    "dataset": "datasets",
    "datasets": "datasets",
    "eval": "evals",
    "evals": "evals",
    "corpus": "corpora",
    "corpora": "corpora",
    "checkpoint": "checkpoints",
    "checkpoints": "checkpoints",
    "receipt": "receipts",
    "receipts": "receipts",
    "harness": "harness",
}

# Held-out data does not belong in the folders where a training job looks for its input.
_TRAINABLE_KINDS = frozenset({"datasets", "corpora"})

# Keep the original import path for clients inspecting the role vocabulary.
HELD_OUT_SPLITS = leak_guard.HELD_OUT_SPLITS
_row_is_held_out = leak_guard.row_is_held_out

_ROW_SUFFIXES = frozenset({".jsonl", ".rows", ".ndjson"})
# Formats that hold rows as well, which the row inspection does not read.
_UNREAD_ROW_SUFFIXES = frozenset({".parquet", ".arrow", ".feather", ".csv", ".tsv"})
_COMPRESSED_SUFFIXES = frozenset({".gz", ".zst", ".xz", ".bz2"})
_TEXT_SCAN_SUFFIXES: frozenset[str] = _ROW_SUFFIXES | frozenset(
    {".json", ".md", ".txt", ".yaml", ".yml", ".toml", ".env", ".csv"}
)

_NO_ROWS_THINKING: Mapping[str, Any] = {
    "has_thinking": False,
    "thinking_rows": 0,
    "non_thinking_rows": 0,
    "thinking_ratio": 0.0,
    "formats": {},
    "payload_boundary_tokens": [],
}
_INLINE_THINK_RE = re.compile(r"<think>.*?</think>|<\|thought\|>.*?<\|thought\|>", re.DOTALL)
_STRUCTURED_THINK_RE = re.compile(r"<\|content_thinking\|>|<\|content_text\|>")
_README_TAG_RE = re.compile(r"^\|\s*\*\*([^*]+)\*\*\s*\|\s*`([^`]*)`\s*\|", re.MULTILINE)
_GOVERNANCE_ROOT_MARKERS: frozenset[str] = frozenset(
    {
        "shard_manifest.json",
        "MANIFEST.json",
        "README.md",
        EPHEMERAL_DISTILL_MARKER,
        NEVER_TRAIN_MARKER,
        SEALED_MARKER,
        PURGE_RECEIPT,
        METADATA_STUB_ZST,
        METADATA_STUB_GZ,
    }
)
_STUB_ARCHIVES = (METADATA_STUB_ZST, METADATA_STUB_GZ)
# A directory with one of these is an asset of its own, whatever directory it sits in.
_ASSET_MARKERS = frozenset({NEVER_TRAIN_MARKER, SEALED_MARKER, EPHEMERAL_DISTILL_MARKER, "MANIFEST.json"})
# What capture_topk_shards and the external packers call their files, for a capture that never got to list them.
_SHARD_FILE_RE = re.compile(r"batch_\d+(?:\.safetensors|_meta\.npz)")


@dataclasses.dataclass(frozen=True)
class AssetInspection:
    total_rows: int
    target_rows: int
    replay_rows: int
    synthetic_rows: int
    row_level_blocked_rows: int
    thinking: dict[str, Any]
    distillation: dict[str, Any]
    provenance: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class AssetVerificationReceipt:
    passed: bool
    status: str
    asset_dir: str
    errors: list[str]
    secret_findings: list[str]
    has_manifest: bool
    has_shard_manifest: bool
    never_train: bool
    held_out: bool
    ephemeral_distill: bool
    sealed_on_drive: bool
    thinking: dict[str, Any]
    distillation: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class SealReceipt:
    asset_dir: str
    remote_uri: str
    manifest_sha256: str
    verified_remote: bool
    purged_local_payload: bool
    reclaimed_bytes: int
    purged_files: int
    metadata_archive: str | None
    dry_run: bool


@dataclasses.dataclass(frozen=True)
class CleanupCandidate:
    path: str
    reason: str
    reclaimable_bytes: int
    priority: int


@dataclasses.dataclass(frozen=True)
class StorageCleanupReceipt:
    dry_run: bool
    ceiling_bytes: int | None
    before_bytes: int
    after_bytes: int
    reclaimed_bytes: int
    cleaned: list[CleanupCandidate]
    protected_skipped: list[str]


def canonical_kind(kind: str) -> str:
    norm = kind.strip().lower()
    if norm not in CANONICAL_KIND_MAP:
        allowed = ", ".join(sorted(set(CANONICAL_KIND_MAP.values())))
        raise ValueError(f"Unsupported asset kind '{kind}'; expected one of: {allowed}")
    return CANONICAL_KIND_MAP[norm]


def scan_for_secrets(
    root_or_file: str | Path,
    *,
    max_bytes_per_file: int = 64 * 1024 * 1024,
    use_scrump: bool = True,
    scrump_bin: str | Path | None = None,
) -> tuple[bool, list[str]]:
    """Read every file of an asset for tokens and private keys. See `myron.contracts.secret_scan`."""
    from myron.contracts.secret_scan import scan_for_secrets as _scan

    return _scan(
        root_or_file,
        max_bytes_per_file=max_bytes_per_file,
        use_scrump=use_scrump,
        scrump_bin=scrump_bin,
    )


def _classify_row_thinking(row: Mapping[str, Any]) -> tuple[str, list[str]]:
    formats: set[str] = set()
    boundaries: set[str] = set()
    rc_top = str(row.get("reasoning_content") or "").strip()
    if rc_top:
        formats.add("reasoning_content_field")

    texts: list[str] = []
    for k in ("response", "chosen", "rejected", "completion", "output"):
        val = row.get(k)
        if isinstance(val, str) and val.strip():
            texts.append(val)
    msgs = row.get("messages")
    if isinstance(msgs, Sequence) and not isinstance(msgs, (str, bytes)):
        for m in msgs:
            if isinstance(m, Mapping):
                if str(m.get("reasoning_content") or "").strip():
                    formats.add("reasoning_content_field")
                c = m.get("content")
                if isinstance(c, str) and m.get("role") in ("assistant", "model"):
                    texts.append(c)

    for txt in texts:
        if _STRUCTURED_THINK_RE.search(txt):
            formats.add("structured_content_thinking")
            if "<|content_text|>" in txt:
                boundaries.add("<|content_text|>")
        if _INLINE_THINK_RE.search(txt):
            formats.add("inline_think_tags")
            if "</think>" in txt:
                boundaries.add("</think>")
            if "<|thought|>" in txt:
                boundaries.add("<|thought|>")

    if not formats:
        return "none", []
    if "structured_content_thinking" in formats:
        primary = "structured_content_thinking"
    elif "reasoning_content_field" in formats:
        primary = "reasoning_content_field"
    else:
        primary = "inline_think_tags"
    return primary, sorted(boundaries)


def _row_files(root: Path, *, trainable: bool = False) -> Iterator[Path]:
    """Discover line-delimited records in a file or a nested library payload."""
    if not root.is_dir():
        if not root.is_file():
            if trainable:
                raise ValueError(f"Expected a regular row file: {root}")
            return
        if trainable or root.suffix.lower() in _ROW_SUFFIXES or root.resolve().suffix.lower() in _ROW_SUFFIXES:
            yield root
        return

    def fail(exc: OSError) -> None:
        raise exc

    protections = (NEVER_TRAIN_MARKER, SEALED_MARKER, "MANIFEST.json")
    for base, dirs, names in os.walk(root, onerror=fail):
        # The caller checked the root already. Recheck protection boundaries, not every shard.
        directory = Path(base)
        if (
            trainable
            and directory != root
            and any(p in names or p in dirs for p in protections)
            and training_blocked(directory)
        ):
            raise PermissionError(f"Training blocked on '{directory}': protected data directory.")
        for name in sorted(names):
            path = directory / name
            if path.suffix.lower() in _ROW_SUFFIXES:
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"Expected a regular row file: {path}")
                yield path


def _holds_unread_rows(path: Path) -> bool:
    """Whether a file holds rows in a format that `_row_files` does not look for."""
    suffix = path.suffix.lower()
    if suffix in _COMPRESSED_SUFFIXES:
        return Path(path.stem).suffix.lower() in _UNREAD_ROW_SUFFIXES | _ROW_SUFFIXES | {".json"}
    if suffix != ".json":
        return suffix in _UNREAD_ROW_SUFFIXES
    # A list of objects or one object per line. A single object is metadata.
    with path.open("rb") as stream:
        if re.match(rb"\s*\[\s*\{", stream.read(4096)):
            return True
        stream.seek(0)
        first, second = stream.readline().strip(), stream.readline().strip()
        return first.startswith(b"{") and first.endswith(b"}") and second.startswith(b"{")


def _sort_findings(
    root: Path, hits: Sequence[str], accepts: Callable[[str], bool]
) -> tuple[list[str], dict[str, list[str]]]:
    """The secret scan's findings that stand, and by file those in files whose findings somebody has checked."""
    standing: list[str] = []
    accepted: dict[str, list[str]] = {}
    for hit in hits:
        parts = hit.split(":")  # A file name can hold a colon too.
        names = (":".join(parts[:n]) for n in range(len(parts) - 1, 0, -1))
        name = next((n for n in names if os.path.lexists(root / n)), "")
        if name and accepts(name):
            accepted.setdefault(name, []).append(hit[len(name) + 1 :])
        else:
            standing.append(hit)
    return standing, accepted


def _accepted_files(root: Path) -> frozenset[str]:
    """The files whose findings were accepted when the asset was marked. Its manifest pins the bytes that were checked."""
    try:
        doc = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
        return frozenset(doc["metadata"]["secret_scan"]["accepted"]) if "files" in doc else frozenset()
    except (KeyError, TypeError, ValueError, OSError):
        return frozenset()


def _scan_problems(hits: Sequence[str]) -> list[str]:
    """The secret scan's findings in words: a file it could not read blocks an asset too, but is not a secret."""
    unread = (":0:not_scanned:", ":0:read_error")
    return [f"{'Not scanned for secrets' if any(u in h for u in unread) else 'Secret detected'}: {h}" for h in hits]


def _unread_row_files(root: Path) -> list[str]:
    files = (Path(base) / name for base, _, names in os.walk(root) for name in names)
    return sorted(fp.relative_to(root).as_posix() for fp in files if _holds_unread_rows(fp))


def _json_rows(path: Path) -> Iterator[tuple[int, Mapping[str, Any]]]:
    with path.open("rb") as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise ValueError(f"{path}:{line_no}: invalid JSON record") from None
            if isinstance(row, Mapping):
                yield line_no, row
                continue
            raise ValueError(f"{path}:{line_no}: expected JSON object")


def _check_training_rows(root: Path) -> None:
    for path in _row_files(root, trainable=True):
        for line_no, row in _json_rows(path):
            if _row_is_held_out(row):
                raise PermissionError(
                    f"Training blocked on '{path}:{line_no}': row carries held_out/never_train exclusion flag."
                )


def inspect_jsonl_thinking_and_metadata(jsonl_paths: Sequence[str | Path]) -> AssetInspection:
    """Stream JSONL files to summarize thinking format, teacher/distillation provenance, and held-out flags."""
    total_rows = 0
    replay_rows = 0
    target_thinking_rows = 0
    synthetic_rows = 0
    blocked_rows = 0
    fmt_counts: Counter[str] = Counter()
    boundaries: set[str] = set()
    teachers: set[str] = set()
    slices: set[str] = set()
    tasks: set[str] = set()
    langs: set[str] = set()
    licences: set[str] = set()
    prov_sources: set[str] = set()

    for raw_p in jsonl_paths:
        for _, row in _json_rows(Path(raw_p)):
            total_rows += 1
            if bool(row.get("is_replay")):
                replay_rows += 1
            if _row_is_held_out(row):
                blocked_rows += 1
            t_model = str(row.get("teacher_model") or "").strip()
            if t_model:
                teachers.add(t_model)
            if bool(row.get("is_synthetic") or row.get("synthetic") or t_model):
                synthetic_rows += 1
            for key, bucket in (
                ("slice", slices),
                ("task_type", tasks),
                ("language", langs),
                ("lang", langs),
                ("licence", licences),
                ("license", licences),
            ):
                v = str(row.get(key) or "").strip()
                if v:
                    bucket.add(v)
            prov = row.get("provenance")
            if isinstance(prov, str) and prov.strip():
                prov_sources.add(prov.strip())
            elif isinstance(prov, Mapping):
                src = str(prov.get("source") or prov.get("mode") or "").strip()
                if src:
                    prov_sources.add(src)

            fmt, b_toks = _classify_row_thinking(row)
            fmt_counts[fmt] += 1
            target_thinking_rows += fmt != "none" and not row.get("is_replay")
            boundaries.update(b_toks)

    thinking_rows = total_rows - fmt_counts.get("none", 0)
    target_rows = max(0, total_rows - replay_rows)
    thinking_summary = {
        "has_thinking": thinking_rows > 0,
        "thinking_rows": thinking_rows,
        "non_thinking_rows": fmt_counts.get("none", 0),
        "thinking_ratio": round(thinking_rows / max(1, total_rows), 4),
        "target_rows": target_rows,
        "target_thinking_rows": target_thinking_rows,
        "formats": dict(sorted(fmt_counts.items())),
        "payload_boundary_tokens": sorted(boundaries),
    }
    distill_summary = {
        "has_teacher_traces": bool(teachers) or synthetic_rows > 0,
        "teacher_models": sorted(teachers),
        "synthetic_rows": synthetic_rows,
        "replay_rows": replay_rows,
    }
    prov_summary = {
        "slices": sorted(slices),
        "task_types": sorted(tasks),
        "languages": sorted(langs),
        "licences": sorted(licences),
        "sources": sorted(prov_sources),
    }
    return AssetInspection(
        total_rows=total_rows,
        target_rows=target_rows,
        replay_rows=replay_rows,
        synthetic_rows=synthetic_rows,
        row_level_blocked_rows=blocked_rows,
        thinking=thinking_summary,
        distillation=distill_summary,
        provenance=prov_summary,
    )


def inspect_asset_content(asset_dir: str | Path) -> AssetInspection:
    return _inspect_asset_content(Path(asset_dir), trainable=False)


def _inspect_asset_content(root: Path, *, trainable: bool) -> AssetInspection:
    jsonls = list(_row_files(root, trainable=trainable))
    base_insp = inspect_jsonl_thinking_and_metadata(jsonls) if jsonls else AssetInspection(
        total_rows=0,
        target_rows=0,
        replay_rows=0,
        synthetic_rows=0,
        row_level_blocked_rows=0,
        thinking=dict(_NO_ROWS_THINKING),
        distillation={
            "has_teacher_traces": False,
            "teacher_models": [],
            "synthetic_rows": 0,
            "replay_rows": 0,
        },
        provenance={"slices": [], "task_types": [], "languages": [], "licences": [], "sources": []},
    )

    if root.is_dir() and (root / "shard_manifest.json").is_file():
        sm = json.loads((root / "shard_manifest.json").read_text(encoding="utf-8"))
        dist = dict(base_insp.distillation)
        dist.update(
            {
                "is_topk_shards": True,
                "format": sm.get("format", "myron_topk_shards_v1"),
                "num_batches": int(sm.get("num_batches", 0)),
                "num_examples": int(sm.get("num_examples", 0)),
                "top_k": int(sm.get("top_k", 0)),
                "vocab_size": int(sm.get("vocab_size", 0)),
                "logit_softcap": sm.get("logit_softcap"),
                "teacher_model": sm.get("teacher_model", ""),
                "source_dataset_sha256": sm.get("source_dataset_sha256", ""),
            }
        )
        if sm.get("teacher_model") and sm["teacher_model"] not in dist["teacher_models"]:
            dist["teacher_models"] = sorted([*dist["teacher_models"], str(sm["teacher_model"])])
        # The profile of the rows the shards came from. A row file beside them, like a capture log, is not their source.
        recorded = sm.get("thinking")
        return dataclasses.replace(
            base_insp,
            total_rows=base_insp.total_rows or int(sm.get("num_examples", 0)),
            thinking={**_NO_ROWS_THINKING, **(recorded if isinstance(recorded, Mapping) else {})},
            distillation=dist,
        )
    return base_insp


def stamp_topk_shard_hashes(
    shard_dir: str | Path,
    *,
    teacher_model: str = "",
    teacher_revision: str = "",
    teacher_quantization: str = "",
    logit_softcap: float | None = None,
    source_dataset_sha256: str = "",
    thinking: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Ensure every `.safetensors` and `_meta.npz` entry in `shard_manifest.json` carries exact `bytes` and `sha256`."""
    sdir = Path(shard_dir)
    mp = sdir / "shard_manifest.json"
    if not mp.is_file():
        raise FileNotFoundError(f"Missing shard_manifest.json in {sdir}")
    doc = json.loads(mp.read_text(encoding="utf-8"))
    total_bytes = 0
    batch_files: set[str] = set()
    for rec in doc.get("batches", []):
        st_name = str(rec["file"])
        mt_name = str(rec["meta_file"])
        batch_files.add(st_name)
        batch_files.add(mt_name)
        st_p = sdir / st_name
        mt_p = sdir / mt_name
        if not st_p.is_file() or st_p.is_symlink():
            raise FileNotFoundError(f"Missing or linked shard tensor file: {st_p}")
        if not mt_p.is_file() or mt_p.is_symlink():
            raise FileNotFoundError(f"Missing or linked shard meta file: {mt_p}")
        st_sz = st_p.stat().st_size
        mt_sz = mt_p.stat().st_size
        rec["bytes"] = st_sz
        rec["sha256"] = sha256_file(st_p)
        rec["meta_bytes"] = mt_sz
        rec["meta_sha256"] = sha256_file(mt_p)
        total_bytes += st_sz + mt_sz

    sidecar_records: list[dict[str, Any]] = []
    for entry in sorted(sdir.iterdir()):
        if entry.name.startswith(".") or entry.name in batch_files or entry.name in _GOVERNANCE_ROOT_MARKERS:
            continue
        if entry.is_symlink() or not entry.is_file():
            raise ValueError(f"Non-regular file or directory in Top-K shard directory: {entry.name}")
        if entry.name.endswith((".safetensors", "_meta.npz", ".npz")):
            raise ValueError(f"Unlisted shard tensor/meta file in {sdir}: {entry.name}")
        sc_sz = entry.stat().st_size
        sidecar_records.append({"file": entry.name, "bytes": sc_sz, "sha256": sha256_file(entry)})
        total_bytes += sc_sz

    doc["sidecar_files"] = sidecar_records
    doc["total_verified_bytes"] = total_bytes
    if teacher_model:
        doc["teacher_model"] = teacher_model
    if teacher_revision:
        doc["teacher_revision"] = teacher_revision
    if teacher_quantization:
        doc["teacher_quantization"] = teacher_quantization
    if logit_softcap is not None:
        doc["logit_softcap"] = float(logit_softcap)
    if source_dataset_sha256:
        doc["source_dataset_sha256"] = source_dataset_sha256
    if thinking is not None:
        doc["thinking"] = dict(thinking)
    doc["sha256_stamped"] = True
    mp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def verify_topk_shard_dir(
    shard_dir: str | Path,
    *,
    require_hashes: bool = True,
    expected_source_sha256: str | None = None,
) -> tuple[bool, list[str]]:
    """Verify Top-K teacher shard directory integrity, detecting missing, mutated, or extra unlisted shards."""
    sdir = Path(shard_dir)
    mp = sdir / "shard_manifest.json"
    errors: list[str] = []
    if mp.is_symlink() or not mp.is_file():
        return False, ["Missing or linked shard_manifest.json"]
    try:
        doc = json.loads(mp.read_text(encoding="utf-8"))
        batches = doc.get("batches")
        if not isinstance(batches, list) or not batches:
            return False, ["Empty or invalid batches list in shard_manifest.json"]
        if int(doc.get("num_batches", -1)) != len(batches):
            errors.append("num_batches disagrees with len(batches)")
        if expected_source_sha256:
            recorded_src = str(doc.get("source_dataset_sha256") or "")
            if recorded_src and recorded_src != expected_source_sha256:
                errors.append(
                    f"Stale distillation shards: source_dataset_sha256={recorded_src[:12]} != expected {expected_source_sha256[:12]}"
                )
        # The stamper leaves these unlisted, so a directory it has stamped must verify with them.
        expected_files: set[str] = set(_GOVERNANCE_ROOT_MARKERS)

        for idx, rec in enumerate(batches):
            for f_key, sz_key, sha_key in (
                ("file", "bytes", "sha256"),
                ("meta_file", "meta_bytes", "meta_sha256"),
            ):
                rel = str(rec.get(f_key) or "")
                if not rel or "/" in rel or "\\" in rel:
                    errors.append(f"Batch {idx}: invalid relative filename '{rel}'")
                    continue
                expected_files.add(rel)
                fp = sdir / rel
                if fp.is_symlink() or not fp.is_file():
                    errors.append(f"Missing shard file: {rel}")
                    continue
                if sz_key in rec and fp.stat().st_size != int(rec[sz_key]):
                    errors.append(f"Size mismatch for {rel}")
                elif sha_key in rec:
                    if sha256_file(fp) != str(rec[sha_key]):
                        errors.append(f"SHA-256 mismatch for {rel}")
                elif require_hashes:
                    errors.append(f"Unstamped SHA-256 for {rel}")

        for sc in doc.get("sidecar_files") or []:
            rel = str(sc.get("file") or "")
            if not rel or "/" in rel or "\\" in rel or rel.endswith((".safetensors", "_meta.npz")):
                errors.append(f"Invalid shard sidecar entry: '{rel}'")
                continue
            expected_files.add(rel)
            fp = sdir / rel
            if fp.is_symlink() or not fp.is_file():
                errors.append(f"Missing shard sidecar file: {rel}")
            elif fp.stat().st_size != int(sc["bytes"]):
                errors.append(f"Size mismatch for sidecar {rel}")
            elif sha256_file(fp) != str(sc["sha256"]):
                errors.append(f"SHA-256 mismatch for sidecar {rel}")

        for entry in sorted(sdir.iterdir()):
            if entry.name.startswith("."):
                continue
            if entry.is_symlink():
                errors.append(f"Symlink not permitted in shard directory: {entry.name}")
            elif entry.is_file() and entry.name not in expected_files:
                hint = "" if entry.name.endswith((".safetensors", ".npz")) else " (`myron data mark` lists it in the manifest)"
                errors.append(f"Unlisted extra file in shard directory: {entry.name}{hint}")
    except (KeyError, TypeError, ValueError, OSError) as exc:
        errors.append(f"Invalid shard_manifest.json: {exc}")
    return (len(errors) == 0), errors


def _render_asset_readme(
    *,
    asset_id: str,
    kind: str,
    version: str,
    lifecycle: str,
    held_out: bool,
    never_train: bool,
    ephemeral_distill: bool,
    inspection: AssetInspection,
    metadata: Mapping[str, Any],
) -> str:
    drive_tag = "NEVER-TRAIN" if never_train else ("EPHEMERAL-DISTILL" if ephemeral_distill else "TRAINABLE")
    th = inspection.thinking
    dist = metadata.get("distillation", {})
    prov = metadata.get("provenance", {})
    langs = ", ".join(prov.get("languages") or ["unspecified"])
    tasks = ", ".join(prov.get("task_types") or prov.get("slices") or ["general"])
    licences = ", ".join(prov.get("licences") or ["internal-verified"])
    quality = str(metadata.get("quality_tier") or "verified")

    lines = [
        f"# `{asset_id}` (`{kind}/{asset_id}/{version}`)",
        "",
        "| Field | Value |",
        "| :--- | :--- |",
        f"| **Drive Tag** | `{drive_tag}` |",
        f"| **Lifecycle** | `{lifecycle}` |",
        f"| **Held-Out Eval** | `{str(held_out).lower()}` |",
        f"| **Never Train** | `{str(never_train).lower()}` |",
        f"| **Ephemeral Distillation** | `{str(ephemeral_distill).lower()}` |",
        f"| **Rows / Examples** | `{inspection.total_rows}` (`target={inspection.target_rows}`, `replay={inspection.replay_rows}`) |",
        f"| **Thinking / CoT** | `has_thinking={str(th['has_thinking']).lower()}` (`{th['thinking_rows']}/{th['thinking_rows'] + th['non_thinking_rows']}`, formats=`{json.dumps(th['formats'])}`) |",
        f"| **Languages** | `{langs}` |",
        f"| **Tasks / Slices** | `{tasks}` |",
        f"| **Licences** | `{licences}` |",
        f"| **Quality Tier** | `{quality}` |",
    ]
    if dist.get("teacher_model") or dist.get("teacher_models"):
        t_str = dist.get("teacher_model") or ", ".join(dist.get("teacher_models") or [])
        lines.append(f"| **Teacher Model** | `{t_str}` |")
    if dist.get("teacher_quantization"):
        lines.append(f"| **Teacher Quantization** | `{dist['teacher_quantization']}` |")
    if dist.get("source_dataset_sha256"):
        lines.append(f"| **Source Dataset SHA-256** | `{dist['source_dataset_sha256']}` |")
    lines.append("")
    return "\n".join(lines)


def _enforce_thinking_policy(policy: str, thinking: Mapping[str, Any], unread: Sequence[str], counted_in: str) -> None:
    """The manifest records the policy as met, so refuse one the rows break and one that not every row was inspected for."""
    missing = ""
    if unread:
        missing = f"the rows in {', '.join(unread[:5])} were not inspected"
    elif not thinking["thinking_rows"] + thinking["non_thinking_rows"]:
        missing = "no rows were inspected"
    elif "target_rows" not in thinking:
        missing = "the profile recorded with the shards does not count target rows"
    if missing:
        raise ValueError(
            f"thinking_policy='{policy}' cannot be certified: {missing}. Row files are {', '.join(sorted(_ROW_SUFFIXES))}; "
            "for Top-K shards name the rows they come from with source_dataset_path (--source-dataset)"
        )
    if policy == "required" and thinking["target_thinking_rows"] < thinking["target_rows"]:
        raise ValueError(
            f"thinking_policy='required' violated: only {thinking['target_thinking_rows']}/{thinking['target_rows']} target rows carry thinking traces (counted in {counted_in})"
        )
    if policy == "forbidden" and thinking["thinking_rows"] > 0:
        raise ValueError(
            f"thinking_policy='forbidden' violated: {thinking['thinking_rows']} row(s) contain thinking traces (counted in {counted_in})"
        )


def _read_existing_protections(root: Path) -> tuple[bool, bool, bool]:
    """Read existing `held_out`, `never_train`, and `ephemeral_distill` protections before any writes."""
    nt_marker = root / NEVER_TRAIN_MARKER
    if nt_marker.is_symlink() or (nt_marker.exists() and not nt_marker.is_file()):
        raise ValueError(f"{NEVER_TRAIN_MARKER} must be a regular file")
    ep_marker = root / EPHEMERAL_DISTILL_MARKER
    if ep_marker.is_symlink() or (ep_marker.exists() and not ep_marker.is_file()):
        raise ValueError(f"{EPHEMERAL_DISTILL_MARKER} must be a regular file")

    existing_ephem = ep_marker.is_file()
    existing_held_out = False
    existing_never_train = nt_marker.is_file() or training_blocked(root)

    man_p = root / "MANIFEST.json"
    if man_p.is_symlink() or (man_p.exists() and not man_p.is_file()):
        raise ValueError("MANIFEST.json must be a regular file")
    if man_p.is_file():
        doc = json.loads(man_p.read_text(encoding="utf-8"))
        if not isinstance(doc, Mapping):
            raise ValueError("Existing MANIFEST.json must be a JSON object")
        entry = doc.get("registry_entry", doc)
        if not isinstance(entry, Mapping):
            raise ValueError("Existing MANIFEST.json registry_entry must be a JSON object")
        if bool(entry.get("held_out")) or str(entry.get("kind") or "") in ("eval", "evals"):
            existing_held_out = True
        tag = str(entry.get("drive_tag") or "").strip().upper()
        if existing_held_out or bool(entry.get("never_train")) or tag in (
            "NEVER-TRAIN",
            "NEVER TRAIN",
            "HELD-OUT / NEVER TRAIN",
        ):
            existing_never_train = True
        md = entry.get("metadata")
        if isinstance(md, Mapping):
            lc = str(md.get("lifecycle") or "")
            if lc == "held_out_eval":
                existing_held_out = True
                existing_never_train = True
            elif lc == "protected_never_train":
                existing_never_train = True
            elif lc == "ephemeral_distill":
                existing_ephem = True
            dist = md.get("distillation")
            if isinstance(dist, Mapping) and bool(dist.get("is_temp_distillation")):
                existing_ephem = True

    return existing_held_out, existing_never_train, existing_ephem


def mark_asset(
    asset_dir: str | Path,
    *,
    asset_id: str,
    kind: str,
    version: str = "v1",
    held_out: bool = False,
    never_train: bool = False,
    ephemeral_distill: bool = False,
    thinking_policy: str = "auto",
    teacher_model: str = "",
    teacher_revision: str = "",
    teacher_quantization: str = "",
    logit_softcap: float | None = None,
    source_dataset_path: str | Path | None = None,
    accept_findings: Sequence[str] = (),
    languages: Sequence[str] = (),
    licences: Sequence[str] = (),
    quality_tier: str = "verified",
    extra_metadata: Mapping[str, Any] | None = None,
    write_readme: bool = True,
) -> dict[str, Any]:
    """Mark an asset directory with held-out/ephemeral markers, thinking & distillation metadata, README.md, and SHA-256 MANIFEST.json.

    `thinking_policy` holds an asset to its own rows, and Top-K shards to the rows they came from: those of
    `source_dataset_path`, or without one the profile recorded by the capture or by the last mark that named a source.

    `accept_findings` are globs of files that you have checked yourself, such as a git pack that the secret scan cannot
    open. What the scan reports in them goes into the manifest instead of stopping the mark, and `verify_asset` and
    `seal_asset` accept it for the same bytes.
    """
    root = Path(asset_dir)
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"Asset directory must be an existing non-symlink directory: {root}")
    if (root / SEALED_MARKER).exists() or (root / SEALED_MARKER).is_symlink():
        raise ValueError("Cannot mark a sealed stub; restore payload first")

    c_kind = canonical_kind(kind)
    ex_held_out, ex_never_train, ex_ephem = _read_existing_protections(root)
    if held_out and c_kind in _TRAINABLE_KINDS:
        raise ValueError(
            f"Held-out data needs kind 'evals', not '{c_kind}', which would file it among data to train on; "
            "never_train protects an asset of any kind"
        )
    held_out = bool(held_out or ex_held_out or c_kind == "evals")
    if held_out and c_kind in _TRAINABLE_KINDS:
        c_kind = "evals"  # like its other protections, a new mark cannot take this away
    never_train = bool(never_train or held_out or ex_never_train)

    if never_train and (ephemeral_distill or ex_ephem):
        raise ValueError("An asset cannot combine NEVER-TRAIN / held-out protection with EPHEMERAL-DISTILL")
    if thinking_policy not in ("auto", "required", "forbidden"):
        raise ValueError(f"Unsupported thinking_policy '{thinking_policy}'")

    _, secret_hits = scan_for_secrets(root)
    standing, accepted = _sort_findings(
        root, secret_hits, lambda name: any(fnmatch.fnmatchcase(name, glob) for glob in accept_findings)
    )
    if standing:
        more = f"; and {len(standing) - 5} more" if len(standing) > 5 else ""
        raise ValueError(
            f"Refusing to mark asset after the secret scan: {'; '.join(_scan_problems(standing[:5]))}{more}. For files "
            "that you have checked yourself, accept_findings (--accept-findings GLOB) records this in the manifest instead"
        )

    src_sha = ""
    src_thinking: dict[str, Any] | None = None
    if source_dataset_path is not None:
        sp = Path(source_dataset_path)
        src_sha = sha256_file(sp) if sp.is_file() else sha256_file(sp / "MANIFEST.json")
        # Recorded with the shards, so a later mark that names no source still knows which rows nobody has read.
        src_thinking = {**inspect_asset_content(sp).thinking, "unread_row_files": _unread_row_files(sp)}

    insp = _inspect_asset_content(root, trainable=not never_train)
    if not never_train and insp.row_level_blocked_rows > 0:
        raise ValueError(
            f"Found {insp.row_level_blocked_rows} row(s) with held_out/never_train flags inside trainable asset {root}"
        )

    is_shard_dir = (root / "shard_manifest.json").is_file()
    if is_shard_dir and src_thinking is not None and src_sha == insp.distillation["source_dataset_sha256"]:
        if not (src_thinking["thinking_rows"] + src_thinking["non_thinking_rows"] or src_thinking["unread_row_files"]):
            src_thinking = None  # the capture read this very file, whatever its suffix, so its profile stands
    if thinking_policy != "auto":
        if not is_shard_dir:
            _enforce_thinking_policy(thinking_policy, insp.thinking, _unread_row_files(root), f"'{root}'")
        else:
            thinking, counted_in = insp.thinking, "the profile recorded with the shards; --source-dataset replaces it"
            if src_thinking is not None:
                thinking, counted_in = src_thinking, f"'{source_dataset_path}'"
            _enforce_thinking_policy(thinking_policy, thinking, thinking.get("unread_row_files", ()), counted_in)
            if thinking_policy == "forbidden":  # which goes for every row in the asset, their source or not
                beside = inspect_jsonl_thinking_and_metadata(list(_row_files(root))).thinking["thinking_rows"]
                if beside:
                    raise ValueError(
                        f"thinking_policy='forbidden' violated: {beside} row(s) in the row files beside the shards contain thinking traces"
                    )

    if is_shard_dir:
        stamp_topk_shard_hashes(
            root,
            teacher_model=teacher_model,
            teacher_revision=teacher_revision,
            teacher_quantization=teacher_quantization,
            logit_softcap=logit_softcap,
            source_dataset_sha256=src_sha,
            thinking=src_thinking,
        )
        insp = _inspect_asset_content(root, trainable=not never_train)

    if never_train:
        marker_p = root / NEVER_TRAIN_MARKER
        if not marker_p.exists():
            marker_p.write_text(
                f"NEVER-TRAIN: id={asset_id} kind={c_kind} version={version} held_out={held_out}\n",
                encoding="utf-8",
            )

    lifecycle = (
        "held_out_eval"
        if held_out
        else ("protected_never_train" if never_train else ("ephemeral_distill" if ephemeral_distill else "trainable_dataset"))
    )

    ephem_p = root / EPHEMERAL_DISTILL_MARKER
    existing_consumed: list[dict[str, Any]] = []
    # Shards were stamped from their files just now. An older MANIFEST.json speaks for the payload while it verifies.
    if ephem_p.is_file() and (is_shard_dir or verify_sha256_manifest(root)[0]):
        existing_consumed = _consumed_runs(root)

    if ephemeral_distill:
        ephem_doc = {
            "marker": "EPHEMERAL-DISTILL",
            "id": asset_id,
            "kind": c_kind,
            "version": version,
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "teacher_model": teacher_model or insp.distillation.get("teacher_model", ""),
            "teacher_revision": teacher_revision,
            "teacher_quantization": teacher_quantization,
            "logit_softcap": logit_softcap if logit_softcap is not None else insp.distillation.get("logit_softcap"),
            "source_dataset_sha256": src_sha or insp.distillation.get("source_dataset_sha256", ""),
            "auto_purge_after_use": True,
            "consumed_by_runs": existing_consumed,
        }
        ephem_p.write_text(json.dumps(ephem_doc, indent=2) + "\n", encoding="utf-8")
    elif ephem_p.exists():
        ephem_p.unlink()

    merged_langs = sorted(set(insp.provenance["languages"]) | {s.strip() for s in languages if s.strip()})
    merged_lics = sorted(set(insp.provenance["licences"]) | {s.strip() for s in licences if s.strip()})
    prov_meta = {
        **insp.provenance,
        "languages": merged_langs,
        "licences": merged_lics,
    }
    dist_meta = {
        **insp.distillation,
        "is_temp_distillation": bool(ephemeral_distill),
        "teacher_model": teacher_model or insp.distillation.get("teacher_model", ""),
        "teacher_revision": teacher_revision,
        "teacher_quantization": teacher_quantization,
        "source_dataset_sha256": src_sha or insp.distillation.get("source_dataset_sha256", ""),
        "consumed_by_runs": existing_consumed,
    }
    if logit_softcap is not None:
        dist_meta["logit_softcap"] = float(logit_softcap)

    meta: dict[str, Any] = {
        "lifecycle": lifecycle,
        "quality_tier": quality_tier,
        "thinking_policy": thinking_policy,
        "rows": {
            "total": insp.total_rows,
            "target": insp.target_rows,
            "replay": insp.replay_rows,
            "synthetic": insp.synthetic_rows,
        },
        "thinking": insp.thinking,
        "distillation": dist_meta,
        "provenance": prov_meta,
    }
    if accepted:
        meta["secret_scan"] = {"accepted": accepted}
    if extra_metadata:
        for k, v in dict(extra_metadata).items():
            if k in ("rows", "thinking", "distillation", "provenance") and isinstance(meta.get(k), dict):
                if isinstance(v, Mapping):
                    meta[k].update(dict(v))
                else:
                    meta[k][f"{k}_note"] = v
            else:
                meta[k] = v

    if write_readme:
        readme_txt = _render_asset_readme(
            asset_id=asset_id,
            kind=c_kind,
            version=version,
            lifecycle=lifecycle,
            held_out=held_out,
            never_train=never_train,
            ephemeral_distill=ephemeral_distill,
            inspection=insp,
            metadata=meta,
        )
        (root / "README.md").write_text(readme_txt, encoding="utf-8")

    return build_sha256_manifest(
        asset_dir=root,
        asset_id=asset_id,
        kind=c_kind,
        version=version,
        held_out=held_out,
        metadata=meta,
    )


def verify_asset(
    asset_dir: str | Path,
    *,
    check_secrets: bool = True,
    require_shard_hashes: bool = True,
) -> AssetVerificationReceipt:
    """Verify an asset's SHA-256 MANIFEST.json, Top-K shard_manifest.json, sealed stub state, and secret hygiene."""
    root = Path(asset_dir)
    errors: list[str] = []
    secret_hits: list[str] = []

    if not root.exists() or root.is_symlink() or not root.is_dir():
        return AssetVerificationReceipt(
            passed=False,
            status="invalid_directory",
            asset_dir=str(root),
            errors=["Asset directory does not exist or is a symlink"],
            secret_findings=[],
            has_manifest=False,
            has_shard_manifest=False,
            never_train=False,
            held_out=False,
            ephemeral_distill=False,
            sealed_on_drive=False,
            thinking={},
            distillation={},
        )

    if check_secrets:
        _, secret_hits = scan_for_secrets(root)
        standing, _ = _sort_findings(root, secret_hits, _accepted_files(root).__contains__)
        errors.extend(_scan_problems(standing))

    for m_chk in (NEVER_TRAIN_MARKER, EPHEMERAL_DISTILL_MARKER, SEALED_MARKER, "MANIFEST.json", "README.md"):
        mp_chk = root / m_chk
        if mp_chk.is_symlink():
            errors.append(f"Symlink marker/metadata not permitted: {m_chk}")

    has_man = (root / "MANIFEST.json").is_file() and not (root / "MANIFEST.json").is_symlink()
    has_shard = (root / "shard_manifest.json").is_file() and not (root / "shard_manifest.json").is_symlink()
    is_sealed = (root / SEALED_MARKER).is_file() and not (root / SEALED_MARKER).is_symlink()
    is_ephem = (root / EPHEMERAL_DISTILL_MARKER).is_file() and not (root / EPHEMERAL_DISTILL_MARKER).is_symlink()
    never_tr = (root / NEVER_TRAIN_MARKER).exists() or (root / NEVER_TRAIN_MARKER).is_symlink()
    held_out = False
    md_lifecycle = ""
    thinking_meta: dict[str, Any] = {}
    distill_meta: dict[str, Any] = {}

    if has_man:
        try:
            doc = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
            entry = doc.get("registry_entry", doc) if isinstance(doc, Mapping) else {}
            if isinstance(entry, Mapping):
                tag_val = str(entry.get("drive_tag") or "").strip().upper()
                never_tr = (
                    never_tr
                    or bool(entry.get("never_train"))
                    or bool(entry.get("held_out"))
                    or str(entry.get("kind") or "") in ("eval", "evals")
                    or tag_val in ("NEVER-TRAIN", "NEVER TRAIN", "HELD-OUT / NEVER TRAIN")
                )
                held_out = bool(entry.get("held_out")) or str(entry.get("kind") or "") in ("eval", "evals")
                md = entry.get("metadata")
                if isinstance(md, Mapping):
                    md_lifecycle = str(md.get("lifecycle") or "")
                    thinking_meta = dict(md.get("thinking") or {})
                    distill_meta = dict(md.get("distillation") or {})
        except (OSError, ValueError) as exc:
            errors.append(f"Unreadable MANIFEST.json: {exc}")

    if not is_sealed and training_blocked(root) and not never_tr:
        never_tr = True
        errors.append("Asset sits under a training-blocked ancestor without root NEVER-TRAIN protection")

    is_temp_meta = bool(distill_meta.get("is_temp_distillation")) or md_lifecycle == "ephemeral_distill"
    if (never_tr or held_out) and (is_ephem or is_temp_meta):
        errors.append("Conflicting NEVER-TRAIN/held-out and EPHEMERAL-DISTILL restrictions")
    if is_ephem and has_man and md_lifecycle and md_lifecycle != "ephemeral_distill":
        errors.append(f"EPHEMERAL-DISTILL.txt conflicts with metadata.lifecycle='{md_lifecycle}'")
    if not is_ephem and is_temp_meta:
        errors.append("ephemeral_distill metadata present without EPHEMERAL-DISTILL.txt marker")

    if md_lifecycle:
        expected_lc = (
            "held_out_eval"
            if held_out
            else ("protected_never_train" if never_tr else ("ephemeral_distill" if is_ephem else "trainable_dataset"))
        )
        if md_lifecycle != expected_lc:
            errors.append(f"Inconsistent metadata.lifecycle='{md_lifecycle}' (expected '{expected_lc}')")

    readme_p = root / "README.md"
    if readme_p.is_file() and not readme_p.is_symlink():
        try:
            r_tags = dict(_README_TAG_RE.findall(readme_p.read_text(encoding="utf-8")))
            exp_drive_tag = "NEVER-TRAIN" if never_tr else ("EPHEMERAL-DISTILL" if is_ephem else "TRAINABLE")
            exp_lc = (
                "held_out_eval"
                if held_out
                else ("protected_never_train" if never_tr else ("ephemeral_distill" if is_ephem else "trainable_dataset"))
            )
            for t_name, exp_val in (
                ("Drive Tag", exp_drive_tag),
                ("Lifecycle", exp_lc),
                ("Held-Out Eval", str(held_out).lower()),
                ("Never Train", str(never_tr).lower()),
                ("Ephemeral Distillation", str(is_ephem).lower()),
            ):
                if t_name in r_tags and r_tags[t_name] != exp_val:
                    errors.append(f"README.md '{t_name}' is '{r_tags[t_name]}' (expected '{exp_val}')")
        except OSError as exc:
            errors.append(f"Unreadable README.md: {exc}")

    if is_sealed:
        if not has_man:
            errors.append("Sealed stub missing MANIFEST.json")
        else:
            try:
                seal_doc = json.loads((root / SEALED_MARKER).read_text(encoding="utf-8"))
                exp_sha = str(seal_doc.get("manifest_sha256") or "")
                if not exp_sha or sha256_file(root / "MANIFEST.json") != exp_sha:
                    errors.append("Sealed stub MANIFEST.json SHA-256 does not match SEALED_ON_DRIVE.txt")
                if not str(seal_doc.get("remote_uri") or ""):
                    errors.append("SEALED_ON_DRIVE.txt missing remote_uri")
                if not ((root / METADATA_STUB_ZST).is_file() or (root / METADATA_STUB_GZ).is_file()):
                    errors.append("Sealed stub missing compressed METADATA.tar.zst / METADATA.tar.gz archive")
                if (never_tr or held_out) and not (root / NEVER_TRAIN_MARKER).is_file():
                    errors.append("Protected sealed stub missing NEVER-TRAIN.txt")
            except (OSError, ValueError) as exc:
                errors.append(f"Invalid SEALED_ON_DRIVE.txt: {exc}")
        status = "sealed_stub" if not errors else "corrupt_sealed_stub"
    else:
        if not has_man and not has_shard:
            errors.append("Neither MANIFEST.json nor shard_manifest.json present")
        if has_man:
            ok_m, m_errs = verify_sha256_manifest(root)
            if not ok_m:
                errors.extend(m_errs)
        if has_shard:
            ok_s, s_errs = verify_topk_shard_dir(root, require_hashes=require_shard_hashes)
            if not ok_s:
                errors.extend(s_errs)
        if not errors:
            try:
                if not thinking_meta and not distill_meta:
                    insp = _inspect_asset_content(root, trainable=not never_tr)
                    thinking_meta = insp.thinking
                    distill_meta = insp.distillation
                    if not never_tr and insp.row_level_blocked_rows:
                        errors.append("Trainable asset contains held_out/never_train records")
                elif not never_tr:
                    # Older manifests may predate support for these filenames or split labels.
                    _check_training_rows(root)
            except (OSError, ValueError) as exc:
                errors.append(f"Row verification failed: {exc}")
        status = "verified" if not errors else "verification_failed"

    return AssetVerificationReceipt(
        passed=(len(errors) == 0),
        status=status,
        asset_dir=str(root),
        errors=errors,
        secret_findings=secret_hits,
        has_manifest=has_man,
        has_shard_manifest=has_shard,
        never_train=never_tr,
        held_out=held_out,
        ephemeral_distill=is_ephem,
        sealed_on_drive=is_sealed,
        thinking=thinking_meta,
        distillation=distill_meta,
    )


def _find_enclosing_manifest_dir(path: Path) -> Path | None:
    cur = path if path.is_dir() else path.parent
    for cand in (cur.absolute(), cur.resolve()):
        for parent in (cand, *cand.parents):
            if (parent / "MANIFEST.json").is_file():
                return parent
    return None


def assert_trainable_input(
    path: str | Path,
    *,
    verify_hashes: bool = True,
    expected_source_sha256: str | None = None,
) -> None:
    """Hard pre-training guard: blocks NEVER-TRAIN, SEALED_ON_DRIVE stubs, row-level held-out leaks, and corrupt SHA manifests."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Training input does not exist: {p}")
    if training_blocked(p):
        raise PermissionError(
            f"Training blocked on '{p}': protected dataset (NEVER-TRAIN, held_out/never_train manifest, or SEALED_ON_DRIVE stub)."
        )

    if verify_hashes:
        man_root = _find_enclosing_manifest_dir(p)
        if man_root is not None:
            ok_m, m_errs = verify_sha256_manifest(man_root)
            if not ok_m:
                raise ValueError(f"SHA-256 MANIFEST verification failed for '{man_root}': {'; '.join(m_errs[:5])}")
        if p.is_dir() and (p / "shard_manifest.json").is_file():
            sm_doc = json.loads((p / "shard_manifest.json").read_text(encoding="utf-8"))
            has_stamped = bool(sm_doc.get("sha256_stamped")) or any(
                "sha256" in b for b in sm_doc.get("batches", []) if isinstance(b, Mapping)
            )
            ok_s, s_errs = verify_topk_shard_dir(
                p,
                require_hashes=has_stamped,
                expected_source_sha256=expected_source_sha256,
            )
            if not ok_s:
                raise ValueError(f"Top-K shard verification failed for '{p}': {'; '.join(s_errs[:5])}")

    _check_training_rows(p)


def _is_local_archive_root(remote_root: str) -> bool:
    s = remote_root.strip()
    if s.startswith(("file://", "/", "./", "../", "~")):
        return True
    return ":" not in s


def _absolute_archive_root(remote_root: str) -> str:
    """The stub outlives the working directory, so a relative local archive root is recorded as an absolute path."""
    scheme = "file://" if remote_root.startswith("file://") else ""
    path = Path(remote_root[len(scheme) :]).expanduser()
    return scheme + str(path if path.is_absolute() else path.resolve())


def _resolve_local_archive_path(remote_uri: str) -> Path:
    if remote_uri.startswith("file://"):
        return Path(remote_uri[len("file://") :]).expanduser().resolve()
    return Path(remote_uri).expanduser().resolve()


def _write_compressed_metadata_stub(asset_dir: Path, keep_files: Sequence[str], out_dir: Path) -> str:
    """Archive `keep_files` into `out_dir` under a name that no file of the asset has."""
    raw_tar = io.BytesIO()
    with tarfile.open(fileobj=raw_tar, mode="w") as tf:
        for rel in keep_files:
            fp = asset_dir / rel
            if fp.is_file():
                tf.add(fp, arcname=rel)
    tar_bytes = raw_tar.getvalue()

    zstd_bin = shutil.which("zstd")
    if zstd_bin is not None and not (asset_dir / METADATA_STUB_ZST).exists():
        zst_p = out_dir / METADATA_STUB_ZST
        proc = subprocess.run(
            [zstd_bin, "-q", "-f", "-19", "-o", str(zst_p)],
            input=tar_bytes,
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and zst_p.is_file():
            return METADATA_STUB_ZST

    if (asset_dir / METADATA_STUB_GZ).exists():
        raise ValueError(f"The payload of '{asset_dir}' has a file named {METADATA_STUB_GZ}, which the sealed stub needs")
    gz_p = out_dir / METADATA_STUB_GZ
    with tarfile.open(gz_p, mode="w:gz") as tf_gz:
        for rel in keep_files:
            fp = asset_dir / rel
            if fp.is_file():
                tf_gz.add(fp, arcname=rel)
    return METADATA_STUB_GZ


def _file_states(root: Path) -> dict[str, tuple[int, int]]:
    files = (Path(base) / name for base, _, names in os.walk(root) for name in names)
    return {fp.relative_to(root).as_posix(): ((st := fp.lstat()).st_size, st.st_mtime_ns) for fp in files}


def _sync(path: Path, drive: bool = False) -> None:
    """fsync a file or a directory. `drive` also empties the cache of the drive, which macOS leaves out of fsync."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        if drive and sys.platform == "darwin":
            import fcntl

            with contextlib.suppress(OSError):  # not every file system has it
                fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
    except OSError as exc:  # some network file systems have no fsync for a directory
        if exc.errno not in (errno.EINVAL, errno.ENOTSUP) or not path.is_dir():
            raise
    finally:
        os.close(fd)


def _sync_tree(root: Path) -> None:
    """Put every file under `root` and its name on disk, so that a power cut after this cannot take one."""
    for base, _, names in os.walk(root):
        for path in (*(Path(base) / name for name in names), Path(base)):
            _sync(path)
    for above in root.parents:
        if not os.access(above, os.W_OK):  # no seal has made a directory in there
            break
        if os.access(above, os.R_OK):
            _sync(above)
        else:  # a directory that cannot be listed cannot be opened for an fsync either
            os.sync()
    _sync(root, drive=True)


def _stage_for(root: Path, use: str) -> Path:
    """A new directory whose files can be renamed into `root`.

    It is beside `root`, so that a stopped run leaves nothing in the asset, or inside when `root` is a volume of its own
    or its parent is read-only.
    """
    beside = os.access(root.parent, os.W_OK | os.X_OK) and not root.is_mount()
    return Path(tempfile.mkdtemp(prefix=f".{root.name}.{use}-", dir=root.parent if beside else root))


def _purge_to_stub(root: Path, seal_doc: Mapping[str, Any], archived: Mapping[str, tuple[int, int]]) -> dict[str, Any]:
    """Swap the payload of a sealed asset for a stub, and return what SEALED_ON_DRIVE.txt says in the end.

    Only that marker records where the payload is, so it goes in before the first file goes out, with its totals still
    open. New files are staged and renamed into it. Whatever stops the purge, the directory is then either the whole
    asset or a stub that `restore_sealed_asset` accepts.

    `archived` is what `_file_states` found before the asset was verified and copied. A file that came in or changed
    since then has no copy, so it stops the purge.
    """
    root = root.resolve()
    changed = sorted({name for name, _ in _file_states(root).items() ^ archived.items()})
    if changed:
        raise RuntimeError(
            f"'{root}' changed while it was being sealed, and nothing was purged: {', '.join(changed[:5])}. "
            f"'{seal_doc['remote_uri']}' holds what was there before"
        )
    keep = [n for n in ("MANIFEST.json", "README.md", NEVER_TRAIN_MARKER, EPHEMERAL_DISTILL_MARKER) if (root / n).is_file()]
    payload: list[Path] = []
    for base, _, names in os.walk(root):
        if not os.access(base, os.W_OK | os.X_OK):
            raise PermissionError(f"Cannot purge '{root}': no permission to delete from '{base}'")
        payload += [fp for name in names if (fp := Path(base) / name).relative_to(root).as_posix() not in keep]
    stage = _stage_for(root, "seal")

    def publish(doc: dict[str, Any]) -> dict[str, Any]:
        with (stage / SEALED_MARKER).open("w", encoding="utf-8") as stream:
            stream.write(json.dumps(doc, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stage / SEALED_MARKER, root / SEALED_MARKER)
        _sync(root, drive=True)
        return doc

    try:
        archive = _write_compressed_metadata_stub(root, keep, stage)
        doc = {**seal_doc, "purged_files": None, "reclaimed_bytes": None, "metadata_archive": archive}
        reclaimed = 0
        try:
            publish(doc)
            os.replace(stage / archive, root / archive)
            for fp in payload:
                size = fp.stat().st_size
                fp.unlink()
                reclaimed += size
        except BaseException:
            if all(fp.is_file() for fp in payload):  # nothing is gone, so the asset goes back to what it was
                (root / archive).unlink(missing_ok=True)
                (root / SEALED_MARKER).unlink(missing_ok=True)
            raise
        for base, _, _ in os.walk(root, topdown=False):
            if Path(base) not in (root, stage) and not any(Path(base).iterdir()):
                Path(base).rmdir()
        return publish({**doc, "purged_files": len(payload), "reclaimed_bytes": reclaimed})
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _run_remote_cmd(cmd: list[str], *, low_priority: bool) -> subprocess.CompletedProcess[str]:
    full_cmd = list(cmd)
    if low_priority and shutil.which("systemd-run") is not None:
        full_cmd = [
            "systemd-run",
            "--user",
            "--scope",
            "-p",
            "CPUWeight=20",
            "-p",
            "IOWeight=20",
            "-p",
            "MemoryMax=4G",
            "--",
            *full_cmd,
        ]
    return subprocess.run(full_cmd, capture_output=True, text=True, check=False)


def seal_asset(
    asset_dir: str | Path,
    remote_root: str = "drive:ml-library",
    *,
    purge_local_payload: bool = False,
    allow_ephemeral: bool = False,
    overwrite_remote: bool = False,
    low_priority: bool = False,
    rclone_bin: str = "rclone",
    dry_run: bool = False,
) -> SealReceipt:
    """Verify SHA-256s + zero secrets, copy to `<remote_root>/<kind>/<id>/<version>/`, run one-way check, and optionally purge local bulky files into a `SEALED_ON_DRIVE.txt` stub.

    A published version is immutable: the seal stops when the remote holds another revision of it or cannot be listed.
    `overwrite_remote` replaces that revision and deletes the remote files the asset no longer has. A purge needs the asset
    to be what was copied: a file that changed in the meantime stops it.
    """
    root = Path(asset_dir)
    if (root / SEALED_MARKER).exists():
        raise ValueError(f"Asset '{root}' is already a sealed stub")
    if (root / EPHEMERAL_DISTILL_MARKER).exists() and not allow_ephemeral:
        raise ValueError(
            f"Refusing to seal temporary distillation asset '{root}' to permanent storage; clean after use or pass allow_ephemeral=True."
        )

    archived = _file_states(root)
    ver = verify_asset(root, check_secrets=True)
    if not ver.passed or not ver.has_manifest:
        reasons = "; ".join(ver.errors) if ver.errors else "MANIFEST.json is required before sealing"
        raise ValueError(f"Pre-seal verification failed for '{root}': {reasons}")

    man_path = root / "MANIFEST.json"
    man_sha = sha256_file(man_path)
    doc = json.loads(man_path.read_text(encoding="utf-8"))
    entry = doc.get("registry_entry", doc)
    c_kind = canonical_kind(str(entry["kind"]))
    if ver.held_out and c_kind in _TRAINABLE_KINDS:
        raise ValueError(
            f"Held-out asset '{root}' is recorded with kind '{c_kind}' and would be filed among data to train on; mark it again with kind 'evals'"
        )
    asset_id = str(entry["id"]).strip()
    version = str(entry.get("version") or "v1").strip()
    if not asset_id or not version or not {"", ".", ".."}.isdisjoint(f"{asset_id}/{version}".split("/")):
        # overwrite_remote empties the target, which must not be the folder of other versions or assets.
        raise ValueError(f"'{c_kind}/{asset_id}/{version}' names no directory of its own; mark '{root}' with a plain id and version")
    remote_root = remote_root.strip()
    if not remote_root:
        raise ValueError("remote_root is empty; name an rclone remote or a local archive directory")
    if _is_local_archive_root(remote_root):
        remote_root = _absolute_archive_root(remote_root)
    remote_uri = f"{remote_root.rstrip('/')}/{c_kind}/{asset_id}/{version}"

    if dry_run:
        keep_set = {"MANIFEST.json", "README.md", NEVER_TRAIN_MARKER, EPHEMERAL_DISTILL_MARKER}
        est_bytes = sum(
            p.stat().st_size
            for base, _, names in os.walk(root)
            for name in names
            if (p := Path(base) / name).is_file() and p.relative_to(root).as_posix() not in keep_set
        )
        return SealReceipt(
            asset_dir=str(root),
            remote_uri=remote_uri,
            manifest_sha256=man_sha,
            verified_remote=False,
            purged_local_payload=False,
            reclaimed_bytes=(est_bytes if purge_local_payload else 0),
            purged_files=0,
            metadata_archive=None,
            dry_run=True,
        )

    if _is_local_archive_root(remote_root):
        dest_dir = _resolve_local_archive_path(remote_uri)
        if dest_dir.is_symlink() or (dest_dir.exists() and not dest_dir.is_dir()):
            raise ValueError(f"Invalid archive destination '{dest_dir}'")
        has_existing = dest_dir.exists() and any(dest_dir.iterdir())
        if has_existing and not overwrite_remote:
            rem_man = dest_dir / "MANIFEST.json"
            rem_ok = (
                rem_man.is_file()
                and not rem_man.is_symlink()
                and sha256_file(rem_man) == man_sha
                and verify_asset(dest_dir, check_secrets=False).passed
            )
            if not rem_ok:
                raise ValueError(
                    f"Immutable archive target '{dest_dir}' already exists with conflicting or extra files; bump version or pass overwrite_remote=True"
                )
        else:
            dest_dir.parent.mkdir(parents=True, exist_ok=True)
            stage_dest = Path(tempfile.mkdtemp(prefix=f".{dest_dir.name}.seal-", dir=str(dest_dir.parent)))
            try:
                shutil.rmtree(stage_dest)
                shutil.copytree(root, stage_dest)
                ok_rem, rem_errs = verify_sha256_manifest(stage_dest)
                if not ok_rem:
                    raise RuntimeError(
                        f"One-way verification failed on archive target '{dest_dir}': {'; '.join(rem_errs)}"
                    )
                if dest_dir.exists():
                    shutil.rmtree(dest_dir)
                os.replace(stage_dest, dest_dir)
            finally:
                if stage_dest.exists():
                    shutil.rmtree(stage_dest, ignore_errors=True)
    else:
        if not overwrite_remote:
            ls_res = _run_remote_cmd(
                [rclone_bin, "lsf", "--files-only", "--recursive", remote_uri],
                low_priority=low_priority,
            )
            # rclone exits with 3 when the directory does not exist. Any other failure leaves open what is there.
            if ls_res.returncode not in (0, 3):
                raise RuntimeError(
                    f"rclone lsf failed (exit {ls_res.returncode}), so '{remote_uri}' may hold this version already; nothing was copied: {ls_res.stderr.strip()}"
                )
            if ls_res.stdout.strip():
                with tempfile.TemporaryDirectory() as td:
                    rem_man_tmp = Path(td) / "MANIFEST.json"
                    cp_m = _run_remote_cmd(
                        [rclone_bin, "copyto", f"{remote_uri}/MANIFEST.json", str(rem_man_tmp)],
                        low_priority=low_priority,
                    )
                    if cp_m.returncode != 0 or not rem_man_tmp.is_file() or sha256_file(rem_man_tmp) != man_sha:
                        raise ValueError(
                            f"Immutable remote target '{remote_uri}' already holds a different or missing MANIFEST.json; bump version or pass overwrite_remote=True"
                        )
                bi_pre = _run_remote_cmd([rclone_bin, "check", str(root), remote_uri], low_priority=low_priority)
                if bi_pre.returncode != 0:
                    raise ValueError(
                        f"Immutable remote target '{remote_uri}' already holds conflicting or extra files; bump version or pass overwrite_remote=True"
                    )

        # copy never deletes, so an overwrite has to sync or it keeps the files that the new revision dropped.
        verb = "sync" if overwrite_remote else "copy"
        cp_res = _run_remote_cmd([rclone_bin, verb, str(root), remote_uri], low_priority=low_priority)
        if cp_res.returncode != 0:
            raise RuntimeError(f"rclone {verb} failed (exit {cp_res.returncode}): {cp_res.stderr.strip()}")
        chk_res = _run_remote_cmd([rclone_bin, "check", "--one-way", str(root), remote_uri], low_priority=low_priority)
        if chk_res.returncode != 0:
            raise RuntimeError(
                f"rclone check --one-way failed (exit {chk_res.returncode}); aborting local purge: {chk_res.stderr.strip()}"
            )
        bi_res = _run_remote_cmd([rclone_bin, "check", str(root), remote_uri], low_priority=low_priority)
        if bi_res.returncode != 0:
            raise RuntimeError(
                f"Bidirectional rclone check detected extra or mismatched remote files at '{remote_uri}' (exit {bi_res.returncode}); aborting local purge: {bi_res.stderr.strip()}"
            )

    stub: dict[str, Any] = {}
    if purge_local_payload:
        if _is_local_archive_root(remote_root):
            _sync_tree(dest_dir)  # also when an earlier run made the copy: from here on it is the only one
        stub = _purge_to_stub(
            root,
            {
                "status": "SEALED_ON_DRIVE",
                "id": asset_id,
                "kind": c_kind,
                "version": version,
                "remote_uri": remote_uri,
                "manifest_sha256": man_sha,
                "verified_one_way": True,
                "sealed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            archived,
        )

    return SealReceipt(
        asset_dir=str(root),
        remote_uri=remote_uri,
        manifest_sha256=man_sha,
        verified_remote=True,
        purged_local_payload=purge_local_payload,
        reclaimed_bytes=stub.get("reclaimed_bytes", 0),
        purged_files=stub.get("purged_files", 0),
        metadata_archive=stub.get("metadata_archive"),
        dry_run=False,
    )


def _refuse_to_lose(root: Path, names: Iterable[str]) -> None:
    if lost := sorted(names):
        raise ValueError(
            f"'{root}' has files that came in or changed after it was sealed: {', '.join(lost[:5])}. The archive does not "
            "have them, so move them out before the restore"
        )


def restore_sealed_asset(
    asset_dir: str | Path,
    *,
    remote_override: str = "",
    rclone_bin: str = "rclone",
) -> AssetVerificationReceipt:
    """Fetch the payload, verify the pinned `manifest_sha256` and every byte, then move it into the stub's directory.

    The marker that says where the payload is goes out last. Whatever stops the restore, the directory is then either a
    stub that can be restored again or the whole asset. A file that the archive does not have as it is stops it.
    """
    root = Path(asset_dir).resolve()
    seal_p = root / SEALED_MARKER
    if seal_p.is_symlink() or not seal_p.is_file():
        raise ValueError(f"No regular {SEALED_MARKER} found in '{root}'")
    man_p = root / "MANIFEST.json"
    if man_p.is_symlink() or not man_p.is_file():
        raise ValueError(f"Missing regular MANIFEST.json in sealed stub '{root}'")

    seal_doc = json.loads(seal_p.read_text(encoding="utf-8"))
    exp_sha = str(seal_doc.get("manifest_sha256") or "")
    if not exp_sha or sha256_file(man_p) != exp_sha:
        raise RuntimeError("Local MANIFEST.json SHA-256 does not match SEALED_ON_DRIVE.txt; refusing untrusted restore")

    remote_uri = remote_override.strip() or str(seal_doc.get("remote_uri") or "").strip()
    if not remote_uri:
        raise ValueError("No remote_uri specified in SEALED_ON_DRIVE.txt")

    archive = seal_doc.get("metadata_archive")
    own = {SEALED_MARKER, "MANIFEST.json", *([archive] if archive else _STUB_ARCHIVES)}
    present = {
        (path := Path(base) / name).relative_to(root).as_posix(): path
        for base, dirs, names in os.walk(root)
        for name in (*names, *(d for d in dirs if (Path(base) / d).is_symlink()))
    }
    man = json.loads(man_p.read_text(encoding="utf-8"))
    if "files" in man:  # This layout lists every file, so what is new here shows before anything is fetched.
        _refuse_to_lose(root, present.keys() - own - {str(rec["path"]) for rec in man["files"]})

    stage_dir = _stage_for(root, "restore")
    try:
        if _is_local_archive_root(remote_uri):
            src_dir = _resolve_local_archive_path(remote_uri)
            if not src_dir.is_dir() or src_dir.is_symlink():
                raise FileNotFoundError(f"Archive directory does not exist or is a symlink: {src_dir}")
            for base, dirs, names in os.walk(src_dir):
                for d_name in dirs:
                    if (Path(base) / d_name).is_symlink():
                        raise RuntimeError(f"Linked directory in remote archive: {d_name}")
                for name in names:
                    sp = Path(base) / name
                    if sp.is_symlink() or not sp.is_file():
                        raise RuntimeError(f"Non-regular file in remote archive: {name}")
                    rel = sp.relative_to(src_dir)
                    dp = stage_dir / rel
                    dp.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(sp, dp)
        else:
            cp_res = subprocess.run(
                [rclone_bin, "copy", remote_uri, str(stage_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            if cp_res.returncode != 0:
                raise RuntimeError(f"rclone copy restore failed (exit {cp_res.returncode}): {cp_res.stderr.strip()}")

        if (stage_dir / SEALED_MARKER).exists() or (stage_dir / SEALED_MARKER).is_symlink():
            raise RuntimeError("Remote archive contains a sealed stub rather than the full payload")
        staged_man = stage_dir / "MANIFEST.json"
        if staged_man.is_symlink() or not staged_man.is_file():
            raise RuntimeError("Retrieved payload is missing regular MANIFEST.json")
        if sha256_file(staged_man) != exp_sha:
            raise RuntimeError(
                "Retrieved MANIFEST.json SHA-256 does not match pinned SEALED_ON_DRIVE.txt manifest_sha256"
            )

        intact, errors = verify_sha256_manifest(stage_dir)
        if not intact:
            raise RuntimeError(f"Restored payload failed SHA-256 verification: {'; '.join(errors)}")

        payload = list(_file_states(stage_dir))
        _refuse_to_lose(
            root,
            (
                rel
                for rel, path in present.items()
                if rel not in own
                and (path.is_symlink() or rel not in payload or not filecmp.cmp(path, stage_dir / rel, shallow=False))
            ),
        )
        for rel in payload:
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            os.replace(stage_dir / rel, root / rel)
        for name in own.difference(payload) - {SEALED_MARKER}:
            (root / name).unlink(missing_ok=True)
        seal_p.unlink()
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    return verify_asset(root, check_secrets=False)


def _claim_from_above(path: Path) -> str:
    """Why the files below `path` belong to an asset further up, which stops verifying when they change. Empty if none."""
    for holder in path.parents:
        man_p = holder / "MANIFEST.json"
        if not man_p.is_file():
            continue
        try:
            doc = json.loads(man_p.read_text(encoding="utf-8"))
            if {"registry_entry", "manifest", "files"}.isdisjoint(doc):
                continue  # the manifest of something else, like a web app
            library = "registry_entry" in doc
            base = holder / "data" if library else holder
            if path.is_relative_to(base):
                prefix = "" if path == base else f"{path.relative_to(base).as_posix()}/"
                files = doc["manifest"]["files"] if library else doc["files"]
                if any(str(rec["path"]).startswith(prefix) for rec in files):
                    return f"'{man_p}' lists these files, so they belong to that asset"
        except (AttributeError, KeyError, TypeError, ValueError, OSError):
            return f"'{man_p}' cannot be read as an asset manifest, and it may list these files"
    return ""


def _ephemeral_marker(root: Path) -> dict[str, Any]:
    """What EPHEMERAL-DISTILL.txt records. Empty for a plain note, which declares the asset just as well."""
    try:
        return dict(json.loads((root / EPHEMERAL_DISTILL_MARKER).read_text(encoding="utf-8")))
    except (TypeError, ValueError):
        return {}


def why_not_ephemeral(asset_dir: str | Path) -> str:
    """Why a run must not mark a directory consumed and a clean must not purge it. Empty for a temporary asset of its own.

    EPHEMERAL-DISTILL.txt does not decide alone. A MANIFEST.json beside it that records another lifecycle wins, and so
    does one above it that lists these files.
    """
    root = Path(asset_dir).resolve()
    if (root / SEALED_MARKER).exists():
        return "it is a sealed stub"
    if claim := _claim_from_above(root):
        return claim
    declare = f"if it is temporary, declare that with `myron data mark '{root}' --id ID --kind datasets --ephemeral-distill`"
    marker, man_p = root / EPHEMERAL_DISTILL_MARKER, root / "MANIFEST.json"
    try:
        if man_p.is_file():
            entry = json.loads(man_p.read_text(encoding="utf-8"))
            if "registry_entry" in entry:
                return "its MANIFEST.json belongs to a version of the training library"
            lifecycle = (entry.get("metadata") or {}).get("lifecycle") or "ephemeral_distill"
            if lifecycle != "ephemeral_distill":
                return f"its MANIFEST.json records the lifecycle '{lifecycle}'; {declare}"
        if marker.is_symlink() or not marker.is_file():
            return f"it has no {EPHEMERAL_DISTILL_MARKER}; {declare}"
        doc = _ephemeral_marker(root)
        if "auto_purge_after_use" in doc and "logit_softcap" not in doc:
            # Runs used to mark whatever shards they had read. A capture and `data mark` always record the softcap.
            return f"its {EPHEMERAL_DISTILL_MARKER} was written by a run of an older version; {declare}"
    except (AttributeError, TypeError, ValueError, OSError) as exc:
        return f"its marker or MANIFEST.json cannot be read: {exc}"
    return ""


def ephemeral_payload_sha256(asset_dir: str | Path) -> str:
    """Digest of the data in an ephemeral asset: file names, hashes and sizes.

    Consumption is recorded against it. Marking or stamping the same files again keeps it. Other data under the same
    names changes it, also while its writer has not replaced the manifest yet. Files a purge has already deleted count
    as the manifest lists them, so a purge cut short can go on. Empty when the directory is no ephemeral asset, when no
    manifest says what it holds, and when it has a batch the manifest does not list, which means one is being written.
    """
    root = Path(asset_dir)
    shard_man, man = root / "shard_manifest.json", root / "MANIFEST.json"
    listing = shard_man if shard_man.is_file() else man
    if not listing.is_file() or why_not_ephemeral(root):
        return ""
    payload = []
    try:
        listed_ns = listing.stat().st_mtime_ns
        doc = json.loads(listing.read_text(encoding="utf-8"))
        if listing == shard_man:
            records = [
                (str(rec[name]), rec.get(sha), rec.get(size))
                for rec in doc["batches"]
                for name, sha, size in (("file", "sha256", "bytes"), ("meta_file", "meta_sha256", "meta_bytes"))
            ]
            if {p.name for p in root.iterdir() if _SHARD_FILE_RE.fullmatch(p.name)} - {rec[0] for rec in records}:
                return ""
        else:
            # A shard_manifest.json that is listed but gone stays in: without it these are no longer the shards a run read.
            skip = _GOVERNANCE_ROOT_MARKERS - {shard_man.name}
            records = [(rec["path"], rec["sha256"], rec["bytes"]) for rec in doc["files"] if rec["path"] not in skip]
        for name, sha, size in records:
            fp = root / name
            if fp.is_file():
                stat = fp.stat()
                size = stat.st_size
                if max(stat.st_mtime_ns, stat.st_ctime_ns) > listed_ns:  # ctime, as a copy can bring an old mtime along
                    sha = None  # written after the manifest, whose hash may be that of an earlier file
            payload.append((name, sha or sha256_file(fp), size))
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        return ""
    return hashlib.sha256(json.dumps(sorted(payload)).encode("utf-8")).hexdigest()


def _consumed_runs(root: Path) -> list[dict[str, Any]]:
    """The runs recorded in the marker that consumed the data now in `root`, not data that was there before it."""
    try:
        runs = _ephemeral_marker(root).get("consumed_by_runs")
        payload = ephemeral_payload_sha256(root) if runs else ""
        return [run for run in runs if run.get("payload_sha256") == payload] if payload else []
    except (AttributeError, TypeError, OSError):
        return []  # an unreadable record proves nothing


def mark_distill_consumed(
    shard_dir: str | Path,
    *,
    run_id: str,
    metrics_summary: Mapping[str, Any] | None = None,
    payload_sha256: str | None = None,
) -> dict[str, Any]:
    """Record that a completed training run consumed an ephemeral asset, which lets a clean purge it.

    `payload_sha256` is what `ephemeral_payload_sha256` returned when the run loaded the shards, in case others have
    taken their place since. Without it the run counts as having read what is in the directory now.

    Returns the updated marker, or {} when there is nothing to record: the shards the run read are gone, or they are not
    a temporary asset of their own (see `why_not_ephemeral`). Training on a permanent dataset does not make it
    disposable.
    """
    root = Path(shard_dir)
    ephem_p = root / EPHEMERAL_DISTILL_MARKER
    if not ephem_p.is_file() and not (root / "shard_manifest.json").is_file():
        raise ValueError(f"'{root}' is neither marked {EPHEMERAL_DISTILL_MARKER} nor a Top-K shard directory")
    payload = ephemeral_payload_sha256(root)
    if not payload or (payload_sha256 and payload_sha256 != payload):
        return {}

    doc = _ephemeral_marker(root) or {"marker": "EPHEMERAL-DISTILL", "id": root.name}
    consumed = list(doc.get("consumed_by_runs") or [])
    consumed.append(
        {
            "run_id": run_id,
            "consumed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "metrics": dict(metrics_summary or {}),
            "payload_sha256": payload,
        }
    )
    doc["consumed_by_runs"] = consumed
    ephem_p.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    man_p = root / "MANIFEST.json"
    if man_p.is_file():
        man_doc = json.loads(man_p.read_text(encoding="utf-8"))
        md = dict(man_doc.get("metadata") or {})
        dist_md = dict(md.get("distillation") or {})
        dist_md["consumed_by_runs"] = consumed
        md["distillation"] = dist_md
        if (root / "shard_manifest.json").is_file():
            build_sha256_manifest(
                asset_dir=root,
                asset_id=str(man_doc["id"]),
                kind=str(man_doc["kind"]),
                version=str(man_doc.get("version") or "v1"),
                held_out=bool(man_doc.get("held_out")),
                metadata=md,
            )
        else:
            # Here MANIFEST.json is the only list of what a purge may delete. A rebuild would add whatever has arrived
            # in the directory since it was marked, so only the marker's own entry is brought up to date.
            size = ephem_p.stat().st_size
            for rec in man_doc["files"]:
                if rec["path"] == EPHEMERAL_DISTILL_MARKER:
                    man_doc["total_bytes"] += size - rec["bytes"]
                    rec.update(bytes=size, sha256=sha256_file(ephem_p))
            man_p.write_text(json.dumps({**man_doc, "metadata": md}, indent=2) + "\n", encoding="utf-8")
    return doc


def _files_of_this_asset(root: Path) -> Iterator[Path]:
    """Every file below `root`, except in directories that are assets of their own."""
    for base, dirs, names in os.walk(root):
        here = Path(base)
        if here != root and not _ASSET_MARKERS.isdisjoint((*dirs, *names)):
            dirs[:] = []
            continue
        yield from (here / name for name in names)


def _ephemeral_files(root: Path) -> list[Path]:
    """The files that make up an ephemeral asset, the manifest that identifies them last so that a purge can be resumed.

    They are the ones its own manifest lists and, among shards, the batches of a capture that never got to write one.
    Anything else below the marker (a run directory, a held-out asset, notes) is not part of the asset.
    """
    shard_man, man = root / "shard_manifest.json", root / "MANIFEST.json"
    found: list[Path] = []
    if shard_man.is_file() or not man.is_file():
        doc = json.loads(shard_man.read_text(encoding="utf-8")) if shard_man.is_file() else {}
        own = {str(rec[key]) for rec in doc.get("batches") or [] for key in ("file", "meta_file")}
        own |= {str(rec["file"]) for rec in doc.get("sidecar_files") or []}
        found = [p for p in root.iterdir() if p.name in own or _SHARD_FILE_RE.fullmatch(p.name)]
    else:
        own = {str(rec["path"]) for rec in json.loads(man.read_text(encoding="utf-8"))["files"]}
        found = [p for p in _files_of_this_asset(root) if p.relative_to(root).as_posix() in own]
    found = [p for p in found if p.parent != root or p.name not in _GOVERNANCE_ROOT_MARKERS]
    found += [*((root / "README.md", man) if man.is_file() else ()), shard_man]
    return [p for p in found if p.is_file() and not p.is_symlink()]


def _ephemeral_candidate(
    root: Path, *, now_s: float, clean_consumed: bool, max_age_hours: float | None
) -> CleanupCandidate | None:
    """What a purge of a directory with an EPHEMERAL-DISTILL marker would free, or None while its files have to stay."""
    try:
        files = [] if why_not_ephemeral(root) else _ephemeral_files(root)
        size = sum(fp.stat().st_size for fp in files)
        changed_s = max(fp.stat().st_mtime for fp in (root / EPHEMERAL_DISTILL_MARKER, *files))
    except (AttributeError, KeyError, TypeError, ValueError, OSError):
        return None  # its manifest does not say what belongs to it
    consumed = clean_consumed and bool(_consumed_runs(root))
    age_h = (now_s - changed_s) / 3600.0
    if not files or not (consumed or (max_age_hours is not None and age_h >= max_age_hours)):
        return None
    return CleanupCandidate(
        path=str(root),
        reason="consumed_ephemeral_distillation" if consumed else f"expired_ephemeral_distillation_{age_h:.1f}h",
        reclaimable_bytes=size,
        priority=1 if consumed else 3,
    )


def _purge_ephemeral(root: Path, reason: str) -> int:
    """Delete the files of an ephemeral asset, leave its marker with a receipt, and return the bytes this freed.

    The runs that consumed the files move into the receipt: whatever comes into the directory next is unused.
    """
    before = _dir_bytes(root)
    doc = _ephemeral_marker(root)
    deleted = 0
    for fp in _ephemeral_files(root):
        deleted += fp.stat().st_size
        fp.unlink()
        folder = fp.parent
        while folder != root and not any(folder.iterdir()):
            folder.rmdir()
            folder = folder.parent
    receipt = {
        "status": "PURGED_EPHEMERAL_DISTILL",
        "reason": reason,
        "purged_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reclaimed_bytes": deleted,
        "consumed_by_runs": doc.get("consumed_by_runs") or [],
    }
    (root / PURGE_RECEIPT).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if doc:
        text = json.dumps({**doc, "consumed_by_runs": []}, indent=2) + "\n"
        (root / EPHEMERAL_DISTILL_MARKER).write_text(text, encoding="utf-8")
    return max(0, before - _dir_bytes(root))


def _dir_bytes(path: Path) -> int:
    total = 0
    if path.is_file() and not path.is_symlink():
        return path.stat().st_size
    if not path.is_dir() or path.is_symlink():
        return 0
    for base, _, names in os.walk(path):
        for name in names:
            fp = Path(base) / name
            if fp.is_file() and not fp.is_symlink():
                total += fp.stat().st_size
    return total


def clean_workspace_storage(
    roots: Sequence[str | Path],
    *,
    ceiling_gib: float | None = None,
    clean_consumed_distill: bool = True,
    max_unconsumed_distill_age_hours: float | None = None,
    clean_intermediate_checkpoints: bool = False,
    dry_run: bool = True,
) -> StorageCleanupReceipt:
    """Enforce disk ceilings and clean consumed ephemeral distillation shards while strictly defending held-out evals and unsealed datasets.

    A purge deletes the files the ephemeral asset's own manifests list and nothing else below its marker. Shards count as
    consumed when a run recorded the digest of what is there now, so older records without one do not make them a candidate.
    A step_* checkpoint stays when it holds an asset or belongs to one. `protected_skipped` names what was kept.
    """
    root_paths = [Path(r).resolve() for r in roots]
    before_bytes = sum(_dir_bytes(r) for r in root_paths if r.exists())
    ceiling_bytes = int(ceiling_gib * (1024**3)) if ceiling_gib is not None else None

    candidates: list[CleanupCandidate] = []
    protected_skipped: list[str] = []
    visited: set[Path] = set()
    judge = functools.partial(
        _ephemeral_candidate,
        now_s=time.time(),
        clean_consumed=clean_consumed_distill,
        max_age_hours=max_unconsumed_distill_age_hours,
    )

    for r in root_paths:
        if not r.is_dir():
            continue
        for base, dirs, _ in os.walk(r, topdown=True):
            cur = Path(base)
            if cur in visited:
                continue
            visited.add(cur)

            if (cur / SEALED_MARKER).is_file():
                dirs[:] = []
                continue
            if (cur / NEVER_TRAIN_MARKER).exists() or training_blocked(cur):
                protected_skipped.append(str(cur))
                dirs[:] = []
                continue

            if (cur / EPHEMERAL_DISTILL_MARKER).is_file():
                # The walk goes on below the marker: a run or a held-out asset in there is judged on its own.
                ephemeral = judge(cur)
                if ephemeral is not None:
                    candidates.append(ephemeral)
                elif any(p.name not in (EPHEMERAL_DISTILL_MARKER, PURGE_RECEIPT) for p in _files_of_this_asset(cur)):
                    protected_skipped.append(str(cur))
                continue

            if clean_intermediate_checkpoints and (cur / "best").is_dir():
                for child in sorted(cur.iterdir()):
                    if child.is_dir() and not child.is_symlink() and re.fullmatch(r"step_\d+", child.name):
                        sz = _dir_bytes(child)
                        holds_asset = any(not _ASSET_MARKERS.isdisjoint((*sub, *names)) for _, sub, names in os.walk(child))
                        if holds_asset or _claim_from_above(child):
                            protected_skipped.append(str(child))
                        elif sz > 0:
                            candidates.append(
                                CleanupCandidate(
                                    path=str(child),
                                    reason="intermediate_step_checkpoint_with_best_present",
                                    reclaimable_bytes=sz,
                                    priority=2,
                                )
                            )

    candidates.sort(key=lambda c: (c.priority, -c.reclaimable_bytes, c.path))

    cleaned: list[CleanupCandidate] = []
    reclaimed = 0
    current_bytes = before_bytes
    for cand in candidates:
        if ceiling_bytes is not None and current_bytes <= ceiling_bytes:
            break
        c_path = Path(cand.path)
        if not dry_run:
            if cand.reason.startswith(("consumed_ephemeral_distillation", "expired_ephemeral_distillation")):
                if judge(c_path) is None:  # new shards have come in since the scan
                    protected_skipped.append(cand.path)
                    continue
                actual_freed = _purge_ephemeral(c_path, cand.reason)
            else:
                actual_freed = _dir_bytes(c_path)
                shutil.rmtree(c_path)
        else:
            actual_freed = cand.reclaimable_bytes

        reclaimed += actual_freed
        current_bytes = max(0, current_bytes - actual_freed)
        cleaned.append(dataclasses.replace(cand, reclaimable_bytes=actual_freed))

    return StorageCleanupReceipt(
        dry_run=dry_run,
        ceiling_bytes=ceiling_bytes,
        before_bytes=before_bytes,
        after_bytes=max(0, before_bytes - reclaimed),
        reclaimed_bytes=reclaimed,
        cleaned=cleaned,
        protected_skipped=sorted(set(protected_skipped)),
    )
