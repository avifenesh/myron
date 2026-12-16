"""Stream training JSONL against a held-out text index. No model backend is required."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from myron.contracts.leak_guard import (
    AuditReceipt,
    LeakageGuard,
    group_key,
    normalize_text,
    row_is_held_out,
    text_fields,
    word_shingles,
)
from myron.contracts.library_bridge import training_blocked


@dataclass
class _Item:
    group: str
    exact: set[str]
    semantic: list[str]
    outputs: list[str]
    explicit: bool
    raw_hex: str
    nonspeech: bool
    protected: bool


def _items(path: Path, audit_field: str | None) -> Iterator[_Item]:
    if path.suffix in {".gz", ".zst", ".xz", ".zip", ".bz2"}:
        raise ValueError("Audit requires readable, uncompressed JSONL")
    read = False
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, Mapping):
                raise ValueError(f"Invalid JSONL object at line {line_no}")
            prompts, outputs = text_fields(row)
            spec = row.get(audit_field) if audit_field else row.get("audit_text") or row.get("spec_text")
            spec = str(spec or "").strip()
            raw_hex = str(row.get("raw_hex") or row.get("gcc_ref_hex") or "").strip()
            exact = {normalize_text(v) for v in prompts + [spec]} - {""}
            if len(prompts) > 1:
                # Preserve the former concatenated exact comparison without crossing turns for n-grams.
                exact.add(normalize_text(" ".join(prompts)))
                exact.discard("")
            group = group_key(row)
            if not (exact or raw_hex or group or any(normalize_text(s) for s in outputs)):
                raise ValueError(f"No auditable text or group at line {line_no}")
            read = True
            semantic = [spec] if spec else ([] if raw_hex else prompts)
            yield _Item(
                group,
                exact,
                semantic,
                outputs,
                bool(spec),
                raw_hex,
                bool(row.get("is_nonspeech") and (prompts or outputs)),
                row_is_held_out(row),
            )
    if not read:
        raise ValueError("Empty audit input")


def run_leak_audit(
    train_paths: Sequence[str | Path],
    eval_paths: Sequence[str | Path],
    *,
    shingle_k: int = 12,
    audit_field: str | None = None,
    hex_shingle_k: int = 24,
    boilerplate_min_eval_df: int = 4,
) -> AuditReceipt:
    """Check full questions, individual user turns, task specifications and group IDs.

    Responses and reasoning can copy a held-out task. Shared short answer labels alone are
    insufficient evidence. Response-to-response checks use complete k-word spans. Count
    each training row at most once per criterion. Empty or unreadable inputs raise.
    """
    if not train_paths or not eval_paths:
        raise ValueError("Provide both training and evaluation inputs")
    groups: set[str] = set()
    exact: set[str] = set()
    plain_df: Counter[bytes] = Counter()
    plain_count = 0
    explicit: set[bytes] = set()
    hex_guard = LeakageGuard(shingle_k=hex_shingle_k)
    for ep in eval_paths:
        for item in _items(Path(ep), audit_field):
            if item.group:
                groups.add(item.group)
            exact.update(item.exact)
            if item.raw_hex:
                hex_guard.register_held_out_text(item.raw_hex)
            # Count each span only once per eval item even when several turns repeat it.
            texts = item.semantic + [s for s in item.outputs if len(normalize_text(s).split()) >= shingle_k]
            if item.explicit:
                explicit.update(word_shingles(item.semantic[0], shingle_k))
                texts = texts[1:]
            if texts:
                plain_count += 1
                plain_df.update({gram for s in texts for gram in word_shingles(s, shingle_k)})

    cap = max(boilerplate_min_eval_df, int(0.20 * plain_count)) if plain_count >= 8 else None
    banned = explicit | {g for g, count in plain_df.items() if cap is None or count < cap}
    total = groups_hit = shingle_hits = exact_hits = nonspeech_hits = 0
    blocked = False
    for tp in train_paths:
        blocked |= training_blocked(Path(tp))
        for item in _items(Path(tp), audit_field):
            total += 1
            blocked |= item.protected
            nonspeech_hits += item.nonspeech
            groups_hit += item.group in groups
            hex_exact, hex_sh = hex_guard.is_text_leaked(item.raw_hex)
            copied = bool(item.exact & exact) or any(normalize_text(s) in exact for s in item.outputs)
            exact_hits += copied or hex_exact
            shingle_hits += hex_sh or any(
                not banned.isdisjoint(word_shingles(s, shingle_k)) for s in item.semantic + item.outputs
            )
    return AuditReceipt(
        passed=not any((blocked, groups_hit, shingle_hits, exact_hits, nonspeech_hits)),
        total_rows=total,
        train_val_group_overlap=groups_hit,
        shingle_hits=shingle_hits,
        exact_text_hits=exact_hits,
        pcm_md5_hits=0,
        nonspeech_nonempty_hits=nonspeech_hits,
        never_train_marker_found=blocked,
    )
