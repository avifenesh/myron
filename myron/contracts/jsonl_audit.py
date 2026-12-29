"""Stream training JSONL against a held-out text index. No model backend is required."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from myron.contracts.leak_guard import (
    AuditReceipt,
    LeakageGuard,
    group_key,
    normalize_text,
    read_row,
    row_is_held_out,
    word_shingles,
)
from myron.contracts.library_bridge import training_blocked


@dataclass
class _Item:
    group: str
    exact: set[str]
    semantic: list[str]
    outputs: list[str]
    other: list[str]
    system: list[str]
    explicit: bool
    raw_hex: str
    nonspeech: bool
    protected: bool
    unread: tuple[str, ...]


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
            text = read_row(row)
            named = row.get(audit_field) if audit_field else row.get("audit_text") or row.get("spec_text")
            spec = read_row({"prompt": named}).inputs if named else []
            raw_hex = str(row.get("raw_hex") or row.get("gcc_ref_hex") or "").strip()
            exact = {normalize_text(v) for v in text.inputs + spec} - {""}
            if len(text.inputs) > 1:
                # Preserve the former concatenated exact comparison without crossing turns for n-grams.
                exact.add(normalize_text(" ".join(text.inputs)))
                exact.discard("")
            group = group_key(row)
            unasked = text.outputs + text.other + text.system
            if not (exact or raw_hex or group or any(normalize_text(s) for s in unasked)):
                raise ValueError(f"No auditable text or group at line {line_no}")
            read = True
            # A row that names its content stands for that content alone, not for the prompt around it.
            focused = bool(spec or raw_hex)
            yield _Item(
                group,
                exact,
                spec if focused else text.inputs,
                text.outputs,
                [] if focused else text.other,
                [] if focused else text.system,
                bool(spec),
                raw_hex,
                bool(row.get("is_nonspeech") and (text.inputs or text.outputs)),
                row_is_held_out(row),
                () if focused else text.unread,
            )
    if not read:
        raise ValueError("Empty audit input")


class _HeldOutSpans:
    """Word spans of held-out text, with the number of eval rows that hold each."""

    def __init__(self, k: int) -> None:
        self.k = k
        self.rows = 0
        self.frequency: Counter[bytes] = Counter()

    def add_row(self, texts: Sequence[str]) -> None:
        if texts:
            self.rows += 1
            # Count each span only once per eval row even when several turns repeat it.
            self.frequency.update({gram for s in texts for gram in word_shingles(s, self.k)})

    def banned(self, min_rows: int) -> set[bytes]:
        """Leave out the prompt wrapper that many eval rows share."""
        cap = max(min_rows, int(0.20 * self.rows)) if self.rows >= 8 else None
        return {gram for gram, count in self.frequency.items() if cap is None or count < cap}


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

    Responses, reasoning, system prompts and tool turns can copy a held-out task. Shared short
    answer labels alone are insufficient evidence. Response-to-response checks use complete
    k-word spans, and so do held-out system prompts, tool turns and columns the guard does not
    know. The same system prompt on both sides is a setting, not a leak. A row whose question sits
    in an unknown column is unauditable and fails the audit: name the column with `audit_field`.
    Count each training row at most once per criterion. Empty or unreadable inputs raise.
    """
    if not train_paths or not eval_paths:
        raise ValueError("Provide both training and evaluation inputs")
    groups: set[str] = set()
    exact: set[str] = set()
    content, settings = _HeldOutSpans(shingle_k), _HeldOutSpans(shingle_k)
    explicit: set[bytes] = set()
    unread: Counter[str] = Counter()
    unauditable = 0
    hex_guard = LeakageGuard(shingle_k=hex_shingle_k)

    def long(texts: list[str]) -> list[str]:
        return [s for s in texts if len(normalize_text(s).split()) >= shingle_k]

    for ep in eval_paths:
        for item in _items(Path(ep), audit_field):
            unauditable += bool(item.unread)
            unread.update(item.unread)
            if item.group:
                groups.add(item.group)
            exact.update(item.exact)
            if item.raw_hex:
                hex_guard.register_held_out_text(item.raw_hex)
            if item.explicit:
                explicit.update(gram for s in item.semantic for gram in word_shingles(s, shingle_k))
            content.add_row(([] if item.explicit else item.semantic) + long(item.outputs + item.other))
            settings.add_row(long(item.system))

    banned = explicit | content.banned(boilerplate_min_eval_df)
    banned_settings = settings.banned(boilerplate_min_eval_df)
    banned_anywhere = banned | banned_settings if banned_settings else banned

    @lru_cache(maxsize=256)  # Training rows repeat their system prompt.
    def system_leaks(text: str) -> bool:
        return not banned.isdisjoint(word_shingles(text, shingle_k))

    total = groups_hit = shingle_hits = exact_hits = nonspeech_hits = 0
    blocked = False
    for tp in train_paths:
        blocked |= training_blocked(Path(tp))
        for item in _items(Path(tp), audit_field):
            total += 1
            unauditable += bool(item.unread)
            unread.update(item.unread)
            blocked |= item.protected
            nonspeech_hits += item.nonspeech
            groups_hit += item.group in groups
            hex_exact, hex_sh = hex_guard.is_text_leaked(item.raw_hex)
            copied = bool(item.exact & exact) or any(normalize_text(s) in exact for s in item.outputs)
            exact_hits += copied or hex_exact
            shingle_hits += (
                hex_sh
                or any(
                    not banned_anywhere.isdisjoint(word_shingles(s, shingle_k))
                    for s in item.semantic + item.outputs + item.other
                )
                or any(map(system_leaks, item.system))
            )
    return AuditReceipt(
        passed=not any((blocked, groups_hit, shingle_hits, exact_hits, nonspeech_hits, unauditable)),
        total_rows=total,
        train_val_group_overlap=groups_hit,
        shingle_hits=shingle_hits,
        exact_text_hits=exact_hits,
        pcm_md5_hits=0,
        nonspeech_nonempty_hits=nonspeech_hits,
        never_train_marker_found=blocked,
        unauditable_rows=unauditable,
        unread_fields=dict(unread),
    )
