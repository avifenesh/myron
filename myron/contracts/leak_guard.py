"""Zero-leakage shingle, PCM audio hash, group_id disjointness, and license auditor."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def word_shingles(text: str, k: int = 12) -> set[bytes]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < k:
        if len(words) >= 6:
            joined = " ".join(words).encode("utf-8")
            return {hashlib.blake2b(joined, digest_size=12).digest()}
        return set()
    out: set[bytes] = set()
    for i in range(len(words) - k + 1):
        gram = " ".join(words[i : i + k]).encode("utf-8")
        out.add(hashlib.blake2b(gram, digest_size=12).digest())
    return out


def pcm16_md5(samples: np.ndarray) -> str:
    arr = np.asarray(samples, dtype=np.int16)
    return hashlib.md5(arr.tobytes()).hexdigest()


@dataclass(frozen=True)
class AuditReceipt:
    passed: bool
    total_rows: int
    train_val_group_overlap: int
    shingle_hits: int
    exact_text_hits: int
    pcm_md5_hits: int
    nonspeech_nonempty_hits: int
    never_train_marker_found: bool
    disallowed_licenses: Mapping[str, int] = field(default_factory=dict)


class LeakageGuard:
    """Indexes held-out evaluation sets to block text, audio, and group leakage pre-training."""

    def __init__(
        self,
        shingle_k: int = 12,
        min_shingle_matches: int = 1,
        allowed_licenses: set[str] | None = None,
    ) -> None:
        self.shingle_k = shingle_k
        self.min_shingle_matches = min_shingle_matches
        self.allowed_licenses = allowed_licenses
        self._banned_exact: set[str] = set()
        self._banned_shingles: set[bytes] = set()
        self._banned_groups: set[str] = set()
        self._banned_pcm_md5: set[str] = set()

    def register_held_out_text(self, text: str, group_id: str | None = None) -> None:
        norm = normalize_text(text)
        if norm:
            self._banned_exact.add(norm)
            self._banned_shingles.update(word_shingles(text, self.shingle_k))
        if group_id:
            self._banned_groups.add(group_id)

    def register_held_out_audio(self, pcm16: np.ndarray, group_id: str | None = None) -> None:
        self._banned_pcm_md5.add(pcm16_md5(pcm16))
        if group_id:
            self._banned_groups.add(group_id)

    def is_text_leaked(self, text: str) -> tuple[bool, bool]:
        """Return (exact_hit, shingle_hit)."""
        norm = normalize_text(text)
        if not norm:
            return False, False
        exact = norm in self._banned_exact
        grams = word_shingles(text, self.shingle_k)
        hits = sum(1 for g in grams if g in self._banned_shingles)
        return exact, hits >= self.min_shingle_matches

    def audit_rows(
        self,
        rows: Iterable[Mapping[str, Any]],
        dataset_dir: Path | None = None,
        audio_lookup: Mapping[str, np.ndarray] | None = None,
    ) -> AuditReceipt:
        never_train = False
        if dataset_dir is not None and (dataset_dir / "NEVER-TRAIN.txt").exists():
            never_train = True

        train_groups: set[str] = set()
        val_groups: set[str] = set()
        bad_lic: dict[str, int] = {}
        shingle_hits = 0
        exact_hits = 0
        pcm_hits = 0
        nonspeech_nonempty = 0
        banned_group_hits = 0
        total = 0

        for row in rows:
            total += 1
            split = str(row.get("split", "train"))
            grp = str(row.get("group_id", "")).strip()
            if grp:
                if split == "train":
                    train_groups.add(grp)
                elif split in ("val", "valid", "eval", "test"):
                    val_groups.add(grp)
                if grp in self._banned_groups:
                    banned_group_hits += 1

            if self.allowed_licenses is not None:
                lic = str(row.get("license", ""))
                if lic not in self.allowed_licenses:
                    bad_lic[lic] = bad_lic.get(lic, 0) + 1

            txt = str(row.get("text") or row.get("prompt") or "")
            if row.get("is_nonspeech", False):
                if txt.strip():
                    nonspeech_nonempty += 1
            elif txt.strip():
                ex, sh = self.is_text_leaked(txt)
                if ex:
                    exact_hits += 1
                if sh:
                    shingle_hits += 1

            audio_key = row.get("audio_id") or row.get("audio")
            if audio_lookup is not None and audio_key in audio_lookup:
                if pcm16_md5(audio_lookup[audio_key]) in self._banned_pcm_md5:
                    pcm_hits += 1

        group_overlap = len(train_groups & val_groups) + banned_group_hits
        passed = (
            not never_train
            and group_overlap == 0
            and shingle_hits == 0
            and exact_hits == 0
            and pcm_hits == 0
            and nonspeech_nonempty == 0
            and len(bad_lic) == 0
        )
        return AuditReceipt(
            passed=passed,
            total_rows=total,
            train_val_group_overlap=group_overlap,
            shingle_hits=shingle_hits,
            exact_text_hits=exact_hits,
            pcm_md5_hits=pcm_hits,
            nonspeech_nonempty_hits=nonspeech_nonempty,
            never_train_marker_found=never_train,
            disallowed_licenses=bad_lic,
        )
