"""Zero-leakage shingle, PCM audio hash, group_id disjointness, and license auditor."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from myron.contracts.library_bridge import training_blocked

_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


_HEBREW_MARKS = dict.fromkeys(i for i in range(0x0591, 0x05C8) if unicodedata.category(chr(i)) == "Mn")


def _words(text: str) -> list[str]:
    # Keep accents in other scripts. Hebrew vowel and cantillation marks are optional.
    folded = text.casefold()
    if not folded.isascii():
        folded = unicodedata.normalize("NFC", folded)
        if any("\u0591" <= ch <= "\u05c7" for ch in folded):
            folded = folded.translate(_HEBREW_MARKS)
    return _WORD_RE.findall(folded)


def normalize_text(text: str) -> str:
    return " ".join(_words(text))


def word_shingles(text: str, k: int = 12) -> set[bytes]:
    return _shingles(_words(text), k)


def _shingles(words: list[str], k: int) -> set[bytes]:
    if k < 1:
        raise ValueError("shingle size must be positive")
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
class TextMatch:
    """Local attribution keys for a single comparison. Never publish the keys."""

    exact: bool
    shingle_hit: bool
    shared: frozenset[bytes]
    total_shingles: int


def group_key(row: Mapping[str, Any]) -> str:
    for key in ("group_id", "task_id", "id"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def text_fields(row: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Return deduplicated user inputs and model outputs without crossing message boundaries."""
    inputs = [row.get(k) for k in ("prompt", "instruction", "input", "text", "question")]
    outputs = [
        row.get(k)
        for k in (
            "response",
            "answer",
            "reference",
            "output",
            "reasoning_content",
            "completion",
            "chosen",
            "rejected",
        )
    ]
    for msg in row.get("messages") or []:
        if not isinstance(msg, Mapping):
            raise ValueError("Expected a JSON object for each chat message")
        if msg.get("role") == "user":
            inputs.append(msg.get("content"))
        elif msg.get("role") == "assistant":
            outputs.extend((msg.get("content"), msg.get("reasoning_content")))

    def unique(values: list) -> list[str]:
        return list(dict.fromkeys(str(x).strip() for x in values if x is not None and str(x).strip()))

    return unique(inputs), unique(outputs)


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
    unauditable_rows: int = 0


class LeakageGuard:
    """Indexes held-out evaluation sets to block text, audio, and group leakage pre-training."""

    def __init__(
        self,
        shingle_k: int = 12,
        min_shingle_matches: int = 1,
        allowed_licenses: set[str] | None = None,
    ) -> None:
        if shingle_k < 1 or min_shingle_matches < 1:
            raise ValueError("Shingle size and match threshold must be positive")
        self.shingle_k = shingle_k
        self.min_shingle_matches = min_shingle_matches
        self.allowed_licenses = allowed_licenses
        self._banned_exact: set[str] = set()
        self._banned_shingles: set[bytes] = set()
        self._banned_groups: set[str] = set()
        self._banned_pcm_md5: set[str] = set()

    def register_held_out_text(self, text: str, group_id: str | None = None) -> None:
        words = _words(text)
        if words:
            self._banned_exact.add(" ".join(words))
            self._banned_shingles.update(_shingles(words, self.shingle_k))
        self.register_held_out_group(group_id)

    def register_held_out_group(self, group_id: str | int | None) -> None:
        if group_id is not None and str(group_id).strip():
            self._banned_groups.add(str(group_id).strip())

    def register_held_out_audio(self, pcm16: np.ndarray, group_id: str | None = None) -> None:
        self._banned_pcm_md5.add(pcm16_md5(pcm16))
        self.register_held_out_group(group_id)

    def is_text_leaked(self, text: str) -> tuple[bool, bool]:
        """Return (exact_hit, shingle_hit)."""
        match = self.match_text(text)
        return match.exact, match.shingle_hit

    def match_text(self, text: str) -> TextMatch:
        """Expose the actual matching keys so a caller can flag every affected evaluation group."""
        words = _words(text)
        grams = _shingles(words, self.shingle_k)
        shared = frozenset(grams.intersection(self._banned_shingles))
        return TextMatch(
            " ".join(words) in self._banned_exact, len(shared) >= self.min_shingle_matches, shared, len(grams)
        )

    def audit_rows(
        self,
        rows: Iterable[Mapping[str, Any]],
        dataset_dir: Path | None = None,
        audio_lookup: Mapping[str, np.ndarray] | None = None,
    ) -> AuditReceipt:
        never_train = dataset_dir is not None and training_blocked(dataset_dir)

        train_groups: set[str] = set()
        val_groups: set[str] = set()
        bad_lic: dict[str, int] = {}
        shingle_hits = 0
        exact_hits = 0
        pcm_hits = 0
        nonspeech_nonempty = 0
        banned_group_hits = 0
        unauditable = 0
        total = 0

        for row in rows:
            total += 1
            split = str(row.get("split", "train"))
            grp = group_key(row)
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

            prompts, outputs = ([], []) if grp and len(row) == 1 else text_fields(row)
            if prompts or outputs:
                if row.get("is_nonspeech", False):
                    nonspeech_nonempty += 1
                hits = [self.is_text_leaked(s) for s in prompts + outputs]
                exact_hits += any(ex for ex, _ in hits)
                shingle_hits += any(sh for _, sh in hits)

            audio_key = row.get("audio_id") or row.get("audio")
            has_audio = audio_lookup is not None and audio_key in audio_lookup
            if has_audio and pcm16_md5(audio_lookup[audio_key]) in self._banned_pcm_md5:
                pcm_hits += 1
            if not (grp or prompts or outputs or has_audio or self.allowed_licenses is not None):
                unauditable += 1

        group_overlap = len(train_groups & val_groups) + banned_group_hits
        passed = (
            total > 0
            and not never_train
            and unauditable == 0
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
            unauditable_rows=unauditable,
        )
