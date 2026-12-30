"""Zero-leakage shingle, PCM audio hash, group_id disjointness, and license auditor."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Hashable, Iterable, Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from myron.contracts.library_bridge import training_blocked

HELD_OUT_SPLITS: frozenset[str] = frozenset(
    {
        "test",
        "eval",
        "evals",
        "held_out",
        "heldout",
        "benchmark",
        "never_train",
        "val",
        "valid",
        "validate",
        "validation",
        "dev",
        "calibrate",
        "reserved",
        "confirmation",
        "calibration",
        "development",
        "evaluation",
    }
)


def _row_partitions(row: Mapping[str, Any]) -> tuple[bool, bool]:
    """Return training and evaluation assignments without letting one shadow the other."""
    split = str(row.get("split") or "").strip().lower()
    role = str(row.get("role") or "").strip().lower()
    train = split in ("fit", "train") or role in ("fit", "train") or not (role or split)
    return train, split in HELD_OUT_SPLITS or role in HELD_OUT_SPLITS


def _has_exclusion_marker(row: Mapping[str, Any]) -> bool:
    if row.get("never_train") or row.get("held_out"):
        return True
    tag = str(row.get("drive_tag") or "").strip().upper()
    return tag in {"NEVER-TRAIN", "NEVER TRAIN", "HELD-OUT / NEVER TRAIN"}


def row_is_held_out(row: Mapping[str, Any]) -> bool:
    """A training input must exclude markers and evaluation assignments alike."""
    return _has_exclusion_marker(row) or _row_partitions(row)[1]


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


def word_spans(text: str, k: int = 12) -> list[bytes]:
    """Keys of the k-word spans in reading order. A text of six to k - 1 words is one span."""
    return _spans(_words(text), k)


def word_shingles(text: str, k: int = 12) -> set[bytes]:
    return set(word_spans(text, k))


def _spans(words: list[str], k: int) -> list[bytes]:
    if k < 1:
        raise ValueError("shingle size must be positive")
    if len(words) < min(k, 6):
        return []
    k = min(k, len(words))
    return [
        hashlib.blake2b(" ".join(words[i : i + k]).encode("utf-8"), digest_size=12).digest()
        for i in range(len(words) - k + 1)
    ]


def _samples(samples: np.ndarray) -> np.ndarray:
    if np.ma.isMaskedArray(samples):
        raise ValueError("Masked samples cannot establish PCM identity")
    arr = np.asarray(samples)
    if arr.ndim not in (1, 2) or arr.size == 0:
        raise ValueError("Expected a nonempty mono or two-dimensional sample array")
    return arr


def pcm16_from_normalized(samples: np.ndarray, *, channels_first: bool | None = None) -> np.ndarray:
    """Recover mono or [frames, channels] PCM16 decoded with a scale of 1/32768.

    Declare the layout for 2D input. This verifies a lossless representation
    change only. Keep source identities across resampling, trimming or mixing.
    """
    arr = _samples(samples)
    if arr.dtype.kind != "f" or arr.dtype.itemsize not in (4, 8):
        raise ValueError("Expected normalized float32 or float64 samples")
    if (channels_first is not None or arr.ndim == 2) and type(channels_first) is not bool:
        raise ValueError("Specify channels_first as True or False for 2D samples")
    if not (-1 <= arr.min() and arr.max() < 1):
        raise ValueError("Normalized PCM16 samples must be finite and in [-1, 1)")
    scaled = np.ldexp(arr.T if channels_first else arr, 15)
    pcm = scaled.astype(np.int16, order="C")
    if not np.array_equal(pcm, scaled):
        raise ValueError("Normalized values must be exact multiples of 1/32768")
    return pcm


def pcm16_md5(samples: np.ndarray) -> str:
    """FLAC PCM16 digest for mono or [frames, channels] integer sample counts."""
    arr = _samples(samples)
    if arr.dtype.kind not in "iu":
        raise ValueError("Expected integer PCM16 counts. Convert normalized audio explicitly")
    if (arr.dtype.kind == "u" or arr.dtype.itemsize > 2) and (
        int(arr.min()) < -32768 or int(arr.max()) > 32767
    ):
        raise ValueError("Integer sample outside the signed PCM16 range")
    pcm = np.ascontiguousarray(arr, dtype="<i2")
    return hashlib.md5(memoryview(pcm).cast("B")).hexdigest()


def _pcm_digest(value: object) -> str:
    # An all-zero STREAMINFO digest means "unknown".
    if not isinstance(value, str) or not re.fullmatch("[a-fA-F0-9]{32}", value) or value == "0" * 32:
        raise ValueError("expected a nonzero, 32-hex-digit PCM16 MD5")
    return value.lower()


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


# The writer decides how a text is compared. A question or an answer can match as a whole. Anything
# else counts by word spans alone, because a short label is no evidence.
_COLUMNS = {
    **dict.fromkeys(("prompt", "instruction", "input", "text", "question"), "inputs"),
    **dict.fromkeys(
        (
            "response",
            "answer",
            "reference",
            "output",
            "reasoning_content",
            "completion",
            "chosen",
            "rejected",
            "chosen_reasoning_content",
            "rejected_reasoning_content",
        ),
        "outputs",
    ),
    **dict.fromkeys(
        ("system", "system_prompt", "system_message", "tools", "functions", "chat_template_kwargs"), "system"
    ),
}
_CHATS = ("messages", "conversations", "conversation", "turns")
# Chat roles, and the keys of a Tether turn.
_WRITERS = {
    **dict.fromkeys(("user", "human", "prompter"), "inputs"),
    **dict.fromkeys(
        ("assistant", "gpt", "model", "assistant_content", "assistant_reasoning", "assistant_raw"), "outputs"
    ),
    **dict.fromkeys(("system", "developer"), "system"),
    **dict.fromkeys(("tool", "function", "observation", "ipython", "environment"), "tools"),
}
# The keys of a chat message that hold its text.
_SAID = ("content", "value", "text", "parts")
_AUDIO = ("audio", "audio_id", "audio_md5", "audio_filepath", "pcm_md5")
_MEDIA = (*_AUDIO, "image", "images", "video")
# Columns that place or describe a row, and media. They hold no text to compare.
_LABELS = frozenset(
    {
        *_MEDIA,
        "id",
        "group_id",
        "task_id",
        "split",
        "role",
        "slice",
        "language",
        "lang",
        "license",
        "licence",
        "provenance",
        "url",
        "timestamp",
        "drive_tag",
        "never_train",
        "held_out",
    }
)
# Keys that place or describe a chat turn.
_TURN_LABELS = _LABELS.difference(_MEDIA) | {"from", "type", "name"}
# WildChat keeps the HTTP headers of a user. Two people with the same browser share no text.
_BROWSER = ("user-agent", "accept-language")
# Part types, or keys of a part without a type, that stand for media or for a tool result: image_url, inlineData.
_PART_RE = re.compile(r"(?:^|_)(?:(image|audio|video|media|file|document|inline)|tool|function)", flags=re.IGNORECASE)
# One ASCII token is a label, a number or a path. Any other text could be the task itself.
_TOKEN_RE = re.compile(r"[\w.:/@-]+", flags=re.ASCII)


@dataclass(frozen=True)
class RowText:
    """The text of one row by writer, without duplicates.

    `nested` holds the values inside JSON in a question or an answer, and parts of an answer such as thinking.
    `other` holds the text of columns and chat roles the guard does not know.
    `tools` holds tool calls and their results.
    `media` tells the pictures and clips of a question apart. It is no text to compare.
    `unread` names the columns with unknown text when no question was read from the row, because
    then nothing says which text is the task.
    """

    inputs: list[str]
    outputs: list[str]
    nested: list[str]
    system: list[str]
    other: list[str]
    tools: list[str]
    media: list[str]
    unread: tuple[str, ...]


def _strings(value: Any, numbers: bool = False) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        yield from _strings(list(value.values()), numbers)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item, numbers)
    elif numbers and value is not None:
        yield str(value)


def _has_number(values: Iterable[Any]) -> bool:
    """Tell if a list holds a number, in a nested list too but not in an object."""
    return any(
        _has_number(item) if isinstance(item, (list, tuple)) else not (item is None or isinstance(item, (str, Mapping)))
        for item in values
    )


def _is_prose(text: str) -> bool:
    return bool(_WORD_RE.search(text)) and not _TOKEN_RE.fullmatch(text)


def _is_message(value: Mapping[str, Any], writer: str) -> bool:
    """Tell if an object is a chat message. A route, an e-mail or a tool parameter can name a role or a sender too."""
    sender = value.get("role") or value.get("from")
    if isinstance(sender, Mapping):
        return False
    if writer in ("outputs", "unknown"):
        return "role" in value or "from" in value  # Any sender could be the one who asks.
    return isinstance(sender, str) and (
        sender.lower() in _WRITERS or (any(key in value for key in _SAID) and ("to" not in value or "role" in value))
    )


def _decoded(text: str) -> Any:
    try:
        return json.loads(text)
    except (ValueError, RecursionError):  # Not JSON, an integer too long to convert, or endless brackets.
        return None


def read_row(row: Mapping[str, Any]) -> RowText:
    """Sort the text of a row by writer, without crossing turns.

    A chat message names its writer wherever it sits, so a `chosen` message list is read like
    `messages`. Text inside a list or an object is read as text, never as the Python repr. Numbers
    count as text only in a question or an answer: masks and sample arrays repeat in every row.
    """
    if row.keys() <= _LABELS:
        return RowText([], [], [], [], [], [], [], ())
    found: dict[str, list[str]] = {
        **{writer: [] for writer in ("inputs", "outputs", "nested", "system", "other", "tools")},
        "media": [text for column in _MEDIA for text in _strings(row.get(column))],
        "unknown": [],
    }
    writers: set[str] = set()  # Of the turns of a chat.

    def add(value: Any, writer: str, numbers: bool = False) -> None:
        if isinstance(value, str):
            if text := value.strip():
                found[writer].append(text)
                if text[0] in "{[":
                    # Tool arguments and results are often JSON in a string, with every line break escaped.
                    with suppress(RecursionError):  # The string itself is already filed, however deep it nests.
                        add(_decoded(text), {"inputs": "nested", "outputs": "nested", "unknown": "other"}.get(writer, writer))
        elif isinstance(value, Mapping) and _is_message(value, writer):
            add_message(value)
        elif isinstance(value, (list, tuple, Mapping)):
            is_object = isinstance(value, Mapping)
            items = [value[key] for key in value if key not in _BROWSER] if is_object else value
            whole = numbers and _has_number(items)
            if whole or (is_object and writer == "inputs"):
                # A grid or an object is one question. Alone, one of its rows, operands or answer options
                # would match any question that has it.
                add("\n".join(_strings(items, numbers=True)), writer)
            if writer != "inputs" or not (whole or is_object):
                for item in items:
                    add(item, writer, numbers and not whole)

    def add_message(msg: Mapping[str, Any]) -> None:
        writer = _WRITERS.get(str(msg.get("role") or msg.get("from")).lower(), "unknown")
        asks = writer in ("inputs", "unknown")
        before = len(found["unknown"])
        sent = False
        for key, value in msg.items():
            if key in _SAID:
                # A turn is one text, however many parts it has.
                said: list[str] = []
                for part in value if isinstance(value, (list, tuple)) else [value]:
                    if not isinstance(part, Mapping):
                        said += _strings(part, numbers=True)
                    elif isinstance(part.get("text"), str):
                        said.append(part["text"])
                        sent |= add_part({k: v for k, v in part.items() if k not in ("type", "text")}, writer)
                    else:
                        sent |= add_part(part, writer, numbers=True)
                add("\n".join(said), writer)
            elif key not in _TURN_LABELS:
                kind = _PART_RE.search(key)
                if asks:
                    sent |= add_part({key: value}, writer)
                else:
                    add(value, "tools" if kind and not kind[1] else writer)
        if asks and sent and not any(map(_is_prose, found["unknown"][before:])):
            writer = "other"  # The user sent media or a tool result alone, so the turn hides no question.
        writers.add(writer)

    def add_part(part: Mapping[str, Any], writer: str, numbers: bool = False) -> bool:
        """File what a turn holds beside its text. Tell if that is media or a tool result."""
        asks = writer in ("inputs", "unknown")
        rest = {}
        sent = False
        # The type of a part covers all of it. Without a type, each key speaks for itself.
        for name, piece in [(part["type"], part)] if part.get("type") else [(key, {key: part[key]}) for key in part]:
            kind = _PART_RE.search(str(name))
            if not kind:
                rest.update(piece)
                continue
            sent = True
            if kind[1] and asks:
                found["media"] += _strings(piece)
            add(piece, "other" if kind[1] else "tools", numbers and not kind[1])
        add(rest, {"inputs": "unknown", "outputs": "nested"}.get(writer, writer), numbers)
        return sent

    def add_turn(turn: Any, column: str) -> None:
        if column == "messages" and not isinstance(turn, Mapping):
            raise ValueError("Expected a JSON object for each chat message")
        if isinstance(turn, Mapping) and ("role" in turn or "from" in turn):
            add_message(turn)
        elif isinstance(turn, Mapping):
            for key, value in turn.items():
                writer = _WRITERS.get(key, "unknown")
                writers.add(writer)
                add(value, writer, writer != "unknown")
        elif isinstance(turn, str) and column == "turns":
            writers.add("inputs")
            add(turn, "inputs")
        else:
            add(turn, "unknown")

    unknown: dict[str, list[str]] = {}
    told: list[str] = []  # What the system and the model say in a question column.
    for column in (*_COLUMNS, *(c for c in row if c not in _COLUMNS and c not in _LABELS)):
        value = row.get(column)
        if value is None:
            continue
        before = len(found["unknown"])
        if column in _COLUMNS:
            writer = _COLUMNS[column]
            marks = {side: len(found[side]) for side in ("system", "outputs")}
            # The numbers of a system column are the limits and defaults of its tools.
            add(value if isinstance(value, (str, list, tuple, Mapping)) else str(value), writer, writer != "system")
            if writer == "inputs":
                told += [text for side, mark in marks.items() for text in found[side][mark:]]
            # Answers stored as messages are no chat. Their question is in another column.
            writers.discard("outputs")
        else:
            chat = _decoded(value) if column in _CHATS and isinstance(value, str) else value
            if column in _CHATS and isinstance(chat, (list, tuple)):
                for turn in chat:
                    add_turn(turn, column)
            else:
                add(value, "unknown")
        unknown[column] = found["unknown"][before:]

    unread: tuple[str, ...] = ()
    # An empty column or user turn is no question, except for the transcript of a clip without speech.
    silent = row.get("text") is not None and (
        row.get("is_nonspeech") or any(row.get(column) is not None for column in _AUDIO)
    )
    # A chat of known writers is complete without a user turn, for example when the assistant opens it.
    complete = "outputs" in writers and writers.isdisjoint(("inputs", "unknown"))
    if not (found["inputs"] or silent or complete):
        unread = tuple(column for column, texts in unknown.items() if any(map(_is_prose, texts)))
    if not (found["inputs"] or silent or unread or found["media"]):
        found["inputs"] += told  # A question column without a user turn: its text is the task.
    found["other"] += found.pop("unknown")
    return RowText(*(list(dict.fromkeys(texts)) for texts in found.values()), unread)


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
    invalid_audio_hashes: int = 0
    unread_fields: Mapping[str, int] = field(default_factory=dict)
    boilerplate_only_rows: int = 0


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
            self._banned_shingles.update(_spans(words, self.shingle_k))
        self.register_held_out_group(group_id)

    def register_held_out_group(self, group_id: str | int | None) -> None:
        if group_id is not None and str(group_id).strip():
            self._banned_groups.add(str(group_id).strip())

    def register_held_out_audio(self, pcm16: np.ndarray, group_id: str | None = None) -> None:
        self.register_held_out_audio_md5(pcm16_md5(pcm16), group_id)

    def register_held_out_audio_md5(self, digest: str, group_id: str | None = None) -> None:
        """Register the hash of decoded PCM16, never of the container file."""
        self._banned_pcm_md5.add(_pcm_digest(digest))
        self.register_held_out_group(group_id)

    def is_text_leaked(self, text: str) -> tuple[bool, bool]:
        """Return (exact_hit, shingle_hit)."""
        match = self.match_text(text)
        return match.exact, match.shingle_hit

    def match_text(self, text: str) -> TextMatch:
        """Expose the actual matching keys so a caller can flag every affected evaluation group."""
        words = _words(text)
        grams = set(_spans(words, self.shingle_k))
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
        """Check rows against the registered held-out data, and training rows against the eval rows among them.

        A row trains unless its split or role is a held-out label. Groups and PCM digests are compared
        across the two sides. Text is compared with registered text only. A clip without a digest fails
        the audit when the other side has audio, and so does a row with nothing the guard can compare.

        `unread_fields` names the columns with text that the guard does not know, in rows without a known
        question. Such a row fails the audit when held-out text is registered. Pass its question as `text`.
        """
        never_train = dataset_dir is not None and training_blocked(dataset_dir)

        train_groups: set[str] = set()
        val_groups: set[str] = set()
        bad_lic: dict[str, int] = {}
        shingle_hits = 0
        exact_hits = 0
        pcm_hits = 0
        invalid_audio = 0
        train_audio: set[str] = set()
        val_audio: set[str] = set()
        # Clips, and clips without a digest, as [training rows, eval rows].
        clips, undigested = [0, 0], [0, 0]
        nonspeech_nonempty = 0
        banned_group_hits = 0
        unauditable = 0
        unread: dict[str, int] = {}
        total = 0

        for row in rows:
            total += 1
            is_train, is_eval = _row_partitions(row)
            if _has_exclusion_marker(row) or (is_train and is_eval):
                never_train = True
            # Mixed audits allow disjoint eval rows. A conflict must not count as a
            # second record overlapping itself.
            grp = group_key(row)
            if grp:
                (val_groups if is_eval else train_groups).add(grp)
                if grp in self._banned_groups:
                    banned_group_hits += 1

            if self.allowed_licenses is not None:
                lic = str(row.get("license", ""))
                if lic not in self.allowed_licenses:
                    bad_lic[lic] = bad_lic.get(lic, 0) + 1

            text = read_row(row)
            for column in text.unread:
                unread[column] = unread.get(column, 0) + 1
            spoken, unspoken = text.inputs + text.outputs, text.nested + text.system + text.other + text.tools
            if spoken and row.get("is_nonspeech", False):
                nonspeech_nonempty += 1
            hits = [self.is_text_leaked(s) for s in spoken]
            exact_hits += any(ex for ex, _ in hits)
            shingle_hits += any(sh for _, sh in hits) or any(self.is_text_leaked(s)[1] for s in unspoken)

            names = (row.get(column) for column in ("audio_id", "audio", "audio_filepath"))
            audio_key = next((name for name in names if name is not None), None)
            hashes: set[str] = set()
            malformed = False
            for field_name in ("audio_md5", "pcm_md5"):
                if field_name in row:
                    try:
                        hashes.add(_pcm_digest(row[field_name]))
                    except ValueError:
                        malformed = True
            if audio_lookup is not None and audio_key is not None:
                if not isinstance(audio_key, Hashable):
                    malformed = True  # A decoded audio object is not a lookup key.
                elif audio_key in audio_lookup:
                    try:
                        hashes.add(pcm16_md5(audio_lookup[audio_key]))
                    except (ValueError, TypeError, OverflowError):
                        malformed = True
            if malformed or len(hashes) > 1:
                invalid_audio += 1
            if hashes or malformed or audio_key is not None:
                clips[is_eval] += 1
                undigested[is_eval] += not (hashes or malformed)
            if not hashes.isdisjoint(self._banned_pcm_md5):
                pcm_hits += 1
            else:
                (val_audio if is_eval else train_audio).update(hashes)

            read = spoken or (unspoken and not text.unread)
            compared = grp or read or hashes or self.allowed_licenses is not None
            missed = text.unread and self._banned_exact
            if missed or not (compared or "never_train" in row or "held_out" in row):
                unauditable += 1

        for side in (False, True):
            if self._banned_pcm_md5 or clips[not side]:
                invalid_audio += undigested[side]
        pcm_hits += len(train_audio & val_audio)
        group_overlap = len(train_groups & val_groups) + banned_group_hits
        passed = (
            total > 0
            and not never_train
            and unauditable == 0
            and group_overlap == 0
            and shingle_hits == 0
            and exact_hits == 0
            and pcm_hits == 0
            and invalid_audio == 0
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
            invalid_audio_hashes=invalid_audio,
            unread_fields=unread,
        )
