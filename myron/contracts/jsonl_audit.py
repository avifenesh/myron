"""Stream training JSONL against a held-out text index. No model backend is required."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from pathlib import Path

from myron.contracts.leak_guard import (
    AuditReceipt,
    LeakageGuard,
    group_key,
    normalize_text,
    read_row,
    row_is_held_out,
    word_shingles,
    word_spans,
)
from myron.contracts.library_bridge import training_blocked

# The longest shared run still taken for a prompt wrapper. Measured wrappers have 12 to 36 words in a
# row. A longer run that many eval rows share is held-out content, such as a passage with its questions.
_WRAPPER_WORDS = 48


@dataclass
class _Item:
    group: str
    exact: set[str]
    named: set[str]
    asked: str
    whole: str
    semantic: list[str]
    outputs: list[str]
    nested: list[str]
    other: list[str]
    tools: list[str]
    system: list[str]
    media: list[str]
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
            named_texts = {normalize_text(v) for v in spec} - {""}
            # The turns together are compared as a whole too. Word spans never cross from one turn to the next.
            asked = normalize_text(" ".join(text.inputs))
            exact = ({normalize_text(v) for v in text.inputs} | named_texts | {asked}) - {""}
            # The recordings of one transcript are one held-out text, not many questions.
            media = [] if row.get("text") else text.media
            group = group_key(row)
            said = text.inputs + text.outputs + text.nested + text.other + text.tools + text.system
            if not (said or spec or raw_hex or group):
                raise ValueError(f"No auditable text or group at line {line_no}")
            # A scene break or an emoji has no word that could overlap. It cannot make a file auditable either.
            read = read or bool(raw_hex or group or exact or any(normalize_text(s) for s in said))
            # A row that names its content stands for that content alone, not for the prompt around it.
            focused = bool(spec or raw_hex)
            yield _Item(
                group,
                exact,
                named_texts,
                asked,
                "\n".join([asked, *sorted(named_texts), *media, raw_hex]),
                spec if focused else text.inputs,
                text.outputs,
                [] if focused else text.nested,
                [] if focused else text.other,
                [] if focused else text.tools,
                [] if focused else text.system,
                media,
                bool(spec),
                raw_hex,
                bool(row.get("is_nonspeech") and (text.inputs or text.outputs)),
                row_is_held_out(row),
                () if spec else tuple(c for c in text.unread if c not in ("raw_hex", "gcc_ref_hex")),
            )
    if not read:
        raise ValueError(f"Empty audit input: no row of {path.name} has text, hex or a group")


def whole_texts(held: Sequence[_Item], audit_field: str | None) -> tuple[set[str], set[str], set[str]]:
    """Return the whole texts of the eval rows in three sets: evidence of a leak, prompts, and wrappers.

    A turn that more than half of the eval questions have alike is a wrapper, such as the one instruction of a task set.
    Those questions differ in their other turns, or in the picture, clip, hex or named content beside the same words.
    An unknown column does not tell questions apart here: it can hold another sample or a note on the same question.

    Where `audit_field` names the content of a row, that content is evidence. The prompt beside it is evidence too, but
    not in a training row that names its own content: the same prompt with other content is another question. A prompt
    that comes with several contents is a wrapper.
    """
    questions: dict[str, set[str]] = {}
    for item in held:
        for text in item.exact:
            questions.setdefault(text, set()).add(item.whole)
    total = len({item.whole for item in held})
    most = total / 2 if total >= 8 else total
    evidence: set[str] = set()
    prompts: set[str] = set()
    for item in held:
        evidence |= item.named
        if not (audit_field and item.named):
            evidence.update(text for text in item.exact if len(questions[text]) <= most)
        elif item.asked and len(questions[item.asked]) == 1:
            prompts.add(item.asked)
    prompts -= evidence
    return evidence, prompts, questions.keys() - evidence - prompts


class _HeldOutSpans:
    """Word spans of held-out text, with the number of eval questions that each comes with."""

    def __init__(self, k: int) -> None:
        self.k = k
        self.rows: dict[tuple[str, ...], set[str]] = {}

    def add_row(self, question: tuple[str, ...], texts: Sequence[str]) -> None:
        """Index the texts of one eval row under its question."""
        if texts:
            self.rows.setdefault(question, set()).update(texts)

    def split(self, min_rows: int, longest: float) -> tuple[set[bytes], set[bytes]]:
        """Return the spans that are evidence of a leak, and the wrapper: runs that many eval rows share.

        A shared run of more than `longest` words is evidence too.
        """
        frequency: Counter[bytes] = Counter()
        for texts in self.rows.values():
            frequency.update({gram for s in texts for gram in word_shingles(s, self.k)})
        cap = max(min_rows, int(0.20 * len(self.rows)))
        wrapper = {gram for gram, count in frequency.items() if count >= cap} if len(self.rows) >= 8 else set()
        if not wrapper:
            return set(frequency), wrapper
        for text in set().union(*self.rows.values()):
            # The spans of one block of text have the same count. The wrapper around a passage has a higher one.
            for count, run in groupby(word_spans(text, self.k), key=frequency.__getitem__):
                block = list(run)
                if count >= cap and len(block) + self.k - 1 > longest:
                    # The outer spans can be part wrapper, so only the inside of the passage is evidence.
                    edge = min(self.k - 1, (len(block) - 1) // 2)
                    wrapper.difference_update(block[edge : len(block) - edge])
        return frequency.keys() - wrapper, wrapper


def run_leak_audit(
    train_paths: Sequence[str | Path],
    eval_paths: Sequence[str | Path],
    *,
    shingle_k: int = 12,
    audit_field: str | None = None,
    hex_shingle_k: int = 24,
    boilerplate_min_eval_df: int = 4,
    running_text: bool = False,
) -> AuditReceipt:
    """Check full questions, individual user turns, task specifications and group IDs.

    Responses, reasoning, system prompts and tool turns can copy a held-out task. Shared short
    answer labels alone are insufficient evidence. Held-out answers are compared by complete k-word
    spans. A question or an answer made of numbers, such as a grid or token ids, is compared as text.

    What comes with a held-out question is not the question. Its system prompt and the columns that
    the guard does not know count only in the questions and answers of the training rows: the same
    system prompt, rubric or document beside other questions is no leak. Tool calls and their results
    do not count. A column that tells eval rows with the same question apart is part of the question.

    `running_text` says that a training row is a whole conversation or a piece of a corpus as one
    text, where nothing tells a system prompt from a question.

    A row whose question sits in an unknown column is unauditable and fails the audit. Name that
    column with `audit_field`. When a row names its content, with `audit_field`, `spec_text`,
    `audit_text` or `raw_hex`, partial comparisons use that content and the answers alone. Beside
    `raw_hex`, an unknown column is named in `unread_fields` but does not fail the audit.

    A run of up to 48 words that many eval rows share is a prompt wrapper, not evidence. So is a whole
    turn that more than half of the eval questions share, such as the one instruction of a task set.
    Rows whose only overlap is a wrapper, or text that came with a held-out question, are counted in
    `boilerplate_only_rows`. A longer run is held-out content, whether the eval rows share all of it or
    a training text repeats that much shared text in a row. For a longer wrapper, put the task itself in
    `spec_text` or `audit_text`.

    Where both sides have the column `audit_field`, the prompt beside it is no evidence: the same
    instruction with another input, or the same question about another document or picture, is another
    question. Pictures and clips are told apart by name, not by what they show.

    Count each training row at most once per criterion. A row without a single word has nothing to
    compare and passes. Empty or unreadable inputs raise.
    """
    if not train_paths or not eval_paths:
        raise ValueError("Provide both training and evaluation inputs")
    groups: set[str] = set()
    held: list[_Item] = []
    explicit: set[bytes] = set()
    unread: Counter[str] = Counter()
    unauditable = 0
    hex_guard = LeakageGuard(shingle_k=hex_shingle_k)

    def long(texts: list[str]) -> list[str]:
        return [s for s in texts if len(normalize_text(s).split()) >= shingle_k]

    for ep in eval_paths:
        for item in _items(Path(ep), audit_field):
            unauditable += bool(item.unread) and not item.raw_hex
            unread.update(item.unread)
            if item.group:
                groups.add(item.group)
            if item.raw_hex:
                hex_guard.register_held_out_text(item.raw_hex)
            if item.explicit:
                explicit.update(gram for s in item.semantic for gram in word_shingles(s, shingle_k))
            held.append(item)
    exact, prompts, wrappers = whole_texts(held, audit_field)
    exact_or_prompt, wrappers_or_prompts = exact | prompts, wrappers | prompts
    whole_questions = {item.whole for item in held if item.asked}

    # The columns that every eval row with the same question has alike, which is all of them for a question asked once.
    alike: dict[tuple[str, ...], set[str]] = {}
    for item in held:
        asked = tuple(item.semantic)
        alike[asked] = alike.get(asked, set(item.other)).intersection(item.other)
    content, settings = _HeldOutSpans(shingle_k), _HeldOutSpans(shingle_k)
    tools: set[bytes] = set()
    for item in held:
        beside = alike[tuple(item.semantic)]
        subject = long([s for s in item.other if s not in beside])
        answers, system = long(item.outputs), long(item.system)
        # Repeated samples of one question are one row, or the question would pass for a wrapper. The same words about
        # another document, picture or clip are another question.
        question = tuple((item.semantic + subject + item.media or answers) + system)
        content.add_row(question, ([] if item.explicit else item.semantic) + answers + long(item.nested) + subject)
        settings.add_row(question, system + long([s for s in item.other if s in beside]))
        tools.update(gram for s in item.tools for gram in word_shingles(s, shingle_k))

    tasks, task_wrapper = content.split(boilerplate_min_eval_df, _WRAPPER_WORDS)
    # A system prompt or a column that many eval rows share is a setting, however long it is.
    banned_settings, settings_wrapper = settings.split(boilerplate_min_eval_df, math.inf)
    banned = explicit | tasks
    banned_speech = banned if running_text or not banned_settings else banned | banned_settings
    harmless = (task_wrapper | settings_wrapper | banned_settings | tools) - banned
    shared_text = task_wrapper - settings_wrapper - banned_settings

    def copies(spans: list[bytes], evidence: set[bytes]) -> bool:
        """Tell if a text holds held-out evidence, or more shared text in a row than a wrapper has.

        A document whose eval rows blank or cut it in different places has no long run of its own there.
        """
        return not evidence.isdisjoint(spans) or any(
            is_shared and sum(1 for _ in run) + shingle_k - 1 > _WRAPPER_WORDS
            for is_shared, run in groupby(spans, key=shared_text.__contains__)
        )

    @lru_cache(maxsize=256)  # Training rows repeat their system prompt.
    def system_leaks(text: str) -> bool:
        return copies(word_spans(text, shingle_k), banned)

    total = groups_hit = shingle_hits = exact_hits = nonspeech_hits = boilerplate_only = 0
    blocked = False
    for tp in train_paths:
        blocked |= training_blocked(Path(tp))
        for item in _items(Path(tp), audit_field):
            total += 1
            unauditable += bool(item.unread) and not item.raw_hex
            unread.update(item.unread)
            blocked |= item.protected
            nonspeech_hits += item.nonspeech
            groups_hit += item.group in groups
            hex_exact, hex_sh = hex_guard.is_text_leaked(item.raw_hex)
            evidence = exact if audit_field and item.named else exact_or_prompt
            copied = item.whole in whole_questions or not evidence.isdisjoint(
                item.exact.union(map(normalize_text, item.outputs))
            )
            exact_hits += copied or hex_exact
            speech = [word_spans(s, shingle_k) for s in item.semantic + item.outputs + item.nested]
            beside = [word_spans(s, shingle_k) for s in item.other + item.tools]
            shared = (
                hex_sh
                or any(copies(grams, banned_speech) for grams in speech)
                or any(copies(grams, banned) for grams in beside)
                or any(map(system_leaks, item.system))
            )
            shingle_hits += shared
            boilerplate_only += not (shared or copied or hex_exact) and (
                not item.exact.isdisjoint(wrappers_or_prompts)
                or any(not harmless.isdisjoint(grams) for grams in speech + beside)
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
        boilerplate_only_rows=boilerplate_only,
    )
