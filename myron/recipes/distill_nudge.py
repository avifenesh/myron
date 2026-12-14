"""Mid-CoT Surgical Nudge On-Policy Self-Distillation Harvester (raw /v1/completions)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

import torch

from myron.recipes.sft_pref import PreferenceBatch, SftBatch

_THINK_RE = re.compile(r"<think>(.*?)(?:</think>|$)", flags=re.DOTALL)


@dataclass(frozen=True)
class NudgePromptItem:
    item_id: str
    rendered_prompt: str  # Raw completion prompt ending right before <think>
    gold_target: str


@dataclass(frozen=True)
class RepairedTrace:
    item_id: str
    rendered_prompt: str
    repaired_completion: str
    failed_first_completion: str
    attempts_used: int


@dataclass(frozen=True)
class NudgeHarvestSummary:
    total_items: int
    first_pass_correct: list[tuple[NudgePromptItem, str]]
    repaired_traces: list[RepairedTrace]
    unresolved_items: list[tuple[NudgePromptItem, str]]


class RawCompletionEngine(Protocol):
    """Protocol for raw /v1/completions (vLLM, SGLang, oMLX, or local model) preserving special tokens."""

    def complete_raw(self, raw_prompt_prefix: str, max_tokens: int) -> str: ...


def split_think_and_answer(raw_completion: str) -> tuple[str, str]:
    """Parse `<think>...</think>final_answer` without stripping special tokens."""
    m = _THINK_RE.search(raw_completion)
    if not m:
        return "", raw_completion.strip()
    reasoning = m.group(1).strip()
    end_tag = "</think>"
    pos = raw_completion.find(end_tag)
    answer = raw_completion[pos + len(end_tag) :].strip() if pos != -1 else ""
    return reasoning, answer


class SurgicalNudgeHarvester:
    """Verifies student rollouts, splices 1-3 sentence mid-CoT nudges on failure, and emits SFT + SMPO data."""

    def __init__(
        self,
        engine: RawCompletionEngine,
        verifier_fn: Callable[[NudgePromptItem, str, str], bool],
        nudger_fn: Callable[[NudgePromptItem, str, str], tuple[str, str]],
        max_repairs: int = 2,
        max_tokens: int = 1024,
        open_think_tag: str = "<think>\n",
    ) -> None:
        self.engine = engine
        self.verifier_fn = verifier_fn
        self.nudger_fn = nudger_fn
        self.max_repairs = max_repairs
        self.max_tokens = max_tokens
        self.open_think_tag = open_think_tag

    def harvest(self, items: Sequence[NudgePromptItem]) -> NudgeHarvestSummary:
        first_ok: list[tuple[NudgePromptItem, str]] = []
        repaired: list[RepairedTrace] = []
        unresolved: list[tuple[NudgePromptItem, str]] = []

        for item in items:
            raw_try1 = self.engine.complete_raw(item.rendered_prompt, self.max_tokens)
            cot1, ans1 = split_think_and_answer(raw_try1)
            if self.verifier_fn(item, cot1, ans1):
                first_ok.append((item, raw_try1))
                continue

            cur_cot, cur_ans, last_raw = cot1, ans1, raw_try1
            fixed = False
            for attempt in range(1, self.max_repairs + 1):
                keep_prefix, minimal_nudge = self.nudger_fn(item, cur_cot, cur_ans)
                injected_prefix = (
                    f"{keep_prefix.rstrip()}\n{minimal_nudge.strip()}\n"
                    if keep_prefix.strip()
                    else f"{minimal_nudge.strip()}\n"
                )
                prefill_prompt = f"{item.rendered_prompt}{self.open_think_tag}{injected_prefix}"
                continuation = self.engine.complete_raw(prefill_prompt, self.max_tokens)
                full_repaired = f"{self.open_think_tag}{injected_prefix}{continuation}"
                cot_r, ans_r = split_think_and_answer(full_repaired)
                if self.verifier_fn(item, cot_r, ans_r):
                    repaired.append(
                        RepairedTrace(
                            item_id=item.item_id,
                            rendered_prompt=item.rendered_prompt,
                            repaired_completion=full_repaired,
                            failed_first_completion=raw_try1,
                            attempts_used=attempt,
                        )
                    )
                    fixed = True
                    break
                cur_cot, cur_ans, last_raw = cot_r, ans_r, full_repaired

            if not fixed:
                unresolved.append((item, last_raw))

        return NudgeHarvestSummary(
            total_items=len(items),
            first_pass_correct=first_ok,
            repaired_traces=repaired,
            unresolved_items=unresolved,
        )


def encode_repaired_traces_to_batches(
    traces: Sequence[RepairedTrace],
    encode_fn: Callable[[str], list[int]],
    device: torch.device | str = "cpu",
) -> tuple[list[SftBatch], list[PreferenceBatch]]:
    """Convert verified surgical repairs into exact assistant-masked SftBatch and SMPO PreferenceBatch."""
    sft_out: list[SftBatch] = []
    pref_out: list[PreferenceBatch] = []

    for tr in traces:
        p_ids = encode_fn(tr.rendered_prompt)
        win_ids = encode_fn(tr.repaired_completion)
        lose_ids = encode_fn(tr.failed_first_completion)

        chosen_full = torch.tensor([p_ids + win_ids], dtype=torch.int64, device=device)
        chosen_lbl = chosen_full.clone()
        chosen_lbl[:, : len(p_ids)] = -100

        rej_full = torch.tensor([p_ids + lose_ids], dtype=torch.int64, device=device)
        rej_lbl = rej_full.clone()
        rej_lbl[:, : len(p_ids)] = -100

        sft_out.append(SftBatch(input_ids=chosen_full, labels=chosen_lbl))
        pref_out.append(
            PreferenceBatch(
                chosen_ids=chosen_full,
                chosen_labels=chosen_lbl,
                rejected_ids=rej_full,
                rejected_labels=rej_lbl,
            )
        )
    return sft_out, pref_out
