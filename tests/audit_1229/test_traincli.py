"""Audit 2026-12-29, area traincli: myron train, myron harvest and the Hugging Face bridge.

The real entry points on CPU, with a character tokenizer and tiny models.
"""

from __future__ import annotations

import copy
import json
import re
import shutil
from collections import OrderedDict
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from myron import cli
from myron.adapters.lora import LoRALinear, inject_lora
from myron.adapters.sidecars import DeltaSidecar
from myron.backends.torch_cuda.runner import CudaEngineRunner
from myron.cli import train_causal_lm
from myron.data import build_eval_slices, build_sft_batches, capture_topk_shards, tokenize_chat_dataset
from myron.hf import WrappedCausalLM, merge_peft_wise_ft, save_peft_pretrained, wrap_hf_causal_lm
from myron.protocol import RunConfig
from myron.recipes.sft_pref import SftPreferenceRecipe, token_mean_logprob_slice


VOCAB = 4 + 128


class _CharTokenizer:
    """One token per ASCII character, and one each for <think>, </think> and the end of a turn."""

    pad_token_id, eos_token_id = 0, 1
    special = {"<|im_end|>": 1, "<think>": 2, "</think>": 3}

    def encode(self, text, add_special_tokens=False):
        ids = []
        for part in re.split(r"(<\|im_end\|>|</?think>)", text):
            ids += [self.special[part]] if part in self.special else [4 + ord(c) for c in part]
        return ids

    def decode(self, ids, skip_special_tokens=False):
        special = {} if skip_special_tokens else {i: text for text, i in self.special.items()}
        return "".join(chr(i - 4) if i >= 4 else special.get(i, "") for i in ids)


class _Trunk(nn.Module):
    def __init__(self, vocab, d):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.embed(input_ids)
        return SimpleNamespace(last_hidden_state=self.norm(h + self.o_proj(F.silu(self.q_proj(h)))))


class _ToyLM(nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.model = _Trunk(VOCAB, 24)
            self.lm_head = nn.Linear(24, VOCAB, bias=False)

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(logits=self.lm_head(self.model(input_ids).last_hidden_state))


TRAIN = [
    {
        "prompt": f"write machine code function variant {i} with distinct specification alpha beta case",
        "response": "<think>plan</think>89F8C3",
    }
    for i in range(6)
]
PAIRS = [{"prompt": f"pref prompt {i}", "chosen": "<think>ok</think>4801F8C3", "rejected": "bad"} for i in range(4)]
EVAL = [
    {"prompt": "what is the determinant of this unrelated held out matrix", "response": "89C3", "slice": "dev_math"},
    {"prompt": "translate these bytes into assembly", "response": "F8C3", "slice": "dev_mc"},
]


def _train(out_dir, *, base_seed=0, model=None, **options):
    defaults = dict(
        mode="sft", train_jsonl=TRAIN, eval_jsonl=EVAL, tokenizer=_CharTokenizer(), lora_r=4, lora_alpha=8.0,
        total_steps=12, batch_size=2, grad_accum=1, lr=5e-3, dtype=torch.float32, gradient_checkpointing=False,
    )
    return train_causal_lm(model or _ToyLM(base_seed), out_dir=out_dir, **(defaults | options))


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _adapter(directory):
    return load_file(str(Path(directory) / "adapter_model.safetensors"))


def _same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _receipt(run):
    return json.loads((run / "stage_receipt.json").read_text(encoding="utf-8"))


def _files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


# R10-8: rows without a supervised token are counted, and an eval slice does not vanish.

LONG = " ".join(f"word{i}" for i in range(90))


def test_r10_8_rows_without_a_target_are_counted():
    rows = [
        {"id": "ok", "prompt": "short question", "response": "42"},
        {"id": "long", "prompt": LONG, "response": "42"},
        {"id": "open", "messages": [{"role": "user", "content": "short question"}]},
    ]
    with pytest.warns(UserWarning, match="skipped 2/3"):
        encoded = tokenize_chat_dataset(_CharTokenizer(), rows, max_length=200)
    assert [e.row_id for e in encoded] == ["ok"]
    assert [row_id for row_id, _ in encoded.skipped_rows] == ["long", "open"]
    assert "max_length=200" in encoded.skipped_rows[0][1] and "assistant" in encoded.skipped_rows[1][1]
