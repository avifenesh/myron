"""Raw text in, right-padded classification batches out."""

import json
from pathlib import Path

import torch

from myron.contracts.data_governance import assert_trainable_input
from myron.contracts.jsonl_audit import run_leak_audit


def check_splits(train, validation):
    assert_trainable_input(train)
    if validation:
        audit = run_leak_audit([train], [validation], audit_field="text")
        if not audit.passed:
            raise ValueError(f"LeakageGuard blocked the classification split: {audit}")


def read_rows(path, tok, length, classes=18):
    if not 1 <= length <= 2048:
        raise ValueError("Choose a token limit from 1 through 2048")
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for row, line in enumerate(stream, 1):
            item = json.loads(line)
            text, label = item["text"], item["label"]
            if not isinstance(text, str) or not text.strip() or type(label) is not int or not 0 <= label < classes:
                raise ValueError(f"Row {row}: expected text and an integer label in [0, {classes})")
            ids = tok.encode(text, add_special_tokens=False).ids[:length]
            if not ids:
                raise ValueError(f"Row {row} has no tokens")
            rows.append((ids, label))
    if not rows:
        raise ValueError("No examples")
    return rows


def batch(rows, device="cuda"):
    length = max(len(ids) for ids, _ in rows)
    # 248044 is the source's end-of-text ID. Never infer the mask by
    # comparing token values: that ID may also appear inside a document.
    ids = torch.full((len(rows), length), 248044, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for i, (values, _) in enumerate(rows):
        ids[i, :len(values)] = torch.as_tensor(values)
        mask[i, :len(values)] = 1
    labels = torch.tensor([label for _, label in rows], dtype=torch.long)
    return dict(input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device))
