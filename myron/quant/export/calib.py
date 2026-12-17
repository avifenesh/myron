"""Calibration and held-out text: load, window, and check they do not overlap."""

import json
from pathlib import Path
import tempfile

# Pinned public defaults. Each loader records the dataset revision it resolved.
DEFAULT_CALIBRATION = ("HuggingFaceH4/ultrachat_200k", None, "train_sft")
DEFAULT_HELDOUT = ("Salesforce/wikitext", "wikitext-2-raw-v1", "test")


def read_texts(path, field="text"):
    """Texts from a JSONL file (one object per line, `field` holds the text) or a plain text file."""
    path = Path(path)
    if path.suffix == ".jsonl":
        texts = []
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"{path.name} line {n}: expected a nonempty string in {field!r}")
            texts.append(row[field])
        return texts
    text = path.read_text(encoding="utf-8")
    return [t for t in text.split("\n\n") if t.strip()]


def hub_texts(name, config, split, limit, revision=None):
    """Texts from a Hugging Face dataset, with the revision the hub resolved."""
    from datasets import load_dataset
    from huggingface_hub import HfApi
    sha = revision or HfApi().dataset_info(name).sha
    ds = load_dataset(name, config, split=split, revision=sha)
    texts = []
    for row in ds:
        if "messages" in row:
            text = "\n".join(m["content"] for m in row["messages"] if isinstance(m.get("content"), str))
        else:
            text = row.get("text", "")
        if text.strip():
            texts.append(text)
        if len(texts) >= limit:
            break
    return texts, sha


def windows(tokenizer, texts, length, count):
    """Concatenate the texts and cut `count` token windows of exactly `length` tokens."""
    if length < 8 or count < 1:
        raise ValueError("Expected a window length of at least 8 and a positive count")
    ids = []
    for text in texts:
        ids.extend(tokenizer(text, add_special_tokens=False)["input_ids"])
        if tokenizer.eos_token_id is not None:
            ids.append(tokenizer.eos_token_id)
        if len(ids) >= length * count:
            break
    out = [ids[i:i + length] for i in range(0, len(ids) - length + 1, length)][:count]
    if len(out) < count:
        raise ValueError(f"Only {len(out)} windows of {length} tokens; need {count}")
    return out


def check_disjoint(calibration, heldout):
    """LeakageGuard over calibration and held-out text, so the gate never scores text the
    quantizer was fitted on."""
    from myron.contracts.jsonl_audit import run_leak_audit
    with tempfile.TemporaryDirectory() as tmp:
        a, b = Path(tmp) / "calibration.jsonl", Path(tmp) / "heldout.jsonl"
        a.write_text("".join(json.dumps({"text": t}) + "\n" for t in calibration), encoding="utf-8")
        b.write_text("".join(json.dumps({"text": t}) + "\n" for t in heldout), encoding="utf-8")
        audit = run_leak_audit([a], [b], audit_field="text")
    if not audit.passed:
        raise ValueError(f"Calibration and held-out text overlap: {audit}")
    return audit
