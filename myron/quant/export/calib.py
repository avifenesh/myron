"""Calibration and held-out text: load, window, and check they do not overlap."""

import json
from pathlib import Path
import tempfile

# Pinned public defaults. Each loader records the dataset revision it resolved.
DEFAULT_CALIBRATION = ("HuggingFaceH4/ultrachat_200k", None, "train_sft")
DEFAULT_HELDOUT = ("Salesforce/wikitext", "wikitext-2-raw-v1", "test")


def _rows(path):
    with path.open(encoding="utf-8") as lines:
        for n, line in enumerate(lines, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path.name} line {n}: expected a JSON object")
                yield n, row


def read_texts(path, field="text"):
    """Texts from a JSONL file (one object per line, `field` holds the text) or a plain text file."""
    path = Path(path)
    if path.suffix == ".jsonl":
        texts = []
        for n, row in _rows(path):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"{path.name} line {n}: expected a nonempty string in {field!r}")
            texts.append(row[field])
        return texts
    text = path.read_text(encoding="utf-8")
    return [t for t in text.split("\n\n") if t.strip()]


def check_calibration(path):
    """Refuse a calibration file that training may not read: a quantizer is fitted on it. That covers files below
    a NEVER-TRAIN, held-out or sealed marker and rows marked as held out. Rows set aside for calibration pass."""
    from myron.contracts.leak_guard import row_is_held_out
    from myron.contracts.library_bridge import training_blocked
    path = Path(path)
    if training_blocked(path):
        raise PermissionError(f"Calibration on {path} refused: it belongs to a NEVER-TRAIN, held-out or sealed asset")
    if path.suffix != ".jsonl":
        return
    for n, row in _rows(path):
        # The guard counts "calibration" among the held-out roles. Here it is the intended use.
        row = {k: v for k, v in row.items()
               if k not in ("split", "role") or str(v).strip().lower() not in ("calibrate", "calibration")}
        if row_is_held_out(row):
            raise PermissionError(f"Calibration on {path} refused: line {n} is marked as held out or never-train")


def hub_texts(name, config, split, limit, revision=None):
    """Texts from a Hugging Face dataset, with the revision the hub resolved."""
    from myron.contracts.arrow import require_pyarrow
    require_pyarrow()  # datasets opens the Parquet files of the Hub with it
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
    quantizer was fitted on. Pieces without a word, such as a rule or a lone brace, have nothing to compare."""
    from myron.contracts.jsonl_audit import run_leak_audit
    from myron.contracts.leak_guard import normalize_text
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for name, texts in (("calibration", calibration), ("held-out", heldout)):
            rows = [json.dumps({"text": t}) + "\n" for t in texts if normalize_text(t)]
            if not rows:
                raise ValueError(f"The {name} text has no words")
            paths.append(Path(tmp) / f"{name}.jsonl")
            paths[-1].write_text("".join(rows), encoding="utf-8")
        audit = run_leak_audit(paths[:1], paths[1:], audit_field="text")
    if not audit.passed:
        raise ValueError(f"Calibration and held-out text overlap: {audit}")
    return audit
