"""Frozen feature panel with two distinct works per label."""

import argparse
import hashlib
import json
from pathlib import Path
import re


REV = "164853d214065df26a630ee1ab91a0c39e461caf"
FILE = "data/en-00000-of-00052-7cda8f63c262acf8.parquet"
SHA = "63d4ba4e7541798d3ae9fca4326ea7f4cec522fe237dbf1176cf010b8dd94e50"
PAIRS = [
    (35338, 7058), (22782, 48495), (13504, 15369), (40749, 40727), (44464, 22942), (45573, 3429),
    (55244, 50162), (32062, 35143), (16447, 44328), (1403, 1410), (16505, 15603), (53341, 37820),
    (21632, 671), (16677, 2014), (8133, 55850), (12002, 51181), (50169, 65310), (38300, 37167),
]


def extract(source, windows=(4, 2), chars=None):
    """Default: the fixed 72/36 panel. With other window counts or a width, an
    opt-in larger dev panel: evenly spaced windows of one width, none overlapping."""
    default = windows == (4, 2) and chars is None
    import pyarrow.parquet as pq
    if hashlib.sha256(source.read_bytes()).hexdigest() != SHA:
        raise ValueError("Wrong Gutenberg shard")
    wanted = {str(key) for pair in PAIRS for key in pair}
    books = {}
    for batch in pq.ParquetFile(source).iter_batches(batch_size=8):
        for row in batch.to_pylist():
            key = row["id"].split("-")[0]
            if key not in wanted or key in books:
                continue
            text = row["text"]
            author = re.search(r"^Author: *(.+)", text[:2500], re.I | re.M)
            if author and len(text) >= 85_000:
                books[key] = (author[1].strip(), text)
    if set(books) != wanted or len({a for a, _ in books.values()}) != len(PAIRS):
        raise ValueError("Book census changed")
    rows = {"train": [], "test": []}
    for label, (a, b) in enumerate(PAIRS):
        if books[str(a)][0] != books[str(b)][0]:
            raise ValueError("Mismatched attribution")
        for book, split, count in [(a, "train", windows[0]), (b, "test", windows[1])]:
            text = books[str(book)][1]
            for i in range(count):
                start = len(text) * (i + 1) // (count + 2)
                if default:
                    # The two Russell volumes share a passage after character
                    # 8,760 in this window. All 2,048 tokens fit before the cut.
                    width = 8700 if (book, i) == (40749, 2) else 13_000
                else:
                    width = min(chars or 13_000, len(text) // (count + 2))
                rows[split].append(dict(label=label, book=book, offset=start, text=text[start:start + width]))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--parquet", type=Path)
    parser.add_argument("--windows", default="4,2", help="Train and test windows per author (default 4,2)")
    parser.add_argument("--chars", type=int, help="Window width in characters for a dev panel")
    args = parser.parse_args()
    windows = tuple(int(x) for x in args.windows.split(","))
    if len(windows) != 2 or min(windows) < 1 or (args.chars is not None and args.chars < 200):
        parser.error("Expected --windows TRAIN,TEST with positive counts and --chars of at least 200")
    if args.parquet is None:
        from huggingface_hub import hf_hub_download
        args.parquet = Path(hf_hub_download("manu/project_gutenberg", FILE, repo_type="dataset", revision=REV))
    data = extract(args.parquet, windows, args.chars)
    args.out.mkdir(parents=True, exist_ok=False)
    if (windows, args.chars) != ((4, 2), None):
        # Some authors repeat passages across their two books. In a dev panel,
        # drop each test window that LeakageGuard ties to the training side.
        import tempfile
        from myron.contracts.jsonl_audit import run_leak_audit
        train = args.out / "train.jsonl"
        train.write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in data["train"]).encode())
        kept = []
        with tempfile.TemporaryDirectory() as tmp:
            probe = Path(tmp) / "one.jsonl"
            for row in data["test"]:
                probe.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
                if run_leak_audit([train], [probe], audit_field="text").passed:
                    kept.append(row)
        print("dropped test windows that overlap training:", len(data["test"]) - len(kept))
        data["test"] = kept
        train.unlink()
    for split, rows in data.items():
        path = args.out / f"{split}.jsonl"
        path.write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode())
        print(split, len(rows), hashlib.sha256(path.read_bytes()).hexdigest())
    from myron.recipes.qwen_style.data import check_splits
    check_splits(args.out / "train.jsonl", args.out / "test.jsonl")


if __name__ == "__main__":
    main()
