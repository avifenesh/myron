"""Time the secret scan of `myron data mark`, `verify` and `seal` on synthetic chat rows.

    python experiments/secret_scan_1230/bench_scan.py --dir DATA
    PYTHONPATH=OTHER_CHECKOUT python experiments/secret_scan_1230/bench_scan.py --dir DATA

The first call writes 16 JSONL files of 60 MiB to DATA, always the same. Needs /usr/share/dict/words and scrump.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import myron
from myron.contracts.data_governance import scan_for_secrets


def write_rows(root: Path, files: int = 16, mib: int = 60) -> None:
    rng = random.Random(0)
    words = [word for word in Path("/usr/share/dict/words").read_text().split() if len(word) < 12]
    root.mkdir(parents=True)
    for n in range(files):
        with (root / f"rows{n}.jsonl").open("w") as out:
            size = 0
            while size < mib * 2**20:
                question, answer = (" ".join(rng.choices(words, k=k)) for k in (60, 240))
                chat = [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
                row = json.dumps({"id": f"{n}-{size}", "messages": chat}) + "\n"
                size += 6 * out.write(row)
                out.write(row * 5)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    if not args.dir.exists():
        write_rows(args.dir)
    mib = sum(path.stat().st_size for path in args.dir.iterdir()) / 2**20
    for _ in range(args.runs):
        start = time.perf_counter()
        clean, findings = scan_for_secrets(args.dir)
        seconds = time.perf_counter() - start
        result = {"mib": round(mib), "seconds": round(seconds, 2), "mib_per_s": round(mib / seconds, 1), "clean": clean}
        print(json.dumps({"code": str(Path(myron.__file__).parents[1].name), **result, "findings": findings}), flush=True)


if __name__ == "__main__":
    main()
