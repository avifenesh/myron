"""Ship rows a generator writes (myron.tether.corpus --out FILE) to an island store, in complete chunks.

    ISLAND_STORE_TOKEN=... python tools/tether/ship_rows.py --src gen.jsonl --store https://.../ \
        --prefix harvest/gen1 --every 300

Every --every seconds the new complete lines of --src go into one object PREFIX/chunk-NNNNNN.jsonl.
The offset already shipped is kept next to the source, so a restart neither drops nor repeats rows.
A teacher worker started with --follow-glob '<store dir>/harvest/*/chunk-*.jsonl' trains on them.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from myron.tether.islands import open_store


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--every", type=float, default=300.0)
    ap.add_argument("--min-rows", type=int, default=64)
    ap.add_argument("--once", action="store_true", help="ship what is there (any number of rows) and exit")
    args = ap.parse_args()
    src = Path(args.src)
    state_p = src.with_suffix(src.suffix + ".shipped.json")
    st = json.loads(state_p.read_text()) if state_p.is_file() else {"offset": 0, "chunk": 0, "rows": 0, "tokens": 0}
    store = open_store(args.store)
    while True:
        if src.is_file():
            with open(src, "rb") as f:
                f.seek(st["offset"])
                data = f.read()
            end = data.rfind(b"\n") + 1  # complete lines only
            lines = [ln for ln in data[:end].splitlines() if ln.strip()]
            if len(lines) >= (1 if args.once else args.min_rows):
                tok = sum(len(json.loads(ln).get("response_ids", [])) for ln in lines)
                store.put(f"{args.prefix}/chunk-{st['chunk']:06d}.jsonl", b"\n".join(lines) + b"\n")
                st["offset"] += end
                st["chunk"] += 1
                st["rows"] += len(lines)
                st["tokens"] += tok
                state_p.write_text(json.dumps(st))
                print(json.dumps({"shipped_chunk": st["chunk"] - 1, "rows": len(lines), "response_tokens": tok,
                                  "total_rows": st["rows"], "total_response_tokens": st["tokens"]}), flush=True)
        if args.once:
            return
        time.sleep(args.every)


if __name__ == "__main__":
    main()
