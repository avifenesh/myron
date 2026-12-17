import json, pathlib
for a in ("constant", "cosine", "cosine_pool"):
    p = pathlib.Path("out") / a / "log.jsonl"
    if not p.exists():
        continue
    for line in p.read_text().splitlines():
        e = json.loads(line)
        if e.get("event") == "eval":
            s = e["slices"]["macro_f1"]
            print(a, e["step"], round(s["aux"]["accuracy"], 4), round(s["score"], 4), round(s["aux"]["cross_entropy"], 3))
