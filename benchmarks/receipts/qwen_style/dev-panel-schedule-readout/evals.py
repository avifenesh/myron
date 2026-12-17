import json
import pathlib
for a in ("constant", "cosine", "cosine_pool"):
    p = pathlib.Path("out") / a / "log.jsonl"
    if not p.exists():
        continue
    for line in p.read_text().splitlines():
        e = json.loads(line)
        if e.get("event") == "eval":
            s = e["slices"]["macro_f1"]
            aux = s["aux"]
            print(a, e["step"], round(aux["accuracy"], 4), round(s["score"], 4), round(aux["cross_entropy"], 3))
