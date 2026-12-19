import json, sys
d = sys.argv[1]
def text(path):
    m = json.load(open(path))["choices"][0]["message"]
    return (m.get("reasoning_content") or "") + (m.get("content") or "")
for i in (1, 2, 3):
    plain = text(f"{d}/g-{i}-none.affine8.main.json")
    try:
        toks = json.load(open(f"{d}/lp-{i}.json"))["choices"][0]["logprobs"]["content"]
    except Exception:
        toks = []
    for name in ("draft.affine8.main", "draft.affine8.route", "draft.affine8.serve"):
        other = text(f"{d}/g-{i}-{name}.json")
        if other == plain:
            print(f"prompt {i} {name}: identical"); continue
        if not toks:
            print(f"prompt {i} {name}: departs, no logprobs"); continue
        first = next((n for n in range(len(toks)) if "".join(t["token"] for t in toks[n:n + 12]).startswith(plain[:12])), 0)
        pos, idx = 0, None
        for n, t in enumerate(toks):
            if n < first:
                continue
            if other[pos:pos + len(t["token"])] != t["token"]:
                idx = n; break
            pos += len(t["token"])
        t = toks[idx]
        tops = [(x["token"], round(x["logprob"], 4)) for x in t.get("top_logprobs", [])]
        print(f"prompt {i} {name}: departs at token {idx - first} {t['token']!r}; top3 {tops}; gap {round(tops[0][1] - tops[1][1], 4)}; other wrote {other[pos:pos + 12]!r}")
