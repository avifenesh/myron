import json, sys, glob, os
O, R = sys.argv[1], sys.argv[2]
def load(tag):
    for name in (f"{R}/{tag}.json", f"{R}/{tag}/results.json"):
        if os.path.exists(name):
            return json.load(open(name))
    raise SystemExit(f"no results for {tag} in {R}: {os.listdir(R)}")
tags = ["solo-plain", "solo-spec", "concurrent", "concurrent-plain"]
runs = {t: load(t) for t in tags}
def text(row):
    return (row.get("reasoning") or "") + (row.get("text") or "")
for i in range(3):
    r = json.load(open(f"{O}/lp-{i + 1}.json"))
    ch = r["choices"][0]
    m = ch["message"]
    toks = (ch.get("logprobs") or {}).get("content") or []
    again = (m.get("reasoning_content") or "") + (m.get("content") or "")
    rows = runs["solo-plain"]
    rows = rows if isinstance(rows, list) else rows.get("results", rows)
    plain = text(rows[i])
    print(f"prompt {i}: {len(toks)} tokens with logprobs; this plain run equals the earlier solo plain run: {again == plain}")
    for tag in tags[1:]:
        other_rows = runs[tag]
        other_rows = other_rows if isinstance(other_rows, list) else other_rows.get("results", other_rows)
        other = text(other_rows[i])
        if other == plain:
            print(f"  {tag}: identical"); continue
        k = next((j for j in range(min(len(plain), len(other))) if plain[j] != other[j]), min(len(plain), len(other)))
        joined = "".join(t["token"] for t in toks)
        first = next((n for n in range(len(toks)) if "".join(t["token"] for t in toks[n:n + 12]).startswith(plain[:12])), 0)
        pos, idx = 0, None
        for n, t in enumerate(toks):
            if n < first:
                continue
            if other[pos:pos + len(t["token"])] != t["token"]:
                idx = n; break
            pos += len(t["token"])
        if idx is None:
            print(f"  {tag}: departs at char {k}, outside the logprob tokens"); continue
        t = toks[idx]
        tops = [(x["token"], round(x["logprob"], 4)) for x in t.get("top_logprobs", [])]
        gap = round(tops[0][1] - tops[1][1], 4) if len(tops) > 1 else None
        print(f"  {tag}: departs at token {idx} {t['token']!r}; top3 {tops}; gap {gap}; other wrote {other[k - 5:k + 20]!r}")
