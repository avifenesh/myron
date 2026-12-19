import glob, json, os, statistics as st
B = os.path.expanduser("~/models/glimmer15/")
def each(p, skip):
    return [x["decode_tok_s"] for q in json.load(open(p))["rounds"][skip:] for x in q["each"] if x]
for lab, pat, skip in (("main/stack afternoon", "upstream2/doc-*.json", 1), ("val", "val/doc-plain-*.json", 1), ("plain in place", "upstream3/doc-*.json", 1), ("v7 64K", "v7/doc-*.json", 1), ("v7 988K", "v7/big-*.json", 0), ("final 988K", "final/big-*.json", 0), ("main/stack evening", "upstream4/doc-*.json", 1)):
    for p in sorted(glob.glob(B + pat)):
        e = each(p, skip); print(f"{lab:22s} {os.path.basename(p):38s} median {st.median(e):6.2f} worst {min(e):6.2f} best {max(e):6.2f} n {len(e)}")
for p in sorted(glob.glob(B + "upstream4/short-*.json") + glob.glob(B + "upstream2/short-*.json") + glob.glob(B + "v7/short-*.json")):
    r = json.load(open(p)); print("short", p.split("/")[-2], os.path.basename(p), r["each_tok_s_median"], r["each_tok_s_best"], r["round_tok_s_median"])
