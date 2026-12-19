import json, sys, glob, os
d = sys.argv[1]
def text(path):
    m = json.load(open(path))["choices"][0]["message"]
    return (m.get("reasoning_content") or "") + "|" + (m.get("content") or "")
names = sorted({os.path.basename(p).split("-", 2)[2][:-5] for p in glob.glob(d + "/g-*-*.json")})
print("runs:", names)
for i in (1, 2, 3):
    base = {kv: text(f"{d}/g-{i}-none.{kv}.main.json") for kv in ("native", "affine8")}
    print(f"prompt {i}: none native == none affine8: {base['native'] == base['affine8']}")
    for name in names:
        kv = name.split(".")[1]
        t = text(f"{d}/g-{i}-{name}.json")
        a = base[kv]
        if t == a:
            print(f"  {name}: identical"); continue
        k = next((j for j in range(min(len(a), len(t))) if a[j] != t[j]), min(len(a), len(t)))
        print(f"  {name}: DIFFERENT at char {k} of {len(a)}")
