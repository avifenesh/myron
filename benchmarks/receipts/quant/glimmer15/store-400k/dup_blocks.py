import os, re, collections
def look(path, label):
    order = []
    for l in open(path, errors="replace"):
        m = re.search(r"(\d\d:\d\d:\d\d),\d+.*Enqueued block for SSD cache write: ([0-9a-f]{16}).*size=([\d.]+) MB", l)
        if m:
            order.append((m[1], m[2], float(m[3])))
    seen, first, again = {}, [], []
    for i, (t, h, s) in enumerate(order):
        if h in seen:
            again.append((seen[h], t))
        else:
            seen[h] = len(seen); first.append((t, s))
    print(label, "distinct", len(seen), "GB", round(sum(s for _, s in first) / 1024, 2), "first store", first[0][0], "to", first[-1][0])
    if again:
        pos = [p for p, _ in again]
        print("  written again:", len(again), "positions", min(pos), "to", max(pos), "contiguous from the head:", sorted(pos) == list(range(len(pos))), "at", again[0][1], "to", again[-1][1])
base = os.path.expanduser("~/models/glimmer15/store400/serve-glimmer15-v2.log")
look(base, "400K")
lines = open(base, errors="replace").read().splitlines()
snap = [l for l in lines if "Captured prefill boundary cache snapshot" in l]
print("boundary snapshots staged during the first prefill:", sum(1 for l in snap if l[11:19] < "19:19:29"))
