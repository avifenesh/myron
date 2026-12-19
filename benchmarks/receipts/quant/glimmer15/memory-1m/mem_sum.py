import os, re
d = os.path.expanduser("~/models/glimmer15/mem")
sec = lambda t: sum(int(x) * k for x, k in zip(t.split(":"), (3600, 60, 1)))
mlx = {}
for l in open(d + "/mlx.log"):
    m = re.match(r"(\S+) active=([\d.]+) cache=([\d.]+)", l)
    if m: mlx[sec(m[1])] = (float(m[2]), float(m[3]))
fp = {}
for l in open(d + "/footprint.log"):
    m = re.match(r"(\S+) .*phys_footprint: ([\d.]+) (GB|MB)", l)
    if m: fp[sec(m[1])] = float(m[2]) / (1 if m[3] == "GB" else 1024)
marks = [(sec(m[1]), m[2]) for m in (re.match(r"== (\S+) (.*)", l) for l in open(os.path.expanduser("~/models/glimmer15/mem_job.log"))) if m]
marks.append((10**9, "end"))
med = lambda v: sorted(v)[len(v) // 2] if v else None
for (a, name), (b, _) in zip(marks, marks[1:]):
    t = [x for x in mlx if a <= x < b]
    if not t: continue
    # the middle half of the phase is steady decoding
    q = sorted(t)[len(t) // 4: max(len(t) // 4 + 1, 3 * len(t) // 4)]
    act = [mlx[x][0] for x in q]; pool = [mlx[x][1] for x in q]; f = [fp[x] for x in q if x in fp]
    print(f"{name:14s} secs {len(t):4d} | steady: live {med(act):6.2f} pool {med(pool):5.2f} footprint {med(f)} | max live {max(mlx[x][0] for x in t):6.2f} max pool {max(mlx[x][1] for x in t):5.2f} max footprint {max([fp[x] for x in t if x in fp], default=0)}")
