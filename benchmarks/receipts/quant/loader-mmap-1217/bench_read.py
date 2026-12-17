import json
import os
import sys
import time
import threading
import importlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# usage: hb4.py ARM SRC_ROOT MODULE PACK [KEYS...]; ARM serial|N
arm, src, modname, root = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
sys.path.insert(0, src)
ck = importlib.import_module(modname)
from safetensors.torch import load_file  # noqa: E402  (after the sys.path insert above)

lock = json.loads((root / "drinkme.json").read_bytes())
keys = sys.argv[5:] or [k for k in lock["files"] if k.endswith(".safetensors") and not k.startswith("layer-")]
keys = [k for k in keys if (root / k).exists()]
evict = os.environ.get("EVICT", "1") == "1"
if evict:
    for k in keys:
        fd = os.open(root / k, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)


def mem():
    d = {}
    for line in open("/proc/self/status"):
        if line.startswith(("VmRSS", "RssAnon", "RssFile", "RssShmem")):
            d[line.split(":")[0]] = int(line.split()[1]) // 1024
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            d["MemAvailable"] = int(line.split()[1]) // 1024
    return d


m0 = mem()
peak = {"RssAnon": 0, "min_avail": m0["MemAvailable"]}
stop = False


def watch():
    while not stop:
        m = mem()
        peak["RssAnon"] = max(peak["RssAnon"], m["RssAnon"])
        peak["min_avail"] = min(peak["min_avail"], m["MemAvailable"])
        time.sleep(0.05)


w = threading.Thread(target=watch, daemon=True)
w.start()
t = time.perf_counter()
if arm == "serial":
    import hashlib

    for k in keys:
        h = hashlib.sha256()
        with open(root / k, "rb") as f:
            for b in iter(lambda: f.read(64 << 20), b""):
                h.update(b)
        assert h.hexdigest() == lock["files"][k]["sha256"], k
    out = {k: load_file(root / k) for k in keys}
else:
    with ThreadPoolExecutor(max_workers=int(arm)) as pool:
        out = dict(zip(keys, pool.map(lambda k: ck._read_verified(root / k, lock["files"][k]), keys)))
dt = time.perf_counter() - t
stop = True
w.join()
m1 = mem()
n = sum(lock["files"][k]["bytes"] for k in keys)
print(
    json.dumps(
        {
            "arm": arm,
            "reader": modname,
            "files": len(keys),
            "GB": round(n / 1e9, 2),
            "seconds": round(dt, 2),
            "peak_RssAnon_MiB": peak["RssAnon"],
            "end": m1,
            "start_MemAvailable_MiB": m0["MemAvailable"],
            "min_MemAvailable_MiB": peak["min_avail"],
            "tensors": sum(len(v) for v in out.values()),
        }
    ),
    flush=True,
)
