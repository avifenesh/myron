import json, os, sys, time, hashlib, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, sys.argv[2])
mode, root = sys.argv[1], Path(sys.argv[3])
from safetensors.torch import load_file
from drinkme.affine import checkpoint as ck
from drinkme.affine.qwen import sha256
lock = json.loads((root / "drinkme.json").read_bytes())
early = [k for k in lock["files"] if k.endswith(".safetensors") and not k.startswith("layer-")]
for k in early:  # evict from the page cache so every arm reads from disk
    fd = os.open(root / k, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
t = time.perf_counter()
if mode == "serial":
    for k in early:
        if sha256(root / k) != lock["files"][k]["sha256"]:
            raise SystemExit("bad " + k)
    out = {k: load_file(root / k) for k in early}
else:
    with ThreadPoolExecutor(max_workers=int(mode)) as pool:
        out = dict(zip(early, pool.map(lambda k: ck._read_verified(root / k, lock["files"][k]), early)))
dt = time.perf_counter() - t
n = sum(lock["files"][k]["bytes"] for k in early)
print(json.dumps({"arm": mode, "files": len(early), "bytes": n, "seconds": round(dt, 2), "GBps": round(n / dt / 1e9, 3), "tensors": sum(len(v) for v in out.values())}), flush=True)
