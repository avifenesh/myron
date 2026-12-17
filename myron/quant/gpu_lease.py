from __future__ import annotations

"""Optional cooperative GPU flock lease and thermal safety check (< 90 C default)."""

from contextlib import contextmanager
import fcntl
import os
import subprocess
import tempfile
from typing import Dict, Iterator, List, Optional


def check_gpu_thermals(max_temp_c: float = 90.0) -> List[Dict]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,temperature.gpu,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    cards = []
    for line in out.strip().splitlines():
        idx_s, uuid, temp_s, mem_s = [p.strip() for p in line.split(",")]
        temp = float(temp_s)
        if temp >= max_temp_c:
            raise RuntimeError(f"GPU {idx_s} ({uuid}) temperature {temp}C >= safety ceiling {max_temp_c}C")
        cards.append({"index": int(idx_s), "uuid": uuid, "temp_c": temp, "mem_mib": float(mem_s)})
    return cards


@contextmanager
def lease_gpu(
    index: int,
    max_temp_c: float = 90.0,
    require_idle_mib: Optional[float] = 256.0,
) -> Iterator[str]:
    """Check GPU thermals and acquire optional non-blocking flock file(s) configured via env vars."""
    cards = check_gpu_thermals(max_temp_c=max_temp_c)
    match = [c for c in cards if c["index"] == index]
    if not match:
        raise ValueError(f"GPU index {index} not found in nvidia-smi output")
    card = match[0]
    uuid = card["uuid"]

    lock_paths = []
    idx_dir = os.environ.get("DRINKME_GPU_INDEX_LOCK_DIR", "")
    if idx_dir and os.path.isdir(idx_dir):
        lock_paths.append(os.path.join(idx_dir, f"gpu{index}.lock"))
    uuid_dir = os.environ.get("DRINKME_GPU_UUID_LOCK_DIR", os.path.join(tempfile.gettempdir(), "drinkme-gpu-locks"))
    if uuid_dir:
        os.makedirs(uuid_dir, exist_ok=True)
        lock_paths.append(os.path.join(uuid_dir, f"{uuid}.lock"))

    fds = []
    try:
        for lp in lock_paths:
            fd = os.open(lp, os.O_CREAT | os.O_RDWR, 0o666)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                os.close(fd)
                raise RuntimeError(f"GPU {index} ({uuid}) lock busy at {lp}") from exc
            fds.append(fd)
        if require_idle_mib is not None and card["mem_mib"] > require_idle_mib:
            raise RuntimeError(f"Unleased process holds {card['mem_mib']} MiB on GPU {index} ({uuid})")
        yield uuid
    finally:
        for fd in reversed(fds):
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
