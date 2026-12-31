from __future__ import annotations

"""Optional cooperative GPU flock lease and thermal safety check (< 90 C default)."""

from contextlib import contextmanager, suppress
import fcntl
import os
import pwd
import subprocess
import tempfile
from typing import Dict, Iterator, List, Optional
import warnings


def _reading(field: str) -> Optional[float]:
    """A number, or None where the device does not report one, such as memory.used on a DGX Spark."""
    return None if field.strip("[]") in ("N/A", "Not Supported") else float(field)


def check_gpu_thermals(max_temp_c: float = 90.0) -> List[Dict]:
    """List the cards and raise if one is too hot. `temp_c` and `mem_mib` are None where a card does not report them."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,temperature.gpu,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    cards = []
    for line in out.strip().splitlines():
        idx_s, uuid, temp_s, mem_s = [p.strip() for p in line.split(",")]
        temp = _reading(temp_s)
        if temp is None:
            warnings.warn(f"GPU {idx_s} ({uuid}) reports no temperature, so the {max_temp_c}C ceiling is not checked",
                          stacklevel=2)
        elif temp >= max_temp_c:
            raise RuntimeError(f"GPU {idx_s} ({uuid}) temperature {temp}C >= safety ceiling {max_temp_c}C")
        cards.append({"index": int(idx_s), "uuid": uuid, "temp_c": temp, "mem_mib": _reading(mem_s)})
    return cards


def _card(index: int, max_temp_c: float) -> Dict:
    match = [c for c in check_gpu_thermals(max_temp_c=max_temp_c) if c["index"] == index]
    if not match:
        raise ValueError(f"GPU index {index} not found in nvidia-smi output")
    return match[0]


def _account_lock_dir() -> str:
    """The same directory in every session of an account. TMPDIR and HOME can differ between two sessions."""
    try:
        home = pwd.getpwuid(os.getuid()).pw_dir
    except KeyError:  # a container started with a user id that has no account
        home = os.environ.get("HOME", "/")
    return os.path.join(home, ".cache", "myron", "gpu-locks")


@contextmanager
def lease_gpu(
    index: int,
    max_temp_c: float = 90.0,
    require_idle_mib: Optional[float] = 256.0,
) -> Iterator[str]:
    """Check GPU thermals, lock the card or fail at once, then check that no other process holds memory on it.

    The lock file is `~/.cache/myron/gpu-locks/<uuid>.lock`. DRINKME_GPU_UUID_LOCK_DIR names another directory, for
    example one that several accounts or containers share: each of them must be able to add files to it. An empty value
    turns this lock off. If the directory DRINKME_GPU_INDEX_LOCK_DIR exists, `gpu<index>.lock` in it is locked too.
    """
    uuid = _card(index, max_temp_c)["uuid"]
    fds = []

    def hold(path: str) -> None:
        try:
            fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o666)
            with suppress(PermissionError):  # it is the file of another account
                os.fchmod(fd, 0o666)  # whatever the umask: other accounts have to open it
        except PermissionError:  # a lock needs no write access, and the file of another account often gives none
            if not os.path.exists(path):
                raise
            fd = os.open(path, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            if isinstance(exc, BlockingIOError):
                raise RuntimeError(f"GPU {index} ({uuid}) lock busy at {path}") from exc
            raise
        fds.append(fd)

    try:
        idx_dir = os.environ.get("DRINKME_GPU_INDEX_LOCK_DIR", "")
        if idx_dir and os.path.isdir(idx_dir):
            hold(os.path.join(idx_dir, f"gpu{index}.lock"))
        uuid_dir = os.environ.get("DRINKME_GPU_UUID_LOCK_DIR")
        if uuid_dir:
            os.makedirs(uuid_dir, exist_ok=True)
            hold(os.path.join(uuid_dir, f"{uuid}.lock"))
        elif uuid_dir is None:
            # Older versions lock only the directory under TMPDIR. While one of them can still start jobs on the machine,
            # both are locked, so that its jobs and those of this version exclude each other.
            mine = os.path.realpath(_account_lock_dir())
            older = os.path.realpath(os.path.join(tempfile.gettempdir(), "drinkme-gpu-locks"))
            held, failed = [], []
            for path in dict.fromkeys((mine, older)):
                try:
                    if path == mine:
                        os.makedirs(path, mode=0o700, exist_ok=True)
                    elif not os.path.isdir(path):
                        with suppress(FileExistsError):  # a job that starts at the same moment was faster
                            os.mkdir(path)
                            os.chmod(path, 0o1777)  # whatever the umask: other accounts add the files of other cards
                    hold(os.path.join(path, f"{uuid}.lock"))
                    held.append(path)
                except OSError as exc:
                    failed.append(exc)
            if not held:
                raise RuntimeError(f"No place for the lock of GPU {index} ({uuid}): {failed[0]}. "
                                   "Set DRINKME_GPU_UUID_LOCK_DIR to a directory that can be written")
            if failed:
                warnings.warn(f"{failed[0]}: GPU {index} ({uuid}) is locked only in {held[0]}, where a job of another "
                              "account, TMPDIR or version may not look. Set DRINKME_GPU_UUID_LOCK_DIR to a directory that "
                              "all jobs share", stacklevel=3)
        if require_idle_mib is not None:
            used = _card(index, max_temp_c)["mem_mib"]  # as it is now that the lock is held
            if used is None:
                warnings.warn(f"GPU {index} ({uuid}) reports no memory use, so an unleased process on it goes unnoticed",
                              stacklevel=3)
            elif used > require_idle_mib:
                raise RuntimeError(f"Unleased process holds {used} MiB on GPU {index} ({uuid})")
        yield uuid
    finally:
        for fd in reversed(fds):
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
