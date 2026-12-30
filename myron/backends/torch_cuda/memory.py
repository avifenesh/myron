"""How much GPU memory a process can take, and how it runs out."""

from __future__ import annotations

import contextlib
import gc
from collections.abc import Iterator
from pathlib import Path

import torch


def is_out_of_memory(exc: BaseException) -> bool:
    """Kernels built outside PyTorch, such as the transformers Hub kernels, raise it as a plain RuntimeError."""
    return isinstance(exc, torch.cuda.OutOfMemoryError) or ("CUDA" in str(exc) and "out of memory" in str(exc))


def available_share(index: int, meminfo: Path = Path("/proc/meminfo")) -> float:
    """Share of the GPU memory that this process holds or can still take."""
    gc.collect()
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info(index)
    if torch.cuda.get_device_properties(index).is_integrated:
        # The CPU uses the same memory (GB10). `free` leaves out the page cache, which Linux gives back when asked. And
        # when memory runs out, the kernel kills processes and no allocation fails, so a fifth stays free for the host.
        sizes = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in meminfo.read_text().splitlines()}
        free = max(0, sizes["MemAvailable"] - sizes["MemTotal"] // 5)
    return min(1.0, (free + torch.cuda.memory_reserved(index)) / total)


@contextlib.contextmanager
def memory_limit(share: float, index: int) -> Iterator[None]:
    """Let PyTorch take at most this share of the GPU memory. An allocation beyond it fails like on a full GPU."""
    # torch 2.4 and 2.5 cannot tell the current limit.
    before = getattr(torch.cuda, "get_per_process_memory_fraction", lambda _: 1.0)(index)
    torch.cuda.set_per_process_memory_fraction(min(before, share), index)
    try:
        yield
    finally:
        torch.cuda.set_per_process_memory_fraction(before, index)
