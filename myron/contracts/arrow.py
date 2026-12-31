"""Read Parquet only with a pyarrow whose Brotli decoder is fixed."""

from __future__ import annotations

from types import ModuleType

_FIXED = (26, 0, 1)


def require_pyarrow() -> ModuleType:
    """pyarrow 26.0.1 or newer, or an ImportError that says what to do. Call it before anything that opens Parquet.

    Earlier wheels carry the Brotli decoder of CVE-2026-111497 (GHSA-9v8h-qqgm-4m35), which writes out of bounds on a
    crafted stream. A Parquet file names the codec of its own pages, so any file can reach that decoder.
    """
    needed = "Parquet needs pyarrow 26.0.1 or newer, which needs Python 3.11 or newer"
    try:
        import pyarrow
    except ImportError:
        raise ImportError(f"pyarrow is not installed. {needed}") from None
    if pyarrow.cpp_version_info < _FIXED:
        raise ImportError(f"pyarrow {pyarrow.__version__} has the Brotli flaw CVE-2026-111497. {needed}")
    return pyarrow
