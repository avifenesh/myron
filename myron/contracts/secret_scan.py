"""Secret scanning: every file of an asset is read by built-in key patterns and, when it is installed, by `scrump`.

A scan is clean only when it has read everything. Files of any size and name are read, large ones in parts, and
gzip, bzip2, xz, zstd, tar, zip, SQLite and Parquet files are opened, also one inside another. What stands next to the
packed data, such as names, comments and metadata, is read too. A file that cannot be read (damaged, encrypted, or
packed in a format with no decoder here) is a finding, `<file>:0:not_scanned:<reason>`, so the check fails instead of
passing.

Three limits remain:

- Text that is encoded (base64, or UTF-16 and UTF-32 without a byte order mark), or that a format not named here holds
  packed inside itself, such as a PDF or a self-extracting program, is not seen.
- Arrow files (`.arrow`, `.feather`) are read as plain binary data. A key that fills a cell touches the cells beside it
  and can be missed there, and compressed buffers are not opened.
- A packed file with damaged first bytes is recognised only by a name such as `rows.jsonl.gz` or `shard.tgz`.

`scrump` (https://github.com/avifenesh/scrump), from `PATH` or `~/.local/bin/scrump`, gets the same text in batches
(`scrump --records scan --fail-on-hit -`), but not the packed bytes of Parquet and zstd files, and parses pcap, hprof,
JFR and perf captures itself (`scrump scan --fail-on-hit`). The built-in patterns always run, so hosts without
`scrump` stay protected. Matched secret values are never emitted (`--samples` is never passed). In the name of a file
or a member, a key that the built-in patterns know is replaced by the name of its rule.
"""

from __future__ import annotations

import bz2
import codecs
import contextlib
import functools
import gzip
import hashlib
import io
import lzma
import os
import re
import shutil
import sqlite3
import stat
import string
import subprocess
import tarfile
import tempfile
import threading
import zipfile
import zlib
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, BinaryIO

import numpy as np

from myron.contracts.arrow import require_pyarrow

if TYPE_CHECKING:
    import pyarrow.parquet as pq

ROW_SUFFIXES: frozenset[str] = frozenset({".jsonl", ".rows", ".ndjson"})
# Known text, scanned whole even when it holds a NUL byte. Any other data with NUL bytes counts as binary.
TEXT_SCAN_SUFFIXES: frozenset[str] = ROW_SUFFIXES | frozenset(
    {".json", ".md", ".txt", ".yaml", ".yml", ".toml", ".env", ".csv"}
)


def _key(literal: str, rest: str) -> re.Pattern[str]:
    r"""A key that starts with `literal`, where a word starts or right after one of these:

    - the length of a string in binary data, which can be a letter or a digit. It follows a protobuf tag, or the
      string mark of a pickle (`\x8c`) or MessagePack (`\xd9`).
    - an escape in a JSON row or a `repr`, such as `\n`, `\x1b` or `\u00a0`.

    The literal comes first and the look behind it second: the regex engine then searches for the literal alone,
    which is ten times faster on a large shard than a leading `\b`.
    """
    starts = [rf"(?<!\w{literal})", rf"(?<=[\x00-\x08\x0e-\x1f\x8c\xd9]\w{literal})"]
    escapes = [r"\\[bfnrt]", r"\\x[0-9a-fA-F]{2}", r"\\u[0-9a-fA-F]{4}"]
    starts += [f"(?<={escape}{literal})" for escape in escapes]
    return re.compile(rf"{literal}(?:{'|'.join(starts)}){rest}\b", re.ASCII)


SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_or_sk_token", _key("sk-", r"(?:proj-|ant-)?[A-Za-z0-9\-_]{24,}")),
    ("huggingface_token", _key("hf_", r"[A-Za-z0-9]{24,}")),
    ("github_token", _key("gh", r"[pousr]_[A-Za-z0-9]{24,}")),
    ("aws_access_key", _key("AKIA", r"[0-9A-Z]{16}")),
    ("google_api_key", _key("AIza", r"[0-9A-Za-z\-_]{35}")),
    ("private_key_pem", re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----")),
)
_BYTE_PATTERNS = tuple((name, re.compile(pattern.pattern.encode())) for name, pattern in SECRET_PATTERNS)

_SCRUMP_RULE_RE = re.compile(r"\brule=([A-Za-z0-9_.\-]+)")
_SCRUMP_SPAN_RE = re.compile(r":0x([0-9a-fA-F]+)\+(\d+)\s+rule=([A-Za-z0-9_.\-]+)")
_SCRUMP_RECORD_RE = re.compile(r'origin=Section\("record (\d+)"\)')
_HEX64_BYTES_RE = re.compile(rb"[0-9a-fA-F]{64}")
_TEXT_RUN_RE = re.compile(rb"[ -~]{15,}")
# For binary data: a batch that starts with bytes that are not UTF-8 takes scrump four times longer.
_ASCII_ONLY = bytes(range(128)) + bytes(128)
_BASE64 = (string.ascii_letters + string.digits + "+/=").encode()
# A key stands alone. No scrump rule describes a value of more than 1000 characters.
_PAYLOAD_CHARS = 1024
_RECORD_BATCH_MAX_BYTES = 32 * 1024 * 1024
# One scrump uses one core and reads about 25 MiB/s. Sixteen at once were no faster than eight.
_SCRUMP_AT_ONCE = 8

# Two parts of one file overlap by more than the longest key, PEM blocks included.
_OVERLAP_BYTES = 64 * 1024
# How far a pattern looks behind the start of a key.
_LOOK_BEHIND_BYTES = 8
# Kept on each side of text in binary data: the name of a key is usually next to its value.
_CONTEXT_BYTES = 64
# Stops at an archive that contains itself.
_MAX_NESTING = 16

_SCRUMP_CAPTURE_RE = re.compile(
    rb"JAVA PROFILE |FLR\x00|PERFILE2"
    rb"|\xd4\xc3\xb2\xa1|\xa1\xb2\xc3\xd4|\x4d\x3c\xb2\xa1|\xa1\xb2\x3c\x4d"  # pcap
    rb"|\n\r\r\n[\x00-\xff]{4}(?:\x4d\x3c\x2b\x1a|\x1a\x2b\x3c\x4d)"  # pcapng
)
_NO_DECODER: dict[bytes, str] = {
    b"7z\xbc\xaf\x27\x1c": "7z archive",
    b"Rar!\x1a\x07": "RAR archive",
    b"\x04\x22\x4d\x18": "LZ4 data",
    b"\x02\x21\x4c\x18": "LZ4 data",  # the older frame
    b"\xff\x06\x00\x00sNaPpY": "Snappy data",
    b"PACK\x00\x00\x00": "git pack",
    # Changes that are not in the database file yet. A checkpoint moves them there and the log goes away.
    b"\x37\x7f\x06\x82": "SQLite write-ahead log",
    b"\x37\x7f\x06\x83": "SQLite write-ahead log",
}
_BYTE_ORDER_MARKS: tuple[tuple[bytes, str], ...] = (
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


def _is_executable(path: Path) -> bool:
    return path.is_file() and os.access(path, os.X_OK)


def resolve_scrump_binary(
    scrump_bin: str | Path | None = None,
    *,
    use_scrump: bool = True,
) -> str | None:
    """Resolve `scrump` CLI path, returning None when disabled or absent."""
    if not use_scrump:
        return None
    if scrump_bin is not None:
        raw = str(scrump_bin).strip()
        cand = Path(raw).expanduser()
        if _is_executable(cand):
            return str(cand)
        found = shutil.which(raw)
        if found:
            return found
        raise FileNotFoundError(f"Requested scrump binary is not executable: {scrump_bin}")

    env_val = os.environ.get("MYRON_SCRUMP_BIN")
    if env_val is not None:
        norm = env_val.strip()
        if norm.lower() in ("", "0", "false", "off", "none"):
            return None
        cand = Path(norm).expanduser()
        if _is_executable(cand):
            return str(cand)
        found = shutil.which(norm)
        if found:
            return found
        raise FileNotFoundError(f"MYRON_SCRUMP_BIN is not executable: {env_val}")

    found = shutil.which("scrump")
    if found:
        return found
    local_default = Path.home() / ".local" / "bin" / "scrump"
    if _is_executable(local_default):
        return str(local_default)
    return None


def _exec_scrump(
    cmd: list[str],
    *,
    stdin_bytes: bytes | None = None,
) -> tuple[int, bytes, bytes]:
    """Execute `scrump` via Popen so `rclone` subprocess.run mocks do not intercept it."""
    # The output goes to files, so the input can go in one write. communicate() writes 512 bytes at a time on macOS,
    # and with several scrumps running, those writes wait for each other.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        with subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            bufsize=0,
        ) as proc, contextlib.suppress(BrokenPipeError):  # its exit status says why it stopped reading
            rest = memoryview(stdin_bytes or b"")
            while rest:
                rest = rest[proc.stdin.write(rest) :]
        out.seek(0)
        err.seek(0)
        return proc.returncode, out.read(), err.read()


def _collect_asset_file_sha256s(root: Path) -> set[str]:
    """Compute SHA-256 digests of regular files in `root` as cryptographic preimage witnesses."""
    digests: set[str] = set()
    for base, _, names in os.walk(root):
        for name in sorted(names):
            p = Path(base) / name
            if not p.is_file() or p.is_symlink():
                continue
            try:
                h = hashlib.sha256()
                with p.open("rb") as stream:
                    while chunk := stream.read(1024 * 1024):
                        h.update(chunk)
                digests.add(h.hexdigest())
            except OSError:
                continue
    return digests


def _is_sha256_file_witness(
    buf: bytes,
    offset: int,
    length: int,
    get_witness_hashes: Callable[[], set[str]],
) -> bool:
    if length != 64 or offset < 0 or offset + 64 > len(buf):
        return False
    cand = buf[offset : offset + 64]
    if not _HEX64_BYTES_RE.fullmatch(cand):
        return False
    return cand.decode("ascii").lower() in get_witness_hashes()


def _in_base64_payload(buf: bytes, offset: int, length: int) -> bool:
    """Whether a hit is a piece of a long base64 payload, such as an image, where hundreds of rules match by chance."""
    before = buf[max(offset - _PAYLOAD_CHARS, 0) : offset]
    after = buf[offset + length : offset + length + _PAYLOAD_CHARS]
    around = len(before) - len(before.rstrip(_BASE64)) + len(after) - len(after.lstrip(_BASE64))
    return around >= _PAYLOAD_CHARS and not buf[offset : offset + length].strip(_BASE64)


def _run_scrump_file(scrump_exe: str, file_path: str, rel: str, where: str) -> list[str]:
    """Run format-aware `scrump scan --fail-on-hit` on a capture without `--samples`."""
    try:
        rc, out_b, err_b = _exec_scrump([scrump_exe, "scan", "--fail-on-hit", os.path.abspath(file_path)])
    except OSError as exc:
        return [f"{rel}:0:scrump_error:{exc}{where}"]

    if rc == 0:
        return []
    if rc != 3:
        return [f"{rel}:0:scrump_error:exit_{rc}{where}"]
    text_out = (out_b + b"\n" + err_b).decode("utf-8", errors="replace")
    rules = dict.fromkeys(_SCRUMP_RULE_RE.findall(text_out)) or ["secret_hit"]
    return [f"{rel}:scrump:{rule}{where}" for rule in rules]


def _run_scrump_record_batch(
    scrump_exe: str,
    batch: list[tuple[str, str, bytes]],
    *,
    get_witness_hashes: Callable[[], set[str]],
) -> list[str]:
    """Scan many texts, each with its file and place, in one `scrump --records scan --fail-on-hit -` pass."""
    payload = b"\x1e".join(raw.replace(b"\x1e", b" ") for _, _, raw in batch)
    try:
        rc, out_b, err_b = _exec_scrump(
            [scrump_exe, "--records", "scan", "--fail-on-hit", "-"],
            stdin_bytes=payload,
        )
    except OSError as exc:
        return [f"{batch[0][0]}:0:scrump_error:{exc}"]

    if rc == 0:
        return []
    if rc != 3:
        return [f"{batch[0][0]}:0:scrump_error:exit_{rc}"]

    text_out = (out_b + b"\n" + err_b).decode("utf-8", errors="replace")
    hits: list[str] = []
    saw_rule_line = False
    for line in text_out.splitlines():
        rule_m = _SCRUMP_RULE_RE.search(line)
        if not rule_m:
            continue
        saw_rule_line = True
        rec_m = _SCRUMP_RECORD_RE.search(line)
        span_m = _SCRUMP_SPAN_RE.search(line)
        if rec_m is not None and span_m is not None:
            off = int(span_m.group(1), 16)
            ln = int(span_m.group(2))
            if _in_base64_payload(payload, off, ln) or _is_sha256_file_witness(payload, off, ln, get_witness_hashes):
                continue
        idx = int(rec_m.group(1)) if rec_m else 0
        rel, where, _ = batch[idx] if 0 <= idx < len(batch) else batch[0]
        hits.append(f"{rel}:scrump:{rule_m.group(1)}{where}")
    if not saw_rule_line:
        hits.append(f"{batch[0][0]}:scrump:secret_hit")
    return list(dict.fromkeys(hits))


class _Unreadable(Exception):
    """Data that this scan has no way to read."""


# What missing decoders, damaged data and values that do not fit a Python object raise.
_READ_ERRORS: tuple[type[Exception], ...] = (
    _Unreadable,
    ArithmeticError,
    OSError,
    EOFError,
    zlib.error,
    lzma.LZMAError,
    tarfile.TarError,
    zipfile.BadZipFile,
    sqlite3.Error,
    NotImplementedError,
    ValueError,
)


def _without_keys(finding: str) -> str:
    """The names of files and members can hold a key too."""
    for name, pattern in SECRET_PATTERNS:
        finding = pattern.sub(f"<{name}>", finding)
    return finding


def _reason(exc: Exception) -> str:
    return " ".join(str(exc).split()) or type(exc).__name__


class _Replay(io.RawIOBase):
    """A stream that cannot seek, with the bytes already read from it in front again."""

    def __init__(self, head: bytes, rest: BinaryIO) -> None:
        self._head = head
        self._rest = rest

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: memoryview) -> int:
        data = self._head[: len(buffer)]
        self._head = self._head[len(data) :]
        data = data or self._rest.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


class _Streams(io.RawIOBase):
    """The unpacked data of a .bz2, .xz or .lzma file, which can hold many streams, one after the other.

    bz2.BZ2File and lzma.LZMAFile take padding or damage at the start of a later stream for the end of the file, and
    leave the rest unread without an error.
    """

    def __init__(self, new_decoder: type[bz2.BZ2Decompressor | lzma.LZMADecompressor], packed: BinaryIO) -> None:
        self._new_decoder = new_decoder
        self._decoder = new_decoder()
        self._packed = packed

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: memoryview) -> int:
        data = b""
        while not data:
            piece = b""
            if self._decoder.eof:
                piece = self._decoder.unused_data.lstrip(b"\x00")  # zeros between two streams are padding
                while not piece:
                    if not (piece := self._packed.read(io.DEFAULT_BUFFER_SIZE)):
                        return 0
                    piece = piece.lstrip(b"\x00")
                self._decoder = self._new_decoder()
            elif self._decoder.needs_input and not (piece := self._packed.read(io.DEFAULT_BUFFER_SIZE)):
                raise EOFError("the file ends inside a compressed stream")
            data = self._decoder.decompress(piece, len(buffer))
        buffer[: len(data)] = data
        return len(data)


@contextlib.contextmanager
def _on_disk(stream: BinaryIO) -> Iterator[BinaryIO]:
    """The stream as a file with a name that can seek, copied to a temporary file when it comes out of an archive."""
    if isinstance(stream.raw, io.FileIO):
        yield stream
        return
    with tempfile.NamedTemporaryFile(prefix="myron-secret-scan-") as copy:
        shutil.copyfileobj(stream, copy, 1024 * 1024)
        copy.flush()
        copy.seek(0)
        yield copy


@contextlib.contextmanager
def _unzstd(file: BinaryIO) -> Iterator[BinaryIO]:
    """Decompress with the `zstd` command: the standard library has no zstd before Python 3.14."""
    exe = shutil.which("zstd")
    if exe is None:
        raise _Unreadable("zstd data, and the zstd command is not installed")
    # The command skips symbolic links.
    cmd = [exe, "-dcq", "--long=31", os.path.realpath(file.name)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        yield proc.stdout
        proc.stdout.close()
        error = proc.stderr.read().decode("utf-8", "replace")
        if proc.wait() != 0:
            raise _Unreadable(error or f"zstd exit {proc.returncode}")


# An .lzma file starts with its properties, a dictionary size and the length of the data, or -1. The size is 2**n or
# 2**n + 2**(n - 1) bytes. Without that check, token ids that start with 93 look the same.
_LZMA_ALONE = rb"\x5d(?:%s)(?:\xff{8}|[\x00-\xff]{5}\x00{3})\x00" % b"|".join(
    re.escape(size.to_bytes(4, "little")) for n in range(12, 31) for size in (1 << n, 3 << (n - 1))
)
_DECODERS: tuple[tuple[re.Pattern[bytes], Callable[[BinaryIO], contextlib.AbstractContextManager]], ...] = (
    (re.compile(rb"\x1f\x8b\x08"), lambda file: gzip.GzipFile(fileobj=file)),
    (
        re.compile(rb"BZh[1-9](?:1AY&SY|\x17rE8P\x90)"),
        lambda file: io.BufferedReader(_Streams(bz2.BZ2Decompressor, file)),
    ),
    (
        re.compile(rb"\xfd7zXZ\x00|" + _LZMA_ALONE),
        lambda file: io.BufferedReader(_Streams(lzma.LZMADecompressor, file)),
    ),
    # The second form is the skippable frame that pzstd writes first.
    (re.compile(rb"\x28\xb5\x2f\xfd|[\x50-\x5f]\x2a\x4d\x18"), _unzstd),
)
# Short for .tar.gz, .tar.bz2, .tar.lzma, .tar.xz and .tar.zst, as GNU tar has them.
_PACKED_TAR_SUFFIXES: frozenset[str] = frozenset(
    {".taz", ".tbz", ".tbz2", ".tgz", ".tlz", ".txz", ".tz2", ".tzst"}
)
# A file with one of these names that no decoder knows is damaged or packed in another way, unless it is plain text or
# one of the kinds below.
_PACKED_SUFFIXES: frozenset[str] = _PACKED_TAR_SUFFIXES | frozenset(
    {".7z", ".br", ".bz2", ".gz", ".lz4", ".lzma", ".parquet", ".rar", ".snappy", ".tar", ".xz", ".z", ".zip", ".zst"}
)
_NOT_TEXT_RE = re.compile(rb"[\x00-\x08\x0e-\x1f\xf5-\xff]")  # control bytes, and bytes that UTF-8 never has
_NOT_PACKED_RE = re.compile(
    rb"PK\x05\x06"  # an empty zip file
    rb"|\x00\x05\x16\x07\x00[\x01\x02]\x00\x00"  # AppleDouble: macOS keeps the attributes of x.gz in ._x.gz
    rb"|\x80[\x02-\x05]"  # a pickle, as torch.save wrote before version 1.6, often to checkpoint.pth.tar
)


def _unpacked_name(name: str) -> str:
    path = PurePosixPath(name)
    return f"{path.stem}.tar" if path.suffix.lower() in _PACKED_TAR_SUFFIXES else path.stem


class _TarInfo(tarfile.TarInfo):
    """Raises at a damaged header. tarfile takes one for the end of the archive and leaves the rest unread."""

    @classmethod
    def fromtarfile(cls, tar: tarfile.TarFile) -> tarfile.TarInfo:
        try:
            return super().fromtarfile(tar)
        except (tarfile.InvalidHeaderError, tarfile.TruncatedHeaderError) as exc:
            raise tarfile.ReadError(f"damaged tar header: {exc}") from exc


def _is_tar(head: bytes) -> bool:
    try:
        tarfile.TarInfo.frombuf(head, "utf-8", "replace")
    except tarfile.HeaderError:
        return False
    return True


def _open_zip_member(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> BinaryIO:
    if info.flag_bits & 1:
        raise _Unreadable("encrypted")
    return archive.open(info)


def _joined(pieces: Iterable[bytes], size: int) -> Iterator[bytes]:
    """Join small pieces into parts of about `size` bytes."""
    part: list[bytes] = []
    length = 0
    for piece in pieces:
        part.append(piece)
        length += len(piece)
        if length >= size:
            yield b"".join(part)
            part, length = [], 0
    if part:
        yield b"".join(part)


def _inside(outer: str, name: str) -> str:
    return f"{outer}!{name}" if outer else name


def _as_text(value: object) -> bytes:
    """Names and values on one line, like a JSON row, but with binary values as they are."""
    if isinstance(value, dict):
        return b"{" + b", ".join(_as_text(name) + b": " + _as_text(item) for name, item in value.items()) + b"}"
    if isinstance(value, (list, tuple)):
        return b"[" + b", ".join(map(_as_text, value)) + b"]"
    data = value if isinstance(value, bytes) else str(value).encode("utf-8", "replace")
    return b'"' + data.replace(b"\n", b"\\n") + b'"'


def _parquet_rows(parquet: pq.ParquetFile) -> Iterator[bytes]:
    """The text and binary columns of a Parquet file, one line for each row.

    Numbers and times cannot hold a key and are not decoded: some, such as a date after the year 9999, do not fit a
    Python object.
    """
    leaves = [parquet.schema.column(i) for i in range(len(parquet.schema))]
    names = [
        leaf.path
        for leaf in leaves
        if leaf.physical_type.endswith("BYTE_ARRAY") and leaf.logical_type.type not in ("DECIMAL", "FLOAT16")
    ]
    for batch in parquet.iter_batches(batch_size=1024, columns=names):
        # By position: a dict of the row would drop all but one of the columns with the same name.
        labels = [_as_text(name) + b": " for name in batch.schema.names]
        for row in zip(*batch.columns, strict=True):
            cells = (label + _as_text(value.as_py()) for label, value in zip(labels, row, strict=True))
            yield b", ".join(cells) + b"\n"


def _text_spans(data: bytes) -> list[tuple[int, int]]:
    """Where binary data holds text: each run of 15 or more printable bytes, with `_CONTEXT_BYTES` on both sides.

    Weights hold next to no text, and scrump reads binary data at 15 MiB/s. A run of 15 bytes contains a whole
    aligned 8-byte word, so testing the words, at memory speed, finds every place to look at. The shortest key that
    the built-in patterns know has 20 characters.
    """
    words = np.frombuffer(data, dtype=np.uint64, count=len(data) // 8)
    outside = words - np.uint64(0x2020202020202020)  # sets the high bit of a byte below 0x20
    outside |= words  # and of a byte above 0x7f
    outside &= np.uint64(0x8080808080808080)
    text = np.flatnonzero(outside == 0)
    if not text.size:
        return []
    gaps = np.flatnonzero(np.diff(text) * 8 > 2 * _CONTEXT_BYTES)
    first = text[np.r_[0, gaps + 1]] * 8 - _CONTEXT_BYTES
    last = text[np.r_[gaps, -1]] * 8 + 8 + _CONTEXT_BYTES
    spans = zip(first.clip(0).tolist(), last.clip(None, len(data)).tolist(), strict=True)
    return [span for span in spans if _TEXT_RUN_RE.search(data, *span)]


class _Scan:
    """One scan: opens what is packed and gives the text of every file to the built-in patterns and to scrump."""

    def __init__(
        self, root: Path, scrump_exe: str | None, part_bytes: int, pool: ThreadPoolExecutor, at_once: int
    ) -> None:
        self.scrump_exe = scrump_exe
        self.part_bytes = part_bytes
        self.scrump_hits: list[str] = []
        self.hits: list[str] = []
        self.batch: list[tuple[str, str, bytes]] = []
        self.batch_bytes = 0
        self.pool = pool
        self.at_once = at_once
        self.running: deque[Future[list[str]]] = deque()
        self._witnesses = functools.cache(functools.partial(_collect_asset_file_sha256s, root))
        self._witness_lock = threading.Lock()

    def witness_hashes(self) -> set[str]:
        with self._witness_lock:  # reads every file of the asset, so only one thread does it
            return self._witnesses()

    def scan_directory(self, root: Path) -> None:
        def unreadable(exc: OSError) -> None:
            self.hits.append(f"{Path(exc.filename).relative_to(root).as_posix()}:0:read_error:{exc}")

        for base, dirs, names in os.walk(root, onerror=unreadable):
            dirs.sort()
            for name in dirs:
                p = Path(base) / name
                if p.is_symlink():
                    self.hits.append(f"{p.relative_to(root).as_posix()}:0:not_scanned:linked directory")
            for name in sorted(names):
                p = Path(base) / name
                self.scan_file(p, p.relative_to(root).as_posix())

    def scan_file(self, path: Path, rel: str) -> None:
        try:
            if not stat.S_ISREG(path.stat().st_mode):
                raise _Unreadable("not a regular file")
            with path.open("rb") as stream:
                self._scan_stream(stream, rel, rel, "", 0)
        except _READ_ERRORS as exc:
            # Only an error of the system has a number.
            kind = "read_error" if getattr(exc, "errno", None) else "not_scanned"
            self.hits.append(f"{rel}:0:{kind}:{_reason(exc)}")

    def result(self) -> tuple[bool, list[str]]:
        self._flush()
        self._collect()
        findings = list(dict.fromkeys(map(_without_keys, self.scrump_hits + self.hits)))
        return not findings, findings

    def _scan_stream(self, stream: BinaryIO, name: str, rel: str, member: str, depth: int) -> None:
        """Scan a file or a member of an archive called `name`, after opening it when it is packed."""
        if depth > _MAX_NESTING:
            raise _Unreadable(f"packed more than {_MAX_NESTING} times over")
        head = stream.read(tarfile.BLOCKSIZE)
        if depth == 0:
            stream.seek(0)
        else:
            stream = io.BufferedReader(_Replay(head, stream))
        suffix = PurePosixPath(name).suffix.lower()

        for magic, kind in _NO_DECODER.items():
            if head.startswith(magic):
                raise _Unreadable(f"{kind}, no decoder")
        for magic, decoder in _DECODERS:
            if magic.match(head):
                # Fast levels of zstd store long values in pieces of text, like snappy below.
                as_it_is = self._scan_as_it_is(stream, rel, member, scrump=decoder is not _unzstd)
                with as_it_is as file, decoder(file) as unpacked:
                    self._scan_stream(unpacked, _unpacked_name(name), rel, member, depth + 1)
                return
        # An empty tar file is all zeros.
        if _is_tar(head) or (suffix == ".tar" and head == bytes(tarfile.BLOCKSIZE)):
            self._scan_tar(stream, rel, member, depth)
        # Before zip: the first cell can be one, such as a .docx. PARE is an encrypted footer, or text such as PARENT.
        elif head.startswith(b"PAR1") or (head.startswith(b"PARE") and _NOT_TEXT_RE.search(head)):
            # snappy and LZ4 store long values, such as images, in pieces of text that scrump takes for keys.
            with self._scan_as_it_is(stream, rel, member, scrump=False) as file:
                self._scan_parquet(file, rel, member)
        elif b"PK\x03\x04" in head:  # a .pyz file starts with the name of its interpreter
            with self._scan_as_it_is(stream, rel, member) as file:
                self._scan_zip(file, rel, member, depth)
        elif head.startswith(b"SQLite format 3\x00"):
            with self._scan_as_it_is(stream, rel, member) as file:  # deleted rows
                self._scan_sqlite(file, rel, member)
        elif encoding := next((name for mark, name in _BYTE_ORDER_MARKS if head.startswith(mark)), None):
            # Binary data can start with these bytes too.
            with self._scan_as_it_is(stream, rel, member) as file:
                decoded = codecs.iterdecode(self._parts(file), encoding, "replace")
                self._scan_text((text.encode("utf-8", "replace") for text in decoded), rel, member)
        elif self.scrump_exe is not None and _SCRUMP_CAPTURE_RE.match(head):
            with self._scan_as_it_is(stream, rel, member) as file:
                where = f" ({member})" if member else ""
                self._collect()
                self.scrump_hits += _run_scrump_file(self.scrump_exe, file.name, rel, where)
        elif suffix in _PACKED_SUFFIXES and _NOT_TEXT_RE.search(head) and not _NOT_PACKED_RE.match(head):
            raise _Unreadable(f"{suffix} data by its name, but damaged or packed in a format with no decoder")
        else:
            self._scan_text(self._parts(stream), rel, member)

    @contextlib.contextmanager
    def _scan_as_it_is(
        self, stream: BinaryIO, rel: str, member: str, *, scrump: bool = True
    ) -> Iterator[BinaryIO]:
        """Scan the bytes of a packed file, with its names, comments and metadata, and give the file to open it."""
        with _on_disk(stream) as file:
            self._scan_text(self._parts(file), rel, member, scrump=scrump)
            file.seek(0)
            yield file

    def _parts(self, stream: BinaryIO) -> Iterator[bytes]:
        return iter(lambda: stream.read(self.part_bytes), b"")

    def _scan_tar(self, stream: BinaryIO, rel: str, member: str, depth: int) -> None:
        # ignore_zeros reads on through archives that were joined with cat.
        with (
            tarfile.open(
                fileobj=stream, mode="r|", tarinfo=_TarInfo, ignore_zeros=True, errors="replace"
            ) as archive,
            tempfile.SpooledTemporaryFile(self.part_bytes) as headers,
        ):
            pax_headers: dict[str, str] = {}
            while (info := archive.next()) is not None:
                archive.members.clear()  # tarfile keeps the header of every member it has read
                names = {"name": info.name, "linkname": info.linkname, "uname": info.uname, "gname": info.gname}
                if info.pax_headers != pax_headers:
                    pax_headers = info.pax_headers
                    names |= {f"pax {key}": value for key, value in pax_headers.items()}
                headers.write(_as_text(names) + b"\n")
                # A link has no data of its own, and neither has a directory or a device.
                if not (info.islnk() or info.issym() or info.isdir() or info.isdev()):
                    self._scan_member(functools.partial(archive.extractfile, info), rel, member, info.name, depth)
            headers.seek(0)
            self._scan_text(self._parts(headers), rel, _inside(member, "tar headers"))

    def _scan_zip(self, file: BinaryIO, rel: str, member: str, depth: int) -> None:
        start = file.read(tarfile.BLOCKSIZE).index(b"PK\x03\x04")
        with zipfile.ZipFile(file) as archive:
            if start not in (info.header_offset for info in archive.infolist()):
                raise _Unreadable("zip archive that starts with a member that its directory does not list")
            for info in archive.infolist():
                if not info.is_dir():
                    opener = functools.partial(_open_zip_member, archive, info)
                    self._scan_member(opener, rel, member, info.filename, depth)

    def _scan_parquet(self, file: BinaryIO, rel: str, member: str) -> None:
        try:
            pa = require_pyarrow()
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise _Unreadable(f"Parquet data, and {exc}") from None
        try:
            parquet = pq.ParquetFile(file)
            schema = parquet.schema_arrow.to_string(truncate_metadata=False)
            self._scan_text([schema.encode("utf-8", "replace")], rel, _inside(member, "schema"))
            rows = _joined(_parquet_rows(parquet), self.part_bytes)
            self._scan_text(rows, rel, _inside(member, "rows"))
        except pa.ArrowException as exc:
            raise _Unreadable(f"Parquet: {exc}") from exc

    def _scan_sqlite(self, file: BinaryIO, rel: str, member: str) -> None:
        """Scan the cells of every table: in the file they touch each other, and long ones are cut into pages."""
        uri = f"{Path(file.name).resolve().as_uri()}?immutable=1"
        with contextlib.closing(sqlite3.connect(uri, uri=True)) as db:
            # A damaged file can read as one with fewer rows or no table at all.
            db.execute("PRAGMA ignore_check_constraints = ON")  # they can call functions that are not known here
            damage = db.execute("PRAGMA quick_check(1)").fetchone()[0]
            if damage != "ok":
                raise _Unreadable(f"damaged SQLite file: {damage}")
            # A virtual table has no root page. It keeps its data in ordinary tables.
            tables = db.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND rootpage > 0").fetchall()
            db.text_factory = bytes
            for (table,) in tables:
                quoted = table.replace('"', '""')
                rows = db.execute(f'SELECT * FROM "{quoted}"')
                cells = (cell + b"\n" for row in rows for cell in row if isinstance(cell, bytes))
                self._scan_text(_joined(cells, self.part_bytes), rel, _inside(member, table))

    def _scan_member(self, opener: Callable[[], BinaryIO], rel: str, outer: str, name: str, depth: int) -> None:
        member = _inside(outer, name)
        try:
            with opener() as stream:
                self._scan_stream(stream, name, rel, member, depth + 1)
        except _READ_ERRORS as exc:
            self.hits.append(f"{rel}:0:not_scanned:{_reason(exc)} ({member})")

    def _scan_text(self, parts: Iterable[bytes], rel: str, member: str, *, scrump: bool = True) -> None:
        """Scan data part by part. Each part starts with the end of the one before it."""
        is_text = PurePosixPath(member or rel).suffix.lower() in TEXT_SCAN_SUFFIXES
        where = f" ({member})" if member else ""
        parts = iter(parts)
        data, first, line = next(parts, b""), 0, 1
        while data:
            following = next(parts, b"")
            if not following:
                self._scan_part(data, first, len(data), line, is_text, rel, where, scrump)
                return
            # The next part starts at a line, unless the line is longer than the overlap.
            cut = max(len(data) - _OVERLAP_BYTES, 0)
            cut = data.rfind(b"\n", max(cut - _OVERLAP_BYTES, 0), cut) + 1 or cut
            # A key that starts at the cut is looked for here, where the bytes before it are known.
            self._scan_part(data, first, cut + _LOOK_BEHIND_BYTES, line, is_text, rel, where, scrump)
            first = _LOOK_BEHIND_BYTES
            line += data.count(b"\n", 0, cut)
            data = data[cut:] + following

    def _scan_part(
        self, data: bytes, first: int, stop: int, line: int, is_text: bool, rel: str, where: str, scrump: bool
    ) -> None:
        """Find the keys that start in `data[first:stop]` and queue the text for scrump. `data` starts at `line`."""
        whole = is_text or b"\x00" not in data
        spans = [(0, len(data))] if whole else _text_spans(data)
        found: list[tuple[int, str]] = []
        for name, pattern in _BYTE_PATTERNS:
            at, at_line = 0, line
            for start, end in spans:
                for match in pattern.finditer(data, max(start, first), end):
                    if match.start() >= stop:
                        break
                    at_line += data.count(b"\n", at, match.start())
                    at = match.start()
                    found.append((at_line, name))
        found.sort(key=lambda hit: hit[0])
        self.hits += [f"{rel}:{at_line}:{name}{where}" for at_line, name in found]

        if scrump and self.scrump_exe is not None and spans:
            text = data if whole else b"\n".join(data[start:end] for start, end in spans).translate(_ASCII_ONLY)
            self.batch.append((rel, where, text))
            self.batch_bytes += len(text)
            if self.batch_bytes >= _RECORD_BATCH_MAX_BYTES:
                self._flush()

    def _flush(self) -> None:
        """Start scrump on the batch. The number that run together also limits how much text is held in memory."""
        if self.batch:
            self._collect(self.at_once - 1)
            scan = functools.partial(_run_scrump_record_batch, get_witness_hashes=self.witness_hashes)
            self.running.append(self.pool.submit(scan, self.scrump_exe, self.batch))
        self.batch = []
        self.batch_bytes = 0

    def _collect(self, still_running: int = 0) -> None:
        """Wait for the oldest runs and take their findings, in the order of the files."""
        while len(self.running) > still_running:
            self.scrump_hits += self.running.popleft().result()


def scan_for_secrets(
    root_or_file: str | Path,
    *,
    max_bytes_per_file: int = 64 * 1024 * 1024,
    use_scrump: bool = True,
    scrump_bin: str | Path | None = None,
) -> tuple[bool, list[str]]:
    """Scan a file, or every file under a directory, and return `(clean, findings)` without logging values.

    `max_bytes_per_file` is about how much of one file is held in memory at a time. A larger file is read in parts,
    none is skipped. Uses `scrump` when available and always runs the built-in patterns.
    """
    target = Path(root_or_file)
    # Two parts are in memory together, and a part shorter than the overlap would only repeat itself.
    part_bytes = max(max_bytes_per_file // 2, _OVERLAP_BYTES)
    scrump_exe = resolve_scrump_binary(scrump_bin, use_scrump=use_scrump)
    at_once = min(_SCRUMP_AT_ONCE, os.cpu_count() or 1)
    with ThreadPoolExecutor(at_once) as pool:
        scan = _Scan(target, scrump_exe, part_bytes, pool, at_once)
        if target.is_dir():
            scan.scan_directory(target)
        else:
            scan.scan_file(target, target.name)
        return scan.result()
