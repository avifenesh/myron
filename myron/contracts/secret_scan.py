"""Secret scanning via format-aware `scrump` (https://github.com/avifenesh/scrump) with Python fallback.

Uses `scrump` (`scrump scan --fail-on-hit` for archives/binary captures and batched
`scrump --records scan --fail-on-hit -` for text/JSONL shards) whenever available on
`PATH` or `~/.local/bin/scrump`, and runs built-in zero-dependency token/key regexes
as a portable fallback so environments without `scrump` remain protected. Matched
secret values are never emitted (`--samples` is never passed).
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

ROW_SUFFIXES: frozenset[str] = frozenset({".jsonl", ".rows", ".ndjson"})
TEXT_SCAN_SUFFIXES: frozenset[str] = ROW_SUFFIXES | frozenset(
    {".json", ".md", ".txt", ".yaml", ".yml", ".toml", ".env", ".csv"}
)
SCRUMP_CAPTURE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".tar",
        ".gz",
        ".tgz",
        ".zst",
        ".bz2",
        ".xz",
        ".zip",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".pcap",
        ".pcapng",
        ".nsys-rep",
        ".hprof",
        ".jfr",
    }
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

_SCRUMP_RULE_RE = re.compile(r"\brule=([A-Za-z0-9_.\-]+)")
_SCRUMP_SPAN_RE = re.compile(r":0x([0-9a-fA-F]+)\+(\d+)\s+rule=([A-Za-z0-9_.\-]+)")
_SCRUMP_RECORD_RE = re.compile(r'origin=Section\("record (\d+)"\)')
_HEX64_BYTES_RE = re.compile(rb"[0-9a-fA-F]{64}")
_RECORD_BATCH_MAX_BYTES = 32 * 1024 * 1024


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
    with subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin_bytes is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as proc:
        out, err = proc.communicate(stdin_bytes)
        return proc.returncode, out, err


def _collect_asset_file_sha256s(root: Path, max_bytes_per_file: int) -> set[str]:
    """Compute SHA-256 digests of regular files in `root` as cryptographic preimage witnesses."""
    digests: set[str] = set()
    for base, _, names in os.walk(root):
        for name in sorted(names):
            p = Path(base) / name
            if not p.is_file() or p.is_symlink():
                continue
            try:
                if p.stat().st_size > max_bytes_per_file:
                    continue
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
    get_witness_hashes: Callable[[], set[str]] | None,
) -> bool:
    if length != 64 or get_witness_hashes is None or offset < 0 or offset + 64 > len(buf):
        return False
    cand = buf[offset : offset + 64]
    if not _HEX64_BYTES_RE.fullmatch(cand):
        return False
    return cand.decode("ascii").lower() in get_witness_hashes()


def _run_scrump_file(
    scrump_exe: str,
    file_path: Path,
    rel: str,
    *,
    get_witness_hashes: Callable[[], set[str]] | None = None,
) -> list[str]:
    """Run format-aware `scrump scan --fail-on-hit` on a single file without `--samples`."""
    try:
        rc, out_b, err_b = _exec_scrump([scrump_exe, "scan", "--fail-on-hit", str(file_path)])
    except OSError as exc:
        return [f"{rel}:0:scrump_error:{exc}"]

    if rc == 0:
        return []
    if rc != 3:
        return [f"{rel}:0:scrump_error:exit_{rc}"]

    text_out = (out_b + b"\n" + err_b).decode("utf-8", errors="replace")
    hits: list[str] = []
    seen_rules: set[str] = set()
    saw_rule_line = False
    raw_cache: bytes | None = None
    for line in text_out.splitlines():
        m = _SCRUMP_RULE_RE.search(line)
        if not m:
            continue
        saw_rule_line = True
        rule = m.group(1)
        span_m = _SCRUMP_SPAN_RE.search(line)
        if span_m is not None and "origin=Raw" in line and get_witness_hashes is not None:
            off = int(span_m.group(1), 16)
            ln = int(span_m.group(2))
            if ln == 64:
                if raw_cache is None:
                    try:
                        raw_cache = file_path.read_bytes()
                    except OSError:
                        raw_cache = b""
                if _is_sha256_file_witness(raw_cache, off, ln, get_witness_hashes):
                    continue
        if rule not in seen_rules:
            seen_rules.add(rule)
            hits.append(f"{rel}:scrump:{rule}")
    if not saw_rule_line:
        hits.append(f"{rel}:scrump:secret_hit")
    return hits


def _run_scrump_record_batch(
    scrump_exe: str,
    batch: list[tuple[str, bytes]],
    *,
    get_witness_hashes: Callable[[], set[str]] | None = None,
) -> list[str]:
    """Scan multiple text files in one `scrump --records scan --fail-on-hit -` pass."""
    if not batch:
        return []
    payload = b"\x1e".join(raw.replace(b"\x1e", b" ") for _, raw in batch)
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
    seen: set[tuple[str, str]] = set()
    saw_rule_line = False
    for line in text_out.splitlines():
        rule_m = _SCRUMP_RULE_RE.search(line)
        if not rule_m:
            continue
        saw_rule_line = True
        rule = rule_m.group(1)
        rec_m = _SCRUMP_RECORD_RE.search(line)
        span_m = _SCRUMP_SPAN_RE.search(line)
        if rec_m is not None and span_m is not None and get_witness_hashes is not None:
            off = int(span_m.group(1), 16)
            ln = int(span_m.group(2))
            if _is_sha256_file_witness(payload, off, ln, get_witness_hashes):
                continue
        idx = int(rec_m.group(1)) if rec_m else 0
        rel = batch[idx][0] if 0 <= idx < len(batch) else batch[0][0]
        key = (rel, rule)
        if key not in seen:
            seen.add(key)
            hits.append(f"{rel}:scrump:{rule}")
    if not saw_rule_line:
        hits.append(f"{batch[0][0]}:scrump:secret_hit")
    return hits


def _scan_text_regex_fallback(paths: list[tuple[Path, str]]) -> list[str]:
    findings: list[str] = []
    for p, rel in paths:
        try:
            with p.open("r", encoding="utf-8", errors="replace") as stream:
                for line_no, line in enumerate(stream, start=1):
                    for pat_name, regex in SECRET_PATTERNS:
                        if regex.search(line):
                            findings.append(f"{rel}:{line_no}:{pat_name}")
        except OSError as exc:
            findings.append(f"{rel}:0:read_error:{exc}")
    return findings


def scan_for_secrets(
    root_or_file: str | Path,
    *,
    max_bytes_per_file: int = 64 * 1024 * 1024,
    use_scrump: bool = True,
    scrump_bin: str | Path | None = None,
) -> tuple[bool, list[str]]:
    """Scan text, metadata, JSONL, and capture/archive files for secrets without logging values.

    Uses format-aware `scrump` (https://github.com/avifenesh/scrump) when available
    and always runs the built-in Python regex fallback on text/JSONL inputs.
    """
    target = Path(root_or_file)
    scrump_exe = resolve_scrump_binary(scrump_bin, use_scrump=use_scrump)
    findings: list[str] = []

    if target.is_file():
        if target.is_symlink():
            return True, []
        try:
            size = target.stat().st_size
        except OSError as exc:
            return False, [f"{target.name}:0:read_error:{exc}"]
        if size > max_bytes_per_file:
            return True, []
        rel = target.name
        if scrump_exe is not None:
            findings.extend(_run_scrump_file(scrump_exe, target, rel))
        if target.suffix.lower() not in SCRUMP_CAPTURE_SUFFIXES and target.name != "perf.data":
            findings.extend(_scan_text_regex_fallback([(target, rel)]))
        deduped = list(dict.fromkeys(findings))
        return (len(deduped) == 0), deduped

    if not target.is_dir():
        return True, []

    text_paths: list[tuple[Path, str]] = []
    capture_paths: list[tuple[Path, str]] = []
    for base, _, names in os.walk(target):
        for name in sorted(names):
            p = Path(base) / name
            if not p.is_file() or p.is_symlink():
                continue
            try:
                size = p.stat().st_size
            except OSError as exc:
                rel_err = p.relative_to(target).as_posix()
                findings.append(f"{rel_err}:0:read_error:{exc}")
                continue
            if size > max_bytes_per_file:
                continue
            rel = p.relative_to(target).as_posix()
            suf = p.suffix.lower()
            if suf in TEXT_SCAN_SUFFIXES:
                text_paths.append((p, rel))
            elif scrump_exe is not None and (suf in SCRUMP_CAPTURE_SUFFIXES or name == "perf.data"):
                capture_paths.append((p, rel))

    if scrump_exe is not None:
        witness_cache: set[str] | None = None

        def _witness_hashes() -> set[str]:
            nonlocal witness_cache
            if witness_cache is None:
                witness_cache = _collect_asset_file_sha256s(target, max_bytes_per_file)
            return witness_cache

        batch: list[tuple[str, bytes]] = []
        batch_bytes = 0
        for p, rel in text_paths:
            try:
                raw = p.read_bytes()
            except OSError as exc:
                findings.append(f"{rel}:0:read_error:{exc}")
                continue
            if batch and batch_bytes + len(raw) > _RECORD_BATCH_MAX_BYTES:
                findings.extend(
                    _run_scrump_record_batch(scrump_exe, batch, get_witness_hashes=_witness_hashes)
                )
                batch = []
                batch_bytes = 0
            batch.append((rel, raw))
            batch_bytes += len(raw)
        if batch:
            findings.extend(
                _run_scrump_record_batch(scrump_exe, batch, get_witness_hashes=_witness_hashes)
            )

        for p, rel in capture_paths:
            findings.extend(_run_scrump_file(scrump_exe, p, rel, get_witness_hashes=_witness_hashes))

    findings.extend(_scan_text_regex_fallback(text_paths))
    deduped = list(dict.fromkeys(findings))
    return (len(deduped) == 0), deduped
