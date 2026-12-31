"""Audit of 29 December 2026: a secret scan reads every file of an asset, or names the one it could not read."""

from __future__ import annotations

import base64
import bz2
import contextlib
import datetime
import gzip
import hashlib
import io
import json
import lzma
import os
import pickle
import shutil
import sqlite3
import struct
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from myron.contracts import secret_scan
from myron.contracts.data_governance import mark_asset, seal_asset, verify_asset
from myron.contracts.library_bridge import build_sha256_manifest
from myron.contracts.secret_scan import resolve_scrump_binary, scan_for_secrets

# Synthetic shapes, no real credentials.
HF = "hf_" + "Z9y8X7w6" * 4
GH = "ghp_" + "A1b2C3d4" * 9
AWS = "AKIA" + "Z9Y8X7W6" * 2
LEAK = json.dumps({"prompt": f"HF_TOKEN={HF} GH_TOKEN={GH}"}).encode() + b"\n"
ROW = json.dumps({"id": 1, "prompt": "a question", "response": "fine"}).encode() + b"\n"
CLEAN = ROW * 200

needs_scrump = pytest.mark.skipif(resolve_scrump_binary() is None, reason="scrump is not installed")
needs_zstd = pytest.mark.skipif(shutil.which("zstd") is None, reason="the zstd command is not installed")


@pytest.fixture(params=[False, pytest.param(True, marks=needs_scrump)], ids=["patterns", "scrump"])
def use_scrump(request: pytest.FixtureRequest) -> bool:
    return request.param


def _dir(root: Path, files: dict[str, bytes]) -> Path:
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root


def _tar(members: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return out.getvalue()


def _zip(members: dict[str, bytes]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            # Without the time of the run: one of its bytes can be a line break.
            archive.writestr(zipfile.ZipInfo(name), data, zipfile.ZIP_DEFLATED)
    return out.getvalue()


def _zst(data: bytes, level: str = "-3") -> bytes:
    return subprocess.run(["zstd", "-q", "-c", level], input=data, capture_output=True, check=True).stdout


def _apple_double(value: bytes) -> bytes:
    """What macOS stores as `._NAME` for a file with an extended attribute that holds `value`."""
    name = b"com.apple.metadata:kMDItemWhereFroms\x00"
    start = 120 + 11 + len(name)
    attributes = struct.pack(">4s5I12xHH", b"ATTR", 0, start + len(value), start, len(value), 0, 0, 1)
    attributes += struct.pack(">IIHB", start, len(value), 0, len(name)) + name + value
    head = struct.pack(">II16sH", 0x00051607, 0x00020000, b"Mac OS X        ", 2)
    entries = struct.pack(">6I", 9, 50, 34 + len(attributes), 2, 84 + len(attributes), 0)
    return head + entries + bytes(34) + attributes


def _tar_with_a_damaged_start() -> bytes:
    return b"\xff" * 512 + _tar({"rows.jsonl.gz": gzip.compress(LEAK)})[512:]


def _image_and_its_end(size: int) -> tuple[bytes, bytes]:
    """A base64 image that ends in 88 characters with the shape of a database key.

    snappy and the fast levels of zstd store new text as it is, and text that comes back as a reference. The part
    before the end comes back from the start of the image, so the end stands alone in the packed file.
    """
    noise = np.random.default_rng(0).integers(0, 256, size, dtype=np.uint8).tobytes()
    image = base64.b64encode(noise)
    end = image.replace(b"+", b"").replace(b"/", b"")[86:0:-1] + b"=="
    return image + image[:3000] + end, end


# R2-1, L7-1, L5-2: files above 64 MiB


def test_file_over_64_mib_is_read_to_its_last_row(tmp_path: Path) -> None:
    row = json.dumps({"id": "1", "prompt": "x" * 1000, "response": "ok"}).encode() + b"\n"
    rows = 64 * 1024 * 1024 // len(row) + 1
    ds = _dir(tmp_path / "ds", {"train.jsonl": row * rows + LEAK})
    expected = [f"train.jsonl:{rows + 1}:huggingface_token", f"train.jsonl:{rows + 1}:github_token"]

    assert scan_for_secrets(ds / "train.jsonl", use_scrump=False) == (False, expected)
    with pytest.raises(ValueError, match=r"Refusing to mark asset .*train\.jsonl:"):
        mark_asset(ds, asset_id="big", kind="datasets")


def test_keys_on_the_edges_of_a_file_read_in_parts(tmp_path: Path, use_scrump: bool) -> None:
    part = 64 * 1024
    # One line: a key starts at every offset around the first edge, and is found once.
    for start in range(part - len(HF) - 1, part + 12):
        path = _dir(tmp_path, {"line.json": b"-" * start + HF.encode() + b"-" * 2 * part}) / "line.json"
        for cap in (0, 2 * part):
            found = scan_for_secrets(path, max_bytes_per_file=cap, use_scrump=False)
            assert found == (False, ["line.json:1:huggingface_token"])

    # Many lines: every key at its own line.
    ds = _dir(tmp_path / "ds", {"train.jsonl": b"".join(LEAK if i % 37 == 0 else ROW for i in range(1, 9001))})
    clean, hits = scan_for_secrets(ds, max_bytes_per_file=2 * part, use_scrump=use_scrump)
    assert not clean
    assert [h for h in hits if h.endswith(":huggingface_token")] == [
        f"train.jsonl:{i}:huggingface_token" for i in range(37, 9001, 37)
    ]


@needs_scrump
def test_scrump_gets_archives_and_captures_of_any_size(tmp_path: Path) -> None:
    packet = LEAK + bytes(2048)
    pcap = struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1) + struct.pack("<IIII", 1, 0, *[len(packet)] * 2)
    tar = _tar({"trace.txt": LEAK, "pad.bin": bytes(100_000)})
    ds = _dir(tmp_path, {"capture.tar": tar, "net.pcap": pcap + packet})
    clean, hits = scan_for_secrets(ds, max_bytes_per_file=1024)
    assert not clean
    for name in ("capture.tar", "net.pcap"):
        assert any(h.startswith(f"{name}:scrump:github") for h in hits)


@needs_scrump
def test_digest_of_a_large_file_is_still_a_witness(tmp_path: Path) -> None:
    plan = CLEAN * 20
    index = json.dumps({"protocols": {"plan.jsonl": hashlib.sha256(plan).hexdigest()}}).encode()
    pkg = _dir(tmp_path, {"protocols/plan.jsonl": plan, "index.json": index})
    assert scan_for_secrets(pkg, max_bytes_per_file=1024) == (True, [])


# R2-4: which files a directory scan reads


NAMES = (
    *(".env", ".env.local", ".netrc", "README", "config.ini", "id_rsa", "launch.sh", "nb.ipynb", "notes.tsv"),
    *("rows.jsonl.bak", "run.log", "train.py", "args.jsonl", "prod.env"),
)


def test_directory_scan_reads_files_of_any_name(tmp_path: Path, use_scrump: bool) -> None:
    ds = _dir(tmp_path / "ds", {name: LEAK for name in NAMES})
    clean, hits = scan_for_secrets(ds, use_scrump=use_scrump)
    assert not clean
    for name in NAMES:
        found = [h for h in hits if h.startswith(f"{name}:")]
        assert f"{name}:1:huggingface_token" in found
        assert scan_for_secrets(ds / name, use_scrump=use_scrump) == (False, found)
    assert all(HF not in h and GH not in h for h in hits)


def test_asset_with_a_dotenv_or_a_log_cannot_be_marked_or_sealed(tmp_path: Path) -> None:
    for name in (".env", "run.log"):
        asset = _dir(tmp_path / name.strip("."), {"train.jsonl": CLEAN, name: LEAK})
        with pytest.raises(ValueError, match="huggingface_token"):
            mark_asset(asset, asset_id="leaky", kind="datasets")
        # The manifest of an asset that an older scan let through.
        build_sha256_manifest(asset, asset_id="leaky", kind="datasets")
        receipt = verify_asset(asset)
        assert not receipt.passed and f"{name}:1:huggingface_token" in receipt.secret_findings
        with pytest.raises(ValueError, match="Pre-seal verification failed"):
            seal_asset(asset, remote_root=str(tmp_path / "archive"))
    assert not (tmp_path / "archive").exists()


def test_text_inside_binary_files_is_read(tmp_path: Path, use_scrump: bool) -> None:
    noise = np.random.default_rng(0).integers(0, 256, 300_001, dtype=np.uint8).tobytes()
    weights = (np.random.default_rng(1).standard_normal(100_000) * 0.02).astype(np.float16).tobytes()
    ds = _dir(tmp_path / "clean", {"a.bin": noise, "b.safetensors": weights, "c.npy": bytes(100_000)})
    assert scan_for_secrets(ds, use_scrump=use_scrump) == (True, [])

    # What a trainer leaves behind: a pickled configuration with the token that was passed to it. The pickle puts
    # the length of a string right before it, and 76, the length of the second one, is the letter L.
    args = pickle.dumps({"lr": 1e-4, "hub_token": HF, "github": GH})
    for shift in range(8):
        ds = _dir(tmp_path / "leak", {"training_args.bin": noise[: 100_000 + shift] + args + noise})
        clean, hits = scan_for_secrets(ds, max_bytes_per_file=1024, use_scrump=use_scrump)
        assert not clean
        assert {h.rpartition(":")[2] for h in hits} >= {"huggingface_token", "github_token"}
        assert any(":scrump:github" in h for h in hits) == use_scrump


def test_utf16_text_is_read(tmp_path: Path, use_scrump: bool) -> None:
    text = "first line\r\n" + LEAK.decode()
    ds = _dir(tmp_path, {"windows.log": text.encode("utf-16"), "be.txt": b"\xfe\xff" + text.encode("utf-16-be")})
    clean, hits = scan_for_secrets(ds, use_scrump=use_scrump)
    assert not clean
    assert {"windows.log:2:huggingface_token", "be.txt:2:huggingface_token"} <= set(hits)


def test_links_and_unreadable_paths_are_not_reported_clean(tmp_path: Path) -> None:
    outside = _dir(tmp_path / "outside", {"rows.jsonl": LEAK})
    ds = _dir(tmp_path / "ds", {"ok.txt": b"ok", "locked/rows.jsonl": LEAK})
    (ds / "link.jsonl").symlink_to(outside / "rows.jsonl")
    (ds / "linked").symlink_to(outside, target_is_directory=True)
    (ds / "locked").chmod(0)
    try:
        clean, hits = scan_for_secrets(ds, use_scrump=False)
    finally:
        (ds / "locked").chmod(0o700)
    assert not clean
    assert {"link.jsonl:1:huggingface_token", "linked:0:not_scanned:linked directory"} <= set(hits)
    if os.geteuid():
        assert any(h.startswith("locked:0:read_error:") for h in hits)

    assert not scan_for_secrets(ds / "link.jsonl", use_scrump=False)[0]
    clean, hits = scan_for_secrets(tmp_path / "no_such_file.jsonl", use_scrump=False)
    assert not clean and hits[0].startswith("no_such_file.jsonl:0:read_error:")


# R2-2, L7-1: private keys without scrump


@pytest.mark.parametrize("kind", ["", "RSA ", "EC ", "DSA ", "OPENSSH ", "ENCRYPTED ", "PGP "])
def test_private_key_headers(tmp_path: Path, kind: str) -> None:
    end = " BLOCK" if kind == "PGP " else ""
    block = f"-----BEGIN {kind}PRIVATE KEY{end}-----\n{'b3BlbnNzaC1r' * 5}\n-----END {kind}PRIVATE KEY{end}-----\n"
    row = json.dumps({"tool": "cat key", "result": block}).encode() + b"\n"
    ds = _dir(tmp_path, {"key.txt": block.encode(), "rows.jsonl": CLEAN + row})
    expected = ["key.txt:1:private_key_pem", "rows.jsonl:201:private_key_pem"]
    assert scan_for_secrets(ds, use_scrump=False) == (False, expected)


@pytest.mark.parametrize("label", ["PUBLIC KEY", "RSA PUBLIC KEY", "CERTIFICATE", "PGP PUBLIC KEY BLOCK", "RSA KEY"])
def test_public_pem_blocks_are_clean(tmp_path: Path, label: str) -> None:
    block = f"-----BEGIN {label}-----\n{'b3BlbnNzaC1r' * 5}\n-----END {label}-----\n".encode()
    assert scan_for_secrets(_dir(tmp_path, {"notes.txt": block}), use_scrump=False) == (True, [])


# R2-3: compressed files and archives


PACKERS = {
    "gz": gzip.compress,
    "bz2": bz2.compress,
    "xz": lzma.compress,
    "lzma": lambda data: lzma.compress(data, format=lzma.FORMAT_ALONE),
    "zst": _zst,
}


@pytest.mark.parametrize("ext", [pytest.param(ext, marks=needs_zstd if ext == "zst" else ()) for ext in PACKERS])
def test_compressed_shards_are_opened(tmp_path: Path, ext: str, use_scrump: bool) -> None:
    pack = PACKERS[ext]
    archive = _tar({"a.txt": b"ok", "n/rows.jsonl": LEAK})
    leaky = _dir(tmp_path / "leaky", {f"rows.jsonl.{ext}": pack(CLEAN + LEAK), f"x.tar.{ext}": pack(archive)})
    clean, hits = scan_for_secrets(leaky, use_scrump=use_scrump)
    assert not clean
    assert {
        f"rows.jsonl.{ext}:201:huggingface_token",
        f"rows.jsonl.{ext}:201:github_token",
        f"x.tar.{ext}:1:huggingface_token (n/rows.jsonl)",
        f"x.tar.{ext}:1:github_token (n/rows.jsonl)",
    } <= set(hits)
    for name in (f"rows.jsonl.{ext}", f"x.tar.{ext}"):
        assert any(h.startswith(f"{name}:scrump:github") for h in hits) == use_scrump
        assert not scan_for_secrets(leaky / name, use_scrump=use_scrump)[0]

    shards = {f"data/train.jsonl.{ext}": pack(CLEAN), f"x.tar.{ext}": pack(_tar({"a.jsonl": CLEAN}))}
    ds = _dir(tmp_path / "shards", shards)
    assert scan_for_secrets(ds, use_scrump=use_scrump) == (True, [])
    mark_asset(ds, asset_id="shards", kind="datasets")
    assert verify_asset(ds).passed


PADDED = {ext: PACKERS[ext] for ext in ("gz", "bz2", "xz")}


@pytest.mark.parametrize("ext", [*PADDED, pytest.param("zst", marks=needs_zstd)])
def test_every_stream_of_a_compressed_file_is_read(tmp_path: Path, ext: str, use_scrump: bool) -> None:
    pack, name = PACKERS[ext], f"rows.jsonl.{ext}"
    damaged = bytearray(pack(CLEAN))
    damaged[30] ^= 0xFF

    def scan(data: bytes) -> tuple[bool, list[str]]:
        return scan_for_secrets(_dir(tmp_path, {name: data}), use_scrump=use_scrump)

    # Short streams start at every place of a read buffer.
    streams = b"".join(pack(ROW * (1 + i % 3)) for i in range(150))
    assert scan(streams) == (True, [])
    assert f"{name}:301:github_token" in scan(streams + pack(LEAK))[1]

    for rest in (bytes(damaged) + pack(LEAK), pack(LEAK)[:-9], b"\n" + LEAK):
        clean, hits = scan(pack(CLEAN) + rest)
        assert not clean
        assert any(h.startswith(f"{name}:0:not_scanned:") for h in hits)
        with pytest.raises(ValueError, match="Refusing to mark"):
            mark_asset(tmp_path, asset_id="unread", kind="datasets")
    # The last one is plain text, so its key is found too.
    assert any(h.endswith(":github_token") for h in hits)


@pytest.mark.parametrize("ext", PADDED)
def test_padding_between_streams_is_not_the_end_of_the_file(tmp_path: Path, ext: str) -> None:
    pack, name = PADDED[ext], f"rows.jsonl.{ext}"
    for zeros in (4, 512, 100_000):
        path = _dir(tmp_path, {name: pack(CLEAN) + bytes(zeros)}) / name
        assert scan_for_secrets(path, use_scrump=False) == (True, [])
        path.write_bytes(pack(CLEAN) + bytes(zeros) + pack(LEAK))
        expected = [f"{name}:201:huggingface_token", f"{name}:201:github_token"]
        assert scan_for_secrets(path, use_scrump=False) == (False, expected)


def _gzip_with_comment(data: bytes, comment: bytes) -> bytes:
    packed = gzip.compress(data)
    return packed[:3] + b"\x10" + packed[4:10] + comment + b"\x00" + packed[10:]


def _zip_with_comments(archive_comment: bytes, member_comment: bytes) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        info = zipfile.ZipInfo("rows.jsonl")
        info.comment = member_comment
        archive.writestr(info, CLEAN)
        archive.comment = archive_comment
    return out.getvalue()


def _tar_with_comment(comment: str) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name in ("a.txt", "b.txt"):
            info = tarfile.TarInfo(name)
            info.pax_headers = {"comment": comment}
            tar.addfile(info, io.BytesIO())
    return out.getvalue()


# Each one holds a text that is not a part of the packed data.
WITH_TEXT = {
    "archive_comment.zip": lambda text: _zip_with_comments(text, b""),
    "member_comment.zip": lambda text: _zip_with_comments(b"", text),
    "comment.jsonl.gz": lambda text: _gzip_with_comment(CLEAN, text),
    "comment.tar": lambda text: _tar_with_comment(text.decode()),
    "skipped_frame.jsonl.zst": lambda text: struct.pack("<II", 0x184D2A50, len(text)) + text + _zst(CLEAN),
    "app.pyz": lambda text: b"#!/usr/bin/env python3\n" + _zip({"__main__.py": text}),
}


@pytest.mark.parametrize(
    "name", [pytest.param(name, marks=needs_zstd if name.endswith("zst") else ()) for name in WITH_TEXT]
)
def test_text_beside_the_packed_data_is_read(tmp_path: Path, name: str, use_scrump: bool) -> None:
    make = WITH_TEXT[name]
    assert scan_for_secrets(_dir(tmp_path, {name: make(b"made on a build host")}), use_scrump=use_scrump) == (True, [])
    leaky = make(f"HF_TOKEN={HF} GH_TOKEN={GH}".encode())
    for files in ({name: leaky}, {name: gzip.compress(leaky)}, {name: _tar({name: leaky})}):
        clean, hits = scan_for_secrets(_dir(tmp_path, files), use_scrump=use_scrump)
        assert not clean
        assert {h.split(":")[2].split(" ")[0] for h in hits} >= {"huggingface_token", "github_token"}
        # scrump does not get packed zstd data, see test_piece_of_an_image_in_a_zstd_file_is_not_a_key.
        assert any(":scrump:github" in h for h in hits) == (use_scrump and not name.endswith("zst"))


@pytest.mark.parametrize("form", [tarfile.USTAR_FORMAT, tarfile.GNU_FORMAT, tarfile.PAX_FORMAT])
@pytest.mark.parametrize("field", ["name", "linkname", "uname", "gname"])
def test_names_in_a_tar_file_are_read(tmp_path: Path, field: str, form: int, use_scrump: bool) -> None:
    def scan(value: str) -> tuple[bool, list[str]]:
        out = io.BytesIO()
        with tarfile.open(fileobj=out, mode="w", format=form) as tar:
            for name in ("a.txt", "b.txt"):
                info = tarfile.TarInfo(name)
                info.type = tarfile.SYMTYPE if field == "linkname" else tarfile.REGTYPE
                if name == "b.txt":
                    setattr(info, field, value)
                tar.addfile(info)
        return scan_for_secrets(_dir(tmp_path, {"x.tar": out.getvalue()}), use_scrump=use_scrump)

    assert scan("someone") == (True, [])
    clean, hits = scan(AWS)  # short enough for the name of an owner
    assert not clean and "x.tar:2:aws_access_key (tar headers)" in hits


def test_a_key_in_a_name_is_not_printed(tmp_path: Path, use_scrump: bool) -> None:
    files = {f"{HF}.txt": LEAK, "x.tar": _tar({f"{HF}.txt": LEAK}), "x.zip": _zip({f"{HF}.txt": LEAK})}
    clean, hits = scan_for_secrets(_dir(tmp_path, files), use_scrump=use_scrump)
    assert not clean
    assert {
        "<huggingface_token>.txt:1:github_token",
        "x.tar:1:huggingface_token (tar headers)",
        "x.tar:1:github_token (<huggingface_token>.txt)",
        "x.zip:1:huggingface_token",
        "x.zip:1:github_token (<huggingface_token>.txt)",
    } <= set(hits)
    assert not any(HF in h for h in hits)


def test_archives_inside_archives_are_opened(tmp_path: Path, use_scrump: bool) -> None:
    rows = {"n/rows.jsonl": LEAK}
    ds = _dir(
        tmp_path,
        {
            "gz_in.tar": _tar({"rows.jsonl.gz": gzip.compress(LEAK)}),
            "tgz_in.tar": _tar({"ok.txt": b"ok", "in.tgz": gzip.compress(_tar(rows))}),
            "zip_in.tar": _tar({"in.zip": _zip(rows)}),
            "gz_in.zip": _zip({"rows.jsonl.gz": gzip.compress(LEAK)}),
            "zip_in.zip": _zip({"in.zip": _zip(rows)}),
            "two.tar": _tar({"ok.txt": b"ok"}) + _tar(rows),
        },
    )
    clean, hits = scan_for_secrets(ds, use_scrump=use_scrump)
    assert not clean
    assert {h for h in hits if ":github_token" in h} == {
        "gz_in.tar:1:github_token (rows.jsonl.gz)",
        "tgz_in.tar:1:github_token (in.tgz!n/rows.jsonl)",
        "zip_in.tar:1:github_token (in.zip!n/rows.jsonl)",
        "gz_in.zip:1:github_token (rows.jsonl.gz)",
        "zip_in.zip:1:github_token (in.zip!n/rows.jsonl)",
        "two.tar:1:github_token (n/rows.jsonl)",
    }


def test_sqlite_cells_are_read(tmp_path: Path, use_scrump: bool) -> None:
    ds = tmp_path / "ds"
    ds.mkdir()
    with contextlib.closing(sqlite3.connect(ds / "trace.db")) as db:
        db.execute('create table "a ""quoted"" name"(name text, value text, size integer)')
        db.execute("create table clean(id integer primary key, note text)")
        db.executemany("insert into clean values (?, ?)", ((i, f"question {i}") for i in range(500)))
        db.commit()
        assert scan_for_secrets(ds, use_scrump=use_scrump) == (True, [])

        # Neighbouring cells touch in the file, and a long cell is cut into pages there.
        db.execute('insert into "a ""quoted"" name" values (?, ?, ?)', ("token", HF, 1))
        db.execute("insert into clean(note) values (?)", ("-".join([GH] * 2000),))
        db.commit()
    clean, hits = scan_for_secrets(ds, max_bytes_per_file=1024, use_scrump=use_scrump)
    assert not clean
    assert 'trace.db:2:huggingface_token (a "quoted" name)' in hits
    assert "trace.db:501:github_token (clean)" in hits
    assert any(h.startswith("trace.db:scrump:github") for h in hits) == use_scrump
    packed = _dir(tmp_path / "packed", {"trace.db.gz": gzip.compress((ds / "trace.db").read_bytes())})
    assert "trace.db.gz:501:github_token (clean)" in scan_for_secrets(packed, use_scrump=use_scrump)[1]


def test_sqlite_file_with_open_changes_or_damage_fails_the_scan(tmp_path: Path, use_scrump: bool) -> None:
    path = tmp_path / "kv.db"
    with contextlib.closing(sqlite3.connect(path)) as db:
        db.execute("pragma journal_mode = wal")
        db.create_function("known_elsewhere", 1, lambda _value: True)
        db.execute("create table kv(name text, value text check (known_elsewhere(value)))")
        db.execute("pragma wal_checkpoint(truncate)")
        assert scan_for_secrets(tmp_path, use_scrump=use_scrump) == (True, [])
        db.execute("insert into kv values ('HF_TOKEN', ?)", (HF,))
        db.commit()
        clean, hits = scan_for_secrets(tmp_path, use_scrump=use_scrump)
        assert not clean
        assert "kv.db-wal:0:not_scanned:SQLite write-ahead log, no decoder" in hits
    # Closing the database moves the row into the file.
    assert scan_for_secrets(tmp_path, use_scrump=False) == (False, ["kv.db:2:huggingface_token (kv)"])

    data = path.read_bytes()
    path.write_bytes(data[:2000] + bytes(40) + data[2000:])
    clean, hits = scan_for_secrets(tmp_path, use_scrump=use_scrump)
    assert not clean and hits[0].startswith("kv.db:0:not_scanned:"), hits


# What cannot be read is reported


def _damaged_tar() -> bytes:
    data = bytearray(_tar({"a.txt": b"ok", "b.txt": LEAK}))
    data[1024 + 148 : 1024 + 156] = b"garbage!"  # the checksum of the second header
    return bytes(data)


def _encrypted_zip() -> bytes:
    data = bytearray(_zip({"rows.jsonl": LEAK}))
    data[6] |= 1
    data[data.index(b"PK\x01\x02") + 8] |= 1
    return bytes(data)


def _packed_again_and_again() -> bytes:
    data = LEAK
    for _ in range(40):
        data = gzip.compress(data)
    return data


SEVEN_ZIP = b"7z\xbc\xaf\x27\x1c" + bytes(100)
UNREADABLE = {
    "cut.jsonl.gz": lambda: gzip.compress(CLEAN)[:-20],
    "cut.jsonl.xz": lambda: lzma.compress(CLEAN)[:-20],
    "cut.zip": lambda: _zip({"rows.jsonl": LEAK})[:-30],
    "joined.zip": lambda: _zip({"rows.jsonl": LEAK}) + _zip({"ok.txt": b"ok"}),
    "cut.tar": lambda: _tar({"rows.jsonl": CLEAN})[:2000],
    "damaged.tar": _damaged_tar,
    "damaged.db": lambda: b"SQLite format 3\x00" + b"\xff" * 5000,
    "locked.zip": _encrypted_zip,
    "deep.gz": _packed_again_and_again,
    "rows.7z": lambda: SEVEN_ZIP,
    "rows.lz4": lambda: b"\x04\x22\x4d\x18" + bytes(100),
    "legacy.bin": lambda: b"\x02\x21\x4c\x18" + bytes(100),
    "text_after.jsonl.lzma": lambda: lzma.compress(CLEAN, format=lzma.FORMAT_ALONE) + ROW,
    # The first bytes no longer say what the file is, but its name does.
    "damaged_start.jsonl.gz": lambda: b"\x00" + gzip.compress(LEAK)[1:],
    "damaged_start.zip": lambda: bytes(4) + _zip({"rows.jsonl": LEAK})[4:],
    "damaged_start.tar.gz": lambda: gzip.compress(_tar_with_a_damaged_start()),
    "damaged_start.tgz": lambda: gzip.compress(_tar_with_a_damaged_start()),
    "damaged_start.tbz2": lambda: bz2.compress(_tar_with_a_damaged_start()),
    "damaged_start.TXZ": lambda: lzma.compress(_tar_with_a_damaged_start()),
    "damaged_start.tar": lambda: _tar({"rows.7z": b"\xff" + SEVEN_ZIP}).replace(b"rows.7z", b"\xff" * 7, 1),
    "inner.tar": lambda: _tar({"ok.txt": b"ok", "rows.7z": SEVEN_ZIP}),
}


@pytest.mark.parametrize("name", UNREADABLE)
def test_file_that_cannot_be_read_fails_the_scan(tmp_path: Path, name: str, use_scrump: bool) -> None:
    ds = _dir(tmp_path, {"train.jsonl": CLEAN, name: UNREADABLE[name]()})
    clean, hits = scan_for_secrets(ds, use_scrump=use_scrump)
    assert not clean
    assert hits and all(h.startswith(f"{name}:0:") for h in hits)
    assert scan_for_secrets(ds / name, use_scrump=use_scrump) == (clean, hits)
    with pytest.raises(ValueError, match="Refusing to mark"):
        mark_asset(ds, asset_id="unread", kind="datasets")


def test_files_that_macos_keeps_beside_packed_files(tmp_path: Path, use_scrump: bool) -> None:
    for value, expected in ((b"a download", True), (f"https://host/x?token={HF}".encode(), False)):
        beside = _apple_double(value)
        pair = {"rows.jsonl.gz": gzip.compress(CLEAN), "._rows.jsonl.gz": beside, "._x.zip": beside}
        archives = {"mac.tar": _tar(pair), "mac.tgz": gzip.compress(_tar(pair)), "mac.zip": _zip(pair)}
        ds = _dir(tmp_path, {**pair, **archives})
        clean, hits = scan_for_secrets(ds, use_scrump=use_scrump)
        assert clean == expected, hits
        for name in () if expected else ("._rows.jsonl.gz", "._x.zip"):
            assert f"{name}:1:huggingface_token" in hits
            for archive in archives:
                assert f"{archive}:1:huggingface_token ({name})" in hits


def test_checkpoint_in_the_older_torch_format_named_tar(tmp_path: Path, use_scrump: bool) -> None:
    def scan(args: dict[str, str]) -> tuple[bool, list[str]]:
        state = {"epoch": 1, "args": args, "state_dict": {"w": torch.zeros(64, 64)}}
        torch.save(state, tmp_path / "checkpoint.pth.tar", _use_new_zipfile_serialization=False)
        return scan_for_secrets(tmp_path, use_scrump=use_scrump)

    assert scan({"arch": "resnet18"}) == (True, [])
    clean, hits = scan({"hub_token": HF})
    assert not clean and any(h.startswith("checkpoint.pth.tar:") and h.endswith(":huggingface_token") for h in hits)


def test_names_and_first_bytes_that_only_look_packed(tmp_path: Path, use_scrump: bool) -> None:
    noise = np.random.default_rng(0).integers(0, 256, 5000, dtype=np.uint8).tobytes()
    tokens = [93, 500, 7, 9, 11, 300, 2, 1] * 50
    files = {
        "unpacked_by_the_download.jsonl.gz": CLEAN,
        "weights.bin.gz": gzip.compress(b"\x00" + noise),
        "empty.gz": b"",
        "empty.zip": _zip({}),
        "empty.tar": _tar({}),
        # Token 93 is also the first byte of an .lzma file.
        "tokens_i64.bin": np.array(tokens, dtype=np.int64).tobytes(),
        "tokens_u32.bin": np.array([93, 7, 7, 0, *tokens], dtype=np.uint32).tobytes(),
    }
    assert scan_for_secrets(_dir(tmp_path, files), use_scrump=use_scrump) == (True, [])


@needs_zstd
def test_zstd_frames_damage_and_a_missing_decoder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # pzstd starts a file with a frame that a decoder skips.
    skipped = struct.pack("<II", 0x184D2A50, 4) + b"size"
    path = _dir(tmp_path, {"rows.jsonl.zst": skipped + _zst(CLEAN) + _zst(LEAK)}) / "rows.jsonl.zst"
    assert "rows.jsonl.zst:201:github_token" in scan_for_secrets(path, use_scrump=False)[1]

    path.write_bytes(_zst(CLEAN)[:-20])
    clean, hits = scan_for_secrets(path, use_scrump=False)
    assert not clean and hits[0].startswith("rows.jsonl.zst:0:not_scanned:")

    path.write_bytes(_zst(CLEAN))
    assert scan_for_secrets(path, use_scrump=False) == (True, [])
    monkeypatch.setattr("myron.contracts.secret_scan.shutil.which", lambda _name: None)
    clean, hits = scan_for_secrets(path, use_scrump=False)
    assert not clean and hits[0].startswith("rows.jsonl.zst:0:not_scanned:")


def test_parquet_without_pyarrow_fails_the_scan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    metadata = f"\x00cmd\x00HF_TOKEN={HF}\x00".encode()
    ds = _dir(tmp_path, {"train.parquet": b"PAR1" + bytes(100) + metadata + b"PAR1"})
    clean, hits = scan_for_secrets(ds, use_scrump=False)
    assert not clean
    assert hits[0] == "train.parquet:1:huggingface_token"
    assert hits[1].startswith("train.parquet:0:not_scanned:Parquet data, and pyarrow is not installed")


def test_parquet_is_not_opened_with_the_vulnerable_brotli_decoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pq.write_table(pa.table({"text": ["ok"]}), tmp_path / "train.parquet", compression="brotli")
    with tarfile.open(tmp_path / "shards.tar", "w") as archive:
        archive.add(tmp_path / "train.parquet", "train.parquet")
    monkeypatch.setattr(pa, "cpp_version_info", (26, 0, 1))
    assert scan_for_secrets(tmp_path, use_scrump=False) == (True, [])
    monkeypatch.setattr(pa, "cpp_version_info", (26, 0, 0))
    clean, hits = scan_for_secrets(tmp_path, use_scrump=False)
    assert not clean and len(hits) == 2, hits
    for hit, name in zip(sorted(hits), ("shards.tar", "train.parquet"), strict=True):
        assert hit.startswith(f"{name}:0:not_scanned:Parquet data, and pyarrow ") and "CVE-2026-111497" in hit


def test_parquet_with_a_zip_in_its_first_cell_is_opened_as_parquet(tmp_path: Path) -> None:
    # Such as a .docx: the header of the zip is in the first bytes of the file, and its directory near the end.
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    document = _zip({"document.bin": np.random.default_rng(0).bytes(6000)})
    table = pa.table({"file": [document], "text": ["ok " * 2000 + HF]})
    pq.write_table(table, tmp_path / "docs.parquet", compression="zstd")
    raw = (tmp_path / "docs.parquet").read_bytes()
    assert b"PK\x03\x04" in raw[:512] and HF.encode() not in raw
    assert scan_for_secrets(tmp_path, use_scrump=False) == (False, ["docs.parquet:1:huggingface_token (rows)"])


@pytest.mark.parametrize("magic", [b"PAR1", b"PARE"], ids=["plain", "encrypted_footer"])
def test_parquet_that_cannot_be_opened_fails_the_scan_under_any_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, magic: bytes
) -> None:
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    ds = _dir(tmp_path, {"part-0": magic + bytes(20) + _zip({"ok.txt": b"ok"}) + bytes(100) + magic})
    clean, hits = scan_for_secrets(ds, use_scrump=False)
    assert not clean and len(hits) == 1 and hits[0].startswith("part-0:0:not_scanned:"), hits


def test_text_that_starts_like_an_encrypted_parquet_file_is_read_as_text(tmp_path: Path) -> None:
    ds = _dir(tmp_path, {"tree.csv": b"PARENT,CHILD\na,b\n", "job.env": f"PARENT=1\nHF_TOKEN={HF}\n".encode()})
    assert scan_for_secrets(ds, use_scrump=False) == (False, ["job.env:2:huggingface_token"])


def test_parquet_rows_are_read(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rows = [{"text": f"row {i}", "meta": {"tags": ["ok"], "raw": b"\x89PNG"}} for i in range(3000)]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "train.parquet", compression="zstd")
    assert scan_for_secrets(tmp_path, use_scrump=False) == (True, [])
    rows[2500]["meta"]["tags"] = ["ok", HF]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "train.parquet", compression="zstd")
    clean, hits = scan_for_secrets(tmp_path, use_scrump=False)
    assert not clean and "train.parquet:2501:huggingface_token (rows)" in hits
    (tmp_path / "train.parquet").write_bytes(b"PAR1" + bytes(100) + b"PAR1")
    clean, hits = scan_for_secrets(tmp_path, use_scrump=False)
    assert not clean and hits[0].startswith("train.parquet:0:not_scanned:")


def test_parquet_names_metadata_and_columns_of_one_name_are_read(tmp_path: Path, use_scrump: bool) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    key = f"GH_TOKEN={GH}"
    ok = pa.array(["ok"])
    two = pa.schema([pa.field("text", pa.string()), pa.field("text", pa.string())])
    tables = {
        "first_of_two": (pa.Table.from_arrays([pa.array([key]), ok], schema=two), "rows"),
        "second_of_two": (pa.Table.from_arrays([ok, pa.array([key])], schema=two), "rows"),
        "map_key": (pa.table({"m": pa.array([[(key, 1)]], pa.map_(pa.string(), pa.int64()))}), "rows"),
        "categories": (pa.table({"c": pa.array(["ok", key]).dictionary_encode()}), "rows"),
        "bytes": (pa.table({"b": pa.array([b"\x00\xff" + key.encode() + b"\x00"])}), "rows"),
        "column": (pa.table({key: [1]}), "schema"),
        "file_metadata": (pa.table({"a": [1]}).replace_schema_metadata({"cmd": key}), "schema"),
        "field_metadata": (
            pa.table([pa.array([1])], schema=pa.schema([pa.field("a", pa.int64(), metadata={"cmd": key})])),
            "schema",
        ),
    }
    for name, (table, where) in tables.items():
        path = tmp_path / f"{name}.parquet"
        pq.write_table(table, path, compression="zstd", write_statistics=False)
        clean, hits = scan_for_secrets(path, use_scrump=use_scrump)
        assert not clean, name
        found = [h for h in hits if h.endswith(f" ({where})")]
        assert any(":github_token " in h for h in found), (name, hits)
        assert any(":scrump:github" in h for h in found) == use_scrump, (name, hits)


def test_parquet_values_that_do_not_fit_a_python_object(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    far = {
        "date": pa.array([5_000_000], pa.date32()),
        "time": pa.array([2**60], pa.timestamp("us")),
        "length": pa.array([2**62], pa.duration("s")),
        "nanoseconds": pa.array([1766999999123456789], pa.timestamp("ns")),
        "days": pa.array([[5_000_000]], pa.list_(pa.date32())),
        "by_day": pa.array([[("k", 5_000_000)]], pa.map_(pa.string(), pa.date32())),
        "row": pa.array([{"at": 5_000_000, "text": "ok"}], pa.struct([("at", pa.date32()), ("text", pa.string())])),
    }
    ds = tmp_path / "ds"
    ds.mkdir()
    pq.write_table(pa.table({**far, "day": [datetime.date(2026, 12, 29)], "text": ["ok"]}), ds / "train.parquet")
    assert scan_for_secrets(ds, use_scrump=False) == (True, [])
    mark_asset(ds, asset_id="dates", kind="datasets")

    # A value that cannot be converted names its file. pyarrow selects both columns when they have one name.
    two = pa.Table.from_arrays([pa.array(["ok"]), far["date"]], names=["a", "a"])
    pq.write_table(two, tmp_path / "two.parquet")
    clean, hits = scan_for_secrets(tmp_path / "two.parquet", use_scrump=False)
    assert not clean and hits[0].startswith("two.parquet:0:not_scanned:")


@needs_scrump
def test_piece_of_an_image_in_a_parquet_file_is_not_a_key(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    image, end = _image_and_its_end(6000)
    path = tmp_path / "images.parquet"
    pq.write_table(pa.table({"image": [image.decode()]}), path, compression="snappy", use_dictionary=False)
    assert end in path.read_bytes()
    assert scan_for_secrets(path) == (True, [])


@needs_scrump
@needs_zstd
def test_piece_of_an_image_in_a_zstd_file_is_not_a_key(tmp_path: Path) -> None:
    # The text of a zstd block is stored in one piece. A block holds 128 KiB, so the end is in the second one.
    image, end = _image_and_its_end(128 * 1024 * 3 // 4)
    path = _dir(tmp_path, {"image.txt.zst": _zst(image, "--fast=5")}) / "image.txt.zst"
    assert end in path.read_bytes()
    assert scan_for_secrets(path) == (True, [])


# Found while reading files above 64 MiB: scrump takes pieces of an image for keys


@needs_scrump
def test_piece_of_a_base64_payload_is_not_a_key(tmp_path: Path) -> None:
    piece = "AIza" + "Sy4" * 11 + "Sy"  # the shape of a Google key
    payload = "iVBORw0KGgo" * 200 + piece + "AAAANSUhEUg" * 200
    rows = json.dumps({"image": f"data:image/png;base64,{payload}"}).encode()
    assert scan_for_secrets(_dir(tmp_path / "image", {"rows.jsonl": rows})) == (True, [])
    # On its own it is reported.
    clean, hits = scan_for_secrets(_dir(tmp_path / "key", {"rows.jsonl": json.dumps({"key": piece}).encode()}))
    assert not clean and "rows.jsonl:scrump:google_api_key" in hits


# Found on the way: a key right after an escaped character of a JSON row


@pytest.mark.parametrize("before", ["\n", "\t", "\r\n", "\u662f"], ids=["newline", "tab", "crlf", "cjk"])
def test_key_after_an_escaped_character(tmp_path: Path, before: str) -> None:
    for ascii_only in (True, False):
        row = json.dumps({"response": f"your token:{before}{HF}{before}"}, ensure_ascii=ascii_only).encode()
        path = _dir(tmp_path, {"rows.jsonl": row}) / "rows.jsonl"
        assert scan_for_secrets(path, use_scrump=False) == (False, ["rows.jsonl:1:huggingface_token"])
    # Inside a longer word it is not a key.
    row = json.dumps({"response": f"x{HF} task-{'a-b' * 12}\ntask-{'a-b' * 12}"}).encode()
    path = _dir(tmp_path, {"rows.jsonl": row}) / "rows.jsonl"
    assert scan_for_secrets(path, use_scrump=False) == (True, [])


# scrump uses one core and reads about 25 MiB/s, so the batches of a large asset go to several of them at once.


def _fake_scrump(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\nimport os, sys, time\n{body}")
    path.chmod(0o755)
    return path


def test_scrump_reads_several_batches_at_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    met = tmp_path / "met"
    met.mkdir()
    # Alone, it waits for another one in vain. The first batches take the longest, and the findings keep their order.
    scrump = _fake_scrump(
        tmp_path / "scrump",
        f"""
records = sys.stdin.buffer.read().split(b"\x1e")
open(os.path.join({str(met)!r}, str(os.getpid())), "w").close()
end = time.monotonic() + 10
while len(os.listdir({str(met)!r})) < 2:
    if time.monotonic() > end:
        sys.exit(9)
    time.sleep(0.01)
hits = [n for n, record in enumerate(records) if b"planted" in record]
time.sleep(0.3 if b"slow" in records[0] else 0)
for n in hits:
    print(f'origin=Section("record {{n}}") rule=fake')
sys.exit(3 if hits else 0)
""",
    )
    monkeypatch.setattr(secret_scan, "_RECORD_BATCH_MAX_BYTES", len(CLEAN))
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    files = {f"rows{n}.jsonl": CLEAN + (b'"planted"\n' if n % 3 == 0 else b"") + (b"slow\n" if n < 2 else b"") for n in range(12)}
    asset = _dir(tmp_path / "asset", files)
    clean, hits = scan_for_secrets(asset, scrump_bin=scrump)
    assert not clean and hits == [f"rows{n}.jsonl:scrump:fake" for n in sorted((0, 3, 6, 9), key=str)]


@pytest.mark.parametrize(
    "body,finding",
    [
        ("print('x' * 2**21)\nsys.stdin.buffer.read()\nsys.exit(0)", None),
        ("sys.exit(7)", "rows.jsonl:0:scrump_error:exit_7"),
    ],
    ids=["writes before it reads", "stops reading"],
)
def test_scrump_with_a_large_input(tmp_path: Path, body: str, finding: str | None) -> None:
    asset = _dir(tmp_path / "asset", {"rows.jsonl": CLEAN * 200})
    scrump = _fake_scrump(tmp_path / "scrump", body)
    assert scan_for_secrets(asset, scrump_bin=scrump) == (finding is None, [finding] if finding else [])
