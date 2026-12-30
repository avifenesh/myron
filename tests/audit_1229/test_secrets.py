"""Audit of 29 December 2026: the built-in key patterns of the secret scan."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from myron.contracts.secret_scan import scan_for_secrets

# Synthetic shapes, no real credentials.
HF = "hf_" + "Z9y8X7w6" * 4
ROW = json.dumps({"id": 1, "prompt": "a question", "response": "fine"}).encode() + b"\n"
CLEAN = ROW * 200


def _dir(root: Path, files: dict[str, bytes]) -> Path:
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root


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
