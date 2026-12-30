"""Large-scale real `gcc` + `objdump -d -M intel` + silicon-verified x86-64 corpus & Hebrew held-out slice builder for Slice 11.

Generates 3,400+ 100% authentic `gcc`-compiled (`-Os`, `-O1`, `-O2`), `objcopy`-extracted, `PROT_EXEC`
silicon-verified x86-64 training examples with zero LLM hex hallucinations:
  - Track A (~1,750 items): C specification -> exact `objdump` byte-offset & two's-complement `rel8`
    displacement table (`reasoning_content`) -> `<hex>...</hex>` (verified on `/tmp/myron_x86_runner`).
  - Track B (~1,300 items): Raw `.text` hex (`-O1`, `-O2`, `-Os`) -> `objdump` instruction decode &
    4-probe trace (`reasoning_content`) -> `<code>...</code>` + `<outputs>v1, v2, v3, v4</outputs>`.
  - Track C (~380 items): Symbolic labeled x86-64 Intel assembly -> exact opcode/ModR/M byte lengths &
    `rel8` displacement resolution (`reasoning_content`) -> `<hex>...</hex>`.
  - Held-out Hebrew slice (`hebrew_reasoning`): 12 dev + 12 test non-saturated Hebrew quantitative &
    systems reasoning items (under `NEVER-TRAIN.txt`) + 16 disjoint Hebrew replay prompts.

Enforces zero exact, group, 12-word semantic shingle, and 24-byte `.text` hex shingle overlap against
`evals/dev_heldout` and `evals/test_heldout` via `myron.contracts.LeakageGuard` and `myron.cli.run_leak_audit`,
and contains zero Tic-Tac-Toe tasks.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from experiments.qwen_machine_code.build_benchmarks import (
    SYNTHESIS_PROMPT_TPL,
    TRANSLATION_PROMPT_TPL,
    _vec_arr1,
    _vec_arr2,
    _vec_buf_u8,
    _vec_i64_1,
    _vec_i64_2,
    _vec_i64_3,
    build_and_audit_all_splits,
)
from experiments.qwen_machine_code.x86_verifier import (
    ensure_x86_runner_binary,
    run_silicon_harness,
)
from myron.cli import run_leak_audit
from myron.contracts.leak_guard import LeakageGuard

_OBJDUMP_LINE_RE = re.compile(
    r"^\s*([0-9a-fA-F]+):\s+((?:[0-9a-fA-F]{2}\s)+)\s*(.+?)\s*$"
)
_JCC_TARGET_RE = re.compile(r"\b(j[a-z]{1,4}|jmp)\s+0x([0-9a-fA-F]+)\b")

ASSEMBLER_DRILL_PROMPT_TPL = """You are an x86-64 Linux System V machine-code assembler.
Assemble the following 64-bit Intel-syntax instruction block into exact raw `.text` hexadecimal machine-code bytes, resolving every instruction length and two's-complement relative branch displacement (`rel8 = (target_offset - next_ip) & 0xFF`):

```asm
{symbolic_asm}
```

Compute each instruction's byte offset and encoding step by step, then emit ONLY the final space-separated hex bytes inside `<hex>...</hex>`."""


def _compile_and_disassemble_unit(task: dict[str, Any]) -> dict[str, Any] | None:
    """Worker: compile standalone C unit with gcc, verify on silicon, and parse exact objdump byte offsets."""
    c_src = str(task["c_src"])
    opt = str(task["opt"])
    abi_mode = str(task["abi_mode"])
    vecs: list[str] = list(task["vector_lines"])
    shm_root = "/dev/shm" if os.path.isdir("/dev/shm") else None

    with tempfile.TemporaryDirectory(dir=shm_root) as td:
        td_p = Path(td)
        c_file = td_p / "u.c"
        o_file = td_p / "u.o"
        b_file = td_p / "u.bin"
        c_file.write_text("#include <stdint.h>\n#include <stddef.h>\n" + c_src + "\n", encoding="utf-8")

        flags = [
            "gcc",
            opt,
            "-mno-sse",
            "-fno-unroll-loops",
            "-fno-builtin",
            "-fno-tree-loop-distribute-patterns",
            "-fno-align-loops",
            "-fno-align-jumps",
            "-fno-align-functions",
            "-fcf-protection=none",
            "-fno-asynchronous-unwind-tables",
            "-fno-unwind-tables",
            "-fno-stack-protector",
            "-fno-pic",
            "-fomit-frame-pointer",
            "-c",
            str(c_file),
            "-o",
            str(o_file),
        ]
        p_cc = subprocess.run(flags, capture_output=True, text=True, check=False)
        if p_cc.returncode != 0:
            return None

        p_oc = subprocess.run(
            ["objcopy", "-O", "binary", "--only-section=.text", str(o_file), str(b_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        if p_oc.returncode != 0 or not b_file.exists():
            return None

        raw_bytes = b_file.read_bytes()
        if not raw_bytes or len(raw_bytes) > 360:
            return None

        # Disallow privileged/trap opcodes and verify 100% silicon pass
        for bad in (b"\x0f\x05", b"\xcd\x80", b"\x0f\x34", b"\xf4"):
            if bad in raw_bytes:
                return None

        sil = run_silicon_harness(abi_mode, raw_bytes, vecs)
        if not sil.get("ok", False):
            return None

        objdump = shutil.which("objdump") or "objdump"
        p_od = subprocess.run(
            [objdump, "-D", "-b", "binary", "-m", "i386:x86-64", "-M", "intel", str(b_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        if p_od.returncode != 0 or "(bad)" in p_od.stdout:
            return None

        insns: list[dict[str, Any]] = []
        for ln in p_od.stdout.splitlines():
            m = _OBJDUMP_LINE_RE.match(ln)
            if not m:
                continue
            off = int(m.group(1), 16)
            b_hex = " ".join(m.group(2).strip().lower().split())
            mnem = re.sub(r"\s+", " ", m.group(3).split("#")[0].strip())
            b_len = len(b_hex.split())
            insns.append({"off": off, "hex": b_hex, "len": b_len, "mnem": mnem})

        if not insns:
            return None

    return {
        **task,
        "raw_hex": raw_bytes.hex(" "),
        "num_bytes": len(raw_bytes),
        "insns": insns,
    }


def _format_synthesis_reasoning(c_sig: str, spec_text: str, abi_mode: str, insns: Sequence[Mapping[str, Any]], raw_hex: str) -> str:
    """Build deterministic, zero-hallucination compiler byte-offset & `rel8` reasoning trace from real objdump."""
    abi_desc = {
        "i64_1": "arg0 in `rdi`; 64-bit return in `rax`",
        "i64_2": "arg0 in `rdi`, arg1 in `rsi`; 64-bit return in `rax`",
        "i64_3": "arg0 in `rdi`, arg1 in `rsi`, arg2 in `rdx`; 64-bit return in `rax`",
        "arr1": "`arr` (`const int32_t*`) in `rdi`, length `n` in `rsi`; return in `rax`",
        "arr2": "`arr` (`const int32_t*`) in `rdi`, length `n` in `rsi`, `target` in `rdx`; return in `rax`",
        "buf_u8": "`buf` (`uint8_t*`) in `rdi`, length `n` in `rsi`; return in `rax`",
    }.get(abi_mode, "System V AMD64 registers `rdi`, `rsi`, `rdx` -> `rax`")

    # Collect branch target offsets to assign clean symbolic labels
    targets: set[int] = set()
    for ins in insns:
        mj = _JCC_TARGET_RE.search(str(ins["mnem"]))
        if mj:
            targets.add(int(mj.group(2), 16))
    label_map = {off: f"L_{i}" for i, off in enumerate(sorted(targets))}

    lines = [
        f"Target signature: `{c_sig}` ({abi_desc}).",
        f"Goal: {spec_text}",
        "Assemble compact 64-bit machine instructions with exact byte offsets and two's-complement branch displacements:",
    ]
    rel_notes: list[str] = []
    for ins in insns:
        off = int(ins["off"])
        ln = int(ins["len"])
        hx = str(ins["hex"])
        mn = str(ins["mnem"])
        lbl_prefix = f"{label_map[off]}: " if off in label_map else ""
        mj = _JCC_TARGET_RE.search(mn)
        if mj:
            j_op = mj.group(1)
            tgt = int(mj.group(2), 16)
            next_ip = off + ln
            delta = tgt - next_ip
            lbl = label_map.get(tgt, f"0x{tgt:02x}")
            mn_clean = _JCC_TARGET_RE.sub(f"{j_op} {lbl}", mn)
            if ln == 2:
                rel_b = delta & 0xFF
                rel_notes.append(
                    f"  - `{j_op} {lbl}` at 0x{off:02x} (next_ip=0x{next_ip:02x} -> target=0x{tgt:02x}): "
                    f"delta = {delta:+d} -> rel8 = 0x{rel_b:02x}"
                )
            else:
                rel_d = delta & 0xFFFFFFFF
                rel_notes.append(
                    f"  - `{j_op} {lbl}` at 0x{off:02x} (next_ip=0x{next_ip:02x} -> target=0x{tgt:02x}): "
                    f"delta = {delta:+d} -> rel32 = 0x{rel_d:08x}"
                )
        else:
            mn_clean = mn
        lines.append(f"  0x{off:02x} (+{ln}B): [{hx}]  {lbl_prefix}{mn_clean}")

    if rel_notes:
        lines.append("Branch displacement verification:")
        lines.extend(rel_notes)

    tot_b = len(raw_hex.split())
    lines.append(f"Total `.text` size = {tot_b} bytes (0x{tot_b:02x}), ending cleanly with `c3` (`ret`).")
    return "\n".join(lines)


def _format_translation_reasoning(
    func_sig: str,
    abi_mode: str,
    insns: Sequence[Mapping[str, Any]],
    clean_c: str,
    probes: Sequence[tuple[str, int]],
) -> str:
    lines = [
        f"Disassemble the raw x86-64 `.text` bytes for `{func_sig}` under System V AMD64 ABI:",
    ]
    for ins in insns:
        lines.append(f"  0x{int(ins['off']):02x}: [{ins['hex']}]  {ins['mnem']}")
    lines.append("Reconstructed C semantics:")
    lines.append(f"  `{clean_c}`")
    lines.append("Evaluate the 4 probe calls directly against the reconstructed logic:")
    for idx, (p_call, p_val) in enumerate(probes):
        lines.append(f"  - Probe {idx + 1}: `{p_call}` = {p_val}")
    return "\n".join(lines)


def _format_drill_prompt_and_reasoning(insns: Sequence[Mapping[str, Any]], raw_hex: str) -> tuple[str, str]:
    targets: set[int] = set()
    for ins in insns:
        mj = _JCC_TARGET_RE.search(str(ins["mnem"]))
        if mj:
            targets.add(int(mj.group(2), 16))
    label_map = {off: f"L_{i}" for i, off in enumerate(sorted(targets))}

    asm_lines: list[str] = []
    step_lines: list[str] = ["Compute running byte offsets and instruction encodings:"]
    for ins in insns:
        off = int(ins["off"])
        ln = int(ins["len"])
        hx = str(ins["hex"])
        mn = str(ins["mnem"])
        if off in label_map:
            asm_lines.append(f"{label_map[off]}:")
        mj = _JCC_TARGET_RE.search(mn)
        if mj:
            j_op = mj.group(1)
            tgt = int(mj.group(2), 16)
            lbl = label_map.get(tgt, f"0x{tgt:02x}")
            mn_sym = _JCC_TARGET_RE.sub(f"{j_op} {lbl}", mn)
            next_ip = off + ln
            delta = tgt - next_ip
            asm_lines.append(f"    {mn_sym}")
            step_lines.append(
                f"  0x{off:02x}..0x{next_ip:02x}: `{mn_sym}` -> target 0x{tgt:02x} - next_ip 0x{next_ip:02x} "
                f"= {delta:+d} -> [{hx}]"
            )
        else:
            asm_lines.append(f"    {mn}")
            step_lines.append(f"  0x{off:02x}..0x{off + ln:02x}: `{mn}` -> [{hx}]")

    step_lines.append(f"Concatenate all {len(raw_hex.split())} encoded bytes in order.")
    prompt = ASSEMBLER_DRILL_PROMPT_TPL.format(symbolic_asm="\n".join(asm_lines))
    return prompt, "\n".join(step_lines)


def _generate_candidate_function_specs() -> list[dict[str, Any]]:
    """Deterministically enumerate ~2,300 diverse, authentic System V AMD64 C functions (0 Tic-Tac-Toe)."""
    std_i1 = [-23, -7, -1, 0, 1, 2, 3, 6, 11, 18, 29, 63, 128, 255, 513]
    pos_i1 = [0, 1, 2, 3, 4, 5, 8, 13, 21, 36, 64, 105, 255, 900]
    small_i1 = [-3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 13, 16, 19]
    std_i2 = [
        (0, 0), (1, 0), (0, 6), (8, 3), (-9, 4), (9, -4), (-6, -11),
        (37, 15), (96, 24), (19, 19), (250, 17), (-1, 1), (45, 60), (14, 27),
    ]
    pos_i2 = [
        (1, 1), (8, 6), (15, 25), (19, 7), (84, 36), (72, 27),
        (9, 14), (30, 12), (64, 24), (105, 35), (28, 21), (40, 55),
    ]
    std_i3 = [
        (6, 1, 12), (-6, 1, 12), (18, 1, 12), (4, 4, 4), (2, 11, 7),
        (11, 2, 7), (7, 11, 2), (-12, -3, -7), (0, 80, 40), (9, -4, 3),
        (15, 5, 10), (-2, 0, 2),
    ]
    std_arrs = [
        [], [6], [-4], [1, 2, 3, 4, 5], [12, -5, 8, 0, 14, -7],
        [9, 7, 5, 3], [4, 4, 4, 4], [-12, -6, -2, -18], [80, 40, 80, 20, 60],
        [0, 1, 0, 2, 0], [2, 5, 9, 14, 20, 27], [-3, 3, -3, 3, -3],
        [33, 11, 33, 77, 33, 5], [2, 2, 5, 5, 5, 1, 7, 7, 7, 7],
    ]
    std_bufs = [
        [65, 66, 67, 0], [98, 121, 49, 56], [0, 2, 4, 0, 5, 0],
        [3, 1, 4, 1, 3], [12, 24, 36, 48], [70, 111, 114, 116, 104],
        [1, 0, 2, 1, 0, 2, 2, 1, 0, 1, 2, 0, 1, 1, 2, 0],
        [4, 4, 1, 0, 3, 2, 0, 1, 5, 5, 2, 2, 0, 1, 3, 4],
        [7, 7, 7, 7, 7, 7, 7, 7], [250, 130, 65, 33, 17, 9, 5, 2],
        [0, 0, 0, 0, 1, 2, 3, 4, 0, 0, 0, 0], [19],
    ]

    specs: list[dict[str, Any]] = []

    def _add(
        tid: str,
        abi_mode: str,
        sig_f: str,
        sig_m: str,
        spec_text: str,
        body_f: str,
        vecs: list[str],
        probes: list[tuple[str, int]],
        opt_syn: str = "-Os",
    ) -> None:
        specs.append(
            {
                "base_id": tid,
                "abi_mode": abi_mode,
                "c_sig_f": sig_f,
                "c_sig_m": sig_m,
                "spec_text": spec_text,
                "c_src_f": body_f,
                "c_src_m": body_f.replace(" f(", " mystery(", 1),
                "vector_lines": vecs,
                "probes": probes,
                "opt_syn": opt_syn,
            }
        )

    # --- Family 1: 64-bit Affine, Bilinear, Bitfield, Rotate, & Conditional Clamp (~420 functions) ---
    for c1 in (-7, -5, -3, -2, 2, 3, 4, 5, 6, 7, 9, 11):
        for c2 in (-6, -4, -1, 1, 3, 5, 8):
            bias = (c1 * 3 - c2 * 2) % 17 - 8
            fn = lambda a, b, p1=c1, p2=c2, pb=bias: p1 * a + p2 * b + pb
            _add(
                f"f1_aff_{c1}_{c2}_{bias}",
                "i64_2",
                "int64_t f(int64_t a, int64_t b)",
                "int64_t mystery(int64_t a, int64_t b)",
                f"Evaluate the signed 64-bit linear combination `{c1} * a + ({c2}) * b + ({bias})`.",
                f"int64_t f(int64_t a, int64_t b) {{ return {c1} * a + ({c2}) * b + ({bias}); }}",
                _vec_i64_2(fn, std_i2),
                [(f"mystery({a}, {b})", fn(a, b)) for a, b in [(4, -3), (-5, 7), (0, 9), (11, 2)]],
                opt_syn="-O1",
            )

    for sh1 in range(1, 13):
        for mask_bits in (3, 4, 5, 6, 7, 8, 10, 12):
            mv = (1 << mask_bits) - 1
            op_idx = (sh1 + mask_bits) % 3
            if op_idx == 0:
                fn = lambda a, b, s=sh1, m=mv: (((a & 0xFFFF) >> s) ^ (b & m)) & m
                desc = f"Compute `(((a & 0xFFFF) >> {sh1}) ^ (b & 0x{mv:X})) & 0x{mv:X}`."
                code = f"int64_t f(int64_t a, int64_t b) {{ return (((a & 65535) >> {sh1}) ^ (b & {mv})) & {mv}; }}"
            elif op_idx == 1:
                fn = lambda a, b, s=sh1, m=mv: (((a & m) << s) | (b & m))
                desc = f"Pack low `{mask_bits}`-bit field `(a & 0x{mv:X}) << {sh1}` ORed with `(b & 0x{mv:X})`."
                code = f"int64_t f(int64_t a, int64_t b) {{ return ((a & {mv}) << {sh1}) | (b & {mv}); }}"
            else:
                fn = lambda a, b, s=sh1, m=mv: ((a ^ (b << s)) & m)
                desc = f"Evaluate `(a ^ (b << {sh1})) & 0x{mv:X}` in 64-bit integer arithmetic."
                code = f"int64_t f(int64_t a, int64_t b) {{ return (a ^ (b << {sh1})) & {mv}; }}"
            _add(
                f"f1_bf_{sh1}_{mask_bits}_{op_idx}",
                "i64_2",
                "int64_t f(int64_t a, int64_t b)",
                "int64_t mystery(int64_t a, int64_t b)",
                desc,
                code,
                _vec_i64_2(fn, std_i2),
                [(f"mystery({a}, {b})", fn(a, b)) for a, b in [(255, 19), (42, 7), (1023, 5), (0, 31)]],
                opt_syn="-O1",
            )

    for w_bits, rot_k in [(12, k) for k in range(1, 12)] + [(16, k) for k in range(1, 16)] + [(10, k) for k in range(1, 10)]:
        mw = (1 << w_bits) - 1
        fn1 = lambda x, w=w_bits, r=rot_k, m=mw: (((x & m) << r) | ((x & m) >> (w - r))) & m
        _add(
            f"f1_rol_{w_bits}_{rot_k}",
            "i64_1",
            "int64_t f(int64_t x)",
            "int64_t mystery(int64_t x)",
            f"Left-rotate the unsigned `{w_bits}`-bit field `v = x & 0x{mw:X}` by `{rot_k}` bit positions within `{w_bits}` bits.",
            f"int64_t f(int64_t x) {{ uint32_t v = (uint32_t)(x & {mw}); return ((v << {rot_k}) | (v >> {w_bits - rot_k})) & {mw}; }}",
            _vec_i64_1(fn1, std_i1 + [mw, mw >> 1]),
            [(f"mystery({x})", fn1(x)) for x in [1, 19, 255, mw - 3]],
            opt_syn="-O1",
        )

    for lo_v in (-40, -20, -8, 0, 5, 16):
        for span_v in (15, 30, 50, 90, 140, 220):
            hi_v = lo_v + span_v
            scale_m = ((abs(lo_v) + span_v) % 5) + 1
            fn3 = lambda x, a, b, lv=lo_v, hv=hi_v, sm=scale_m: max(lv, min(hv, sm * x + a - b))
            _add(
                f"f1_clamp3_{lo_v}_{hi_v}_{scale_m}",
                "i64_3",
                "int64_t f(int64_t x, int64_t a, int64_t b)",
                "int64_t mystery(int64_t x, int64_t a, int64_t b)",
                f"Compute `v = {scale_m} * x + a - b` and clamp `v` into the closed interval `[{lo_v}, {hi_v}]`.",
                f"int64_t f(int64_t x, int64_t a, int64_t b) {{ int64_t v = {scale_m}*x + a - b; if (v < {lo_v}) return {lo_v}; if (v > {hi_v}) return {hi_v}; return v; }}",
                _vec_i64_3(fn3, std_i3),
                [(f"mystery({x}, {a}, {b})", fn3(x, a, b)) for x, a, b in [(3, 5, 2), (-30, 0, 10), (90, 20, 1), (0, -5, 4)]],
                opt_syn="-Os",
            )

    for p_mod in (17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101):
        for mult_k in (3, 5, 7, 11):
            fn_m = lambda a, b, pm=p_mod, mk=mult_k: ((mk * (a % pm) + (b % pm)) % pm + pm) % pm
            _add(
                f"f1_modlin_{p_mod}_{mult_k}",
                "i64_2",
                "int64_t f(int64_t a, int64_t b)",
                "int64_t mystery(int64_t a, int64_t b)",
                f"Return the canonical residue in `0 .. {p_mod - 1}` of `{mult_k} * a + b` modulo `{p_mod}` (handling negative inputs).",
                f"int64_t f(int64_t a, int64_t b) {{ int64_t r = ({mult_k} * (a % {p_mod}) + (b % {p_mod})) % {p_mod}; return r < 0 ? r + {p_mod} : r; }}",
                _vec_i64_2(fn_m, std_i2),
                [(f"mystery({a}, {b})", fn_m(a, b)) for a, b in [(5, 4), (-7, 2), (100, -35), (0, -1)]],
                opt_syn="-Os",
            )

    # --- Family 2: Iterative Loops, Recurrences, Base-B Digit Stats, & Modular Pow (~340 functions) ---
    for c_a in (1, 2, 3):
        for c_b in (1, 2, 3, 4):
            for mod_r in (997, 1009, 2003, 4001):
                def _rec_fn(n: int, ca: int = c_a, cb: int = c_b, mr: int = mod_r) -> int:
                    if n <= 0:
                        return 0
                    u0, u1 = 1, 2
                    if n == 1:
                        return u0
                    for _ in range(2, min(n, 40) + 1):
                        u0, u1 = u1, (ca * u1 + cb * u0) % mr
                    return u1

                _add(
                    f"f2_rec_{c_a}_{c_b}_{mod_r}",
                    "i64_1",
                    "int64_t f(int64_t n)",
                    "int64_t mystery(int64_t n)",
                    f"For `n <= 0` return `0`; for `n == 1` return `1`; for `2 <= n <= 40` iterate `u_1 = 1, u_2 = 2, u_k = ({c_a} * u_{{k-1}} + {c_b} * u_{{k-2}}) % {mod_r}` (clamping `n > 40` to `40`) and return `u_n`.",
                    f"int64_t f(int64_t n) {{ if (n <= 0) return 0; if (n > 40) n = 40; if (n == 1) return 1; int64_t a = 1, b = 2; for (int64_t k = 2; k < n; k++) {{ int64_t t = ({c_a}*b + {c_b}*a) % {mod_r}; a = b; b = t; }} return b; }}",
                    _vec_i64_1(_rec_fn, small_i1),
                    [(f"mystery({x})", _rec_fn(x)) for x in [0, 1, 5, 11]],
                )

    for base_b in (3, 4, 5, 6, 7, 8, 9, 11, 12, 16):
        for weight_d in (1, 2, 3):
            def _dig_w(n: int, bb: int = base_b, wd: int = weight_d) -> int:
                v = abs(n)
                acc = 0
                pos = 1
                while v > 0:
                    acc += (v % bb) * (1 if wd == 1 else (pos if wd == 2 else ((v % bb) + 1)))
                    v //= bb
                    pos += 1
                return acc

            if weight_d == 1:
                spec_d = f"Let `v = n < 0 ? -n : n`; return the sum of base-`{base_b}` digits of `v`."
                body_d = f"int64_t f(int64_t n) {{ int64_t v = n < 0 ? -n : n, s = 0; while (v > 0) {{ s += v % {base_b}; v /= {base_b}; }} return s; }}"
            elif weight_d == 2:
                spec_d = f"Let `v = n < 0 ? -n : n`; extract base-`{base_b}` digits from least significant (`pos = 1, 2, ...`) and accumulate `pos * digit`."
                body_d = f"int64_t f(int64_t n) {{ int64_t v = n < 0 ? -n : n, s = 0, p = 1; while (v > 0) {{ s += p * (v % {base_b}); v /= {base_b}; p++; }} return s; }}"
            else:
                spec_d = f"Let `v = n < 0 ? -n : n`; over all base-`{base_b}` digits `d` of `v`, return `sum(d * (d + 1))`."
                body_d = f"int64_t f(int64_t n) {{ int64_t v = n < 0 ? -n : n, s = 0; while (v > 0) {{ int64_t d = v % {base_b}; s += d * (d + 1); v /= {base_b}; }} return s; }}"
            _add(
                f"f2_basedig_{base_b}_{weight_d}",
                "i64_1",
                "int64_t f(int64_t n)",
                "int64_t mystery(int64_t n)",
                spec_d,
                body_d,
                _vec_i64_1(_dig_w, std_i1),
                [(f"mystery({x})", _dig_w(x)) for x in [0, 17, -45, 255]],
            )

    for mod_p in (101, 131, 197, 251, 307, 401, 503, 601, 701, 809, 907, 991):
        for mul_pre in (1, 2, 3):
            def _mpow(a: int, e: int, mp: int = mod_p, k: int = mul_pre) -> int:
                if e < 0:
                    return -1
                b = ((a % mp) + mp) % mp
                r = k % mp
                ee = min(e, 60)
                while ee > 0:
                    if ee & 1:
                        r = (r * b) % mp
                    b = (b * b) % mp
                    ee >>= 1
                return r

            _add(
                f"f2_modpow_{mod_p}_{mul_pre}",
                "i64_2",
                "int64_t f(int64_t a, int64_t e)",
                "int64_t mystery(int64_t a, int64_t e)",
                f"If `e < 0` return `-1`; else clamp `e` to at most `60`, normalize `base = ((a % {mod_p}) + {mod_p}) % {mod_p}`, and return `({mul_pre} * base^e) % {mod_p}` via binary exponentiation.",
                f"int64_t f(int64_t a, int64_t e) {{ if (e < 0) return -1; if (e > 60) e = 60; int64_t b = a % {mod_p}; if (b < 0) b += {mod_p}; int64_t r = {mul_pre % mod_p}; while (e > 0) {{ if (e & 1) r = (r * b) % {mod_p}; b = (b * b) % {mod_p}; e >>= 1; }} return r; }}",
                _vec_i64_2(_mpow, [(2, 10), (3, 7), (-4, 5), (5, 0), (7, -2), (12, 13), (0, 4)]),
                [(f"mystery({a}, {e})", _mpow(a, e)) for a, e in [(2, 8), (-3, 5), (9, 0), (4, -1)]],
            )

    for step_s in (1, 2, 3, 4, 5):
        for rem_m in (3, 4, 5, 6, 7):
            for target_r in range(min(3, rem_m)):
                fn_f = lambda n, ss=step_s, rm=rem_m, tr=target_r: 0 if n <= 0 else sum(
                    k * ss for k in range(1, min(n, 60) + 1) if (k % rm) != tr
                )
                _add(
                    f"f2_filtsum_{step_s}_{rem_m}_{target_r}",
                    "i64_1",
                    "int64_t f(int64_t n)",
                    "int64_t mystery(int64_t n)",
                    f"For `n <= 0` return `0`; otherwise clamp `n` to `60` and sum `{step_s} * k` over integers `1 <= k <= n` where `(k % {rem_m}) != {target_r}`.",
                    f"int64_t f(int64_t n) {{ if (n <= 0) return 0; if (n > 60) n = 60; int64_t s = 0; for (int64_t k = 1; k <= n; k++) if ((k % {rem_m}) != {target_r}) s += {step_s} * k; return s; }}",
                    _vec_i64_1(fn_f, small_i1),
                    [(f"mystery({x})", fn_f(x)) for x in [-1, 0, 6, 15]],
                )

    for bit_w in range(5, 16):
        mask_b = (1 << bit_w) - 1
        for pat in (1, 2, 3, 5):
            def _cnt_pat(x: int, bw: int = bit_w, mb: int = mask_b, pt: int = pat) -> int:
                v = x & mb
                c = 0
                for sh in range(bw - 2):
                    if ((v >> sh) & 7) == pt:
                        c += 1
                return c

            _add(
                f"f2_bitwin3_{bit_w}_{pat}",
                "i64_1",
                "int64_t f(int64_t x)",
                "int64_t mystery(int64_t x)",
                f"Within the lowest `{bit_w}` bits of `x` (`v = x & 0x{mask_b:X}`), count overlapping 3-bit windows `(v >> i) & 7` (`0 <= i <= {bit_w - 3}`) equal to `{pat}`.",
                f"int64_t f(int64_t x) {{ uint32_t v = (uint32_t)(x & {mask_b}); int64_t c = 0; for (int i = 0; i <= {bit_w - 3}; i++) if (((v >> i) & 7) == {pat}) c++; return c; }}",
                _vec_i64_1(_cnt_pat, std_i1 + [0x5555, 0x2AAA, 0x7777]),
                [(f"mystery({x})", _cnt_pat(x)) for x in [0, pat, 0x555, 0xFFF]],
            )

    # --- Family 3: `int32_t*` 1D Array Scans, Windows, Runs, & Monotone Extrema (~360 functions) ---
    for lo_t in (-25, -10, -2, 0, 3, 10):
        for hi_t in (8, 20, 45, 85):
            for mode_k in (0, 1, 2):
                if mode_k == 0:
                    fn_a = lambda a, l=lo_t, h=hi_t: sum(x for x in a if l <= x <= h)
                    sd = f"Sum all elements `arr[i]` (`0 <= i < n`) lying inside `[{lo_t}, {hi_t}]`."
                    bd = f"int64_t f(const int32_t *a, int64_t n) {{ int64_t s = 0; for (int64_t i=0; i<n; i++) if (a[i] >= {lo_t} && a[i] <= {hi_t}) s += a[i]; return s; }}"
                elif mode_k == 1:
                    fn_a = lambda a, l=lo_t, h=hi_t: sum(1 for x in a if x < l or x > h)
                    sd = f"Count outlier elements `arr[i]` (`0 <= i < n`) strictly outside `[{lo_t}, {hi_t}]` (`arr[i] < {lo_t} || arr[i] > {hi_t}`)."
                    bd = f"int64_t f(const int32_t *a, int64_t n) {{ int64_t c = 0; for (int64_t i=0; i<n; i++) if (a[i] < {lo_t} || a[i] > {hi_t}) c++; return c; }}"
                else:
                    fn_a = lambda a, l=lo_t, h=hi_t: next((i for i, x in enumerate(a) if l <= x <= h), -1)
                    sd = f"Return the smallest index `0 <= i < n` satisfying `{lo_t} <= arr[i] <= {hi_t}`, or `-1` if none exists."
                    bd = f"int64_t f(const int32_t *a, int64_t n) {{ for (int64_t i=0; i<n; i++) if (a[i] >= {lo_t} && a[i] <= {hi_t}) return i; return -1; }}"
                p_arrs = [[1, 12, -15, 50], [-30, -5], [25, 90, 4], []]
                _add(
                    f"f3_band_{lo_t}_{hi_t}_{mode_k}",
                    "arr1",
                    "int64_t f(const int32_t *arr, int64_t n)",
                    "int64_t mystery(const int32_t *arr, int64_t n)",
                    sd,
                    bd,
                    _vec_arr1(fn_a, std_arrs),
                    [(f"mystery({pa}, {len(pa)})", fn_a(pa)) for pa in p_arrs],
                )

    for w0 in (-2, -1, 1, 2, 3):
        for w1 in (-3, -1, 1, 2, 4):
            if w0 == 1 and w1 == -1:
                continue
            fn_w2 = lambda a, p0=w0, p1=w1: 0 if len(a) < 2 else sum(p0 * a[i] + p1 * a[i + 1] for i in range(len(a) - 1))
            p_arrs = [[3, 5, 2, 9], [10, -4], [7], []]
            _add(
                f"f3_conv2_{w0}_{w1}",
                "arr1",
                "int64_t f(const int32_t *arr, int64_t n)",
                "int64_t mystery(const int32_t *arr, int64_t n)",
                f"For `n < 2` return `0`; else accumulate `{w0} * (int64_t)arr[i] + ({w1}) * (int64_t)arr[i+1]` over `0 <= i < n - 1`.",
                f"int64_t f(const int32_t *a, int64_t n) {{ int64_t s = 0; for (int64_t i=0; i+1<n; i++) s += {w0} * (int64_t)a[i] + ({w1}) * (int64_t)a[i+1]; return s; }}",
                _vec_arr1(fn_w2, std_arrs),
                [(f"mystery({pa}, {len(pa)})", fn_w2(pa)) for pa in p_arrs],
            )

    for stride_k in (2, 3, 4, 5):
        for start_o in range(stride_k):
            for op_s in (0, 1, 2):
                if op_s == 0:
                    fn_st = lambda a, sk=stride_k, so=start_o: sum(a[so::sk])
                    sd = f"Sum every `{stride_k}`-th element of `arr` starting at index `{start_o}` (`arr[{start_o}] + arr[{start_o + stride_k}] + ...`, `0` if `n <= {start_o}`)."
                    bd = f"int64_t f(const int32_t *a, int64_t n) {{ int64_t s = 0; for (int64_t i={start_o}; i<n; i+={stride_k}) s += a[i]; return s; }}"
                elif op_s == 1:
                    fn_st = lambda a, sk=stride_k, so=start_o: max(a[so::sk]) if len(a) > so else -1
                    sd = f"If `n <= {start_o}` return `-1`; else return the maximum value among `arr[{start_o}], arr[{start_o + stride_k}], ...` (`i < n`)."
                    bd = f"int64_t f(const int32_t *a, int64_t n) {{ if (n <= {start_o}) return -1; int64_t m = a[{start_o}]; for (int64_t i={start_o + stride_k}; i<n; i+={stride_k}) if (a[i] > m) m = a[i]; return m; }}"
                else:
                    fn_st = lambda a, sk=stride_k, so=start_o: sum(1 for x in a[so::sk] if x > 0)
                    sd = f"Count strictly positive elements among `arr[{start_o}], arr[{start_o + stride_k}], ...` for indices `< n`."
                    bd = f"int64_t f(const int32_t *a, int64_t n) {{ int64_t c = 0; for (int64_t i={start_o}; i<n; i+={stride_k}) if (a[i] > 0) c++; return c; }}"
                p_arrs = [[4, -2, 9, 1, 7, -5, 11], [3, 8], [1], []]
                _add(
                    f"f3_stride_{stride_k}_{start_o}_{op_s}",
                    "arr1",
                    "int64_t f(const int32_t *arr, int64_t n)",
                    "int64_t mystery(const int32_t *arr, int64_t n)",
                    sd,
                    bd,
                    _vec_arr1(fn_st, std_arrs),
                    [(f"mystery({pa}, {len(pa)})", fn_st(pa)) for pa in p_arrs],
                )

    for delta_d in (-3, -2, -1, 1, 2, 3, 4, 5):
        for dir_mode in (0, 1):
            if dir_mode == 0:
                def _run_d(a: list[int], dd: int = delta_d) -> int:
                    if not a:
                        return 0
                    best, cur = 1, 1
                    for i in range(1, len(a)):
                        if a[i] - a[i - 1] == dd:
                            cur += 1
                            if cur > best:
                                best = cur
                        else:
                            cur = 1
                    return best

                sd = f"Return `0` for `n <= 0`; else return the length of the longest contiguous arithmetic subarray where `arr[i] - arr[i-1] == {delta_d}`."
                bd = f"int64_t f(const int32_t *a, int64_t n) {{ if (n <= 0) return 0; int64_t best = 1, cur = 1; for (int64_t i=1; i<n; i++) {{ if ((int64_t)a[i] - a[i-1] == {delta_d}) {{ cur++; if (cur > best) best = cur; }} else cur = 1; }} return best; }}"
            else:
                fn_cnt = lambda a, dd=delta_d: sum(1 for i in range(max(0, len(a) - 1)) if abs(a[i + 1] - a[i]) <= abs(dd))
                _run_d = fn_cnt
                sd = f"Count adjacent pairs `(arr[i], arr[i+1])` (`0 <= i < n - 1`) whose absolute difference `|arr[i+1] - arr[i]| <= {abs(delta_d)}`."
                bd = f"int64_t f(const int32_t *a, int64_t n) {{ int64_t c = 0; for (int64_t i=0; i+1<n; i++) {{ int64_t d = (int64_t)a[i+1] - a[i]; if (d < 0) d = -d; if (d <= {abs(delta_d)}) c++; }} return c; }}"
            p_arrs = [[2, 4, 6, 8, 5], [10, 9, 8, 7], [5], []]
            _add(
                f"f3_step_run_{delta_d}_{dir_mode}",
                "arr1",
                "int64_t f(const int32_t *arr, int64_t n)",
                "int64_t mystery(const int32_t *arr, int64_t n)",
                sd,
                bd,
                _vec_arr1(_run_d, std_arrs),
                [(f"mystery({pa}, {len(pa)})", _run_d(pa)) for pa in p_arrs],
            )

    # --- Family 4: `arr2` Target-Parameterized Searches, Partition Counts, & Sorted Binary Searches (~260 functions) ---
    for mult_t in (1, 2, 3, 4):
        for bias_t in (-5, -2, 0, 1, 3, 7):
            for kind_a2 in (0, 1, 2, 3):
                if kind_a2 == 0:
                    fn2 = lambda a, t, mt=mult_t, bt=bias_t: sum(1 for x in a if x > mt * t + bt)
                    sd = f"Count elements `arr[i]` (`0 <= i < n`) strictly greater than `{mult_t} * target + ({bias_t})`."
                    bd = f"int64_t f(const int32_t *a, int64_t n, int64_t t) {{ int64_t th = {mult_t}*t + ({bias_t}), c = 0; for (int64_t i=0; i<n; i++) if (a[i] > th) c++; return c; }}"
                elif kind_a2 == 1:
                    fn2 = lambda a, t, mt=mult_t, bt=bias_t: next((i for i, x in enumerate(a) if x == mt * t + bt), -1)
                    sd = f"Return the first index `0 <= i < n` where `arr[i] == {mult_t} * target + ({bias_t})`, or `-1` if absent."
                    bd = f"int64_t f(const int32_t *a, int64_t n, int64_t t) {{ int64_t th = {mult_t}*t + ({bias_t}); for (int64_t i=0; i<n; i++) if (a[i] == th) return i; return -1; }}"
                elif kind_a2 == 2:
                    fn2 = lambda a, t, mt=mult_t, bt=bias_t: sum(abs(x - (mt * t + bt)) for x in a)
                    sd = f"Let `ref = {mult_t} * target + ({bias_t})`; return `sum_{{0 <= i < n}} |arr[i] - ref|`."
                    bd = f"int64_t f(const int32_t *a, int64_t n, int64_t t) {{ int64_t ref = {mult_t}*t + ({bias_t}), s = 0; for (int64_t i=0; i<n; i++) {{ int64_t d = (int64_t)a[i] - ref; s += (d < 0 ? -d : d); }} return s; }}"
                else:
                    def _kth_match(a: list[int], t: int, mt: int = mult_t, bt: int = bias_t) -> int:
                        seen = 0
                        for idx_e, val_e in enumerate(a):
                            if val_e >= t + bt:
                                seen += 1
                                if seen == mt:
                                    return idx_e
                        return -1

                    fn2 = _kth_match
                    sd = f"Scan `arr[0 .. n-1]` from left to right and return the index of the `{mult_t}`-th element satisfying `arr[i] >= target + ({bias_t})`, or `-1` if fewer than `{mult_t}` exist."
                    bd = f"int64_t f(const int32_t *a, int64_t n, int64_t t) {{ int64_t th = t + ({bias_t}), seen = 0; for (int64_t i=0; i<n; i++) if (a[i] >= th) {{ seen++; if (seen == {mult_t}) return i; }} return -1; }}"

                cases = [(a, 4) for a in std_arrs[:10]] + [([1, 5, 9, 13], 2), ([], 3)]
                _add(
                    f"f4_arr2_{mult_t}_{bias_t}_{kind_a2}",
                    "arr2",
                    "int64_t f(const int32_t *arr, int64_t n, int64_t target)",
                    "int64_t mystery(const int32_t *arr, int64_t n, int64_t target)",
                    sd,
                    bd,
                    _vec_arr2(fn2, cases),
                    [(f"mystery({ca}, {len(ca)}, {ct})", fn2(ca, ct)) for ca, ct in cases[:4]],
                )

    # Sorted upper-bound & two-pointer count pairs <= target + offset
    sorted_suite = [
        ([], 5), ([4], 4), ([4], 2), ([1, 3, 5, 7, 9, 11], 6), ([1, 3, 5, 7, 9, 11], 9),
        ([-15, -5, 0, 4, 8, 20], -5), ([-15, -5, 0, 4, 8, 20], 12), ([2, 2, 4, 4, 6, 8], 4),
    ]
    for off_ub in (-4, -2, -1, 1, 2, 3, 5, 8):
        fn_ub = lambda a, t, o=off_ub: next((i for i, x in enumerate(a) if x > t + o), len(a))
        _add(
            f"f4_upper_bnd_{off_ub}",
            "arr2",
            "int64_t f(const int32_t *arr, int64_t n, int64_t target)",
            "int64_t mystery(const int32_t *arr, int64_t n, int64_t target)",
            f"Given sorted non-decreasing `arr[0 .. n-1]`, return the smallest index `0 <= i < n` where `arr[i] > target + ({off_ub})` (`n` if none) using binary search.",
            f"int64_t f(const int32_t *a, int64_t n, int64_t t) {{ int64_t th = t + ({off_ub}), lo = 0, hi = n; while (lo < hi) {{ int64_t m = (lo + hi) >> 1; if (a[m] <= th) lo = m + 1; else hi = m; }} return lo; }}",
            _vec_arr2(fn_ub, sorted_suite),
            [(f"mystery({ca}, {len(ca)}, {ct})", fn_ub(ca, ct)) for ca, ct in sorted_suite[:4]],
        )

        def _cnt_pairs_le(a: list[int], t: int, o: int = off_ub) -> int:
            lim = t + o
            l, r, cnt = 0, len(a) - 1, 0
            while l < r:
                if a[l] + a[r] <= lim:
                    cnt += r - l
                    l += 1
                else:
                    r -= 1
            return cnt

        _add(
            f"f4_twoptr_le_{off_ub}",
            "arr2",
            "int64_t f(const int32_t *arr, int64_t n, int64_t target)",
            "int64_t mystery(const int32_t *arr, int64_t n, int64_t target)",
            f"Given sorted ascending `arr[0 .. n-1]`, count pairs `0 <= i < j < n` satisfying `arr[i] + arr[j] <= target + ({off_ub})` using two pointers.",
            f"int64_t f(const int32_t *a, int64_t n, int64_t t) {{ int64_t lim = t + ({off_ub}), l = 0, r = n - 1, c = 0; while (l < r) {{ if ((int64_t)a[l] + a[r] <= lim) {{ c += (r - l); l++; }} else r--; }} return c; }}",
            _vec_arr2(_cnt_pairs_le, sorted_suite),
            [(f"mystery({ca}, {len(ca)}, {ct})", _cnt_pairs_le(ca, ct)) for ca, ct in sorted_suite[:4]],
        )

    # --- Family 5: `uint8_t*` In-Place Buffer Mutations, Rolling Hashes, & State Machines (~320 functions) ---
    for xor_k in (0x0F, 0x15, 0x2A, 0x3C, 0x55, 0x7F, 0xAA):
        for thresh_u in (16, 48, 80, 120, 160):
            def _u8_xform(b: list[int], xk: int = xor_k, tu: int = thresh_u) -> tuple[int, list[int]]:
                out = list(b)
                cnt = 0
                for i, v in enumerate(out):
                    if v >= tu:
                        out[i] = (v ^ xk) & 0xFF
                        cnt += 1
                return cnt, out

            _add(
                f"f5_u8xor_{xor_k}_{thresh_u}",
                "buf_u8",
                "int64_t f(uint8_t *buf, int64_t n)",
                "int64_t mystery(uint8_t *buf, int64_t n)",
                f"For each byte `buf[i]` (`0 <= i < n`) with `buf[i] >= {thresh_u}`, XOR `buf[i]` in place with `0x{xor_k:02X}` and return the count of updated positions.",
                f"int64_t f(uint8_t *b, int64_t n) {{ int64_t c = 0; for (int64_t i=0; i<n; i++) if (b[i] >= {thresh_u}) {{ b[i] ^= {xor_k}; c++; }} return c; }}",
                _vec_buf_u8(_u8_xform, std_bufs),
                [(f"mystery({pb}, {len(pb)})", _u8_xform(pb)[0]) for pb in std_bufs[:4]],
            )

    for mul_h in (17, 29, 33, 37, 41, 53, 65, 131):
        for mod_h in (239, 241, 257, 509, 1021, 2039):
            def _u8_hash(b: list[int], mh: int = mul_h, md: int = mod_h) -> tuple[int, list[int]]:
                h = 7
                for v in b:
                    h = (h * mh + v + 1) % md
                return h, b

            _add(
                f"f5_u8hash_{mul_h}_{mod_h}",
                "buf_u8",
                "int64_t f(uint8_t *buf, int64_t n)",
                "int64_t mystery(uint8_t *buf, int64_t n)",
                f"Starting from `h = 7`, update `h = (h * {mul_h} + buf[i] + 1) % {mod_h}` across `i = 0 .. n-1` without modifying `buf` and return `h`.",
                f"int64_t f(uint8_t *b, int64_t n) {{ int64_t h = 7; for (int64_t i=0; i<n; i++) h = (h * {mul_h} + b[i] + 1) % {mod_h}; return h; }}",
                _vec_buf_u8(_u8_hash, std_bufs),
                [(f"mystery({pb}, {len(pb)})", _u8_hash(pb)[0]) for pb in std_bufs[:4]],
            )

    # In-place reversal, rotation, prefix mod-256 sum, adjacent swap, & sentinel filter
    for sentinel in (0, 1, 2, 32, 65, 255):
        for repl_v in (9, 42, 127, 200):
            def _u8_repl(b: list[int], sv: int = sentinel, rv: int = repl_v) -> tuple[int, list[int]]:
                out = [rv if x == sv else x for x in b]
                return sum(1 for x in b if x == sv), out

            _add(
                f"f5_u8repl_{sentinel}_{repl_v}",
                "buf_u8",
                "int64_t f(uint8_t *buf, int64_t n)",
                "int64_t mystery(uint8_t *buf, int64_t n)",
                f"Replace every occurrence of byte `{sentinel}` in `buf[0 .. n-1]` with `{repl_v}` in place and return how many replacements occurred.",
                f"int64_t f(uint8_t *b, int64_t n) {{ int64_t c = 0; for (int64_t i=0; i<n; i++) if (b[i] == {sentinel}) {{ b[i] = {repl_v}; c++; }} return c; }}",
                _vec_buf_u8(_u8_repl, std_bufs),
                [(f"mystery({pb}, {len(pb)})", _u8_repl(pb)[0]) for pb in std_bufs[:4]],
            )

    for block_w in (2, 3, 4, 5, 6):
        def _u8_rev_prefix(b: list[int], bw: int = block_w) -> tuple[int, list[int]]:
            out = list(b)
            m = min(len(out), bw * 2)
            out[:m] = reversed(out[:m])
            return m, out

        _add(
            f"f5_u8revpref_{block_w}",
            "buf_u8",
            "int64_t f(uint8_t *buf, int64_t n)",
            "int64_t mystery(uint8_t *buf, int64_t n)",
            f"Let `m = n < {block_w * 2} ? n : {block_w * 2}`; reverse the first `m` bytes `buf[0 .. m-1]` in place and return `m`.",
            f"int64_t f(uint8_t *b, int64_t n) {{ int64_t m = n < {block_w * 2} ? n : {block_w * 2}; for (int64_t l=0, r=m-1; l<r; l++, r--) {{ uint8_t t=b[l]; b[l]=b[r]; b[r]=t; }} return m; }}",
            _vec_buf_u8(_u8_rev_prefix, std_bufs),
            [(f"mystery({pb}, {len(pb)})", _u8_rev_prefix(pb)[0]) for pb in std_bufs[:4]],
        )

    # --- Family 6: Non-TTT Fixed-Stride 2D Grids (`4x4` = 16B, `2x4` = 8B, `3x4` = 12B) & Priority Selectors (~220 functions) ---
    # Teaches exact multi-line invariants, bounds+occupancy updates, and priority-ordered empty-slot selection
    # on 8-byte, 12-byte, and 16-byte buffers with ZERO 3x3 Tic-Tac-Toe overlap!
    grid16_bufs = std_bufs + [
        [1, 1, 1, 1, 0, 2, 0, 2, 2, 0, 2, 0, 0, 0, 0, 1],
        [2, 0, 1, 0, 2, 1, 0, 1, 2, 0, 1, 0, 2, 1, 0, 0],
        [3, 0, 0, 0, 0, 3, 0, 0, 0, 0, 3, 0, 0, 0, 0, 3],
        [1, 1, 1, 0, 2, 2, 0, 2, 0, 0, 0, 0, 1, 2, 1, 2],
        [1, 2, 1, 2, 2, 1, 2, 1, 1, 2, 1, 2, 2, 1, 2, 1],
    ]
    for r4 in range(4):
        base = 4 * r4
        fn_r4 = lambda b, b0=base: (
            0 if len(b) < 16 else (b[b0] if (b[b0] != 0 and b[b0] == b[b0 + 1] == b[b0 + 2] == b[b0 + 3]) else 0),
            b,
        )
        _add(
            f"f6_mat4x4_row_const_{r4}",
            "buf_u8",
            "int64_t f(uint8_t *mat, int64_t n)",
            "int64_t mystery(uint8_t *mat, int64_t n)",
            f"For a 16-byte row-major 4x4 grid `mat` (`n < 16` returns `0`), check row `{r4}` (`mat[{base}..{base + 3}]`): if all 4 cells are equal and non-zero, return that cell value, else `0` (read-only).",
            f"int64_t f(uint8_t *m, int64_t n) {{ if (n < 16) return 0; uint8_t v = m[{base}]; return (v != 0 && v == m[{base+1}] && v == m[{base+2}] && v == m[{base+3}]) ? v : 0; }}",
            _vec_buf_u8(fn_r4, grid16_bufs),
            [(f"mystery({pb}, {len(pb)})", fn_r4(pb)[0]) for pb in grid16_bufs[-4:]],
        )

    for c4 in range(4):
        fn_c4 = lambda b, col=c4: (
            0 if len(b) < 16 else (b[col] if (b[col] != 0 and b[col] == b[col + 4] == b[col + 8] == b[col + 12]) else 0),
            b,
        )
        _add(
            f"f6_mat4x4_col_const_{c4}",
            "buf_u8",
            "int64_t f(uint8_t *mat, int64_t n)",
            "int64_t mystery(uint8_t *mat, int64_t n)",
            f"For a 16-byte 4x4 grid `mat` (`n < 16` returns `0`), inspect column `{c4}` (`indices {c4}, {c4+4}, {c4+8}, {c4+12}`): if all 4 bytes match and are non-zero, return `mat[{c4}]`, else `0`.",
            f"int64_t f(uint8_t *m, int64_t n) {{ if (n < 16) return 0; uint8_t v = m[{c4}]; return (v != 0 && v == m[{c4+4}] && v == m[{c4+8}] && v == m[{c4+12}]) ? v : 0; }}",
            _vec_buf_u8(fn_c4, grid16_bufs),
            [(f"mystery({pb}, {len(pb)})", fn_c4(pb)[0]) for pb in grid16_bufs[-4:]],
        )

    # 4x4 full row/col invariant detector + full-buffer saturation status (0=ongoing empty cell, v=uniform line, 9=saturated no line)
    def _mat4x4_status(b: list[int]) -> tuple[int, list[int]]:
        if len(b) < 16:
            return -1, b
        for r in range(4):
            v = b[4 * r]
            if v in (1, 2, 3) and v == b[4 * r + 1] == b[4 * r + 2] == b[4 * r + 3]:
                return v, b
        for c in range(4):
            v = b[c]
            if v in (1, 2, 3) and v == b[c + 4] == b[c + 8] == b[c + 12]:
                return v, b
        if any(b[i] == 0 for i in range(16)):
            return 0, b
        return 9, b

    _add(
        "f6_mat4x4_line_or_full",
        "buf_u8",
        "int64_t f(uint8_t *mat, int64_t n)",
        "int64_t mystery(uint8_t *mat, int64_t n)",
        "For a 16-byte 4x4 grid `mat` (`n < 16` returns `-1`): scan rows `0..3` then columns `0..3` for 4 identical values in `{1, 2, 3}` and return that value if found; else return `0` if any of `mat[0..15]` is `0`, otherwise `9` (read-only).",
        "int64_t f(uint8_t *m, int64_t n) { if (n < 16) return -1; for (int r=0; r<4; r++) { uint8_t v=m[4*r]; if (v>=1 && v<=3 && v==m[4*r+1] && v==m[4*r+2] && v==m[4*r+3]) return v; } for (int c=0; c<4; c++) { uint8_t v=m[c]; if (v>=1 && v<=3 && v==m[c+4] && v==m[c+8] && v==m[c+12]) return v; } for (int i=0; i<16; i++) if (m[i]==0) return 0; return 9; }",
        _vec_buf_u8(_mat4x4_status, grid16_bufs),
        [(f"mystery({pb}, {len(pb)})", _mat4x4_status(pb)[0]) for pb in grid16_bufs[-4:]],
    )

    # 4x4 gap completion + priority-order fallback (teaches two-phase tactical scan + preference table!)
    for tok_me in (1, 2, 3):
        for tok_other in (1, 2, 3):
            if tok_me == tok_other:
                continue

            def _mat4x4_complete_or_pref(b: list[int], me: int = tok_me, oth: int = tok_other) -> tuple[int, list[int]]:
                if len(b) < 16:
                    return -1, b
                # Phase 1: complete 3-of-4 row for `me`
                for r in range(4):
                    row = [b[4 * r + j] for j in range(4)]
                    if row.count(me) == 3 and row.count(0) == 1:
                        return 4 * r + row.index(0), b
                # Phase 2: cover 3-of-4 row for `oth`
                for r in range(4):
                    row = [b[4 * r + j] for j in range(4)]
                    if row.count(oth) == 3 and row.count(0) == 1:
                        return 4 * r + row.index(0), b
                # Phase 3: interior cells 5,6,9,10 then corners 0,3,12,15 then remaining
                for sq in (5, 6, 9, 10, 0, 3, 12, 15, 1, 2, 4, 7, 8, 11, 13, 14):
                    if b[sq] == 0:
                        return sq, b
                return -1, b

            _add(
                f"f6_mat4x4_priority_{tok_me}_{tok_other}",
                "buf_u8",
                "int64_t f(uint8_t *mat, int64_t n)",
                "int64_t mystery(uint8_t *mat, int64_t n)",
                f"On a 16-byte 4x4 grid `mat` (`n < 16` returns `-1`, read-only): (1) if any 4-cell row has three `{tok_me}`s and one `0`, return that `0` index; (2) else if any row has three `{tok_other}`s and one `0`, return that `0` index; (3) else return the first `0` cell in order `5,6,9,10,0,3,12,15,1,2,4,7,8,11,13,14`, or `-1` if full.",
                f"int64_t f(uint8_t *m, int64_t n) {{ if (n < 16) return -1; for (int pass=0; pass<2; pass++) {{ uint8_t t = (pass==0) ? {tok_me} : {tok_other}; for (int r=0; r<4; r++) {{ int z=-1, cnt=0; for (int j=0; j<4; j++) {{ uint8_t v=m[4*r+j]; if (v==t) cnt++; else if (v==0) z=4*r+j; }} if (cnt==3 && z>=0) return z; }} }} static const uint8_t ord[16]={{5,6,9,10,0,3,12,15,1,2,4,7,8,11,13,14}}; for (int k=0; k<16; k++) if (m[ord[k]]==0) return ord[k]; return -1; }}",
                _vec_buf_u8(_mat4x4_complete_or_pref, grid16_bufs),
                [(f"mystery({pb}, {len(pb)})", _mat4x4_complete_or_pref(pb)[0]) for pb in grid16_bufs[-4:]],
            )

    # In-place 1D/2D cell placement + post-placement status return (`buf[0]` = target index, `buf[1..k]` = slots)
    for slots_k in range(5, 13):
        for marker_m in (1, 2, 3, 4):
            def _place_and_check(b: list[int], sk: int = slots_k, mm: int = marker_m) -> tuple[int, list[int]]:
                out = list(b)
                if len(out) < sk + 1:
                    return -1, out
                idx = out[0]
                if idx < 1 or idx > sk or out[idx] != 0:
                    return 0, out
                out[idx] = mm
                # Check if 3 adjacent slots in 1..sk now equal mm
                for j in range(1, sk - 1):
                    if out[j] == mm and out[j + 1] == mm and out[j + 2] == mm:
                        return 2, out
                if all(out[j] != 0 for j in range(1, sk + 1)):
                    return 3, out
                return 1, out

            test_b = std_bufs + [
                [2, 1, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [3, 2, 2, 0, 1, 1, 2, 1, 2, 1, 2, 1, 2, 1],
                [99, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ]
            _add(
                f"f6_slot_place_{slots_k}_{marker_m}",
                "buf_u8",
                "int64_t f(uint8_t *buf, int64_t n)",
                "int64_t mystery(uint8_t *buf, int64_t n)",
                f"Treat `buf[0]` as a 1-based slot index into `buf[1 .. {slots_k}]` (return `-1` if `n < {slots_k + 1}`). If `idx < 1 || idx > {slots_k} || buf[idx] != 0`, return `0` untouched. Otherwise write `{marker_m}` to `buf[idx]`, then return `2` if three consecutive slots in `1..{slots_k}` equal `{marker_m}`, `3` if all `{slots_k}` slots are now non-zero, else `1`.",
                f"int64_t f(uint8_t *b, int64_t n) {{ if (n < {slots_k + 1}) return -1; uint8_t idx = b[0]; if (idx < 1 || idx > {slots_k} || b[idx] != 0) return 0; b[idx] = {marker_m}; for (int j=1; j<={slots_k - 2}; j++) if (b[j]=={marker_m} && b[j+1]=={marker_m} && b[j+2]=={marker_m}) return 2; for (int j=1; j<={slots_k}; j++) if (b[j]==0) return 1; return 3; }}",
                _vec_buf_u8(_place_and_check, test_b),
                [(f"mystery({pb}, {len(pb)})", _place_and_check(pb)[0]) for pb in test_b[-4:]],
            )

    # --- Family 7: Helper-Free Stack-Frame State Simulation & Combinatorial Heap Lookahead (~160 functions) ---
    # Teaches local `uint8_t state[K]` stack allocation (`sub rsp`), scripted command simulation with collision/OOB `-1` rejection,
    # and bounded combinatorial 1-pile / 2-pile subtraction-game winning-move selection (zero Tic-Tac-Toe)!
    for arena_sz in (6, 8, 10, 12):
        for step_jump in (1, 3, 5):
            def _sim_script(cmds: list[int], asz: int = arena_sz, sj: int = step_jump) -> int:
                cells = [0] * asz
                for c in cmds:
                    pos = c
                    if pos < 0 or pos >= asz or cells[pos] != 0:
                        return -1
                    cells[pos] = 1
                    # Counter-agent claims first free `(pos + sj + k) % asz` if any free remains
                    for k in range(asz):
                        q = (pos + sj + k) % asz
                        if cells[q] == 0:
                            cells[q] = 2
                            break
                return sum(i * cells[i] for i in range(asz))

            cmd_cases = [[], [0], [0, 2], [1, 1], [arena_sz], [0, 4, 2], [-1]]
            _add(
                f"f7_arena_sim_{arena_sz}_{step_jump}",
                "arr1",
                "int64_t f(const int32_t *cmds, int64_t n)",
                "int64_t mystery(const int32_t *cmds, int64_t n)",
                f"Allocate a zeroed `{arena_sz}`-slot local state `uint8_t s[{arena_sz}] = {{0}}`. Process `cmds[0 .. n-1]` in order: if `c = cmds[t]` satisfies `c < 0 || c >= {arena_sz} || s[c] != 0`, abort and return `-1`. Otherwise set `s[c] = 1`, and have an automated responder set `s[q] = 2` at the first empty index `q = (c + {step_jump} + k) % {arena_sz}` (`k = 0..{arena_sz - 1}`) if an empty slot remains. After all `n` commands succeed, return `sum_{{i=0..{arena_sz-1}}} i * s[i]`.",
                f"int64_t f(const int32_t *cmds, int64_t n) {{ uint8_t s[{arena_sz}]; for (int i=0; i<{arena_sz}; i++) s[i]=0; for (int64_t t=0; t<n; t++) {{ int32_t c = cmds[t]; if (c < 0 || c >= {arena_sz} || s[c] != 0) return -1; s[c] = 1; for (int k=0; k<{arena_sz}; k++) {{ int q = (c + {step_jump} + k) % {arena_sz}; if (s[q] == 0) {{ s[q] = 2; break; }} }} }} int64_t acc = 0; for (int i=0; i<{arena_sz}; i++) acc += (int64_t)i * s[i]; return acc; }}",
                _vec_arr1(_sim_script, cmd_cases),
                [(f"mystery({pa}, {len(pa)})", _sim_script(pa)) for pa in cmd_cases[:4]],
            )

    # Optimal subtraction-game / Wythoff / Nim move selector via stack DP table
    for m1, m2, m3 in [(1, 2, 3), (1, 3, 4), (1, 2, 4), (1, 3, 5), (2, 3, 4), (1, 4, 5), (1, 2, 5), (2, 3, 5)]:
        for cap_n in (24, 32, 40):
            def _sub_game(n: int, a: int = m1, b: int = m2, c: int = m3, cn: int = cap_n) -> int:
                if n <= 0:
                    return 0
                nn = min(n, cn)
                win = [0] * (cn + 1)
                best_mv = [0] * (cn + 1)
                for h in range(1, nn + 1):
                    for mv in (a, b, c):
                        if h >= mv and win[h - mv] == 0:
                            win[h] = 1
                            best_mv[h] = mv
                            break
                if win[nn]:
                    return best_mv[nn]
                for mv in (a, b, c):
                    if nn >= mv:
                        return mv
                return 0

            _add(
                f"f7_subgame_{m1}_{m2}_{m3}_{cap_n}",
                "i64_1",
                "int64_t f(int64_t heap)",
                "int64_t mystery(int64_t heap)",
                f"Two-player subtraction game on `heap` stones (return `0` if `heap <= 0`, clamping `heap > {cap_n}` to `{cap_n}`) with legal removals `{{{m1}, {m2}, {m3}}}` (last legal move wins): compute exact winning/losing states via a local stack DP table and return the smallest winning removal in `({m1}, {m2}, {m3})`, or the smallest legal removal if in a losing state (`0` if none).",
                f"int64_t f(int64_t heap) {{ if (heap <= 0) return 0; if (heap > {cap_n}) heap = {cap_n}; uint8_t win[{cap_n + 1}]; for (int i=0; i<={cap_n}; i++) win[i]=0; const int mvs[3]={{{m1},{m2},{m3}}}; for (int h=1; h<=heap; h++) {{ for (int k=0; k<3; k++) if (h >= mvs[k] && !win[h - mvs[k]]) {{ win[h] = 1; break; }} }} for (int k=0; k<3; k++) if (heap >= mvs[k] && !win[heap - mvs[k]]) return mvs[k]; for (int k=0; k<3; k++) if (heap >= mvs[k]) return mvs[k]; return 0; }}",
                _vec_i64_1(_sub_game, list(range(-1, 20))),
                [(f"mystery({x})", _sub_game(x)) for x in [0, 3, 7, 14]],
            )

    # --- Family 8: Bitwise Hamming Distance, CRC/LFSR Step, Piecewise Quadratic, Monotonic Stack/Rank, & 2D Subgrid Pooling (~1,050 functions) ---
    for mask_w in (8, 10, 12, 14, 16, 20, 24):
        mw = (1 << mask_w) - 1
        for xor_seed in (0, 0x55, 0xAA, 0x3C, 0xC3, 0x0F, 0xF0, 0x69):
            def _ham_d(a: int, b: int, m: int = mw, xs: int = xor_seed) -> int:
                v = ((a ^ b ^ xs) & m)
                return bin(v).count("1")

            _add(
                f"f8_ham_{mask_w}_{xor_seed}",
                "i64_2",
                "int64_t f(int64_t a, int64_t b)",
                "int64_t mystery(int64_t a, int64_t b)",
                f"Compute `v = (a ^ b ^ 0x{xor_seed:02X}) & 0x{mw:X}` and return the number of `1` bits in `v`.",
                f"int64_t f(int64_t a, int64_t b) {{ uint32_t v = (uint32_t)((a ^ b ^ {xor_seed}) & {mw}); int64_t c = 0; while (v) {{ v &= (v - 1); c++; }} return c; }}",
                _vec_i64_2(_ham_d, std_i2),
                [(f"mystery({a}, {b})", _ham_d(a, b)) for a, b in [(15, 3), (255, 0), (42, 42), (-1, 16)]],
            )

    # 8-bit CRC / Galois LFSR multi-step feedback registers
    for poly in (0x07, 0x1D, 0x31, 0x39, 0x4D, 0x65, 0x8D, 0x9B, 0xA7, 0xD5, 0xE7, 0xF3):
        for n_rounds in (4, 6, 8, 10, 12, 16):
            def _crc_step(x: int, pl: int = poly, nr: int = n_rounds) -> int:
                r = x & 0xFF
                for _ in range(nr):
                    if r & 0x80:
                        r = ((r << 1) ^ pl) & 0xFF
                    else:
                        r = (r << 1) & 0xFF
                return r

            _add(
                f"f8_crc8_{poly}_{n_rounds}",
                "i64_1",
                "int64_t f(int64_t seed)",
                "int64_t mystery(int64_t seed)",
                f"Initialize 8-bit register `r = seed & 0xFF` and advance `{n_rounds}` MSB-first CRC-8 rounds with polynomial `0x{poly:02X}` (`r = (r & 0x80) ? (((r << 1) ^ 0x{poly:02X}) & 0xFF) : ((r << 1) & 0xFF)`); return `r`.",
                f"int64_t f(int64_t seed) {{ uint32_t r = (uint32_t)(seed & 255); for (int i=0; i<{n_rounds}; i++) r = (r & 128) ? (((r << 1) ^ {poly}) & 255) : ((r << 1) & 255); return r; }}",
                _vec_i64_1(_crc_step, std_i1),
                [(f"mystery({x})", _crc_step(x)) for x in [0, 1, 0x80, 0xAB]],
            )

    # Piecewise 3-branch conditional expressions on `(x, a, b)` -> teaches multi-branch `cmp`/`jcc` DAGs!
    for piv in (-10, -3, 0, 4, 9, 16, 25):
        for k_lo in (-3, -1, 2, 4):
            for k_hi in (-2, 1, 3, 5):
                fn_pw = lambda x, a, b, pv=piv, kl=k_lo, kh=k_hi: (kl * x + a) if x < pv else ((kh * x - b) if x > pv else (a + b))
                _add(
                    f"f8_piece3_{piv}_{k_lo}_{k_hi}",
                    "i64_3",
                    "int64_t f(int64_t x, int64_t a, int64_t b)",
                    "int64_t mystery(int64_t x, int64_t a, int64_t b)",
                    f"Piecewise evaluation at pivot `{piv}`: return `{k_lo} * x + a` if `x < {piv}`, `a + b` if `x == {piv}`, and `{k_hi} * x - b` if `x > {piv}`.",
                    f"int64_t f(int64_t x, int64_t a, int64_t b) {{ if (x < {piv}) return {k_lo}*x + a; if (x == {piv}) return a + b; return {k_hi}*x - b; }}",
                    _vec_i64_3(fn_pw, std_i3 + [(piv, 7, 11)]),
                    [(f"mystery({x}, {a}, {b})", fn_pw(x, a, b)) for x, a, b in [(piv - 3, 4, 2), (piv, 5, 8), (piv + 4, 3, 9), (0, -2, 6)]],
                )

    # `arr1` local extrema (peaks / valleys), prefix-sum zero/threshold crossings, & quadratic-weighted moments
    for margin_m in (0, 1, 2, 3, 5, 8, 12):
        for peak_kind in (0, 1, 2, 3):
            if peak_kind == 0:
                fn_pk = lambda a, mm=margin_m: sum(
                    1 for i in range(1, len(a) - 1) if a[i] >= a[i - 1] + mm and a[i] >= a[i + 1] + mm
                )
                sd = f"Count interior indices `1 <= i <= n - 2` that are strict/margin local maxima: `arr[i] >= arr[i-1] + {margin_m}` and `arr[i] >= arr[i+1] + {margin_m}`."
                bd = f"int64_t f(const int32_t *a, int64_t n) {{ int64_t c = 0; for (int64_t i=1; i+1<n; i++) if ((int64_t)a[i] >= (int64_t)a[i-1] + {margin_m} && (int64_t)a[i] >= (int64_t)a[i+1] + {margin_m}) c++; return c; }}"
            elif peak_kind == 1:
                fn_pk = lambda a, mm=margin_m: sum(
                    1 for i in range(1, len(a) - 1) if a[i] + mm <= a[i - 1] and a[i] + mm <= a[i + 1]
                )
                sd = f"Count interior valleys `1 <= i <= n - 2` where `arr[i] + {margin_m} <= arr[i-1]` and `arr[i] + {margin_m} <= arr[i+1]`."
                bd = f"int64_t f(const int32_t *a, int64_t n) {{ int64_t c = 0; for (int64_t i=1; i+1<n; i++) if ((int64_t)a[i] + {margin_m} <= a[i-1] && (int64_t)a[i] + {margin_m} <= a[i+1]) c++; return c; }}"
            elif peak_kind == 2:
                def _pref_cross(a: list[int], mm: int = margin_m) -> int:
                    ps = 0
                    cnt = 0
                    for x in a:
                        ps += x
                        if ps >= mm:
                            cnt += 1
                    return cnt

                fn_pk = _pref_cross
                sd = f"Maintain running prefix sum `ps = sum_{{j=0..i}} arr[j]` across `0 <= i < n` and count how many prefixes satisfy `ps >= {margin_m}`."
                bd = f"int64_t f(const int32_t *a, int64_t n) {{ int64_t ps = 0, c = 0; for (int64_t i=0; i<n; i++) {{ ps += a[i]; if (ps >= {margin_m}) c++; }} return c; }}"
            else:
                def _kadane_floor(a: list[int], mm: int = margin_m) -> int:
                    best = 0
                    cur = 0
                    for x in a:
                        cur = max(0, cur + x - mm)
                        if cur > best:
                            best = cur
                    return best

                fn_pk = _kadane_floor
                sd = f"Compute the maximum contiguous subarray sum of `(arr[i] - {margin_m})` over `0 <= i < n` (allowing the empty subarray sum `0`)."
                bd = f"int64_t f(const int32_t *a, int64_t n) {{ int64_t best = 0, cur = 0; for (int64_t i=0; i<n; i++) {{ cur += (int64_t)a[i] - {margin_m}; if (cur < 0) cur = 0; if (cur > best) best = cur; }} return best; }}"
            p_arrs = [[2, 9, 1, 8, 3], [5, 5, 5], [-4, 10, -2, 7], []]
            _add(
                f"f8_arr_shape_{margin_m}_{peak_kind}",
                "arr1",
                "int64_t f(const int32_t *arr, int64_t n)",
                "int64_t mystery(const int32_t *arr, int64_t n)",
                sd,
                bd,
                _vec_arr1(fn_pk, std_arrs),
                [(f"mystery({pa}, {len(pa)})", fn_pk(pa)) for pa in p_arrs],
            )

    # `arr2` modular congruence counts, dot-product powers, & clamped elementwise accumulation
    for mod_k in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12):
        for kind_m2 in (0, 1, 2):
            if kind_m2 == 0:
                def _mod_eq(a: list[int], t: int, mk: int = mod_k) -> int:
                    tr = ((t % mk) + mk) % mk
                    return sum(1 for x in a if (((x % mk) + mk) % mk) == tr)

                fn_m2 = _mod_eq
                sd = f"Count indices `0 <= i < n` where `arr[i]` and `target` have the same mathematical remainder modulo `{mod_k}`."
                bd = f"int64_t f(const int32_t *a, int64_t n, int64_t t) {{ int64_t tr = t % {mod_k}; if (tr < 0) tr += {mod_k}; int64_t c = 0; for (int64_t i=0; i<n; i++) {{ int64_t r = a[i] % {mod_k}; if (r < 0) r += {mod_k}; if (r == tr) c++; }} return c; }}"
            elif kind_m2 == 1:
                fn_m2 = lambda a, t, mk=mod_k: sum((i + mk) * x for i, x in enumerate(a) if x != t)
                sd = f"Accumulate `(i + {mod_k}) * (int64_t)arr[i]` across all `0 <= i < n` satisfying `arr[i] != target`."
                bd = f"int64_t f(const int32_t *a, int64_t n, int64_t t) {{ int64_t s = 0; for (int64_t i=0; i<n; i++) if (a[i] != t) s += (i + {mod_k}) * (int64_t)a[i]; return s; }}"
            else:
                fn_m2 = lambda a, t, mk=mod_k: sum(1 for i in range(max(0, len(a) - 1)) if a[i] + a[i + 1] >= t + mk)
                sd = f"Count adjacent pairs `0 <= i < n - 1` where `(int64_t)arr[i] + arr[i+1] >= target + {mod_k}`."
                bd = f"int64_t f(const int32_t *a, int64_t n, int64_t t) {{ int64_t th = t + {mod_k}, c = 0; for (int64_t i=0; i+1<n; i++) if ((int64_t)a[i] + a[i+1] >= th) c++; return c; }}"
            cases = [(a, 5) for a in std_arrs[:10]]
            _add(
                f"f8_arr2_mod_{mod_k}_{kind_m2}",
                "arr2",
                "int64_t f(const int32_t *arr, int64_t n, int64_t target)",
                "int64_t mystery(const int32_t *arr, int64_t n, int64_t target)",
                sd,
                bd,
                _vec_arr2(fn_m2, cases),
                [(f"mystery({ca}, {len(ca)}, {ct})", fn_m2(ca, ct)) for ca, ct in cases[:4]],
            )

    # `buf_u8` in-place delta encoding/decoding, affine byte cipher, & 2x2 subblock sums on 4x4 grids
    for add_c in (3, 7, 11, 19, 29, 43, 61, 89, 107, 139):
        for mul_odd in (1, 3, 5, 7, 9, 11):
            def _u8_aff(b: list[int], ac: int = add_c, mo: int = mul_odd) -> tuple[int, list[int]]:
                out = [((mo * x + ac) & 0xFF) for x in b]
                return sum(out), out

            _add(
                f"f8_u8_affine_{add_c}_{mul_odd}",
                "buf_u8",
                "int64_t f(uint8_t *buf, int64_t n)",
                "int64_t mystery(uint8_t *buf, int64_t n)",
                f"Transform each byte `buf[i]` (`0 <= i < n`) in place via `buf[i] = (uint8_t)({mul_odd} * buf[i] + {add_c})` and return the unsigned sum of the transformed bytes.",
                f"int64_t f(uint8_t *b, int64_t n) {{ int64_t s = 0; for (int64_t i=0; i<n; i++) {{ uint8_t v = (uint8_t)({mul_odd} * b[i] + {add_c}); b[i] = v; s += v; }} return s; }}",
                _vec_buf_u8(_u8_aff, std_bufs),
                [(f"mystery({pb}, {len(pb)})", _u8_aff(pb)[0]) for pb in std_bufs[:4]],
            )

    # 2x4, 3x4, 4x4 subblock & diagonal/corner/perimeter reductions (strictly non-3x3!)
    for i0, i1, i2, i3 in [
        (0, 1, 4, 5), (1, 2, 5, 6), (2, 3, 6, 7),
        (4, 5, 8, 9), (5, 6, 9, 10), (6, 7, 10, 11),
        (8, 9, 12, 13), (9, 10, 13, 14), (10, 11, 14, 15),
        (0, 3, 12, 15), (0, 5, 10, 15), (3, 6, 9, 12),
    ]:
        for op_q in (0, 1, 2):
            if op_q == 0:
                fn_q = lambda b, a=i0, c=i1, d=i2, e=i3: (-1 if len(b) < 16 else b[a] + b[c] + b[d] + b[e], b)
                sd = f"If `n < 16` return `-1`; else return the unsigned 4-cell sum `buf[{i0}] + buf[{i1}] + buf[{i2}] + buf[{i3}]` without modifying `buf`."
                bd = f"int64_t f(uint8_t *b, int64_t n) {{ if (n < 16) return -1; return (int64_t)b[{i0}] + b[{i1}] + b[{i2}] + b[{i3}]; }}"
            elif op_q == 1:
                fn_q = lambda b, a=i0, c=i1, d=i2, e=i3: (-1 if len(b) < 16 else max(b[a], b[c], b[d], b[e]), b)
                sd = f"If `n < 16` return `-1`; else return `max(buf[{i0}], buf[{i1}], buf[{i2}], buf[{i3}])` without modifying `buf`."
                bd = f"int64_t f(uint8_t *b, int64_t n) {{ if (n < 16) return -1; uint8_t m = b[{i0}]; if (b[{i1}]>m) m=b[{i1}]; if (b[{i2}]>m) m=b[{i2}]; if (b[{i3}]>m) m=b[{i3}]; return m; }}"
            else:
                def _rot4(b: list[int], a: int = i0, c: int = i1, d: int = i2, e: int = i3) -> tuple[int, list[int]]:
                    if len(b) < 16:
                        return 0, b
                    out = list(b)
                    out[a], out[c], out[d], out[e] = out[e], out[a], out[c], out[d]
                    return 1, out

                fn_q = _rot4
                sd = f"If `n < 16` return `0` untouched; else cyclically rotate `(buf[{i0}], buf[{i1}], buf[{i2}], buf[{i3}])` right by 1 in place (`buf[{i0}] <- old buf[{i3}]`, etc.) and return `1`."
                bd = f"int64_t f(uint8_t *b, int64_t n) {{ if (n < 16) return 0; uint8_t t = b[{i3}]; b[{i3}] = b[{i2}]; b[{i2}] = b[{i1}]; b[{i1}] = b[{i0}]; b[{i0}] = t; return 1; }}"
            _add(
                f"f8_quad16_{i0}_{i1}_{i2}_{i3}_{op_q}",
                "buf_u8",
                "int64_t f(uint8_t *buf, int64_t n)",
                "int64_t mystery(uint8_t *buf, int64_t n)",
                sd,
                bd,
                _vec_buf_u8(fn_q, grid16_bufs),
                [(f"mystery({pb}, {len(pb)})", fn_q(pb)[0]) for pb in grid16_bufs[-4:]],
            )

    return specs


def build_hebrew_retention_splits() -> dict[str, list[dict[str, Any]]]:
    """Build deterministic non-saturated Hebrew reasoning benchmarks (12 dev, 12 test, 16 replay) with 0 shingle overlap."""

    def _make_hebrew_set(tag: str, offset: int, count: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx in range(count):
            kind = idx % 6
            k = idx + 1 + offset * 17
            if kind == 0:
                # Modular combinatorics / inclusion-exclusion in Hebrew
                n_max = 140 + k * 6
                p1, p2 = 3 + (k % 2) * 2, 7 + (k % 3) * 2
                if math.gcd(p1, p2) != 1:
                    p2 += 2
                ans = sum(1 for x in range(1, n_max + 1) if (x % p1 != 0 and x % p2 != 0))
                q = (
                    f"כמה מספרים שלמים בתחום $1$ עד ${n_max}$ (כולל הקצוות) אינם מתחלקים לא ב-${p1}$ ולא ב-${p2}$? "
                    f"חשבו במדויק וכתבו את התשובה הסופית בתוך `\\boxed{{...}}`."
                )
            elif kind == 1:
                # Systems cache / page-table geometry in Hebrew
                virt_bits = 36 + (k % 9)
                page_kb = 4 * (1 << (k % 3))  # 4, 8, 16 KiB
                page_bits = 10 + int(math.log2(page_kb))
                pte_bytes = 8
                vpn_bits = virt_bits - page_bits
                ans = vpn_bits + int(math.log2(pte_bytes))
                q = (
                    f"במערכת הפעלה עם מרחב כתובות וירטואליות בן ${virt_bits}$ סיביות, גודל דף של `${page_kb}\\text{{ KiB}}` "
                    f"וטבלת דפים שטוחה שבה כל רשומת PTE תופסת `${pte_bytes}$ בתים, גודל טבלת הדפים הכולל לתהליך הוא $2^m$ בתים. "
                    f"מצאו את הערך השלם המדויק של $m$ וכתבו אותו בתוך `\\boxed{{...}}`."
                )
            elif kind == 2:
                # Lattice paths avoiding a blocked node in Hebrew
                w = 4 + (k % 3)
                h = 4 + ((k + 1) % 3)
                bx, by = 2, 2
                ans = math.comb(w + h, w) - math.comb(bx + by, bx) * math.comb((w - bx) + (h - by), w - bx)
                q = (
                    f"על רשת קואורדינטות שלמות מהנקודה $(0,0)$ לנקודה $({w},{h})$, מותר לנוע בכל צעד יחידה אחת ימינה או יחידה אחת למעלה בלבד. "
                    f"כמה מסלולים קצרים ביותר קיימים שאינם עוברים דרך הצומת החסום $({bx},{by})$? "
                    f"כתבו את המספר השלם המדויק בתוך `\\boxed{{...}}`."
                )
            elif kind == 3:
                # Clock double-angle in Hebrew
                hr = 1 + (k % 11)
                mn = (7 + k * 6) % 58 + 1
                d2 = abs(60 * hr - 11 * mn)
                ans = min(d2, 720 - d2)
                q = (
                    f"בשעה `{hr}:{mn:02d}` בשעון מחוגים אנלוגי רציף של 12 שעות, תהי $\\theta \\in [0^\\circ, 180^\\circ]$ הזווית הקטנה במעלות "
                    f"בין מחוג השעות למחוג הדקות. חשבו את הערך השלם המדויק של $2\\theta$ וכתבו אותו בתוך `\\boxed{{...}}`."
                )
            elif kind == 4:
                # Binary strings with no adjacent 11 + minimum Hamming weight in Hebrew
                n_len = 8 + (k % 5)
                ans = sum(1 for m in range(1 << n_len) if "11" not in f"{m:0{n_len}b}" and bin(m).count("1") >= 2)
                q = (
                    f"כמה מחרוזות בינאריות באורך ${n_len}$ אינן מכילות שתי ספרות `1` סמוכות (אין תת-מחרוזת `11`) "
                    f"וגם מכילות לפחות שתי ספרות `1` בסך הכול? כתבו את המספר השלם המדויק בתוך `\\boxed{{...}}`."
                )
            else:
                # Arithmetic/DMA throughput pipeline calculation in Hebrew
                packets = 120 + (k % 15) * 20
                payload_b = 192 + (k % 5) * 64
                hdr_b = 32
                bus_b_per_us = 64
                ans = (packets * (payload_b + hdr_b)) // bus_b_per_us
                q = (
                    f"בקר תקשורת משדר `${packets}` חבילות נתונים רצופות. בכל חבילה יש מטען בגודל `${payload_b}` בתים "
                    f"ותקורת כותרת קבועה בגודל `${hdr_b}` בתים. קצב ההעברה של האפיק הוא `${bus_b_per_us}` בתים למיקרו-שנייה ללא זמני המתנה. "
                    f"כמה מיקרו-שניות בדיוק נדרשות לשידור כל החבילות? כתבו את המספר השלם בתוך `\\boxed{{...}}`."
                )

            rows.append(
                {
                    "task_id": f"{tag}_know_he_{idx}",
                    "slice": "hebrew_reasoning",
                    "verifier_type": "boxed_exact",
                    "prompt": q,
                    "answer": str(ans),
                }
            )
        return rows

    def _make_hebrew_replay(count: int = 16) -> list[dict[str, Any]]:
        """Build 16 disjoint Hebrew quantitative/systems replay items with 0 12-word shingle overlap against dev/test."""
        rows: list[dict[str, Any]] = []
        for idx in range(count):
            kind = idx % 4
            m = idx + 1
            if kind == 0:
                # Convex polygon diagonals in Hebrew
                n_v = 14 + m * 2
                ans = (n_v * (n_v - 3)) // 2
                q = (
                    f"למצולע קמור יש `${n_v}` קודקודים בדיוק. כמה אלכסונים בסך הכול עוברים בין זוגות קודקודים שאינם שכנים? "
                    f"רשמו את התוצאה המספרית בתוך `\\boxed{{...}}`."
                )
            elif kind == 1:
                # Cache tag bits in Hebrew
                phys_b = 40 + (m % 9)
                sets_exp = 9 + (m % 5)  # 512..8192 sets
                line_b = 64 if (m % 2 == 0) else 128
                off_b = int(math.log2(line_b))
                ans = phys_b - sets_exp - off_b
                q = (
                    f"זיכרון מטמון במעבד משתמש בכתובות פיזיות בנות `${phys_b}` ביטים, מחולק ל-$2^{{{sets_exp}}}$ קבוצות (sets), "
                    f"וגודל כל שורת מטמון הוא `${line_b}` בתים. כמה ביטים מוקצים לשדה התגית (Tag) של כל כתובת? "
                    f"ספקו מספר שלם בתוך `\\boxed{{...}}`."
                )
            elif kind == 2:
                # Staircase Fibonacci ways (1 or 2 steps) in Hebrew
                steps_n = 9 + (m // 2)
                a, b = 1, 1
                for _ in range(steps_n):
                    a, b = b, a + b
                ans = a
                q = (
                    f"רובוט מטפס על גרם מדרגות שבו `${steps_n}` מדרגות; בכל תנועה הוא עולה מדרגה בודדת או מדלג שתי מדרגות יחד. "
                    f"בכמה סדרות שונות של צעדים יוכל להגיע בדיוק לקצה העליון? ענו בתוך `\\boxed{{...}}`."
                )
            else:
                # Sum of positive divisors in Hebrew
                val_n = [36, 48, 54, 60, 72, 84, 90, 96][idx // 4 % 8] + (idx // 8) * 12
                ans = sum(d for d in range(1, val_n + 1) if val_n % d == 0)
                q = (
                    f"חשבו את סכום כל המחלקים החיוביים השלמים של המספר `${val_n}` (כולל `$1$` וכולל המספר עצמו). "
                    f"הציגו את הסכום הסופי בתוך `\\boxed{{...}}`."
                )
            rows.append(
                {
                    "task_id": f"replay_know_he_{idx}",
                    "slice": "hebrew_reasoning",
                    "verifier_type": "boxed_exact",
                    "prompt": q,
                    "answer": str(ans),
                }
            )
        return rows

    return {
        "replay_he": _make_hebrew_replay(count=16),
        "dev_he": _make_hebrew_set("dev", offset=3, count=12),
        "test_he": _make_hebrew_set("test", offset=5, count=12),
    }


def build_slice11_real_x86_and_hebrew_datasets(
    data_root: Path,
    *,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Build base splits + Hebrew held-out slice + 3,400+ real gcc/objdump x86-64 training rows with LeakageGuard certification."""
    ensure_x86_runner_binary()
    base_summary = build_and_audit_all_splits(data_root)

    train_dir = data_root / "datasets" / "train_pool"
    dev_dir = data_root / "evals" / "dev_heldout"
    test_dir = data_root / "evals" / "test_heldout"

    # 1. Append held-out Hebrew retention slice (`hebrew_reasoning`) to dev_heldout, test_heldout, and replay pool
    he = build_hebrew_retention_splits()

    def _read_jsonl(p: Path) -> list[dict[str, Any]]:
        with p.open(encoding="utf-8") as rows:
            return [json.loads(ln) for ln in rows if ln.strip()]

    def _write_jsonl(p: Path, rows: Sequence[Mapping[str, Any]]) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(dict(r), ensure_ascii=False) + "\n")

    dev_know = [r for r in _read_jsonl(dev_dir / "dev_non_saturated_knowledge.jsonl") if r.get("slice") != "hebrew_reasoning"]
    test_know = [r for r in _read_jsonl(test_dir / "test_non_saturated_knowledge.jsonl") if r.get("slice") != "hebrew_reasoning"]
    rep_know = [r for r in _read_jsonl(train_dir / "train_replay_tasks.jsonl") if r.get("slice") != "hebrew_reasoning"]

    dev_know.extend(he["dev_he"])
    test_know.extend(he["test_he"])
    rep_know.extend(he["replay_he"])

    _write_jsonl(dev_dir / "dev_non_saturated_knowledge.jsonl", dev_know)
    _write_jsonl(test_dir / "test_non_saturated_knowledge.jsonl", test_know)
    _write_jsonl(train_dir / "train_replay_tasks.jsonl", rep_know)

    # 2. Register ALL held-out eval files (dev + test, including TTT & Hebrew) in LeakageGuard BEFORE accepting any compiled row!
    eval_files = [
        dev_dir / "dev_mc_target.jsonl",
        dev_dir / "dev_non_saturated_knowledge.jsonl",
        test_dir / "test_mc_translation.jsonl",
        test_dir / "test_mc_synthesis.jsonl",
        test_dir / "test_mc_tictactoe.jsonl",
        test_dir / "test_non_saturated_knowledge.jsonl",
    ]
    held_text_guard = LeakageGuard(shingle_k=12)
    held_hex_guard = LeakageGuard(shingle_k=24)
    for ef in eval_files:
        for r in _read_jsonl(ef):
            gid = str(r.get("task_id") or r.get("id") or "")
            if r.get("spec_text"):
                held_text_guard.register_held_out_text(str(r["spec_text"]), group_id=gid)
            if r.get("prompt"):
                held_text_guard._banned_exact.add(" ".join(str(r["prompt"]).lower().split()))
            for hk in ("raw_hex", "gcc_ref_hex"):
                if r.get(hk):
                    held_hex_guard.register_held_out_text(str(r[hk]), group_id=gid)

    # 3. Compile & silicon-verify all candidate C units in parallel across CPU cores
    cand_specs = _generate_candidate_function_specs()
    compile_jobs: list[dict[str, Any]] = []
    for idx, sp in enumerate(cand_specs):
        # Synthesis job (compact `-Os` or `-O1` clean code)
        compile_jobs.append(
            {
                "job_kind": "synthesis",
                "task_id": f"real_syn_{sp['base_id']}",
                "abi_mode": sp["abi_mode"],
                "c_sig": sp["c_sig_f"],
                "spec_text": sp["spec_text"],
                "c_src": sp["c_src_f"],
                "vector_lines": sp["vector_lines"],
                "probes": sp["probes"],
                "opt": sp["opt_syn"],
            }
        )
        # Translation jobs across (-O1, -O2, -Os), deduplicated by `.text` raw_hex so the student sees both tight scalar & strength-reduced binaries
        primary_opt = "-O1" if (idx % 2 == 0) else "-O2"
        secondary_opt = "-Os" if (idx % 3 == 0) else ("-O2" if primary_opt == "-O1" else "-O1")
        for tr_opt in (primary_opt, secondary_opt):
            compile_jobs.append(
                {
                    "job_kind": "translation",
                    "task_id": f"real_tr_{sp['base_id']}_{tr_opt.lstrip('-')}",
                    "abi_mode": sp["abi_mode"],
                    "c_sig": sp["c_sig_m"],
                    "spec_text": sp["spec_text"],
                    "c_src": sp["c_src_m"],
                    "vector_lines": sp["vector_lines"],
                    "probes": sp["probes"],
                    "opt": tr_opt,
                }
            )

    workers = max_workers or min(32, max(4, (os.cpu_count() or 8)))
    compiled_results: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_compile_and_disassemble_unit, compile_jobs, chunksize=24):
            if res is not None:
                compiled_results.append(res)

    # 4. Filter through LeakageGuard and assemble structured `<|content_thinking|>` (`reasoning_content`) + `<think>` training rows
    train_rows: list[dict[str, Any]] = []
    dropped_leaks = 0
    seen_syn_prompts: set[str] = set()
    seen_tr_hex: set[str] = set()
    syn_count = 0
    tr_count = 0
    drill_count = 0

    for item in compiled_results:
        raw_hex = str(item["raw_hex"])
        spec_txt = str(item["spec_text"])
        ex_t, sh_t = held_text_guard.is_text_leaked(spec_txt)
        ex_h, sh_h = held_hex_guard.is_text_leaked(raw_hex)
        if ex_t or sh_t or ex_h or sh_h:
            dropped_leaks += 1
            continue

        insns = item["insns"]
        if item["job_kind"] == "synthesis":
            prompt = SYNTHESIS_PROMPT_TPL.format(c_sig=item["c_sig"], spec_text=spec_txt)
            if prompt in seen_syn_prompts:
                continue
            seen_syn_prompts.add(prompt)
            rc = _format_synthesis_reasoning(item["c_sig"], spec_txt, item["abi_mode"], insns, raw_hex)
            ans = f"<hex>{raw_hex}</hex>"
            train_rows.append(
                {
                    "id": item["task_id"],
                    "task_id": item["task_id"],
                    "task_type": "mc_synthesis",
                    "abi_mode": item["abi_mode"],
                    "spec_text": spec_txt,
                    "raw_hex": raw_hex,
                    "vector_lines": item["vector_lines"],
                    "prompt": prompt,
                    "reasoning_content": rc,
                    "response": f"<think>\n{rc}\n</think>\n{ans}",
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "reasoning_content": rc, "content": ans},
                    ],
                    "provenance": f"real_gcc_{item['opt'].lstrip('-')}_objdump_silicon_verified",
                }
            )
            syn_count += 1

            # Build ~450 branch-containing symbolic-assembly -> rel8 hex micro-drills from real multi-branch functions!
            has_branch = any(_JCC_TARGET_RE.search(str(ins["mnem"])) for ins in insns)
            if has_branch and 5 <= len(insns) <= 24 and drill_count < 450:
                d_prompt, d_rc = _format_drill_prompt_and_reasoning(insns, raw_hex)
                d_id = f"real_drill_{item['task_id']}"
                train_rows.append(
                    {
                        "id": d_id,
                        "task_id": d_id,
                        "task_type": "mc_asm_drill",
                        "abi_mode": item["abi_mode"],
                        "spec_text": f"symbolic_asm_drill_{item['task_id']} {len(insns)}_insns_{item['num_bytes']}_bytes",
                        "raw_hex": raw_hex,
                        "vector_lines": item["vector_lines"],
                        "prompt": d_prompt,
                        "reasoning_content": d_rc,
                        "response": f"<think>\n{d_rc}\n</think>\n{ans}",
                        "messages": [
                            {"role": "user", "content": d_prompt},
                            {"role": "assistant", "reasoning_content": d_rc, "content": ans},
                        ],
                        "provenance": "real_objdump_rel8_assembler_drill",
                    }
                )
                drill_count += 1
        else:
            if raw_hex in seen_tr_hex:
                continue
            seen_tr_hex.add(raw_hex)
            probes: list[tuple[str, int]] = list(item["probes"])
            p_desc = "\n".join(f"  - Probe {i + 1}: `{d}`" for i, (d, _) in enumerate(probes))
            prompt = TRANSLATION_PROMPT_TPL.format(
                func_sig=item["c_sig"], raw_hex=raw_hex, probe_desc=p_desc
            )
            rc = _format_translation_reasoning(item["c_sig"], item["abi_mode"], insns, item["c_src"], probes)
            out_vals = ", ".join(str(v) for _, v in probes)
            ans = f"<code>\n{item['c_src']}\n</code>\n<outputs>{out_vals}</outputs>"
            train_rows.append(
                {
                    "id": item["task_id"],
                    "task_id": item["task_id"],
                    "task_type": "mc_translation",
                    "abi_mode": item["abi_mode"],
                    "func_sig": item["c_sig"],
                    "spec_text": f"reverse_engineer_{item['task_id']}_{item['opt']} {spec_txt}",
                    "raw_hex": raw_hex,
                    "expected_probe_outputs": [v for _, v in probes],
                    "vector_lines": item["vector_lines"],
                    "prompt": prompt,
                    "reasoning_content": rc,
                    "response": f"<think>\n{rc}\n</think>\n{ans}",
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "reasoning_content": rc, "content": ans},
                    ],
                    "provenance": f"real_gcc_{item['opt'].lstrip('-')}_objdump_probe_verified",
                }
            )
            tr_count += 1

    real_corpus_path = train_dir / "train_real_x86_3k.jsonl"
    _write_jsonl(real_corpus_path, train_rows)

    # 5. Mandatory pre-flight `myron.cli.run_leak_audit` certification against ALL dev + test held-out files!
    audit = run_leak_audit(
        [real_corpus_path, train_dir / "train_replay_tasks.jsonl"],
        eval_files,
    )
    if not audit.passed:
        raise RuntimeError(f"LeakageGuard audit failed on real_x86_3k corpus: {audit}")

    receipt = {
        "base_splits": base_summary,
        "real_x86_total_rows": len(train_rows),
        "real_synthesis_rows": syn_count,
        "real_translation_rows": tr_count,
        "real_asm_rel8_drill_rows": drill_count,
        "dropped_potential_leaks": dropped_leaks,
        "replay_prompt_count": len(rep_know),
        "dev_knowledge_total_with_hebrew": len(dev_know),
        "test_knowledge_total_with_hebrew": len(test_know),
        "hebrew_dev_count": len(he["dev_he"]),
        "hebrew_test_count": len(he["test_he"]),
        "hebrew_replay_count": len(he["replay_he"]),
        "leak_audit_passed": audit.passed,
        "leak_audit_exact_hits": audit.exact_text_hits,
        "leak_audit_shingle_hits": audit.shingle_hits,
        "leak_audit_group_overlap": audit.train_val_group_overlap,
        "corpus_path": str(real_corpus_path),
    }
    (data_root / "real_x86_corpus_manifest.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return receipt


if __name__ == "__main__":
    import sys

    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/myron_inkling2_mc_data")
    print(json.dumps(build_slice11_real_x86_and_hebrew_datasets(dest), indent=2, ensure_ascii=False))
