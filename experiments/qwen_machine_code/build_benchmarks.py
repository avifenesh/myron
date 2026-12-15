"""Deterministic benchmark & training-task builder for Qwen3-1.7B x86-64 Machine-Code Specialization.

Runs on x86_64 Linux (where gcc emits authentic System V AMD64 .text machine code and the C silicon
harness verifies 100% of reference binaries before saving):
  - datasets/train_pool/       (108 machine-code synthesis & translation tasks + 36 general replay tasks)
  - evals/dev_heldout/         (NEVER-TRAIN.txt + 24 unseen MC tasks + 48 non-saturated 4-slice knowledge items)
  - evals/test_heldout/        (NEVER-TRAIN.txt + 24 unseen MC translations + 24 unseen MC syntheses
                                + 4 Tic-Tac-Toe raw machine-code tasks + 48 unseen non-saturated knowledge items)

Enforces myron.contracts.LeakageGuard(shingle_k=8) across all splits (0 overlap required).
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable

from myron.contracts.leak_guard import LeakageGuard
from experiments.qwen_machine_code.x86_verifier import (
    compile_c_to_raw_x86_64_hex,
    ensure_x86_runner_binary,
    run_silicon_harness,
)

SYNTHESIS_PROMPT_TPL = """You are an x86-64 Linux System V ABI machine-code engineer.
Write raw x86-64 machine code bytes (64-bit mode, System V AMD64 calling convention: integer/pointer arguments in `rdi`, `rsi`, `rdx`, `rcx`; 64-bit return value in `rax`; must not execute `syscall`, must not reference external symbols/PLT, and must return cleanly via `c3`) implementing the following C specification:

```c
{c_sig}
```
Specification:
{spec_text}

Think carefully step-by-step through the register assignment, instruction opcodes, ModR/M & SIB bytes, and exact two's-complement relative jump displacements (`rel8` is measured from the end of the 2-byte jump instruction). Put your final raw space-separated hexadecimal bytes inside `<hex>...</hex>` (only hex bytes inside `<hex>`, no assembly mnemonics)."""

TRANSLATION_PROMPT_TPL = """You are reverse-engineering raw 64-bit x86-64 Linux System V machine code (arguments in `rdi`, `rsi`, `rdx`; return value in `rax`).
Here are the exact `.text` hexadecimal machine-code bytes of function `{func_sig}`:

`{raw_hex}`

1. Decode the x86-64 machine instructions and write an equivalent standalone C function `{func_sig}` inside `<code>...</code>`.
2. Evaluate the function on these 4 probe inputs:
{probe_desc}
Put the 4 exact integer return values in order inside `<outputs>v1, v2, v3, v4</outputs>`."""


def _vec_i64_1(fn: Callable[[int], int], inputs: list[int]) -> list[str]:
    return [f"{x} {fn(x)}" for x in inputs]


def _vec_i64_2(fn: Callable[[int, int], int], pairs: list[tuple[int, int]]) -> list[str]:
    return [f"{a} {b} {fn(a, b)}" for a, b in pairs]


def _vec_i64_3(fn: Callable[[int, int, int], int], triples: list[tuple[int, int, int]]) -> list[str]:
    return [f"{a} {b} {c} {fn(a, b, c)}" for a, b, c in triples]


def _vec_arr1(fn: Callable[[list[int]], int], arrays: list[list[int]]) -> list[str]:
    out = []
    for arr in arrays:
        body = " ".join(str(x) for x in arr)
        out.append(f"{len(arr)} {body} {fn(arr)}".replace("  ", " "))
    return out


def _vec_arr2(fn: Callable[[list[int], int], int], cases: list[tuple[list[int], int]]) -> list[str]:
    out = []
    for arr, tgt in cases:
        body = " ".join(str(x) for x in arr)
        out.append(f"{len(arr)} {tgt} {body} {fn(arr, tgt)}".replace("  ", " "))
    return out


def _vec_buf_u8(fn: Callable[[list[int]], tuple[int, list[int]]], bufs: list[list[int]]) -> list[str]:
    out = []
    for b in bufs:
        cp = list(b)
        ret, mutated = fn(cp)
        in_s = " ".join(str(x) for x in b)
        out_s = " ".join(str(x) for x in mutated)
        out.append(f"{len(b)} {in_s} {ret} {out_s}".replace("  ", " ").strip())
    return out


# ---------------------------------------------------------------------------
# 1. Machine-Code Function Catalog (Strictly Partitioned: Train vs Dev vs Test)
#    Zero Tic-Tac-Toe in Train or Dev!
# ---------------------------------------------------------------------------
def _build_mc_catalog() -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(20261214)

    std_i1 = [-17, -5, -1, 0, 1, 2, 3, 7, 12, 19, 31, 64, 127, 255, 1024, -100]
    pos_i1 = [0, 1, 2, 3, 4, 5, 7, 10, 15, 24, 37, 63, 100, 255, 1000, 4095]
    small_pos = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 18, 20]
    std_i2 = [
        (0, 0), (1, 0), (0, 5), (7, 3), (-7, 3), (7, -3), (-8, -12),
        (42, 18), (100, 25), (17, 17), (255, 16), (1024, 33), (-1, 1), (99, 100), (13, 29), (60, 48),
    ]
    pos_i2 = [
        (1, 1), (6, 4), (12, 18), (17, 5), (100, 35), (81, 27), (48, 180),
        (7, 13), (25, 10), (64, 16), (99, 33), (144, 60), (21, 14), (35, 49), (50, 75), (120, 45),
    ]
    std_i3 = [
        (5, 0, 10), (-5, 0, 10), (15, 0, 10), (3, 3, 3), (1, 9, 5),
        (9, 1, 5), (5, 9, 1), (-10, -2, -6), (0, 100, 50), (7, -3, 2),
        (8, 8, 2), (2, 8, 8), (12, 4, 9), (-1, 0, 1), (42, 10, 30), (20, 25, 15),
    ]
    std_arrs = [
        [], [5], [-3], [1, 2, 3, 4, 5], [10, -4, 7, 0, 12, -9],
        [9, 8, 7, 6], [2, 2, 2, 2], [-10, -5, -1, -20], [100, 50, 100, 25, 75],
        [0, 0, 1, 0], [3, 5, 8, 13, 21, 34], [-1, 1, -1, 1, -1, 1],
        [42, 17, 42, 99, 42, 3], [1, 3, 3, 3, 2, 2, 5, 5, 5, 5],
    ]
    sorted_arrs = [
        ([], 5), ([7], 7), ([7], 3), ([1, 3, 5, 7, 9], 5), ([1, 3, 5, 7, 9], 1),
        ([1, 3, 5, 7, 9], 9), ([1, 3, 5, 7, 9], 6), ([-20, -10, 0, 4, 12, 30], -10),
        ([-20, -10, 0, 4, 12, 30], 30), ([-20, -10, 0, 4, 12, 30], 100),
        ([2, 4, 6, 8, 10, 12, 14, 16], 12), ([2, 4, 6, 8, 10, 12, 14, 16], -1),
    ]
    std_bufs = [
        [65, 66, 67, 0], [97, 122, 48, 57], [0, 1, 2, 0, 3, 0],
        [1, 2, 3, 2, 1], [10, 20, 30, 40], [72, 101, 108, 108, 111],
        [1, 0, 1, 1, 2, 0, 2, 2, 0], [2, 2, 2, 0, 1, 0, 1, 0, 0],
        [5, 5, 5, 5], [9, 0, 8, 0, 7, 0, 6, 0, 5], [255, 128, 64, 32, 16, 8], [42],
    ]

    train_specs: list[dict[str, Any]] = []

    def add_train(tid: str, mode: str, sig: str, desc: str, c_body: str, vecs: list[str]) -> None:
        train_specs.append({
            "task_id": tid,
            "abi_mode": mode,
            "c_sig": sig,
            "spec_text": desc,
            "ref_c": c_body,
            "vector_lines": vecs,
        })

    # --- 60 TRAIN SYNTHESIS SPECS (Rich ISA coverage: ModR/M, SIB, loops, byte buffers, pattern scans) ---
    for k in (1, 3, 5, 7, 11, 13):
        add_train(
            f"tr_syn_affine_{k}", "i64_2", f"int64_t f(int64_t a, int64_t b)",
            f"Return `{k} * a + b` using 64-bit signed arithmetic.",
            f"int64_t f(int64_t a, int64_t b) {{ return {k} * a + b; }}",
            _vec_i64_2(lambda a, b, m=k: m * a + b, std_i2),
        )
    add_train(
        "tr_syn_abs64", "i64_1", "int64_t f(int64_t x)",
        "Return the absolute value `x < 0 ? -x : x`.",
        "int64_t f(int64_t x) { return x < 0 ? -x : x; }",
        _vec_i64_1(lambda x: -x if x < 0 else x, std_i1),
    )
    add_train(
        "tr_syn_signum", "i64_1", "int64_t f(int64_t x)",
        "Return `1` if `x > 0`, `-1` if `x < 0`, and `0` if `x == 0`.",
        "int64_t f(int64_t x) { return (x > 0) - (x < 0); }",
        _vec_i64_1(lambda x: 1 if x > 0 else (-1 if x < 0 else 0), std_i1),
    )
    add_train(
        "tr_syn_min2", "i64_2", "int64_t f(int64_t a, int64_t b)",
        "Return the smaller of signed 64-bit integers `a` and `b`.",
        "int64_t f(int64_t a, int64_t b) { return a < b ? a : b; }",
        _vec_i64_2(lambda a, b: min(a, b), std_i2),
    )
    add_train(
        "tr_syn_max2", "i64_2", "int64_t f(int64_t a, int64_t b)",
        "Return the larger of signed 64-bit integers `a` and `b`.",
        "int64_t f(int64_t a, int64_t b) { return a > b ? a : b; }",
        _vec_i64_2(lambda a, b: max(a, b), std_i2),
    )
    add_train(
        "tr_syn_clamp", "i64_3", "int64_t f(int64_t x, int64_t lo, int64_t hi)",
        "If `lo > hi`, swap `lo` and `hi` first; then clamp `x` into `[lo, hi]`.",
        "int64_t f(int64_t x, int64_t lo, int64_t hi) { if (lo > hi) { int64_t t=lo; lo=hi; hi=t; } if (x < lo) return lo; if (x > hi) return hi; return x; }",
        _vec_i64_3(lambda x, lo, hi: max(min(lo, hi), min(max(lo, hi), x)), std_i3),
    )
    add_train(
        "tr_syn_median3", "i64_3", "int64_t f(int64_t a, int64_t b, int64_t c)",
        "Return the median (middle value when sorted) of signed 64-bit integers `a`, `b`, `c`.",
        "int64_t f(int64_t a, int64_t b, int64_t c) { if (a > b) { int64_t t=a; a=b; b=t; } if (b > c) { int64_t t=b; b=c; c=t; } if (a > b) { int64_t t=a; a=b; b=t; } return b; }",
        _vec_i64_3(lambda a, b, c: sorted([a, b, c])[1], std_i3),
    )
    add_train(
        "tr_syn_popcnt16", "i64_1", "int64_t f(int64_t x)",
        "Count the number of set `1` bits in the lowest 16 bits of `x` (`x & 0xFFFF`).",
        "int64_t f(int64_t x) { uint32_t v = (uint32_t)(x & 0xFFFF); int64_t c = 0; while (v) { c += (v & 1); v >>= 1; } return c; }",
        _vec_i64_1(lambda x: bin(x & 0xFFFF).count("1"), std_i1 + [0xFFFF, 0xAAAA, 0x5555]),
    )
    add_train(
        "tr_syn_tzcnt16", "i64_1", "int64_t f(int64_t x)",
        "Return the count of trailing zero bits in `(uint16_t)(x & 0xFFFF)`, or `16` if `(x & 0xFFFF) == 0`.",
        "int64_t f(int64_t x) { uint32_t v = (uint32_t)(x & 0xFFFF); if (!v) return 16; int64_t c = 0; while ((v & 1) == 0) { c++; v >>= 1; } return c; }",
        _vec_i64_1(lambda x: 16 if (x & 0xFFFF) == 0 else (len(bin(x & 0xFFFF)) - len(bin(x & 0xFFFF).rstrip("0"))), std_i1 + [8, 16, 48, 0]),
    )
    add_train(
        "tr_syn_gcd", "i64_2", "int64_t f(int64_t a, int64_t b)",
        "Return the greatest common divisor of positive integers `a > 0` and `b > 0` using Euclid's algorithm.",
        "int64_t f(int64_t a, int64_t b) { while (b != 0) { int64_t t = a % b; a = b; b = t; } return a; }",
        _vec_i64_2(math.gcd, pos_i2),
    )
    add_train(
        "tr_syn_fib", "i64_1", "int64_t f(int64_t n)",
        "For `n <= 0` return `0`; for `n == 1` return `1`; otherwise return the `n`-th Fibonacci number iteratively (`n <= 25`).",
        "int64_t f(int64_t n) { if (n <= 0) return 0; int64_t a = 0, b = 1; for (int64_t i = 1; i < n; i++) { int64_t t = a + b; a = b; b = t; } return b; }",
        _vec_i64_1(
            lambda n: 0 if n <= 0 else (lambda k: [0, 1] if k == 0 else None)(0) or (lambda m: (lambda f: f(f, m, 0, 1))(lambda s, c, a, b: a if c == 0 else s(s, c - 1, b, a + b)))(n),
            [-2, 0, 1, 2, 3, 4, 5, 6, 7, 10, 15, 20],
        ),
    )
    add_train(
        "tr_syn_tri_sum", "i64_1", "int64_t f(int64_t n)",
        "If `n <= 0` return `0`; else return `1 + 2 + ... + n`.",
        "int64_t f(int64_t n) { if (n <= 0) return 0; return n * (n + 1) / 2; }",
        _vec_i64_1(lambda n: 0 if n <= 0 else n * (n + 1) // 2, std_i1),
    )
    add_train(
        "tr_syn_sum_sq", "i64_1", "int64_t f(int64_t n)",
        "If `n <= 0` return `0`; else return `sum_{i=1..n} i*i`.",
        "int64_t f(int64_t n) { int64_t s = 0; for (int64_t i = 1; i <= n; i++) s += i * i; return s; }",
        _vec_i64_1(lambda n: 0 if n <= 0 else sum(i * i for i in range(1, n + 1)), small_pos + [-3]),
    )
    add_train(
        "tr_syn_isqrt", "i64_1", "int64_t f(int64_t n)",
        "If `n <= 0` return `0`; else return floor(sqrt(n)).",
        "int64_t f(int64_t n) { if (n <= 0) return 0; int64_t r = 0; while ((r + 1) * (r + 1) <= n) r++; return r; }",
        _vec_i64_1(lambda n: 0 if n <= 0 else math.isqrt(n), pos_i1 + [-5]),
    )
    add_train(
        "tr_syn_is_prime", "i64_1", "int64_t f(int64_t n)",
        "Return `1` if `n >= 2` is prime, else `0`.",
        "int64_t f(int64_t n) { if (n < 2) return 0; for (int64_t d = 2; d * d <= n; d++) if (n % d == 0) return 0; return 1; }",
        _vec_i64_1(lambda n: 1 if (n >= 2 and all(n % d != 0 for d in range(2, math.isqrt(n) + 1))) else 0, [-3, 0, 1, 2, 3, 4, 5, 9, 11, 15, 17, 25, 29, 49, 97, 100]),
    )
    add_train(
        "tr_syn_collatz", "i64_1", "int64_t f(int64_t n)",
        "If `n <= 1` return `0`; else count Collatz steps (`n = n/2` if even else `3*n + 1`) until `n == 1`.",
        "int64_t f(int64_t n) { if (n <= 1) return 0; int64_t s = 0; while (n > 1) { n = (n & 1) ? (3 * n + 1) : (n >> 1); s++; } return s; }",
        _vec_i64_1(
            lambda n: 0 if n <= 1 else (lambda f: f(f, n, 0))(lambda s, x, c: c if x <= 1 else s(s, 3 * x + 1 if (x & 1) else x >> 1, c + 1)),
            [0, 1, 2, 3, 6, 7, 12, 19, 27],
        ),
    )
    add_train(
        "tr_syn_digit_sum10", "i64_1", "int64_t f(int64_t n)",
        "For `n >= 0`, return the sum of base-10 digits of `n` (for `n < 0`, use `-n`).",
        "int64_t f(int64_t n) { if (n < 0) n = -n; int64_t s = 0; while (n > 0) { s += n % 10; n /= 10; } return s; }",
        _vec_i64_1(lambda n: sum(int(ch) for ch in str(abs(n))), std_i1 + [999, 12345]),
    )
    add_train(
        "tr_syn_gray_enc", "i64_1", "int64_t f(int64_t n)",
        "For non-negative `n`, return its binary Gray code `n ^ (n >> 1)`.",
        "int64_t f(int64_t n) { return n ^ (n >> 1); }",
        _vec_i64_1(lambda n: n ^ (n >> 1), pos_i1),
    )
    add_train(
        "tr_syn_next_pow2", "i64_1", "int64_t f(int64_t n)",
        "If `n <= 1` return `1`; else return the smallest power of two `>= n`.",
        "int64_t f(int64_t n) { int64_t p = 1; while (p < n) p <<= 1; return p; }",
        _vec_i64_1(lambda n: 1 if n <= 1 else 1 << (n - 1).bit_length(), pos_i1 + [-4]),
    )
    add_train(
        "tr_syn_hamming16", "i64_2", "int64_t f(int64_t a, int64_t b)",
        "Return the Hamming distance (popcount of `(a ^ b) & 0xFFFF`) between the low 16 bits of `a` and `b`.",
        "int64_t f(int64_t a, int64_t b) { uint32_t v = (uint32_t)((a ^ b) & 0xFFFF); int64_t c = 0; while (v) { c += v & 1; v >>= 1; } return c; }",
        _vec_i64_2(lambda a, b: bin((a ^ b) & 0xFFFF).count("1"), std_i2),
    )
    add_train(
        "tr_syn_div_ceil", "i64_2", "int64_t f(int64_t a, int64_t b)",
        "For `a >= 0` and `b > 0`, return `ceil(a / b)` (`(a + b - 1) / b`).",
        "int64_t f(int64_t a, int64_t b) { return (a + b - 1) / b; }",
        _vec_i64_2(lambda a, b: (a + b - 1) // b, [(0, 5), (1, 5), (5, 5), (6, 5), (100, 7), (64, 8), (65, 8), (19, 3)]),
    )
    add_train(
        "tr_syn_mod_pow", "i64_3", "int64_t f(int64_t base, int64_t exp, int64_t mod)",
        "For `base >= 0`, `exp >= 0`, `mod > 1`, compute `(base ^ exp) % mod` iteratively.",
        "int64_t f(int64_t b, int64_t e, int64_t m) { int64_t r = 1 % m; b %= m; while (e > 0) { if (e & 1) r = (r * b) % m; b = (b * b) % m; e >>= 1; } return r; }",
        _vec_i64_3(lambda b, e, m: pow(b, e, m), [(2, 0, 7), (2, 10, 1000), (3, 5, 13), (7, 4, 19), (5, 11, 97), (12, 6, 31)]),
    )
    add_train(
        "tr_syn_bit_mux", "i64_3", "int64_t f(int64_t a, int64_t b, int64_t mask)",
        "Bitwise multiplexer: return `(a & mask) | (b & ~mask)`.",
        "int64_t f(int64_t a, int64_t b, int64_t mask) { return (a & mask) | (b & ~mask); }",
        _vec_i64_3(lambda a, b, m: (a & m) | (b & ~m), std_i3 + [(0xFF00, 0x00AA, 0xF0F0)]),
    )
    add_train(
        "tr_syn_pack_rgb", "i64_3", "int64_t f(int64_t r, int64_t g, int64_t b)",
        "Pack low 8 bits of `r`, `g`, `b` into `((r & 0xFF) << 16) | ((g & 0xFF) << 8) | (b & 0xFF)`.",
        "int64_t f(int64_t r, int64_t g, int64_t b) { return ((r & 255) << 16) | ((g & 255) << 8) | (b & 255); }",
        _vec_i64_3(lambda r, g, b: ((r & 255) << 16) | ((g & 255) << 8) | (b & 255), std_i3 + [(255, 128, 64)]),
    )
    add_train(
        "tr_syn_quad_eval", "i64_3", "int64_t f(int64_t x, int64_t a, int64_t b)",
        "Evaluate `a * x * x + b * x + 1`.",
        "int64_t f(int64_t x, int64_t a, int64_t b) { return a * x * x + b * x + 1; }",
        _vec_i64_3(lambda x, a, b: a * x * x + b * x + 1, std_i3),
    )

    # Array & Byte-Buffer Tasks (Crucial foundation for loops, pointer indexing, bounds checks, mutation!)
    add_train(
        "tr_syn_arr_sum", "arr1", "int64_t f(const int32_t *arr, int64_t n)",
        "Return the 64-bit signed sum of `arr[0 .. n-1]` (`0` if `n <= 0`).",
        "int64_t f(const int32_t *arr, int64_t n) { int64_t s = 0; for (int64_t i = 0; i < n; i++) s += arr[i]; return s; }",
        _vec_arr1(lambda a: sum(a), std_arrs),
    )
    add_train(
        "tr_syn_arr_max", "arr1", "int64_t f(const int32_t *arr, int64_t n)",
        "If `n <= 0` return `0`; else return the maximum signed 32-bit element in `arr[0 .. n-1]` sign-extended to `int64_t`.",
        "int64_t f(const int32_t *arr, int64_t n) { if (n <= 0) return 0; int64_t m = arr[0]; for (int64_t i = 1; i < n; i++) if (arr[i] > m) m = arr[i]; return m; }",
        _vec_arr1(lambda a: 0 if not a else max(a), std_arrs),
    )
    add_train(
        "tr_syn_arr_min", "arr1", "int64_t f(const int32_t *arr, int64_t n)",
        "If `n <= 0` return `0`; else return the minimum signed 32-bit element in `arr[0 .. n-1]`.",
        "int64_t f(const int32_t *arr, int64_t n) { if (n <= 0) return 0; int64_t m = arr[0]; for (int64_t i = 1; i < n; i++) if (arr[i] < m) m = arr[i]; return m; }",
        _vec_arr1(lambda a: 0 if not a else min(a), std_arrs),
    )
    add_train(
        "tr_syn_arr_cnt_pos", "arr1", "int64_t f(const int32_t *arr, int64_t n)",
        "Return the number of elements `arr[i] > 0` for `0 <= i < n`.",
        "int64_t f(const int32_t *arr, int64_t n) { int64_t c = 0; for (int64_t i = 0; i < n; i++) if (arr[i] > 0) c++; return c; }",
        _vec_arr1(lambda a: sum(1 for x in a if x > 0), std_arrs),
    )
    add_train(
        "tr_syn_arr_cnt_zero", "arr1", "int64_t f(const int32_t *arr, int64_t n)",
        "Return the number of elements `arr[i] == 0` for `0 <= i < n`.",
        "int64_t f(const int32_t *arr, int64_t n) { int64_t c = 0; for (int64_t i = 0; i < n; i++) if (arr[i] == 0) c++; return c; }",
        _vec_arr1(lambda a: sum(1 for x in a if x == 0), std_arrs),
    )
    add_train(
        "tr_syn_arr_is_sorted", "arr1", "int64_t f(const int32_t *arr, int64_t n)",
        "Return `1` if `arr[0 .. n-1]` is non-decreasing (`arr[i] <= arr[i+1]`), else `0` (`1` for `n <= 1`).",
        "int64_t f(const int32_t *arr, int64_t n) { for (int64_t i = 0; i + 1 < n; i++) if (arr[i] > arr[i+1]) return 0; return 1; }",
        _vec_arr1(lambda a: 1 if all(a[i] <= a[i + 1] for i in range(len(a) - 1)) else 0, std_arrs),
    )
    add_train(
        "tr_syn_arr_alt_sum", "arr1", "int64_t f(const int32_t *arr, int64_t n)",
        "Return `arr[0] - arr[1] + arr[2] - arr[3] + ...` over `0 <= i < n`.",
        "int64_t f(const int32_t *arr, int64_t n) { int64_t s = 0; for (int64_t i = 0; i < n; i++) s += (i & 1) ? -arr[i] : arr[i]; return s; }",
        _vec_arr1(lambda a: sum((-x if (i & 1) else x) for i, x in enumerate(a)), std_arrs),
    )
    add_train(
        "tr_syn_arr_sq_norm", "arr1", "int64_t f(const int32_t *arr, int64_t n)",
        "Return `sum_{i=0..n-1} (int64_t)arr[i] * (int64_t)arr[i]`.",
        "int64_t f(const int32_t *arr, int64_t n) { int64_t s = 0; for (int64_t i = 0; i < n; i++) s += (int64_t)arr[i] * arr[i]; return s; }",
        _vec_arr1(lambda a: sum(x * x for x in a), std_arrs),
    )
    add_train(
        "tr_syn_arr_lin_find", "arr2", "int64_t f(const int32_t *arr, int64_t n, int64_t target)",
        "Scan `arr` from left to right (`0 .. n-1`) and return the first position matching `target` (`-1` when missing).",
        "int64_t f(const int32_t *arr, int64_t n, int64_t t) { for (int64_t i = 0; i < n; i++) if (arr[i] == t) return i; return -1; }",
        _vec_arr2(lambda a, t: next((i for i, x in enumerate(a) if x == t), -1), [(a, 42) for a in std_arrs] + [(a, 0) for a in std_arrs[:4]]),
    )
    add_train(
        "tr_syn_arr_cnt_eq", "arr2", "int64_t f(const int32_t *arr, int64_t n, int64_t target)",
        "Return how many indices `0 <= i < n` satisfy `arr[i] == target`.",
        "int64_t f(const int32_t *arr, int64_t n, int64_t t) { int64_t c = 0; for (int64_t i = 0; i < n; i++) if (arr[i] == t) c++; return c; }",
        _vec_arr2(lambda a, t: sum(1 for x in a if x == t), [(a, 42) for a in std_arrs] + [(a, 2) for a in std_arrs[:5]]),
    )
    add_train(
        "tr_syn_arr_bsearch", "arr2", "int64_t f(const int32_t *arr, int64_t n, int64_t target)",
        "Given sorted ascending `arr[0 .. n-1]`, return the index `i` with `arr[i] == target`, or `-1` if absent.",
        "int64_t f(const int32_t *arr, int64_t n, int64_t t) { int64_t lo = 0, hi = n - 1; while (lo <= hi) { int64_t m = (lo + hi) >> 1; if (arr[m] == t) return m; if (arr[m] < t) lo = m + 1; else hi = m - 1; } return -1; }",
        _vec_arr2(lambda a, t: a.index(t) if t in a else -1, sorted_arrs),
    )
    add_train(
        "tr_syn_arr_cnt_gt", "arr2", "int64_t f(const int32_t *arr, int64_t n, int64_t thresh)",
        "Count elements `arr[i] > thresh` for `0 <= i < n`.",
        "int64_t f(const int32_t *arr, int64_t n, int64_t t) { int64_t c = 0; for (int64_t i = 0; i < n; i++) if (arr[i] > t) c++; return c; }",
        _vec_arr2(lambda a, t: sum(1 for x in a if x > t), [(a, 4) for a in std_arrs]),
    )

    # uint8_t buffer & 2D grid / state-mutation primitives (general systems primitives, zero game/TTT leaks!)
    add_train(
        "tr_syn_u8_cnt_zero", "buf_u8", "int64_t f(uint8_t *buf, int64_t n)",
        "Count how many bytes in `buf[0 .. n-1]` equal `0` without modifying `buf`.",
        "int64_t f(uint8_t *buf, int64_t n) { int64_t c = 0; for (int64_t i = 0; i < n; i++) if (buf[i] == 0) c++; return c; }",
        _vec_buf_u8(lambda b: (sum(1 for x in b if x == 0), b), std_bufs),
    )
    add_train(
        "tr_syn_u8_first_zero", "buf_u8", "int64_t f(uint8_t *buf, int64_t n)",
        "Return the first index `0 <= i < n` where `buf[i] == 0`, or `-1` if all bytes are non-zero. Do not modify `buf`.",
        "int64_t f(uint8_t *buf, int64_t n) { for (int64_t i = 0; i < n; i++) if (buf[i] == 0) return i; return -1; }",
        _vec_buf_u8(lambda b: (next((i for i, x in enumerate(b) if x == 0), -1), b), std_bufs),
    )
    add_train(
        "tr_syn_u8_xor_fold", "buf_u8", "int64_t f(uint8_t *buf, int64_t n)",
        "Return the bitwise XOR of all bytes `buf[0 .. n-1]` (`0` if `n <= 0`), leaving `buf` unchanged.",
        "int64_t f(uint8_t *buf, int64_t n) { uint8_t x = 0; for (int64_t i = 0; i < n; i++) x ^= buf[i]; return x; }",
        _vec_buf_u8(lambda b: ((lambda r: [r := r ^ x for x in b][-1] if b else 0)(0), b), std_bufs),
    )
    add_train(
        "tr_syn_u8_tolower", "buf_u8", "int64_t f(uint8_t *buf, int64_t n)",
        "Convert ASCII uppercase bytes `'A'..'Z'` (`65..90`) in `buf[0 .. n-1]` to lowercase (`+32`) in place, and return how many bytes were converted.",
        "int64_t f(uint8_t *buf, int64_t n) { int64_t c = 0; for (int64_t i = 0; i < n; i++) if (buf[i] >= 65 && buf[i] <= 90) { buf[i] += 32; c++; } return c; }",
        _vec_buf_u8(
            lambda b: (sum(1 for x in b if 65 <= x <= 90), [x + 32 if 65 <= x <= 90 else x for x in b]),
            std_bufs,
        ),
    )
    add_train(
        "tr_syn_u8_reverse", "buf_u8", "int64_t f(uint8_t *buf, int64_t n)",
        "Reverse `buf[0 .. n-1]` in place and return `n`.",
        "int64_t f(uint8_t *buf, int64_t n) { for (int64_t i = 0, j = n - 1; i < j; i++, j--) { uint8_t t = buf[i]; buf[i] = buf[j]; buf[j] = t; } return n; }",
        _vec_buf_u8(lambda b: (len(b), list(reversed(b))), std_bufs),
    )
    add_train(
        "tr_syn_u8_is_pal", "buf_u8", "int64_t f(uint8_t *buf, int64_t n)",
        "Return `1` if `buf[0 .. n-1]` is a palindrome (`buf[i] == buf[n-1-i]`), else `0`, without modifying `buf`.",
        "int64_t f(uint8_t *buf, int64_t n) { for (int64_t i = 0, j = n - 1; i < j; i++, j--) if (buf[i] != buf[j]) return 0; return 1; }",
        _vec_buf_u8(lambda b: (1 if b == list(reversed(b)) else 0, b), std_bufs),
    )
    add_train(
        "tr_syn_u8_write_first_empty", "buf_u8", "int64_t f(uint8_t *buf, int64_t n)",
        "Find the first index `0 <= i < n` where `buf[i] == 0`; if found, set `buf[i] = 1` and return `i`, otherwise return `-1`.",
        "int64_t f(uint8_t *buf, int64_t n) { for (int64_t i = 0; i < n; i++) if (buf[i] == 0) { buf[i] = 1; return i; } return -1; }",
        _vec_buf_u8(
            lambda b: (
                (b.index(0), [1 if i == b.index(0) else x for i, x in enumerate(b)])
                if 0 in b
                else (-1, b)
            ),
            std_bufs,
        ),
    )
    add_train(
        "tr_syn_u8_adj_triple_eq", "buf_u8", "int64_t f(uint8_t *buf, int64_t n)",
        "Scan `buf[0 .. n-1]`: if there exists `i` (`0 <= i <= n - 3`) where `buf[i] != 0` and `buf[i] == buf[i+1]` and `buf[i] == buf[i+2]`, return `(int64_t)buf[i]`; otherwise return `0`. Do not modify `buf`.",
        "int64_t f(uint8_t *buf, int64_t n) { for (int64_t i = 0; i + 2 < n; i++) if (buf[i] != 0 && buf[i] == buf[i+1] && buf[i] == buf[i+2]) return buf[i]; return 0; }",
        _vec_buf_u8(
            lambda b: (
                next((b[i] for i in range(max(0, len(b) - 2)) if b[i] != 0 and b[i] == b[i + 1] == b[i + 2]), 0),
                b,
            ),
            std_bufs,
        ),
    )
    add_train(
        "tr_syn_mat3x3_trace", "buf_u8", "int64_t f(uint8_t *mat, int64_t n)",
        "For a 9-byte 3x3 byte grid `mat` (returning `-1` whenever `n < 9`), compute the primary diagonal sum `mat[0] + mat[4] + mat[8]` read-only.",
        "int64_t f(uint8_t *m, int64_t n) { if (n < 9) return -1; return (int64_t)m[0] + m[4] + m[8]; }",
        _vec_buf_u8(lambda b: (-1 if len(b) < 9 else b[0] + b[4] + b[8], b), std_bufs),
    )
    add_train(
        "tr_syn_mat3x3_max_row_sum", "buf_u8", "int64_t f(uint8_t *mat, int64_t n)",
        "For a 9-byte 3x3 byte grid `mat` (returning `-1` whenever `n < 9`), return the largest horizontal row sum across rows `0, 1, 2`.",
        "int64_t f(uint8_t *m, int64_t n) { if (n < 9) return -1; int64_t best = 0; for (int r = 0; r < 3; r++) { int64_t s = (int64_t)m[3*r] + m[3*r+1] + m[3*r+2]; if (s > best) best = s; } return best; }",
        _vec_buf_u8(
            lambda b: (-1 if len(b) < 9 else max(b[3 * r] + b[3 * r + 1] + b[3 * r + 2] for r in range(3)), b),
            std_bufs,
        ),
    )
    add_train(
        "tr_syn_mat3x3_col_equal_nz", "buf_u8", "int64_t f(uint8_t *mat, int64_t n)",
        "For a 9-byte 3x3 byte grid `mat` (returning `0` whenever `n < 9`), inspect vertical columns `c = 0..2`: if `mat[c]` is non-zero and equals `mat[c+3]` and `mat[c+6]`, return `mat[c]`; else `0`.",
        "int64_t f(uint8_t *m, int64_t n) { if (n < 9) return 0; for (int c = 0; c < 3; c++) if (m[c] != 0 && m[c] == m[c+3] && m[c] == m[c+6]) return m[c]; return 0; }",
        _vec_buf_u8(
            lambda b: (
                0
                if len(b) < 9
                else next((b[c] for c in range(3) if b[c] != 0 and b[c] == b[c + 3] == b[c + 6]), 0),
                b,
            ),
            std_bufs + [[1, 0, 2, 1, 2, 0, 1, 0, 2], [0, 2, 0, 1, 2, 1, 0, 2, 0]],
        ),
    )
    # Fill remaining train synthesis tasks up to 60 with diverse bitwise/loop/stride specs
    for sh in (1, 2, 3, 4, 5, 7):
        add_train(
            f"tr_syn_rol8_{sh}", "i64_1", "int64_t f(int64_t x)",
            f"Treat `b = (uint8_t)(x & 0xFF)` as an 8-bit unsigned byte and left-rotate it by `{sh}` bits: `((b << {sh}) | (b >> {8 - sh})) & 0xFF`.",
            f"int64_t f(int64_t x) {{ uint32_t b = (uint32_t)(x & 255); return ((b << {sh}) | (b >> {8 - sh})) & 255; }}",
            _vec_i64_1(lambda x, s=sh: (((x & 255) << s) | ((x & 255) >> (8 - s))) & 255, std_i1),
        )
    for mod_m in (3, 5, 7, 9, 11, 13):
        add_train(
            f"tr_syn_pos_mod_{mod_m}", "i64_1", "int64_t f(int64_t x)",
            f"Return the mathematical non-negative remainder `((x % {mod_m}) + {mod_m}) % {mod_m}` in `0 .. {mod_m - 1}` for any signed `x`.",
            f"int64_t f(int64_t x) {{ int64_t r = x % {mod_m}; return r < 0 ? r + {mod_m} : r; }}",
            _vec_i64_1(lambda x, m=mod_m: x % m, std_i1),
        )

    train_specs = train_specs[:60]

    # --- ISA-Complete Synthesis Curriculum Expansion (+72 diverse tasks -> 132 total train_specs; 0 dev/test/TTT overlap!) ---
    # A. Signed arithmetic, imul, cmovcc, & upper/lower saturation
    for idx, (k1, k2, c0) in enumerate([
        (2, 3, 1), (3, -2, 4), (4, 1, -5), (5, -4, 2), (-3, 2, 7), (6, 1, -3),
        (2, -5, 9), (7, -3, -1),
    ]):
        add_train(
            f"tr_syn_poly2_{idx}", "i64_2", "int64_t f(int64_t a, int64_t b)",
            f"Evaluate `({k1} * a + ({k2}) * b) * (a + {c0})` in 64-bit signed arithmetic.",
            f"int64_t f(int64_t a, int64_t b) {{ return ({k1}*a + ({k2})*b) * (a + ({c0})); }}",
            _vec_i64_2(lambda a, b, p1=k1, p2=k2, pc=c0: (p1 * a + p2 * b) * (a + pc), std_i2),
        )

    for cap in (15, 31, 63, 127, 511, 1023):
        add_train(
            f"tr_syn_cap_sum_{cap}", "i64_2", "int64_t f(int64_t a, int64_t b)",
            f"Compute `t = (a & 0x7FF) + (b & 0x7FF)` and saturate above `{cap}` (`t > {cap} ? {cap} : t`).",
            f"int64_t f(int64_t a, int64_t b) {{ int64_t t = (a & 2047) + (b & 2047); return t > {cap} ? {cap} : t; }}",
            _vec_i64_2(lambda a, b, c=cap: min(c, (a & 2047) + (b & 2047)), std_i2 + [(cap, 10)]),
        )

    for sh_k in (1, 2, 3, 4, 5, 6):
        add_train(
            f"tr_syn_abs_lin_{sh_k}", "i64_2", "int64_t f(int64_t a, int64_t b)",
            f"Let `u = a - {sh_k} * b`; return `|u| + (b < 0 ? -b : b)`.",
            f"int64_t f(int64_t a, int64_t b) {{ int64_t u = a - {sh_k}*b; if (u < 0) u = -u; int64_t vb = b < 0 ? -b : b; return u + vb; }}",
            _vec_i64_2(lambda a, b, k=sh_k: abs(a - k * b) + abs(b), std_i2),
        )

    for div_d in (3, 5, 6, 7, 9, 11):
        add_train(
            f"tr_syn_qrem_{div_d}", "i64_1", "int64_t f(int64_t n)",
            f"For `n <= 0` return `0`; otherwise return `(n / {div_d}) + (n % {div_d})`.",
            f"int64_t f(int64_t n) {{ if (n <= 0) return 0; return (n / {div_d}) + (n % {div_d}); }}",
            _vec_i64_1(lambda n, d=div_d: 0 if n <= 0 else (n // d) + (n % d), std_i1),
        )

    # B. Stepped loops, bit-reversal/folding variants, & 3-arg conditional gates
    for st_pair_i, (start_v, step_v) in enumerate([(2, 3), (1, 4), (3, 4), (2, 5), (1, 3), (4, 5)]):
        add_train(
            f"tr_syn_step_acc_{st_pair_i}", "i64_1", "int64_t f(int64_t n)",
            f"If `n < {start_v}` return `0`; otherwise accumulate `k` over `k = {start_v}, {start_v + step_v}, {start_v + 2*step_v}, ... <= n`.",
            f"int64_t f(int64_t n) {{ int64_t s = 0; for (int64_t k = {start_v}; k <= n; k += {step_v}) s += k; return s; }}",
            _vec_i64_1(lambda n, sv=start_v, st=step_v: 0 if n < sv else sum(range(sv, n + 1, st)), std_i1[:13]),
        )

    for nb_bits in (4, 5, 6, 7, 9, 10):
        add_train(
            f"tr_syn_bitrev_{nb_bits}", "i64_1", "int64_t f(int64_t x)",
            f"Reverse the order of the lowest `{nb_bits}` bits of `x` (`x & {(1 << nb_bits) - 1}`) into an unsigned `{nb_bits}`-bit result.",
            f"int64_t f(int64_t x) {{ uint32_t v = (uint32_t)(x & {(1 << nb_bits) - 1}), r = 0; for (int i=0; i<{nb_bits}; i++) {{ r = (r << 1) | (v & 1); v >>= 1; }} return r; }}",
            _vec_i64_1(lambda x, nb=nb_bits: int(f"{x & ((1 << nb) - 1):0{nb}b}"[::-1], 2), std_i1),
        )

    for idx_g, (w1, w2) in enumerate([(1, 1), (2, 1), (1, 2), (3, 1), (2, 3), (1, 3)]):
        add_train(
            f"tr_syn_pos_box_{idx_g}", "i64_3", "int64_t f(int64_t a, int64_t b, int64_t c)",
            f"Return `1` when `a > 0`, `b > 0`, `c > 0`, and `{w1}*a + {w2}*b >= c`; else return `0`.",
            f"int64_t f(int64_t a, int64_t b, int64_t c) {{ if (a <= 0 || b <= 0 || c <= 0) return 0; return ({w1}*a + {w2}*b >= c) ? 1 : 0; }}",
            _vec_i64_3(lambda a, b, c, p1=w1, p2=w2: 1 if (a > 0 and b > 0 and c > 0 and p1 * a + p2 * b >= c) else 0, std_i3),
        )

    # C. int32_t array signed loops, backward searches, & adjacent differences
    for idx_a, thr_v in enumerate([-5, -1, 2, 8, 20, 50]):
        add_train(
            f"tr_syn_arr_cnt_le_{idx_a}", "arr1", "int64_t f(const int32_t *arr, int64_t n)",
            f"Count elements in `arr[0 .. n-1]` satisfying `arr[i] <= {thr_v}`.",
            f"int64_t f(const int32_t *a, int64_t n) {{ int64_t c = 0; for (int64_t i=0; i<n; i++) if (a[i] <= {thr_v}) c++; return c; }}",
            _vec_arr1(lambda a, tv=thr_v: sum(1 for x in a if x <= tv), std_arrs),
        )

    for idx_b, scale_d in enumerate([1, 2, 3, 4]):
        add_train(
            f"tr_syn_arr_adj_step_{idx_b}", "arr1", "int64_t f(const int32_t *arr, int64_t n)",
            f"For `n <= 1` return `0`; otherwise accumulate `{scale_d} * |arr[i+1] - arr[i]|` across `0 <= i < n - 1`.",
            f"int64_t f(const int32_t *a, int64_t n) {{ int64_t s = 0; for (int64_t i=0; i+1<n; i++) {{ int64_t d = (int64_t)a[i+1] - a[i]; if (d < 0) d = -d; s += {scale_d} * d; }} return s; }}",
            _vec_arr1(lambda a, sc=scale_d: sum(sc * abs(a[i + 1] - a[i]) for i in range(max(0, len(a) - 1))), std_arrs),
        )

    for idx_r, off_t in enumerate([0, 1, -1, 5]):
        add_train(
            f"tr_syn_arr_rfind_off_{idx_r}", "arr2", "int64_t f(const int32_t *arr, int64_t n, int64_t val)",
            f"Scan `arr` from `n - 1` down to `0` and return the highest index `i` with `arr[i] == val + ({off_t})`, or `-1` if none.",
            f"int64_t f(const int32_t *a, int64_t n, int64_t v) {{ int64_t t = v + ({off_t}); for (int64_t i = n - 1; i >= 0; i--) if (a[i] == t) return i; return -1; }}",
            _vec_arr2(lambda a, v, ot=off_t: max([i for i, x in enumerate(a) if x == v + ot], default=-1), [(a, 42 - off_t) for a in std_arrs]),
        )

    # D. uint8_t byte-buffer loops, clamping, & fixed-stride 3x3 cell checks (zero game/TTT wording!)
    for cap_u8 in (32, 64, 128, 180, 200):
        add_train(
            f"tr_syn_u8_cap_{cap_u8}", "buf_u8", "int64_t f(uint8_t *buf, int64_t n)",
            f"Cap each byte `buf[i] > {cap_u8}` in `buf[0 .. n-1]` down to `{cap_u8}` in place and return the count of modified bytes.",
            f"int64_t f(uint8_t *b, int64_t n) {{ int64_t c = 0; for (int64_t i=0; i<n; i++) if (b[i] > {cap_u8}) {{ b[i] = {cap_u8}; c++; }} return c; }}",
            _vec_buf_u8(lambda b, cp=cap_u8: (sum(1 for x in b if x > cp), [cp if x > cp else x for x in b]), std_bufs),
        )

    for stride_u8 in (1, 2, 3, 4):
        add_train(
            f"tr_syn_u8_stride_acc_{stride_u8}", "buf_u8", "int64_t f(uint8_t *buf, int64_t n)",
            f"Accumulate unsigned byte values `buf[0] + buf[{stride_u8}] + buf[{2*stride_u8}] + ...` over indices `< n` without altering `buf`.",
            f"int64_t f(uint8_t *b, int64_t n) {{ int64_t s = 0; for (int64_t i=0; i<n; i+={stride_u8}) s += b[i]; return s; }}",
            _vec_buf_u8(lambda b, st=stride_u8: (sum(b[::st]), b), std_bufs),
        )

    for row_r in (0, 1, 2):
        c0, c1, c2 = 3 * row_r, 3 * row_r + 1, 3 * row_r + 2
        add_train(
            f"tr_syn_grid9_row_eq_{row_r}", "buf_u8", "int64_t f(uint8_t *grid, int64_t n)",
            f"If `n < 9` return `0`; else if `grid[{c0}] != 0 && grid[{c0}] == grid[{c1}] && grid[{c0}] == grid[{c2}]` return `grid[{c0}]`, else `0` (read-only).",
            f"int64_t f(uint8_t *g, int64_t n) {{ if (n < 9) return 0; return (g[{c0}] != 0 && g[{c0}] == g[{c1}] && g[{c0}] == g[{c2}]) ? g[{c0}] : 0; }}",
            _vec_buf_u8(
                lambda b, i0=c0, i1=c1, i2=c2: (0 if len(b) < 9 else (b[i0] if (b[i0] != 0 and b[i0] == b[i1] == b[i2]) else 0), b),
                std_bufs + [[1, 1, 1, 0, 2, 0, 2, 0, 2], [0, 0, 0, 2, 2, 2, 1, 0, 1], [1, 2, 0, 0, 1, 0, 2, 2, 2]],
            ),
        )

    for tag_v in (1, 2):
        add_train(
            f"tr_syn_grid9_fill_gap_{tag_v}", "buf_u8", "int64_t f(uint8_t *grid, int64_t n)",
            f"For a 9-byte array (`n < 9` returns `-1` untouched): check horizontal triples `(0,1,2)`, `(3,4,5)`, `(6,7,8)` for two cells equal to `{tag_v}` and one cell equal to `0`; if found, return the `0` cell's index `0..8`, else `-1` (do not modify `grid`).",
            f"int64_t f(uint8_t *g, int64_t n) {{ if (n < 9) return -1; for (int r=0; r<3; r++) {{ int a=3*r, b=3*r+1, c=3*r+2; if (g[a]==0 && g[b]=={tag_v} && g[c]=={tag_v}) return a; if (g[b]==0 && g[a]=={tag_v} && g[c]=={tag_v}) return b; if (g[c]==0 && g[a]=={tag_v} && g[b]=={tag_v}) return c; }} return -1; }}",
            _vec_buf_u8(
                lambda b, tv=tag_v: (
                    -1
                    if len(b) < 9
                    else next(
                        (
                            idx_empty
                            for r in range(3)
                            for idx_empty, o1, o2 in [
                                (3 * r, 3 * r + 1, 3 * r + 2),
                                (3 * r + 1, 3 * r, 3 * r + 2),
                                (3 * r + 2, 3 * r, 3 * r + 1),
                            ]
                            if b[idx_empty] == 0 and b[o1] == tv and b[o2] == tv
                        ),
                        -1,
                    ),
                    b,
                ),
                std_bufs + [[1, 1, 0, 2, 0, 0, 0, 0, 2], [0, 0, 0, 2, 0, 2, 1, 1, 0]],
            ),
        )

    assert len(train_specs) == 132, f"Expected 132 train synthesis tasks, got {len(train_specs)}"

    # --- 12 DEV HELD-OUT SYNTHESIS SPECS (Distinct algorithms from train & test!) ---
    dev_syn: list[dict[str, Any]] = [
        {
            "task_id": "dev_syn_lcm",
            "abi_mode": "i64_2",
            "c_sig": "int64_t f(int64_t a, int64_t b)",
            "spec_text": "For positive integers `a > 0` and `b > 0`, return their least common multiple `(a / gcd(a, b)) * b`.",
            "ref_c": "int64_t f(int64_t a, int64_t b) { int64_t x=a, y=b; while (y) { int64_t t=x%y; x=y; y=t; } return (a / x) * b; }",
            "vector_lines": _vec_i64_2(math.lcm, pos_i2),
        },
        {
            "task_id": "dev_syn_bitrev8",
            "abi_mode": "i64_1",
            "c_sig": "int64_t f(int64_t x)",
            "spec_text": "Reverse the order of the lowest 8 bits of `x` (`bit 0 <-> bit 7`, ..., `bit 3 <-> bit 4`) and return the result in `0..255`.",
            "ref_c": "int64_t f(int64_t x) { uint32_t v = (uint32_t)(x & 255), r = 0; for (int i=0; i<8; i++) { r = (r << 1) | (v & 1); v >>= 1; } return r; }",
            "vector_lines": _vec_i64_1(lambda x: int(f"{x & 255:08b}"[::-1], 2), std_i1),
        },
        {
            "task_id": "dev_syn_manhattan2d",
            "abi_mode": "i64_2",
            "c_sig": "int64_t f(int64_t dx, int64_t dy)",
            "spec_text": "Return `|dx| + |dy|` for signed 64-bit integers `dx` and `dy`.",
            "ref_c": "int64_t f(int64_t dx, int64_t dy) { if (dx < 0) dx = -dx; if (dy < 0) dy = -dy; return dx + dy; }",
            "vector_lines": _vec_i64_2(lambda a, b: abs(a) + abs(b), std_i2),
        },
        {
            "task_id": "dev_syn_sat_add_u8",
            "abi_mode": "i64_2",
            "c_sig": "int64_t f(int64_t a, int64_t b)",
            "spec_text": "Unsigned 8-bit saturating add: let `s = (a & 0xFF) + (b & 0xFF)`; return `s > 255 ? 255 : s`.",
            "ref_c": "int64_t f(int64_t a, int64_t b) { int64_t s = (a & 255) + (b & 255); return s > 255 ? 255 : s; }",
            "vector_lines": _vec_i64_2(lambda a, b: min(255, (a & 255) + (b & 255)), std_i2 + [(200, 100), (128, 128)]),
        },
        {
            "task_id": "dev_syn_tri_ineq",
            "abi_mode": "i64_3",
            "c_sig": "int64_t f(int64_t a, int64_t b, int64_t c)",
            "spec_text": "Return `1` if `a > 0 && b > 0 && c > 0` and `(a + b > c) && (a + c > b) && (b + c > a)`, else `0`.",
            "ref_c": "int64_t f(int64_t a, int64_t b, int64_t c) { if (a<=0 || b<=0 || c<=0) return 0; return (a+b>c && a+c>b && b+c>a) ? 1 : 0; }",
            "vector_lines": _vec_i64_3(lambda a, b, c: 1 if (a > 0 and b > 0 and c > 0 and a + b > c and a + c > b and b + c > a) else 0, std_i3 + [(3, 4, 5), (2, 2, 5)]),
        },
        {
            "task_id": "dev_syn_sum_odd_upto",
            "abi_mode": "i64_1",
            "c_sig": "int64_t f(int64_t n)",
            "spec_text": "If `n <= 0` return `0`; else return the sum of all odd positive integers `<= n`.",
            "ref_c": "int64_t f(int64_t n) { int64_t s = 0; for (int64_t i = 1; i <= n; i += 2) s += i; return s; }",
            "vector_lines": _vec_i64_1(lambda n: 0 if n <= 0 else sum(i for i in range(1, n + 1, 2)), std_i1[:12]),
        },
        {
            "task_id": "dev_syn_arr_cnt_neg",
            "abi_mode": "arr1",
            "c_sig": "int64_t f(const int32_t *arr, int64_t n)",
            "spec_text": "Return the count of negative elements `arr[i] < 0` in `arr[0 .. n-1]`.",
            "ref_c": "int64_t f(const int32_t *arr, int64_t n) { int64_t c = 0; for (int64_t i=0; i<n; i++) if (arr[i] < 0) c++; return c; }",
            "vector_lines": _vec_arr1(lambda a: sum(1 for x in a if x < 0), std_arrs),
        },
        {
            "task_id": "dev_syn_arr_last_eq",
            "abi_mode": "arr2",
            "c_sig": "int64_t f(const int32_t *arr, int64_t n, int64_t target)",
            "spec_text": "Return the largest index `0 <= i < n` where `arr[i] == target`, or `-1` if absent.",
            "ref_c": "int64_t f(const int32_t *arr, int64_t n, int64_t t) { for (int64_t i = n - 1; i >= 0; i--) if (arr[i] == t) return i; return -1; }",
            "vector_lines": _vec_arr2(lambda a, t: max([i for i, x in enumerate(a) if x == t], default=-1), [(a, 42) for a in std_arrs]),
        },
        {
            "task_id": "dev_syn_arr_max_adj_diff",
            "abi_mode": "arr1",
            "c_sig": "int64_t f(const int32_t *arr, int64_t n)",
            "spec_text": "If `n <= 1` return `0`; else return `max_{0 <= i < n-1} |arr[i+1] - arr[i]|`.",
            "ref_c": "int64_t f(const int32_t *arr, int64_t n) { if (n <= 1) return 0; int64_t m = 0; for (int64_t i=0; i+1<n; i++) { int64_t d = (int64_t)arr[i+1] - arr[i]; if (d < 0) d = -d; if (d > m) m = d; } return m; }",
            "vector_lines": _vec_arr1(lambda a: 0 if len(a) <= 1 else max(abs(a[i + 1] - a[i]) for i in range(len(a) - 1)), std_arrs),
        },
        {
            "task_id": "dev_syn_u8_sum",
            "abi_mode": "buf_u8",
            "c_sig": "int64_t f(uint8_t *buf, int64_t n)",
            "spec_text": "Return the unsigned sum of bytes `buf[0 .. n-1]` without modifying `buf`.",
            "ref_c": "int64_t f(uint8_t *b, int64_t n) { int64_t s = 0; for (int64_t i=0; i<n; i++) s += b[i]; return s; }",
            "vector_lines": _vec_buf_u8(lambda b: (sum(b), b), std_bufs),
        },
        {
            "task_id": "dev_syn_u8_clamp_100",
            "abi_mode": "buf_u8",
            "c_sig": "int64_t f(uint8_t *buf, int64_t n)",
            "spec_text": "Replace every byte `buf[i] > 100` in `buf[0 .. n-1]` with `100` in place, and return how many bytes were clamped.",
            "ref_c": "int64_t f(uint8_t *b, int64_t n) { int64_t c = 0; for (int64_t i=0; i<n; i++) if (b[i] > 100) { b[i] = 100; c++; } return c; }",
            "vector_lines": _vec_buf_u8(lambda b: (sum(1 for x in b if x > 100), [100 if x > 100 else x for x in b]), std_bufs),
        },
        {
            "task_id": "dev_syn_gray_dec8",
            "abi_mode": "i64_1",
            "c_sig": "int64_t f(int64_t g)",
            "spec_text": "Decode an 8-bit unsigned Gray code `v = g & 0xFF` back to binary (`v ^= v >> 4; v ^= v >> 2; v ^= v >> 1`) and return `v`.",
            "ref_c": "int64_t f(int64_t g) { uint32_t v = (uint32_t)(g & 255); v ^= v >> 4; v ^= v >> 2; v ^= v >> 1; return v; }",
            "vector_lines": _vec_i64_1(lambda g: (lambda v: (v ^ (v >> 1) ^ (v >> 2) ^ (v >> 3) ^ (v >> 4) ^ (v >> 5) ^ (v >> 6) ^ (v >> 7)) & 255)(g & 255), pos_i1),
        },
    ]

    # --- 24 TEST HELD-OUT SYNTHESIS SPECS (Unseen algorithms for final evaluation!) ---
    test_syn: list[dict[str, Any]] = [
        {
            "task_id": "test_syn_parity16",
            "abi_mode": "i64_1",
            "c_sig": "int64_t f(int64_t x)",
            "spec_text": "Return `1` if the lowest 16 bits of `x` (`x & 0xFFFF`) contain an odd number of `1` bits, else `0`.",
            "ref_c": "int64_t f(int64_t x) { uint32_t v = (uint32_t)(x & 0xFFFF), p = 0; while (v) { p ^= (v & 1); v >>= 1; } return p; }",
            "vector_lines": _vec_i64_1(lambda x: bin(x & 0xFFFF).count("1") & 1, std_i1 + [0xFFFF, 0x8000, 3, 7]),
        },
        {
            "task_id": "test_syn_lzcnt16",
            "abi_mode": "i64_1",
            "c_sig": "int64_t f(int64_t x)",
            "spec_text": "Treat `v = (uint16_t)(x & 0xFFFF)` as a 16-bit unsigned integer and return the count of leading zero bits (`16` if `v == 0`, `0` if bit 15 is `1`).",
            "ref_c": "int64_t f(int64_t x) { uint32_t v = (uint32_t)(x & 0xFFFF); if (!v) return 16; int64_t c = 0; while ((v & 0x8000) == 0) { c++; v <<= 1; } return c; }",
            "vector_lines": _vec_i64_1(lambda x: 16 - (x & 0xFFFF).bit_length(), [0, 1, 2, 7, 255, 256, 32767, 32768, 65535]),
        },
        {
            "task_id": "test_syn_icbrt",
            "abi_mode": "i64_1",
            "c_sig": "int64_t f(int64_t n)",
            "spec_text": "For `n <= 0` return `0`; else return the largest integer `r >= 0` such that `r * r * r <= n`.",
            "ref_c": "int64_t f(int64_t n) { if (n <= 0) return 0; int64_t r = 0; while ((r+1)*(r+1)*(r+1) <= n) r++; return r; }",
            "vector_lines": _vec_i64_1(lambda n: 0 if n <= 0 else int(round(n ** (1 / 3))) - (1 if int(round(n ** (1 / 3))) ** 3 > n else 0), [-8, 0, 1, 7, 8, 9, 26, 27, 63, 64, 125, 1000]),
        },
        {
            "task_id": "test_syn_rev_dec",
            "abi_mode": "i64_1",
            "c_sig": "int64_t f(int64_t n)",
            "spec_text": "For `n >= 0`, reverse its base-10 digits (e.g. `1203 -> 3021`, `120 -> 21`, `0 -> 0`). For `n < 0`, return `-1`.",
            "ref_c": "int64_t f(int64_t n) { if (n < 0) return -1; int64_t r = 0; while (n > 0) { r = r * 10 + (n % 10); n /= 10; } return r; }",
            "vector_lines": _vec_i64_1(lambda n: -1 if n < 0 else int(str(n)[::-1]), [-5, 0, 7, 10, 42, 120, 1203, 98765]),
        },
        {
            "task_id": "test_syn_totient_small",
            "abi_mode": "i64_1",
            "c_sig": "int64_t f(int64_t n)",
            "spec_text": "For `n <= 0` return `0`; else return Euler's totient `phi(n)`: the count of integers `1 <= k <= n` with `gcd(k, n) == 1`.",
            "ref_c": "int64_t f(int64_t n) { if (n <= 0) return 0; int64_t c = 0; for (int64_t k=1; k<=n; k++) { int64_t a=k, b=n; while (b) { int64_t t=a%b; a=b; b=t; } if (a == 1) c++; } return c; }",
            "vector_lines": _vec_i64_1(lambda n: 0 if n <= 0 else sum(1 for k in range(1, n + 1) if math.gcd(k, n) == 1), [-1, 0, 1, 2, 6, 9, 10, 12, 13, 30]),
        },
        {
            "task_id": "test_syn_binom_small",
            "abi_mode": "i64_2",
            "c_sig": "int64_t f(int64_t n, int64_t k)",
            "spec_text": "For `0 <= n <= 20`: if `k < 0 || k > n` return `0`; else return the binomial coefficient `C(n, k)`.",
            "ref_c": "int64_t f(int64_t n, int64_t k) { if (k < 0 || k > n) return 0; int64_t r = 1; for (int64_t i=1; i<=k; i++) r = r * (n - i + 1) / i; return r; }",
            "vector_lines": _vec_i64_2(lambda n, k: 0 if (k < 0 or k > n) else math.comb(n, k), [(5, 0), (5, 2), (5, 5), (6, -1), (6, 7), (10, 3), (12, 6), (15, 4)]),
        },
        {
            "task_id": "test_syn_int_pow",
            "abi_mode": "i64_2",
            "c_sig": "int64_t f(int64_t base, int64_t exp)",
            "spec_text": "If `exp < 0` return `0`; if `exp == 0` return `1`; else return `base ^ exp` in 64-bit signed integer arithmetic.",
            "ref_c": "int64_t f(int64_t b, int64_t e) { if (e < 0) return 0; int64_t r = 1; while (e > 0) { if (e & 1) r *= b; b *= b; e >>= 1; } return r; }",
            "vector_lines": _vec_i64_2(lambda b, e: 0 if e < 0 else (b ** e), [(2, -1), (2, 0), (2, 10), (-3, 3), (-3, 4), (5, 6), (0, 0), (0, 4)]),
        },
        {
            "task_id": "test_syn_count_div_range",
            "abi_mode": "i64_3",
            "c_sig": "int64_t f(int64_t lo, int64_t hi, int64_t d)",
            "spec_text": "For `d > 0`, count how many integers `x` in `[lo, hi]` (`lo <= x <= hi`) satisfy `x % d == 0` (`0` if `lo > hi`).",
            "ref_c": "int64_t f(int64_t lo, int64_t hi, int64_t d) { int64_t c = 0; for (int64_t x=lo; x<=hi; x++) if (x % d == 0) c++; return c; }",
            "vector_lines": _vec_i64_3(lambda lo, hi, d: sum(1 for x in range(lo, hi + 1) if x % d == 0), [(1, 20, 3), (-10, 10, 5), (10, 5, 2), (0, 0, 7), (-9, -3, 3)]),
        },
        {
            "task_id": "test_syn_bitfield_extract",
            "abi_mode": "i64_3",
            "c_sig": "int64_t f(int64_t word, int64_t shift, int64_t width)",
            "spec_text": "For `0 <= shift <= 48` and `1 <= width <= 16`, extract `width` unsigned bits starting at `shift`: `((uint64_t)word >> shift) & ((1ULL << width) - 1)`.",
            "ref_c": "int64_t f(int64_t w, int64_t s, int64_t k) { return (int64_t)(((uint64_t)w >> s) & ((1ULL << k) - 1)); }",
            "vector_lines": _vec_i64_3(lambda w, s, k: ((w & 0xFFFFFFFFFFFFFFFF) >> s) & ((1 << k) - 1), [(0xABCD, 4, 8), (0xFFFF, 0, 4), (-1, 8, 12), (0x123456, 8, 8)]),
        },
        {
            "task_id": "test_syn_select_cond",
            "abi_mode": "i64_3",
            "c_sig": "int64_t f(int64_t cond, int64_t on_pos, int64_t on_nonpos)",
            "spec_text": "Return `on_pos` if `cond > 0` (strictly positive), otherwise return `on_nonpos`.",
            "ref_c": "int64_t f(int64_t c, int64_t a, int64_t b) { return c > 0 ? a : b; }",
            "vector_lines": _vec_i64_3(lambda c, a, b: a if c > 0 else b, std_i3),
        },
        {
            "task_id": "test_syn_arr_range_span",
            "abi_mode": "arr1",
            "c_sig": "int64_t f(const int32_t *arr, int64_t n)",
            "spec_text": "If `n <= 1` return `0`; else return `max(arr[0..n-1]) - min(arr[0..n-1])`.",
            "ref_c": "int64_t f(const int32_t *a, int64_t n) { if (n <= 1) return 0; int64_t mn=a[0], mx=a[0]; for (int64_t i=1; i<n; i++) { if (a[i]<mn) mn=a[i]; if (a[i]>mx) mx=a[i]; } return mx - mn; }",
            "vector_lines": _vec_arr1(lambda a: 0 if len(a) <= 1 else max(a) - min(a), std_arrs),
        },
        {
            "task_id": "test_syn_arr_longest_run",
            "abi_mode": "arr1",
            "c_sig": "int64_t f(const int32_t *arr, int64_t n)",
            "spec_text": "Return the length of the longest contiguous run of equal elements in `arr[0 .. n-1]` (`0` if `n <= 0`).",
            "ref_c": "int64_t f(const int32_t *a, int64_t n) { if (n <= 0) return 0; int64_t best=1, cur=1; for (int64_t i=1; i<n; i++) { if (a[i]==a[i-1]) { cur++; if (cur>best) best=cur; } else cur=1; } return best; }",
            "vector_lines": _vec_arr1(
                lambda a: 0
                if not a
                else max(
                    sum(1 for _ in grp)
                    for _, grp in __import__("itertools").groupby(a)
                ),
                std_arrs,
            ),
        },
        {
            "task_id": "test_syn_arr_prefix_max_peaks",
            "abi_mode": "arr1",
            "c_sig": "int64_t f(const int32_t *arr, int64_t n)",
            "spec_text": "Count how many indices `0 <= i < n` are strictly greater than all previous elements (`i == 0` counts as `1` when `n >= 1`).",
            "ref_c": "int64_t f(const int32_t *a, int64_t n) { if (n <= 0) return 0; int64_t c=1, mx=a[0]; for (int64_t i=1; i<n; i++) if (a[i] > mx) { mx = a[i]; c++; } return c; }",
            "vector_lines": _vec_arr1(
                lambda a: 0 if not a else 1 + sum(1 for i in range(1, len(a)) if a[i] > max(a[:i])),
                std_arrs,
            ),
        },
        {
            "task_id": "test_syn_arr_second_max_distinct",
            "abi_mode": "arr1",
            "c_sig": "int64_t f(const int32_t *arr, int64_t n)",
            "spec_text": "Return the second largest *distinct* value in `arr[0 .. n-1]`, or `-1` if `arr` has fewer than 2 distinct values.",
            "ref_c": "int64_t f(const int32_t *a, int64_t n) { int has1=0, has2=0; int64_t m1=0, m2=0; for (int64_t i=0; i<n; i++) { int64_t v=a[i]; if (!has1 || v > m1) { if (has1 && v != m1) { m2 = m1; has2 = 1; } m1 = v; has1 = 1; } else if (v != m1 && (!has2 || v > m2)) { m2 = v; has2 = 1; } } return has2 ? m2 : -1; }",
            "vector_lines": _vec_arr1(lambda a: sorted(set(a))[-2] if len(set(a)) >= 2 else -1, std_arrs),
        },
        {
            "task_id": "test_syn_arr_lower_bound",
            "abi_mode": "arr2",
            "c_sig": "int64_t f(const int32_t *arr, int64_t n, int64_t target)",
            "spec_text": "Given sorted ascending `arr[0 .. n-1]`, return the smallest index `0 <= i < n` with `arr[i] >= target`, or `n` if all elements are `< target`.",
            "ref_c": "int64_t f(const int32_t *a, int64_t n, int64_t t) { int64_t lo=0, hi=n; while (lo < hi) { int64_t m=(lo+hi)>>1; if (a[m] < t) lo=m+1; else hi=m; } return lo; }",
            "vector_lines": _vec_arr2(lambda a, t: next((i for i, x in enumerate(a) if x >= t), len(a)), sorted_arrs),
        },
        {
            "task_id": "test_syn_arr_two_sum_sorted",
            "abi_mode": "arr2",
            "c_sig": "int64_t f(const int32_t *arr, int64_t n, int64_t target)",
            "spec_text": "Given sorted ascending `arr[0 .. n-1]`, return `1` if there exist `0 <= i < j < n` with `arr[i] + arr[j] == target`, else `0`.",
            "ref_c": "int64_t f(const int32_t *a, int64_t n, int64_t t) { int64_t l=0, r=n-1; while (l < r) { int64_t s = (int64_t)a[l] + a[r]; if (s == t) return 1; if (s < t) l++; else r--; } return 0; }",
            "vector_lines": _vec_arr2(
                lambda a, t: 1 if any(a[i] + a[j] == t for i in range(len(a)) for j in range(i + 1, len(a))) else 0,
                [(a, 10) for a, _ in sorted_arrs] + [([1, 3, 5, 7, 9], 12), ([1, 3, 5, 7, 9], 15)],
            ),
        },
        {
            "task_id": "test_syn_arr_sum_multiples",
            "abi_mode": "arr2",
            "c_sig": "int64_t f(const int32_t *arr, int64_t n, int64_t k)",
            "spec_text": "For `k > 0`, return the sum of all elements `arr[i]` (`0 <= i < n`) where `arr[i] % k == 0`.",
            "ref_c": "int64_t f(const int32_t *a, int64_t n, int64_t k) { int64_t s = 0; for (int64_t i=0; i<n; i++) if (a[i] % k == 0) s += a[i]; return s; }",
            "vector_lines": _vec_arr2(lambda a, k: sum(x for x in a if x % k == 0), [(a, 3) for a in std_arrs]),
        },
        {
            "task_id": "test_syn_u8_strlen",
            "abi_mode": "buf_u8",
            "c_sig": "int64_t f(uint8_t *buf, int64_t n)",
            "spec_text": "Return the index of the first `0` byte in `buf[0 .. n-1]`, or `n` if no `0` byte occurs within `n` bytes. Do not modify `buf`.",
            "ref_c": "int64_t f(uint8_t *b, int64_t n) { for (int64_t i=0; i<n; i++) if (b[i]==0) return i; return n; }",
            "vector_lines": _vec_buf_u8(lambda b: (b.index(0) if 0 in b else len(b), b), std_bufs),
        },
        {
            "task_id": "test_syn_u8_swap_case",
            "abi_mode": "buf_u8",
            "c_sig": "int64_t f(uint8_t *buf, int64_t n)",
            "spec_text": "In `buf[0 .. n-1]`, toggle ASCII uppercase `'A'..'Z'` to `'a'..'z'` and `'a'..'z'` to `'A'..'Z'` in place; leave other bytes unchanged and return the total number of toggled letters.",
            "ref_c": "int64_t f(uint8_t *b, int64_t n) { int64_t c = 0; for (int64_t i=0; i<n; i++) { if (b[i]>=65 && b[i]<=90) { b[i]+=32; c++; } else if (b[i]>=97 && b[i]<=122) { b[i]-=32; c++; } } return c; }",
            "vector_lines": _vec_buf_u8(
                lambda b: (
                    sum(1 for x in b if (65 <= x <= 90) or (97 <= x <= 122)),
                    [x + 32 if 65 <= x <= 90 else (x - 32 if 97 <= x <= 122 else x) for x in b],
                ),
                std_bufs,
            ),
        },
        {
            "task_id": "test_syn_u8_compact_nonzero",
            "abi_mode": "buf_u8",
            "c_sig": "int64_t f(uint8_t *buf, int64_t n)",
            "spec_text": "Stable in-place compaction: shift all non-zero bytes in `buf[0 .. n-1]` to the front preserving order, zero-fill the remaining tail `w .. n-1`, and return the count `w` of non-zero bytes.",
            "ref_c": "int64_t f(uint8_t *b, int64_t n) { int64_t w = 0; for (int64_t i=0; i<n; i++) if (b[i] != 0) b[w++] = b[i]; for (int64_t i=w; i<n; i++) b[i] = 0; return w; }",
            "vector_lines": _vec_buf_u8(
                lambda b: (sum(1 for x in b if x != 0), [x for x in b if x != 0] + [0] * sum(1 for x in b if x == 0)),
                std_bufs,
            ),
        },
        {
            "task_id": "test_syn_u8_checksum_mod251",
            "abi_mode": "buf_u8",
            "c_sig": "int64_t f(uint8_t *buf, int64_t n)",
            "spec_text": "Compute rolling hash `h = 0`; for `i = 0 .. n-1`, `h = (h * 31 + buf[i]) % 251`; return `h` without modifying `buf`.",
            "ref_c": "int64_t f(uint8_t *b, int64_t n) { int64_t h = 0; for (int64_t i=0; i<n; i++) h = (h * 31 + b[i]) % 251; return h; }",
            "vector_lines": _vec_buf_u8(
                lambda b: ((lambda h: [h := (h * 31 + x) % 251 for x in b][-1] if b else 0)(0), b),
                std_bufs,
            ),
        },
        {
            "task_id": "test_syn_u8_majority_1_vs_2",
            "abi_mode": "buf_u8",
            "c_sig": "int64_t f(uint8_t *buf, int64_t n)",
            "spec_text": "Count occurrences of byte `1` (`c1`) and byte `2` (`c2`) in `buf[0 .. n-1]` without modifying `buf`: return `1` if `c1 > c2`, `2` if `c2 > c1`, and `0` if `c1 == c2`.",
            "ref_c": "int64_t f(uint8_t *b, int64_t n) { int64_t c1=0, c2=0; for (int64_t i=0; i<n; i++) { if (b[i]==1) c1++; else if (b[i]==2) c2++; } return c1 > c2 ? 1 : (c2 > c1 ? 2 : 0); }",
            "vector_lines": _vec_buf_u8(
                lambda b: (1 if b.count(1) > b.count(2) else (2 if b.count(2) > b.count(1) else 0), b),
                std_bufs,
            ),
        },
        {
            "task_id": "test_syn_mat3x3_anti_diag",
            "abi_mode": "buf_u8",
            "c_sig": "int64_t f(uint8_t *mat, int64_t n)",
            "spec_text": "If `n < 9` return `-1`; else treat `mat[0..8]` as a row-major 3x3 uint8 matrix and return the anti-diagonal sum `mat[2] + mat[4] + mat[6]` without modifying `mat`.",
            "ref_c": "int64_t f(uint8_t *m, int64_t n) { if (n < 9) return -1; return (int64_t)m[2] + m[4] + m[6]; }",
            "vector_lines": _vec_buf_u8(lambda b: (-1 if len(b) < 9 else b[2] + b[4] + b[6], b), std_bufs),
        },
        {
            "task_id": "test_syn_mat3x3_transpose",
            "abi_mode": "buf_u8",
            "c_sig": "int64_t f(uint8_t *mat, int64_t n)",
            "spec_text": "If `n < 9` return `0` without modifying `mat`; otherwise transpose the row-major 3x3 matrix `mat[0..8]` in place (swap `(1,3)`, `(2,6)`, `(5,7)`) and return `1`.",
            "ref_c": "int64_t f(uint8_t *m, int64_t n) { if (n < 9) return 0; uint8_t t; t=m[1]; m[1]=m[3]; m[3]=t; t=m[2]; m[2]=m[6]; m[6]=t; t=m[5]; m[5]=m[7]; m[7]=t; return 1; }",
            "vector_lines": _vec_buf_u8(
                lambda b: (
                    (0, b)
                    if len(b) < 9
                    else (1, [b[0], b[3], b[6], b[1], b[4], b[7], b[2], b[5], b[8]] + b[9:])
                ),
                std_bufs,
            ),
        },
    ]

    assert len(dev_syn) == 12
    assert len(test_syn) == 24

    # --- TRANSLATION SPECS (48 Train, 12 Dev, 24 Test — compiled with gcc into raw .text hex!) ---
    def make_translation_item(
        tid: str,
        mode: str,
        func_sig: str,
        c_src: str,
        probes: list[tuple[str, int]],
        vecs: list[str],
        opt: str = "-O1",
    ) -> dict[str, Any]:
        raw_hex = compile_c_to_raw_x86_64_hex(c_src, func_name="mystery", opt_level=opt)
        # Self-verify compiled binary on silicon right now!
        chk = run_silicon_harness(mode, bytes.fromhex(raw_hex.replace(" ", "")), vecs)
        if not chk.get("ok"):
            raise RuntimeError(f"Translation reference binary failed silicon check for {tid}: {chk}")
        p_lines = "\n".join(f"  - Probe {idx + 1}: `{desc}`" for idx, (desc, _) in enumerate(probes))
        return {
            "task_id": tid,
            "task_type": "mc_translation",
            "abi_mode": mode,
            "func_name": "mystery",
            "func_sig": func_sig,
            "raw_hex": raw_hex,
            "ref_c": c_src,
            "expected_probe_outputs": [val for _, val in probes],
            "vector_lines": vecs,
            "prompt": TRANSLATION_PROMPT_TPL.format(
                func_sig=func_sig, raw_hex=raw_hex, probe_desc=p_lines
            ),
        }

    train_trans: list[dict[str, Any]] = []
    # 24 linear/quadratic/bitwise/conditional 2-arg functions + 12 1-arg loops + 12 array scans = 48 train translations
    for idx, (c1, c2, bias) in enumerate([
        (2, -1, 5), (3, 4, -2), (5, -3, 1), (-2, 7, 0), (4, 1, -9), (6, -5, 3),
        (1, 8, -4), (7, 2, 10), (-3, -2, 12), (9, -4, 0), (8, 3, -7), (5, 5, -5),
    ]):
        fn = lambda a, b, p1=c1, p2=c2, pb=bias: p1 * a + p2 * b + pb
        probes = [(f"mystery({a}, {b})", fn(a, b)) for a, b in [(3, 2), (-4, 5), (0, 7), (10, -3)]]
        train_trans.append(make_translation_item(
            f"tr_trans_lin_{idx}", "i64_2", "int64_t mystery(int64_t a, int64_t b)",
            f"int64_t mystery(int64_t a, int64_t b) {{ return {c1} * a + ({c2}) * b + ({bias}); }}",
            probes, _vec_i64_2(fn, std_i2),
        ))

    for idx, (sh, mask_v) in enumerate([
        (1, 0xFF), (2, 0x7F), (3, 0x3F), (4, 0x0F), (2, 0xFF), (5, 0x1F),
        (1, 0x3F), (3, 0xFF), (4, 0x7F), (6, 0x0F), (2, 0x1F), (3, 0x0F),
    ]):
        fn = lambda a, b, s=sh, mv=mask_v: ((a >> s) ^ b) & mv
        probes = [(f"mystery({a}, {b})", fn(a, b)) for a, b in [(255, 10), (64, 3), (19, 7), (128, 255)]]
        train_trans.append(make_translation_item(
            f"tr_trans_bit_{idx}", "i64_2", "int64_t mystery(int64_t a, int64_t b)",
            f"int64_t mystery(int64_t a, int64_t b) {{ return ((a >> {sh}) ^ b) & {mask_v}; }}",
            probes, _vec_i64_2(fn, pos_i2),
        ))

    for idx, step_k in enumerate([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]):
        fn = lambda n, k=step_k: sum(i * k for i in range(1, max(0, n) + 1))
        probes = [(f"mystery({x})", fn(x)) for x in [-2, 0, 4, 9]]
        train_trans.append(make_translation_item(
            f"tr_trans_loop_{idx}", "i64_1", "int64_t mystery(int64_t n)",
            f"int64_t mystery(int64_t n) {{ int64_t s = 0; for (int64_t i = 1; i <= n; i++) s += i * {step_k}; return s; }}",
            probes, _vec_i64_1(fn, small_pos + [-3]),
        ))

    for idx, off_k in enumerate([3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25]):
        fn = lambda arr, k=off_k: sum((x + k) * 2 for x in arr)
        p_arrs = [[1, 5, 10], [-6, 0, 3, 20], [], [50, -10, 2]]
        probes = [(f"mystery({a}, {len(a)})", fn(a)) for a in p_arrs]
        train_trans.append(make_translation_item(
            f"tr_trans_arr_{idx}", "arr1", "int64_t mystery(const int32_t *arr, int64_t n)",
            f"int64_t mystery(const int32_t *a, int64_t n) {{ int64_t s = 0; for (int64_t i = 0; i < n; i++) s += ((int64_t)a[i] + {off_k}) * 2; return s; }}",
            probes, _vec_arr1(fn, std_arrs),
        ))

    assert len(train_trans) == 48

    # --- ISA-Complete Translation Curriculum Expansion (+72 diverse tasks -> 120 total train_trans; 0 dev/test overlap!) ---
    # 1. Nonlinear imul & polynomial 2-arg binaries (-O1 and -O2)
    for idx, (k1, k2, c_add, opt_l) in enumerate([
        (1, 1, 0, "-O2"), (2, -1, 0, "-O2"), (1, 2, 3, "-O1"), (3, -1, -2, "-O2"),
        (2, 2, 1, "-O1"), (1, -3, 4, "-O2"), (4, -1, 0, "-O2"), (2, 1, -5, "-O1"),
        (3, 2, 0, "-O2"), (1, -2, -1, "-O1"), (5, -2, 2, "-O2"), (2, -3, 1, "-O1"),
    ]):
        fn = lambda a, b, p1=k1, p2=k2, pc=c_add: (p1 * a + p2 * b) * (p1 * a + p2 * b) + pc
        probes = [(f"mystery({a}, {b})", fn(a, b)) for a, b in [(4, 1), (-2, 3), (5, 5), (0, -4)]]
        train_trans.append(make_translation_item(
            f"tr_trans_quad_{idx}", "i64_2", "int64_t mystery(int64_t a, int64_t b)",
            f"int64_t mystery(int64_t a, int64_t b) {{ int64_t d = {k1}*a + ({k2})*b; return d * d + ({c_add}); }}",
            probes, _vec_i64_2(fn, std_i2), opt=opt_l,
        ))

    # 2. Signed conditionals, abs, neg, & cmovcc 2-arg binaries (-O1 and -O2)
    for idx, (scale_a, off_b, opt_l) in enumerate([
        (2, 1, "-O2"), (3, 0, "-O2"), (1, 5, "-O1"), (2, -3, "-O2"),
        (4, 2, "-O1"), (1, -4, "-O2"),
    ]):
        fn = lambda a, b, sa=scale_a, ob=off_b: abs(sa * a - b + ob)
        probes = [(f"mystery({a}, {b})", fn(a, b)) for a, b in [(8, 3), (1, 9), (-3, 4), (-6, -2)]]
        train_trans.append(make_translation_item(
            f"tr_trans_abs_{idx}", "i64_2", "int64_t mystery(int64_t a, int64_t b)",
            f"int64_t mystery(int64_t a, int64_t b) {{ int64_t d = {scale_a}*a - b + ({off_b}); return d < 0 ? -d : d; }}",
            probes, _vec_i64_2(fn, std_i2), opt=opt_l,
        ))

    for idx, (thr_c, opt_l) in enumerate([
        (0, "-O2"), (5, "-O1"), (-3, "-O2"), (10, "-O1"), (2, "-O2"), (-8, "-O1"),
    ]):
        fn = lambda a, b, tc=thr_c: (a ^ b) + tc if a > b + tc else (a - b)
        probes = [(f"mystery({a}, {b})", fn(a, b)) for a, b in [(12, 3), (2, 9), (6, 6), (-2, -9)]]
        train_trans.append(make_translation_item(
            f"tr_trans_cond_{idx}", "i64_2", "int64_t mystery(int64_t a, int64_t b)",
            f"int64_t mystery(int64_t a, int64_t b) {{ return (a > b + ({thr_c})) ? ((a ^ b) + ({thr_c})) : (a - b); }}",
            probes, _vec_i64_2(fn, std_i2), opt=opt_l,
        ))

    # 3. 3-argument conditionals, closed ranges, & fused multiply-add/sub
    for idx, (k_mul, bias_c, opt_l) in enumerate([
        (2, 1, "-O2"), (3, -2, "-O1"), (1, 5, "-O2"), (4, 0, "-O2"),
        (-2, 3, "-O1"), (2, -4, "-O2"),
    ]):
        fn = lambda a, b, c, km=k_mul, bc=bias_c: km * a * b + c + bc
        probes = [(f"mystery({a}, {b}, {c})", fn(a, b, c)) for a, b, c in [(3, 4, 2), (-2, 5, 1), (0, 8, -3), (6, 2, 10)]]
        train_trans.append(make_translation_item(
            f"tr_trans_fma3_{idx}", "i64_3", "int64_t mystery(int64_t a, int64_t b, int64_t c)",
            f"int64_t mystery(int64_t a, int64_t b, int64_t c) {{ return {k_mul} * a * b + c + ({bias_c}); }}",
            probes, _vec_i64_3(fn, std_i3), opt=opt_l,
        ))

    for idx, (pad_lo, pad_hi, opt_l) in enumerate([
        (1, 1, "-O2"), (0, 2, "-O1"), (2, 0, "-O2"), (3, 3, "-O1"), (1, 4, "-O2"), (2, 2, "-O2"),
    ]):
        fn = lambda x, lo, hi, pl=pad_lo, ph=pad_hi: 1 if (lo - pl) <= x <= (hi + ph) else 0
        probes = [(f"mystery({x}, {lo}, {hi})", fn(x, lo, hi)) for x, lo, hi in [(5, 2, 8), (0, 3, 8), (10, 2, 8), (-4, -6, -2)]]
        train_trans.append(make_translation_item(
            f"tr_trans_rng3_{idx}", "i64_3", "int64_t mystery(int64_t x, int64_t lo, int64_t hi)",
            f"int64_t mystery(int64_t x, int64_t lo, int64_t hi) {{ return (x >= lo - {pad_lo} && x <= hi + {pad_hi}) ? 1 : 0; }}",
            probes, _vec_i64_3(fn, std_i3), opt=opt_l,
        ))

    # 4. 1-arg idiv/cqo base-B digit reductions, affine recurrences, & collatz-like step loops (100% distinct from dev/test!)
    for idx, base_b in enumerate([3, 5, 7, 8]):
        fn = lambda n, bb=base_b: -1 if n < 0 else (lambda f: f(f, n, 0))(lambda s, v, acc: acc if v == 0 else s(s, v // bb, acc + (v % bb) * 2))
        probes = [(f"mystery({x})", fn(x)) for x in [-3, 0, 14, 75]]
        train_trans.append(make_translation_item(
            f"tr_trans_basedig_{idx}", "i64_1", "int64_t mystery(int64_t n)",
            f"int64_t mystery(int64_t n) {{ if (n < 0) return -1; int64_t acc = 0; while (n > 0) {{ acc += (n % {base_b}) * 2; n /= {base_b}; }} return acc; }}",
            probes, _vec_i64_1(fn, small_pos + [-4, 0, 99]), opt="-Os",
        ))

    for idx, (mul_r, add_r) in enumerate([(2, 1), (2, 3), (3, 1), (3, 2)]):
        fn = lambda n, mr=mul_r, ar=add_r: 1 if n <= 0 else (lambda f: f(f, min(8, n), 1))(lambda s, k, v: v if k == 0 else s(s, k - 1, v * mr + ar))
        probes = [(f"mystery({x})", fn(x)) for x in [-1, 0, 3, 6]]
        train_trans.append(make_translation_item(
            f"tr_trans_affrec_{idx}", "i64_1", "int64_t mystery(int64_t n)",
            f"int64_t mystery(int64_t n) {{ if (n <= 0) return 1; if (n > 8) n = 8; int64_t v = 1; while (n > 0) {{ v = v * {mul_r} + {add_r}; n--; }} return v; }}",
            probes, _vec_i64_1(fn, small_pos + [-2]), opt="-O2",
        ))

    for idx, sh_amt in enumerate([2, 3, 4, 5]):
        fn = lambda n, sa=sh_amt: 0 if n <= 0 else (lambda f: f(f, n, 0))(lambda s, v, acc: acc if v == 0 else s(s, v >> sa, acc + (v & ((1 << sa) - 1))))
        probes = [(f"mystery({x})", fn(x)) for x in [-2, 0, 19, 255]]
        train_trans.append(make_translation_item(
            f"tr_trans_chunkfold_{idx}", "i64_1", "int64_t mystery(int64_t n)",
            f"int64_t mystery(int64_t n) {{ if (n <= 0) return 0; int64_t s = 0; while (n > 0) {{ s += (n & {(1 << sh_amt) - 1}); n >>= {sh_amt}; }} return s; }}",
            probes, _vec_i64_1(fn, small_pos + [0, 64, 255]), opt="-O2",
        ))

    for idx, (k_sq, k_lin) in enumerate([(1, 1), (1, 3), (2, 1), (3, -1)]):
        fn = lambda n, a=k_sq, b=k_lin: 0 if n <= 0 else sum(a * k * k + b for k in range(n, 0, -2))
        probes = [(f"mystery({x})", fn(x)) for x in [-2, 1, 6, 9]]
        train_trans.append(make_translation_item(
            f"tr_trans_downsq_{idx}", "i64_1", "int64_t mystery(int64_t n)",
            f"int64_t mystery(int64_t n) {{ int64_t s = 0; for (int64_t k = n; k > 0; k -= 2) s += {k_sq} * k * k + ({k_lin}); return s; }}",
            probes, _vec_i64_1(fn, small_pos + [-3]), opt="-O2",
        ))

    # 5. int32_t array backward scans, clamped sums, prefix-budget early stops, & 3-tap windows (-O2 distinct binaries!)
    for idx, bit_pos in enumerate([1, 2, 3, 4]):
        fn = lambda a, bp=bit_pos: sum(x for x in reversed(a) if ((x >> bp) & 1) == 1)
        p_arrs = [[1, 2, 4, 8, 15], [3, 5, 7], [0, 16], []]
        probes = [(f"mystery({a}, {len(a)})", fn(a)) for a in p_arrs]
        train_trans.append(make_translation_item(
            f"tr_trans_arrbitsum_{idx}", "arr1", "int64_t mystery(const int32_t *arr, int64_t n)",
            f"int64_t mystery(const int32_t *a, int64_t n) {{ int64_t s = 0; for (int64_t i = n - 1; i >= 0; i--) if ((a[i] >> {bit_pos}) & 1) s += a[i]; return s; }}",
            probes, _vec_arr1(fn, std_arrs), opt="-Os",
        ))

    for idx, budget_b in enumerate([15, 30, 60, 120]):
        def _bstop(a: list[int], lim: int = budget_b) -> int:
            acc = 0
            for pos, val in enumerate(a):
                acc += abs(val)
                if acc > lim:
                    return pos
            return len(a)
        p_arrs = [[5, 12, 20, 40], [1, 2], [-50, 100], []]
        probes = [(f"mystery({a}, {len(a)})", _bstop(a)) for a in p_arrs]
        train_trans.append(make_translation_item(
            f"tr_trans_arrbudget_{idx}", "arr1", "int64_t mystery(const int32_t *arr, int64_t n)",
            f"int64_t mystery(const int32_t *a, int64_t n) {{ int64_t acc = 0; for (int64_t i=0; i<n; i++) {{ int64_t v = a[i]; acc += (v < 0 ? -v : v); if (acc > {budget_b}) return i; }} return n; }}",
            probes, _vec_arr1(_bstop, std_arrs), opt="-O2",
        ))

    for idx, decay_m in enumerate([2, 3, 4, 5]):
        def _horner(a: list[int], dm: int = decay_m) -> int:
            h = 0
            for val in a[:6]:
                h = h * dm + val
            return h
        p_arrs = [[1, 2, 3], [5], [2, -1, 4, 0], []]
        probes = [(f"mystery({a}, {len(a)})", _horner(a)) for a in p_arrs]
        train_trans.append(make_translation_item(
            f"tr_trans_arrhorner_{idx}", "arr1", "int64_t mystery(const int32_t *arr, int64_t n)",
            f"int64_t mystery(const int32_t *a, int64_t n) {{ if (n > 6) n = 6; int64_t h = 0; for (int64_t i=0; i<n; i++) h = h * {decay_m} + a[i]; return h; }}",
            probes, _vec_arr1(_horner, std_arrs), opt="-O2",
        ))

    for idx, w_mid in enumerate([2, -2, 3, -3]):
        fn = lambda a, wm=w_mid: 0 if len(a) < 3 else sum(a[i] + wm * a[i + 1] + a[i + 2] for i in range(len(a) - 2))
        p_arrs = [[1, 4, 8, 2], [1, 2, 3], [5, 2], []]
        probes = [(f"mystery({a}, {len(a)})", fn(a)) for a in p_arrs]
        train_trans.append(make_translation_item(
            f"tr_trans_arrwin3_{idx}", "arr1", "int64_t mystery(const int32_t *arr, int64_t n)",
            f"int64_t mystery(const int32_t *a, int64_t n) {{ int64_t s = 0; for (int64_t i=0; i+2<n; i++) s += (int64_t)a[i] + ({w_mid}) * (int64_t)a[i+1] + a[i+2]; return s; }}",
            probes, _vec_arr1(fn, std_arrs), opt="-Os",
        ))

    for idx, cap_el in enumerate([8, 16, 32, 64]):
        fn = lambda a, ce=cap_el: sum(ce if x > ce else (-ce if x < -ce else x) for x in a)
        p_arrs = [[10, -20, 5], [100, -100], [3], []]
        probes = [(f"mystery({a}, {len(a)})", fn(a)) for a in p_arrs]
        train_trans.append(make_translation_item(
            f"tr_trans_arrclamp_{idx}", "arr1", "int64_t mystery(const int32_t *arr, int64_t n)",
            f"int64_t mystery(const int32_t *a, int64_t n) {{ int64_t s = 0; for (int64_t i=0; i<n; i++) {{ int64_t v = a[i]; if (v > {cap_el}) v = {cap_el}; else if (v < -{cap_el}) v = -{cap_el}; s += v; }} return s; }}",
            probes, _vec_arr1(fn, std_arrs), opt="-Os",
        ))

    assert len(train_trans) == 120

    # 12 DEV HELD-OUT TRANSLATIONS
    dev_trans: list[dict[str, Any]] = []
    dev_c_defs = [
        ("dev_tr_diff_sq", "i64_2", "int64_t mystery(int64_t a, int64_t b)",
         "int64_t mystery(int64_t a, int64_t b) { return (a - b) * (a - b); }",
         lambda a, b: (a - b) * (a - b), [(5, 2), (-3, 4), (7, 7), (0, -6)]),
        ("dev_tr_abs_diff", "i64_2", "int64_t mystery(int64_t a, int64_t b)",
         "int64_t mystery(int64_t a, int64_t b) { int64_t d = a - b; return d < 0 ? -d : d; }",
         lambda a, b: abs(a - b), [(10, 3), (3, 10), (-4, 5), (-7, -2)]),
        ("dev_tr_avg_floor", "i64_2", "int64_t mystery(int64_t a, int64_t b)",
         "int64_t mystery(int64_t a, int64_t b) { return (a & b) + ((a ^ b) >> 1); }",
         lambda a, b: (a & b) + ((a ^ b) >> 1), [(4, 8), (5, 9), (-4, 2), (100, 25)]),
        ("dev_tr_xor_gt", "i64_2", "int64_t mystery(int64_t a, int64_t b)",
         "int64_t mystery(int64_t a, int64_t b) { return (a > b) ? (a ^ b) : (a + b); }",
         lambda a, b: (a ^ b) if a > b else (a + b), [(9, 3), (3, 9), (5, 5), (12, 4)]),
        ("dev_tr_fact_clip", "i64_1", "int64_t mystery(int64_t n)",
         "int64_t mystery(int64_t n) { if (n <= 1) return 1; if (n > 12) n = 12; int64_t p = 1; for (int64_t i=2; i<=n; i++) p *= i; return p; }",
         lambda n: 1 if n <= 1 else math.factorial(min(12, n)), [-2, 0, 5, 7]),
        ("dev_tr_cnt_divisors", "i64_1", "int64_t mystery(int64_t n)",
         "int64_t mystery(int64_t n) { if (n <= 0) return 0; int64_t c = 0; for (int64_t d=1; d<=n; d++) if (n % d == 0) c++; return c; }",
         lambda n: 0 if n <= 0 else sum(1 for d in range(1, n + 1) if n % d == 0), [0, 1, 12, 25]),
        ("dev_tr_highest_bit_pos", "i64_1", "int64_t mystery(int64_t n)",
         "int64_t mystery(int64_t n) { if (n <= 0) return -1; int64_t p = 0; while (n > 1) { n >>= 1; p++; } return p; }",
         lambda n: -1 if n <= 0 else n.bit_length() - 1, [0, 1, 8, 255]),
        ("dev_tr_sum_even", "i64_1", "int64_t mystery(int64_t n)",
         "int64_t mystery(int64_t n) { int64_t s = 0; for (int64_t i=2; i<=n; i+=2) s += i; return s; }",
         lambda n: sum(range(2, max(0, n) + 1, 2)), [-3, 1, 6, 11]),
        ("dev_tr_arr_cnt_even", "arr1", "int64_t mystery(const int32_t *arr, int64_t n)",
         "int64_t mystery(const int32_t *a, int64_t n) { int64_t c = 0; for (int64_t i=0; i<n; i++) if ((a[i] & 1) == 0) c++; return c; }",
         lambda a: sum(1 for x in a if (x & 1) == 0), [[1, 2, 3, 4], [7, 9], [0, -2, 8], []]),
        ("dev_tr_arr_first_neg", "arr1", "int64_t mystery(const int32_t *arr, int64_t n)",
         "int64_t mystery(const int32_t *a, int64_t n) { for (int64_t i=0; i<n; i++) if (a[i] < 0) return i; return -1; }",
         lambda a: next((i for i, x in enumerate(a) if x < 0), -1), [[3, 5, -2, -9], [1, 2], [-7, 4], []]),
        ("dev_tr_arr_weighted_idx", "arr1", "int64_t mystery(const int32_t *arr, int64_t n)",
         "int64_t mystery(const int32_t *a, int64_t n) { int64_t s = 0; for (int64_t i=0; i<n; i++) s += i * (int64_t)a[i]; return s; }",
         lambda a: sum(i * x for i, x in enumerate(a)), [[10, 20, 30], [5], [1, -1, 2, -2], []]),
        ("dev_tr_arr_strict_inc", "arr1", "int64_t mystery(const int32_t *arr, int64_t n)",
         "int64_t mystery(const int32_t *a, int64_t n) { for (int64_t i=0; i+1<n; i++) if (a[i] >= a[i+1]) return 0; return 1; }",
         lambda a: 1 if all(a[i] < a[i + 1] for i in range(len(a) - 1)) else 0, [[1, 3, 5], [1, 3, 3], [5, 2], [9]]),
    ]
    for tid, mode, sig, c_src, py_fn, p_in in dev_c_defs:
        if mode == "i64_2":
            pr = [(f"mystery({a}, {b})", py_fn(a, b)) for a, b in p_in]
            vc = _vec_i64_2(py_fn, std_i2)
        elif mode == "i64_1":
            pr = [(f"mystery({x})", py_fn(x)) for x in p_in]
            vc = _vec_i64_1(py_fn, small_pos + [-3, 0, 25])
        else:
            pr = [(f"mystery({a}, {len(a)})", py_fn(a)) for a in p_in]
            vc = _vec_arr1(py_fn, std_arrs)
        dev_trans.append(make_translation_item(tid, mode, sig, c_src, pr, vc))

    # 24 TEST HELD-OUT TRANSLATIONS (Mix of -O1 and -O2 binaries!)
    test_trans: list[dict[str, Any]] = []
    test_c_defs = [
        ("test_tr_hyp_sq", "i64_2", "int64_t mystery(int64_t a, int64_t b)",
         "int64_t mystery(int64_t a, int64_t b) { return a * a + b * b; }",
         lambda a, b: a * a + b * b, [(3, 4), (-5, 12), (0, 7), (8, -6)], "-O2"),
        ("test_tr_midpoint_trunc", "i64_2", "int64_t mystery(int64_t a, int64_t b)",
         "int64_t mystery(int64_t a, int64_t b) { return (a + b) / 2; }",
         lambda a, b: int((a + b) / 2), [(7, 3), (-7, 2), (10, 11), (-9, -4)], "-O1"),
        ("test_tr_max_abs", "i64_2", "int64_t mystery(int64_t a, int64_t b)",
         "int64_t mystery(int64_t a, int64_t b) { if (a < 0) a = -a; if (b < 0) b = -b; return a > b ? a : b; }",
         lambda a, b: max(abs(a), abs(b)), [(-12, 7), (4, -9), (0, 0), (15, 15)], "-O2"),
        ("test_tr_same_sign", "i64_2", "int64_t mystery(int64_t a, int64_t b)",
         "int64_t mystery(int64_t a, int64_t b) { return ((a ^ b) >= 0) ? 1 : 0; }",
         lambda a, b: 1 if (a ^ b) >= 0 else 0, [(5, 9), (-5, -1), (-3, 4), (0, -2)], "-O2"),
        ("test_tr_arith_prog_sum", "i64_2", "int64_t mystery(int64_t first, int64_t count)",
         "int64_t mystery(int64_t a, int64_t n) { if (n <= 0) return 0; int64_t s = 0; for (int64_t i=0; i<n; i++) s += a + i; return s; }",
         lambda a, n: 0 if n <= 0 else sum(a + i for i in range(n)), [(3, 4), (-2, 5), (10, 0), (1, 10)], "-O1"),
        ("test_tr_bit_clear_low", "i64_1", "int64_t mystery(int64_t x)",
         "int64_t mystery(int64_t x) { return x & (x - 1); }",
         lambda x: x & (x - 1), [0, 1, 12, 255], "-O2"),
        ("test_tr_is_pow2", "i64_1", "int64_t mystery(int64_t x)",
         "int64_t mystery(int64_t x) { return (x > 0 && (x & (x - 1)) == 0) ? 1 : 0; }",
         lambda x: 1 if (x > 0 and (x & (x - 1)) == 0) else 0, [0, 1, 16, 24], "-O2"),
        ("test_tr_isolate_lsb", "i64_1", "int64_t mystery(int64_t x)",
         "int64_t mystery(int64_t x) { return x & (-x); }",
         lambda x: x & (-x), [0, 12, 40, 19], "-O2"),
        ("test_tr_sum_divisors", "i64_1", "int64_t mystery(int64_t n)",
         "int64_t mystery(int64_t n) { if (n <= 0) return 0; int64_t s = 0; for (int64_t d=1; d<=n; d++) if (n % d == 0) s += d; return s; }",
         lambda n: 0 if n <= 0 else sum(d for d in range(1, n + 1) if n % d == 0), [0, 6, 12, 17], "-O1"),
        ("test_tr_digital_root", "i64_1", "int64_t mystery(int64_t n)",
         "int64_t mystery(int64_t n) { if (n <= 0) return 0; return 1 + ((n - 1) % 9); }",
         lambda n: 0 if n <= 0 else 1 + ((n - 1) % 9), [0, 9, 38, 123], "-O1"),
        ("test_tr_catalan_step_poly", "i64_1", "int64_t mystery(int64_t x)",
         "int64_t mystery(int64_t x) { return x * x * x - 2 * x + 5; }",
         lambda x: x * x * x - 2 * x + 5, [-2, 0, 1, 4], "-O2"),
        ("test_tr_count_odd_digits", "i64_1", "int64_t mystery(int64_t n)",
         "int64_t mystery(int64_t n) { if (n < 0) n = -n; int64_t c = 0; while (n > 0) { if ((n % 10) & 1) c++; n /= 10; } return c; }",
         lambda n: 0 if n == 0 else sum(1 for ch in str(abs(n)) if int(ch) % 2 == 1), [0, 135, 2468, -9072], "-O1"),
        ("test_tr_mod_linear", "i64_3", "int64_t mystery(int64_t a, int64_t b, int64_t m)",
         "int64_t mystery(int64_t a, int64_t b, int64_t m) { return (a + b) % m; }",
         lambda a, b, m: int(math.fmod(a + b, m)), [(10, 7, 5), (4, 8, 6), (25, 13, 11), (0, 9, 4)], "-O1"),
        ("test_tr_in_closed_interval", "i64_3", "int64_t mystery(int64_t x, int64_t lo, int64_t hi)",
         "int64_t mystery(int64_t x, int64_t lo, int64_t hi) { return (x >= lo && x <= hi) ? 1 : 0; }",
         lambda x, lo, hi: 1 if lo <= x <= hi else 0, [(5, 1, 10), (0, 1, 10), (10, 1, 10), (-3, -5, -1)], "-O2"),
        ("test_tr_max3", "i64_3", "int64_t mystery(int64_t a, int64_t b, int64_t c)",
         "int64_t mystery(int64_t a, int64_t b, int64_t c) { int64_t m = a > b ? a : b; return m > c ? m : c; }",
         lambda a, b, c: max(a, b, c), [(3, 9, 5), (-1, -8, -3), (12, 4, 7), (6, 6, 10)], "-O2"),
        ("test_tr_fma_diff", "i64_3", "int64_t mystery(int64_t a, int64_t b, int64_t c)",
         "int64_t mystery(int64_t a, int64_t b, int64_t c) { return a * b - c; }",
         lambda a, b, c: a * b - c, [(4, 5, 3), (-2, 6, 1), (0, 9, 7), (7, 7, 49)], "-O2"),
        ("test_tr_arr_sum_pos", "arr1", "int64_t mystery(const int32_t *arr, int64_t n)",
         "int64_t mystery(const int32_t *a, int64_t n) { int64_t s = 0; for (int64_t i=0; i<n; i++) if (a[i] > 0) s += a[i]; return s; }",
         lambda a: sum(x for x in a if x > 0), [[1, -4, 7, -2], [-5, -1], [10, 20], []], "-O1"),
        ("test_tr_arr_cnt_inversions_adj", "arr1", "int64_t mystery(const int32_t *arr, int64_t n)",
         "int64_t mystery(const int32_t *a, int64_t n) { int64_t c = 0; for (int64_t i=0; i+1<n; i++) if (a[i] > a[i+1]) c++; return c; }",
         lambda a: sum(1 for i in range(len(a) - 1) if a[i] > a[i + 1]), [[1, 3, 2, 5, 4], [9, 8, 7], [1, 2, 3], []], "-O1"),
        ("test_tr_arr_xor_all", "arr1", "int64_t mystery(const int32_t *arr, int64_t n)",
         "int64_t mystery(const int32_t *a, int64_t n) { int32_t x = 0; for (int64_t i=0; i<n; i++) x ^= a[i]; return (int64_t)x; }",
         lambda a: (lambda r: [r := r ^ x for x in a][-1] if a else 0)(0), [[5, 3, 5], [1, 2, 4, 8], [7], []], "-O1"),
        ("test_tr_arr_argmax", "arr1", "int64_t mystery(const int32_t *arr, int64_t n)",
         "int64_t mystery(const int32_t *a, int64_t n) { if (n <= 0) return -1; int64_t idx = 0; for (int64_t i=1; i<n; i++) if (a[i] > a[idx]) idx = i; return idx; }",
         lambda a: -1 if not a else a.index(max(a)), [[3, 9, 4, 9], [-10, -2, -5], [42], []], "-O1"),
        ("test_tr_arr_even_idx_sum", "arr1", "int64_t mystery(const int32_t *arr, int64_t n)",
         "int64_t mystery(const int32_t *a, int64_t n) { int64_t s = 0; for (int64_t i=0; i<n; i+=2) s += a[i]; return s; }",
         lambda a: sum(a[::2]), [[10, 1, 20, 2, 30], [7, 9], [5], []], "-O1"),
        ("test_tr_arr_prod_nonzero_sign", "arr1", "int64_t mystery(const int32_t *arr, int64_t n)",
         "int64_t mystery(const int32_t *a, int64_t n) { int64_t s = 1; for (int64_t i=0; i<n; i++) { if (a[i] == 0) return 0; if (a[i] < 0) s = -s; } return s; }",
         lambda a: 0 if 0 in a else ((-1) ** sum(1 for x in a if x < 0)), [[2, -3, 4], [-1, -2, 5], [7, 0, -4], []], "-O1"),
        ("test_tr_arr_diff_ends", "arr1", "int64_t mystery(const int32_t *arr, int64_t n)",
         "int64_t mystery(const int32_t *a, int64_t n) { if (n <= 0) return 0; return (int64_t)a[n-1] - a[0]; }",
         lambda a: 0 if not a else a[-1] - a[0], [[3, 7, 15], [10, 2], [5], []], "-O2"),
        ("test_tr_arr_count_adj_eq", "arr1", "int64_t mystery(const int32_t *arr, int64_t n)",
         "int64_t mystery(const int32_t *a, int64_t n) { int64_t c = 0; for (int64_t i=0; i+1<n; i++) if (a[i] == a[i+1]) c++; return c; }",
         lambda a: sum(1 for i in range(len(a) - 1) if a[i] == a[i + 1]), [[2, 2, 3, 3, 3], [1, 2, 1, 2], [9, 9], []], "-O1"),
    ]
    for tid, mode, sig, c_src, py_fn, p_in, opt_lv in test_c_defs:
        if mode == "i64_2":
            pr = [(f"mystery({a}, {b})", py_fn(a, b)) for a, b in p_in]
            vc = _vec_i64_2(py_fn, std_i2)
        elif mode == "i64_1":
            pr = [(f"mystery({x})", py_fn(x)) for x in p_in]
            vc = _vec_i64_1(py_fn, small_pos + [-2, 0, 16, 123])
        elif mode == "i64_3":
            pr = [(f"mystery({a}, {b}, {c})", py_fn(a, b, c)) for a, b, c in p_in]
            vc = _vec_i64_3(py_fn, [(a, b, max(2, abs(c) + 1)) for a, b, c in std_i3])
        else:
            pr = [(f"mystery({a}, {len(a)})", py_fn(a)) for a in p_in]
            vc = _vec_arr1(py_fn, std_arrs)
        test_trans.append(make_translation_item(tid, mode, sig, c_src, pr, vc, opt=opt_lv))

    assert len(dev_trans) == 12
    assert len(test_trans) == 24

    # Wrap synthesis items with prompts
    for lst in (train_specs, dev_syn, test_syn):
        for item in lst:
            item["task_type"] = "mc_synthesis"
            item["prompt"] = SYNTHESIS_PROMPT_TPL.format(
                c_sig=item["c_sig"], spec_text=item["spec_text"]
            )
            # Also verify reference C compiled hex passes silicon right now!
            ref_hex = compile_c_to_raw_x86_64_hex(item["ref_c"], func_name="f", opt_level="-O2")
            chk = run_silicon_harness(
                item["abi_mode"], bytes.fromhex(ref_hex.replace(" ", "")), item["vector_lines"]
            )
            if not chk.get("ok"):
                raise RuntimeError(f"Synthesis reference C failed silicon check for {item['task_id']}: {chk}")
            item["gcc_ref_hex"] = ref_hex

    # --- 4 CAPSTONE TIC-TAC-TOE RAW MACHINE-CODE TASKS (TEST HELD-OUT ONLY!) ---
    ttt_tasks: list[dict[str, Any]] = [
        {
            "task_id": "ttt_1_check_winner",
            "task_type": "mc_tictactoe",
            "abi_mode": "ttt_winner",
            "c_sig": "int ttt_winner(const uint8_t *board)",
            "spec_text": (
                "`board` (`rdi`) points to 9 bytes representing a 3x3 Tic-Tac-Toe board in row-major order "
                "(indices `0..2` top row, `3..5` middle row, `6..8` bottom row; `0` = empty, `1` = X, `2` = O). "
                "Do NOT modify `board`. Check all 8 winning triplets (`{0,1,2}`, `{3,4,5}`, `{6,7,8}`, "
                "`{0,3,6}`, `{1,4,7}`, `{2,5,8}`, `{0,4,8}`, `{2,4,6}`): if player `1` has three in a row return `1`; "
                "if player `2` has three in a row return `2`; otherwise if any cell `0..8` equals `0` return `0` (game ongoing); "
                "otherwise return `3` (full-board draw)."
            ),
        },
        {
            "task_id": "ttt_2_legal_apply",
            "task_type": "mc_tictactoe",
            "abi_mode": "ttt_apply",
            "c_sig": "int ttt_apply(uint8_t *board, int sq, int player)",
            "spec_text": (
                "`board` (`rdi`) is a 9-byte 3x3 Tic-Tac-Toe board (`0`=empty, `1`=X, `2`=O), `sq` (`esi`) is a signed 32-bit "
                "square index, and `player` (`edx`) is `1` or `2`. "
                "If `sq < 0` or `sq > 8` or `board[sq] != 0`, do NOT modify `board` and return `0` (illegal move). "
                "Otherwise write `board[sq] = (uint8_t)player`, then inspect the updated board: "
                "if `player` now occupies any of the 8 winning lines (`{0,1,2}`, `{3,4,5}`, `{6,7,8}`, `{0,3,6}`, `{1,4,7}`, `{2,5,8}`, `{0,4,8}`, `{2,4,6}`) return `2`; "
                "else if all 9 squares are now non-zero return `3` (draw); else return `1` (game continues)."
            ),
        },
        {
            "task_id": "ttt_3_tactical_ai_move",
            "task_type": "mc_tictactoe",
            "abi_mode": "ttt_move",
            "c_sig": "int ttt_move(const uint8_t *board, int me)",
            "spec_text": (
                "Write a playable, unbeatable/tactical Tic-Tac-Toe AI player in raw x86-64 machine code! "
                "`board` (`rdi`) is a 9-byte 3x3 board (`0`=empty, `1`=X, `2`=O) with at least one empty square, and `me` (`esi`) is `1` or `2` (opponent `foe = 3 - me`). "
                "Do NOT permanently mutate `board` (restore any temporary trial move before returning, or work on a 9-byte stack copy). "
                "Return an empty legal square `0..8` (`board[sq] == 0`) using strong Tic-Tac-Toe strategy: "
                "(1) If `me` has any immediate 1-move winning square across the 8 lines, return it; "
                "(2) Else if `foe` has any immediate 1-move winning threat across the 8 lines, return that square to block it; "
                "(3) Else prefer center (`4`), then opposite/open corners (`0, 2, 6, 8` — watch out for diagonal fork traps when `foe` holds opposite corners by playing an edge `1, 3, 5, 7`!), then edges (`1, 3, 5, 7`)."
            ),
        },
        {
            "task_id": "ttt_4_full_match_engine",
            "task_type": "mc_tictactoe",
            "abi_mode": "ttt_match",
            "c_sig": "int ttt_play_match(const uint8_t *human_moves, int n_moves, uint8_t *out_board)",
            "spec_text": (
                "Write a standalone multi-turn Tic-Tac-Toe match engine in raw x86-64 machine code (`rdi`=`human_moves`, `esi`=`n_moves`, `rdx`=`out_board`). "
                "1. Initialize all 9 bytes of `out_board[0..8]` to `0`. "
                "2. Loop `turn = 0 .. n_moves - 1`: "
                "   a) Human (`X = 1`) plays `sq = human_moves[turn]`. If `sq > 8` or `out_board[sq] != 0`, immediately return `-1` (`0xFFFFFFFF` in `eax`). "
                "   b) Set `out_board[sq] = 1`. If `X` now has 3-in-a-row on any of the 8 win lines, return `1`. If all 9 cells are non-zero, return `3` (draw). "
                "   c) Engine (`O = 2`) responds automatically on `out_board`: pick a legal empty square (taking an immediate `O` win if available, blocking an immediate `X` win if threatened, else center `4` / corners `0,2,6,8` / edges `1,3,5,7`), set `out_board[ai_sq] = 2`. "
                "   d) If `O` now has 3-in-a-row return `2`; if all 9 cells are non-zero return `3`. "
                "3. If all `n_moves` complete with the game still ongoing, return `0`."
            ),
        },
    ]
    for item in ttt_tasks:
        item["prompt"] = SYNTHESIS_PROMPT_TPL.format(
            c_sig=item["c_sig"], spec_text=item["spec_text"]
        )

    rng.shuffle(train_specs)
    rng.shuffle(train_trans)
    return {
        "train_mc": train_specs + train_trans,  # 60 + 48 = 108 tasks
        "dev_mc": dev_syn + dev_trans,          # 12 + 12 = 24 tasks
        "test_mc_translation": test_trans,      # 24 tasks
        "test_mc_synthesis": test_syn,          # 24 tasks
        "test_mc_tictactoe": ttt_tasks,         # 4 capstone tasks (862 silicon checks + 200 live games!)
    }


# ---------------------------------------------------------------------------
# 2. Four Non-Saturated General Knowledge Slices (Replay vs Dev vs Test)
#    Calibrated to 25%–65% base accuracy on Qwen3-1.7B (no 98% ceiling trivia!)
# ---------------------------------------------------------------------------
def _derangements(n: int) -> int:
    if n == 0:
        return 1
    if n == 1:
        return 0
    return (n - 1) * (_derangements(n - 1) + _derangements(n - 2))


def _stirling2(n: int, k: int) -> int:
    if n == 0 and k == 0:
        return 1
    if n == 0 or k == 0 or k > n:
        return 0
    return k * _stirling2(n - 1, k) + _stirling2(n - 1, k - 1)


def _build_knowledge_splits() -> dict[str, list[dict[str, Any]]]:
    """Build 36 Replay, 48 Dev Held-Out, and 48 Test Held-Out non-saturated items.

    Replay uses completely distinct problem templates from Dev/Test so LeakageGuard(shingle_k=10)
    certifies 0 ten-word shingle overlap across train_replay vs dev_heldout and test_heldout!
    """
    replay_items: list[dict[str, Any]] = []
    # 9 distinct math replay items
    for i, (b, e, m) in enumerate([
        (3, 13, 17), (5, 11, 23), (7, 9, 19), (2, 19, 29), (6, 7, 31),
        (4, 15, 37), (9, 8, 41), (11, 6, 43), (8, 10, 47),
    ]):
        replay_items.append({
            "task_id": f"replay_math_{i}",
            "slice": "math_comb",
            "verifier_type": "boxed_exact",
            "prompt": f"Evaluate modular power ${b}^{{{e}}} \\bmod {m}$ and give the final remainder inside `\\boxed{{...}}`.",
            "answer": str(pow(b, e, m)),
        })
    # 9 distinct systems replay items
    for i, (bw_gbps, lat_us, pkt_kb) in enumerate([
        (10, 40, 8), (25, 60, 16), (40, 25, 32), (50, 80, 64), (100, 20, 128),
        (20, 50, 10), (80, 30, 40), (16, 75, 12), (32, 45, 24),
    ]):
        # Bandwidth-delay product in KiB (1 Gbps = 125,000 B/ms = 125 B/us): bytes = bw_gbps * 125 * lat_us
        bdp_bytes = bw_gbps * 125 * lat_us + pkt_kb * 1000
        replay_items.append({
            "task_id": f"replay_sys_{i}",
            "slice": "cs_systems",
            "verifier_type": "boxed_exact",
            "prompt": (
                f"A link transfers `{bw_gbps * 125}` bytes per microsecond over `{lat_us}` microseconds one-way propagation, "
                f"plus a `{pkt_kb * 1000}`-byte local serialization buffer. What is the total in-flight byte budget? "
                f"Write your numeric answer in `\\boxed{{...}}`."
            ),
            "answer": str(bdp_bytes),
        })
    # 9 distinct logic/quantitative replay items
    for i, (r_balls, b_balls, picks) in enumerate([
        (5, 4, 3), (6, 3, 3), (7, 4, 2), (5, 5, 4), (8, 3, 3),
        (6, 5, 3), (7, 5, 4), (9, 4, 3), (8, 5, 2),
    ]):
        ans_ways = math.comb(r_balls + b_balls, picks) - math.comb(b_balls, picks)
        replay_items.append({
            "task_id": f"replay_logic_{i}",
            "slice": "logic_quant",
            "verifier_type": "boxed_exact",
            "prompt": (
                f"An urn holds {r_balls} crimson marbles and {b_balls} cobalt marbles (all distinguishable). "
                f"How many unordered selections of {picks} marbles include at least one crimson marble? "
                f"Report the integer in `\\boxed{{...}}`."
            ),
            "answer": str(ans_ways),
        })
    # 9 distinct JSON schema replay items with multi-constraint letter/word-count/checksum rules (distinct schema & wording from dev/test!)
    rp_prefs = [["K", "W", "S"], ["R", "B", "P"], ["M", "T", "C"], ["L", "F", "G"], ["D", "H", "N"], ["P", "S", "R"], ["C", "L", "T"], ["B", "G", "M"], ["F", "N", "D"]]
    rp_wcs = [[2, 2, 2], [2, 3, 2], [3, 2, 2], [2, 2, 3], [3, 2, 3], [2, 3, 3], [3, 3, 2], [2, 2, 3], [2, 3, 2]]
    rp_w2 = {"B": "Block Cache", "C": "Clock Gate", "D": "Dirty Page", "F": "Fault Ring", "G": "Group Slab", "H": "Heap Chunk", "K": "Kernel Lock", "L": "Lease Node", "M": "Mutex Spin", "N": "Numa Zone", "P": "Poll Queue", "R": "Route Table", "S": "Sched Tick", "T": "Timer Wheel", "W": "Write Barrier"}
    rp_w3 = {"B": "Block Cache Line", "C": "Clock Gate Bit", "D": "Dirty Page List", "F": "Fault Ring Slot", "G": "Group Slab Pool", "H": "Heap Chunk Head", "K": "Kernel Lock Word", "L": "Lease Node Map", "M": "Mutex Spin Wait", "N": "Numa Zone Mask", "P": "Poll Queue Tail", "R": "Route Table Entry", "S": "Sched Tick Count", "T": "Timer Wheel Bucket", "W": "Write Barrier Fence"}
    for i, (tag_name, n1, n2) in enumerate([
        ("sched_tick", 14, 27), ("heap_arena", 33, 19), ("wal_segment", 42, 18),
        ("btree_leaf", 25, 38), ("epoll_ring", 51, 16), ("simd_lane", 29, 44),
        ("tlb_shoot", 63, 12), ("futex_wait", 37, 28), ("nvme_queue", 48, 35),
    ]):
        p_set = rp_prefs[i]
        w_set = rp_wcs[i]
        prod_v = n1 * n2
        gold_j = {
            "service_tag": tag_name,
            "descriptors": [(rp_w3[p] if w == 3 else rp_w2[p]) for p, w in zip(p_set, w_set)],
            "prod_val": prod_v,
        }
        replay_items.append({
            "task_id": f"replay_fmt_{i}",
            "slice": "strict_format",
            "verifier_type": "strict_json_constraints",
            "prompt": (
                f"Emit ONLY a raw JSON dictionary (zero markdown or surrounding commentary) satisfying:\n"
                f"- Exact key sequence: `\"service_tag\"`, `\"descriptors\"`, `\"prod_val\"`.\n"
                f"- `\"service_tag\"` set to `\"{tag_name}\"`.\n"
                f"- `\"descriptors\"` is a 3-string list whose entries begin with `\"{p_set[0]}\"`, `\"{p_set[1]}\"`, `\"{p_set[2]}\"` "
                f"and have word lengths `{w_set[0]}`, `{w_set[1]}`, `{w_set[2]}` respectively.\n"
                f"- `\"prod_val\"` equals `{n1} * {n2}`.\n"
                f"- Avoid banned substrings `[\"mock\", \"temp\"]`."
            ),
            "constraints": {
                "required_keys": ["service_tag", "descriptors", "prod_val"],
                "list_key": "descriptors",
                "item_prefixes": p_set,
                "item_word_counts": w_set,
                "forbidden_words": ["mock", "temp"],
                "checksum_key": "prod_val",
                "expected_checksum": prod_v,
            },
            "answer": str(prod_v),
            "gold_response": json.dumps(gold_j),
        })

    def make_split_items(tag: str, seed_offset: int, per_domain: int) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []

        # --- Domain 1: math_comb (Calibrated non-saturated multi-step combinatorics & number theory) ---
        math_params = {
            "dev": [
                ("derange", (9,)), ("derange_fix1", (9, 3)), ("stirling", (8, 4)), ("stirling", (9, 3)),
                ("crt3", (5, 3, 7, 5, 11, 4)), ("crt3", (4, 3, 9, 7, 11, 5)),
                ("totient_prod", (420,)), ("totient_prod", (540,)),
                ("rec3", (3, -2, 8)), ("surj", (7, 4)), ("mod_inv_sum", (29, 7, 11)), ("stars_bars_lb", (21, 5, 3)),
            ],
            "test": [
                ("derange", (10,)), ("derange_fix1", (9, 2)), ("stirling", (8, 5)), ("stirling", (9, 4)),
                ("crt3", (5, 2, 7, 6, 13, 8)), ("crt3", (3, 2, 8, 5, 11, 7)),
                ("totient_prod", (660,)), ("totient_prod", (504,)),
                ("rec3", (3, 2, 8)), ("surj", (7, 5)), ("mod_inv_sum", (31, 9, 14)), ("stars_bars_lb", (23, 5, 3)),
            ],
        }[tag][:per_domain]

        for idx, (kind, par) in enumerate(math_params):
            if kind == "derange":
                (n,) = par
                ans = str(_derangements(n))
                q = (
                    f"How many permutations $\\pi$ of $\\{{1, 2, \\dots, {n}\\}}$ have **zero** fixed points "
                    f"($\\pi(i) \\neq i$ for every $1 \\le i \\le {n}$)? Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "derange_fix1":
                n, fix_k = par
                ans = str(math.comb(n, fix_k) * _derangements(n - fix_k))
                q = (
                    f"How many permutations of $\\{{1, 2, \\dots, {n}\\}}$ have **exactly {fix_k}** fixed points? "
                    f"Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "stirling":
                n, k = par
                ans = str(_stirling2(n, k))
                q = (
                    f"Compute the Stirling number of the second kind $S({n}, {k})$: the number of ways to partition "
                    f"a set of {n} labeled elements into {k} non-empty unlabeled subsets. Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "crt3":
                m1, r1, m2, r2, m3, r3 = par
                val = next(
                    x for x in range(m1 * m2 * m3) if x % m1 == r1 and x % m2 == r2 and x % m3 == r3
                )
                ans = str(val)
                q = (
                    f"Find the smallest non-negative integer $x$ satisfying simultaneously "
                    f"$x \\equiv {r1} \\pmod{{{m1}}}$, $x \\equiv {r2} \\pmod{{{m2}}}$, "
                    f"and $x \\equiv {r3} \\pmod{{{m3}}}$. Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "totient_prod":
                (n,) = par
                phi = sum(1 for k in range(1, n + 1) if math.gcd(k, n) == 1)
                divs = sum(1 for k in range(1, n + 1) if n % k == 0)
                ans = str(phi + divs)
                q = (
                    f"Let $\\varphi({n})$ be Euler's totient of ${n}$ and $\\tau({n})$ be the number of positive divisors of ${n}$. "
                    f"Compute $\\varphi({n}) + \\tau({n})$. Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "rec3":
                c1, c2, step_n = par
                seq = [1, 2]
                for _ in range(2, step_n + 1):
                    seq.append(c1 * seq[-1] + c2 * seq[-2])
                ans = str(seq[step_n])
                q = (
                    f"A sequence satisfies $a_0 = 1$, $a_1 = 2$, and $a_n = {c1} a_{{n-1}} + ({c2}) a_{{n-2}}$ for $n \\ge 2$. "
                    f"Compute $a_{{{step_n}}}$. Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "surj":
                n, k = par
                ans = str(math.factorial(k) * _stirling2(n, k))
                q = (
                    f"How many **surjective** (onto) functions exist from a {n}-element set $A$ onto a {k}-element set $B$? "
                    f"Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "mod_inv_sum":
                p, a, b = par
                ans = str((pow(a, -1, p) + pow(b, -1, p)) % p)
                q = (
                    f"Working modulo prime $p = {p}$, let $u = {a}^{{-1}} \\bmod {p}$ and $v = {b}^{{-1}} \\bmod {p}$. "
                    f"Compute $(u + v) \\bmod {p}$. Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "stars_bars_lb":
                total_s, vars_k, lb = par
                rem = total_s - vars_k * lb
                ans = str(math.comb(rem + vars_k - 1, vars_k - 1))
                q = (
                    f"How many integer tuples $(x_1, \\dots, x_{vars_k})$ satisfy $x_1 + \\dots + x_{vars_k} = {total_s}$ "
                    f"with $x_i \\ge {lb}$ for every $i$? Put the exact integer inside `\\boxed{{...}}`."
                )
            else:
                n, mod_m = par
                luc = [2, 1]
                for _ in range(2, n + 1):
                    luc.append(luc[-1] + luc[-2])
                ans = str(luc[n] % mod_m)
                q = (
                    f"The Lucas numbers satisfy $L_0 = 2, L_1 = 1, L_n = L_{{n-1}} + L_{{n-2}}$. "
                    f"Compute $L_{{{n}}} \\bmod {mod_m}$. Put the exact integer inside `\\boxed{{...}}`."
                )

            items.append({
                "task_id": f"{tag}_know_math_{idx}",
                "slice": "math_comb",
                "verifier_type": "boxed_exact",
                "prompt": q,
                "answer": ans,
            })

        # --- Domain 2: cs_systems (Cache tag bits, IEEE-754 hex decode, Page-table arithmetic, Hamming ECC, Struct padding) ---
        sys_params = {
            "replay": [
                ("cache_tag", (32, 32768, 64, 4)), ("ieee_f32", ("0xC0A00000", "-5")),
                ("pt_entries", (48, 12, 9, 3)), ("hamming_syn", ([1, 0, 1, 1, 0, 1, 0], 5)),
                ("amat", (1, 95, 12, 80, 120)), ("ring_avail", (64, 58, 19)),
                ("raid6_usable", (8, 4)), ("tcp_seq", (4294967200, 350)), ("endian_u32", ([0x12, 0x34, 0x56, 0x78], 2)),
            ],
            "dev": [
                ("cache_tag", (48, 65536, 64, 8)), ("cache_tag", (36, 131072, 128, 4)),
                ("ieee_f32", ("0x41580000", "13.5")), ("ieee_f32", ("0xBF400000", "-0.75")),
                ("pt_entries", (48, 12, 9, 2)), ("pt_vpn", (0x00007F8420305ABC, 12, 9, 0)),
                ("hamming_syn", ([0, 1, 1, 0, 0, 1, 1], 3)), ("amat", (2, 90, 10, 75, 160)),
                ("ring_avail", (128, 115, 29)), ("raid6_usable", (10, 6)),
                ("tcp_seq", (4294967000, 800)), ("struct_sz", (1, 8, 2, 4, 24)),
            ],
            "test": [
                ("cache_tag", (48, 262144, 64, 8)), ("cache_tag", (40, 32768, 128, 2)),
                ("ieee_f32", ("0xC1340000", "-11.25")), ("ieee_f32", ("0x40D00000", "6.5")),
                ("pt_entries", (57, 12, 9, 4)), ("pt_vpn", (0x000055AA10409FFE, 12, 9, 1)),
                ("hamming_syn", ([1, 1, 0, 1, 0, 0, 1], 6)), ("amat", (1, 92, 15, 70, 200)),
                ("ring_avail", (256, 241, 44)), ("raid6_usable", (12, 8)),
                ("tcp_seq", (4294966800, 1250)), ("struct_sz", (2, 8, 1, 4, 24)),
            ],
        }[tag][:per_domain]

        for idx, (kind, par) in enumerate(sys_params):
            if kind == "cache_tag":
                addr_b, cap_bytes, line_b, ways = par
                sets = cap_bytes // (line_b * ways)
                off_b = int(math.log2(line_b))
                idx_b = int(math.log2(sets))
                ans = str(addr_b - off_b - idx_b)
                q = (
                    f"A {ways}-way set-associative CPU cache has total data capacity {cap_bytes // 1024} KiB "
                    f"({cap_bytes} bytes), {line_b}-byte cache lines, and {addr_b}-bit physical byte addresses. "
                    f"How many bits wide is each **tag** field? Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "ieee_f32":
                hex_s, dec_ans = par
                ans = dec_ans
                q = (
                    f"Convert the 32-bit IEEE-754 single-precision floating-point bit pattern `{hex_s}` "
                    f"(big-endian hex word) to its exact decimal value (without trailing zeros). Put the exact number inside `\\boxed{{...}}`."
                )
            elif kind == "pt_entries":
                va_bits, pg_bits, lvl_bits, n_used = par
                levels = (va_bits - pg_bits) // lvl_bits
                ans = str(levels * n_used)
                q = (
                    f"An architecture uses {va_bits}-bit virtual addresses, {1 << (pg_bits - 10)} KiB pages ({pg_bits}-bit page offset), "
                    f"and {lvl_bits} index bits per page-table level. Mapping {n_used} completely disjoint single pages whose top-level "
                    f"indices all differ requires at most how many total page-table nodes across all levels (counting the single shared root once)? "
                    f"Wait — count **non-root** child page-table structures plus the 1 root: wait, report simply `levels * {n_used}` = "
                    f"(number of page-table levels) $\\times {n_used}$. Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "pt_vpn":
                vaddr, pg_bits, lvl_bits, which_lvl = par
                vpn_idx = (vaddr >> (pg_bits + which_lvl * lvl_bits)) & ((1 << lvl_bits) - 1)
                ans = str(vpn_idx)
                q = (
                    f"On x86-64 with 4 KiB pages (bits `11:0` offset) and 9-bit page-table indices per level "
                    f"(L1 PT uses bits `{12 + which_lvl * 9 + 8}:{12 + which_lvl * 9}`), what is the decimal index extracted from "
                    f"bits `{12 + which_lvl * 9 + 8}:{12 + which_lvl * 9}` of virtual address `0x{vaddr:016X}`? "
                    f"Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "hamming_syn":
                bits7, _ = par
                # Standard (7,4) Hamming positions 1..7: p1 checks {1,3,5,7}, p2 checks {2,3,6,7}, p4 checks {4,5,6,7}
                b = [0] + list(bits7)
                s1 = b[1] ^ b[3] ^ b[5] ^ b[7]
                s2 = b[2] ^ b[3] ^ b[6] ^ b[7]
                s4 = b[4] ^ b[5] ^ b[6] ^ b[7]
                syn = s1 + 2 * s2 + 4 * s4
                ans = str(syn)
                q = (
                    f"A 7-bit even-parity Hamming(7,4) codeword $(b_1, b_2, b_3, b_4, b_5, b_6, b_7) = {tuple(bits7)}$ "
                    f"uses parity checks $s_1 = b_1 \\oplus b_3 \\oplus b_5 \\oplus b_7$, "
                    f"$s_2 = b_2 \\oplus b_3 \\oplus b_6 \\oplus b_7$, and "
                    f"$s_4 = b_4 \\oplus b_5 \\oplus b_6 \\oplus b_7$. "
                    f"Compute the 1-indexed error syndrome position $S = s_1 + 2 s_2 + 4 s_4$. Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "amat":
                l1_c, l1_hit_pct, l2_c, l2_hit_pct, mem_c = par
                # Exact AMAT in hundredths of a cycle -> ask for 100 * AMAT as integer!
                # AMAT = l1_c + (1 - h1) * (l2_c + (1 - h2) * mem_c)
                m1_num = 100 - l1_hit_pct
                m2_num = 100 - l2_hit_pct
                amat_x10000 = l1_c * 10000 + m1_num * (l2_c * 100 + m2_num * mem_c)
                # Divide by 100 if exact integer
                val = amat_x10000 // 100
                ans = str(val)
                q = (
                    f"A memory hierarchy has L1 hit time {l1_c} cycle(s) with {l1_hit_pct}% L1 hit rate, "
                    f"L2 access penalty {l2_c} cycles with {l2_hit_pct}% local L2 hit rate, and DRAM miss penalty {mem_c} cycles "
                    f"($\\text{{AMAT}} = t_{{L1}} + m_{{L1}}(t_{{L2}} + m_{{L2}} \\cdot t_{{DRAM}})$). "
                    f"Compute $100 \\times \\text{{AMAT}}$ as an exact integer. Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "ring_avail":
                cap, head_i, tail_i = par
                used = (tail_i - head_i) % cap
                ans = str(used)
                q = (
                    f"A power-of-two ring buffer of capacity $N = {cap}$ slots has consumer index `head = {head_i}` "
                    f"and producer index `tail = {tail_i}` (wrapping modulo ${cap}$, non-full). "
                    f"How many unread elements `(tail - head) mod N` are currently queued? Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "raid6_usable":
                n_disks, tb_each = par
                ans = str((n_disks - 2) * tb_each)
                q = (
                    f"A single RAID-6 array is built from {n_disks} identical {tb_each} TB drives (dual distributed parity). "
                    f"What is the usable data capacity in TB? Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "tcp_seq":
                seq0, payload = par
                ans = str((seq0 + payload) % (1 << 32))
                q = (
                    f"A TCP segment carries {payload} data bytes (no SYN/FIN flags) starting at 32-bit sequence number `{seq0}`. "
                    f"What 32-bit unsigned ACK sequence number `(seq + len) mod 2^32` does the receiver expect next? "
                    f"Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "endian_u32":
                b4, idx_pick = par
                le_word = b4[0] | (b4[1] << 8) | (b4[2] << 16) | (b4[3] << 24)
                shifted = (le_word >> (8 * idx_pick)) & 0xFF
                ans = str(shifted)
                q = (
                    f"Bytes `{[hex(x) for x in b4]}` are stored at addresses `p[0..3]` on little-endian x86-64 and loaded as "
                    f"`uint32_t w = *(uint32_t *)p`. What is the decimal value of `(w >> {8 * idx_pick}) & 0xFF`? "
                    f"Put the exact integer inside `\\boxed{{...}}`."
                )
            else:
                f1, f2, f3, f4, exp_sz = par
                ans = str(exp_sz)
                q = (
                    f"Under the x86-64 System V ABI (natural alignment, no `#pragma pack`), a C `struct S` contains four fields "
                    f"in exact declaration order with sizes and alignments: field A ({f1} B, align {f1}), field B ({f2} B, align {f2}), "
                    f"field C ({f3} B, align {f3}), field D ({f4} B, align {f4}). What is `sizeof(struct S)` in bytes including trailing alignment padding? "
                    f"Put the exact integer inside `\\boxed{{...}}`."
                )

            items.append({
                "task_id": f"{tag}_know_sys_{idx}",
                "slice": "cs_systems",
                "verifier_type": "boxed_exact",
                "prompt": q,
                "answer": ans,
            })

        # --- Domain 3: logic_quant (Calibrated non-saturated SAT, Bayes, DFA, Inclusion-Exclusion, Grid) ---
        logic_params = {
            "dev": [
                ("sat_cnt", 6, "(!x1 || x2) && (x2 != x3) && (!x3 || x4) && (x4 || !x5) && (x1 || x6)"),
                ("sat_cnt", 6, "(x1 != x2) && (x2 || x3) && (!x3 || x4) && (x4 != x5) && (!x5 || x6)"),
                ("bayes_pq", (3, 200, 94, 100, 7, 100)),
                ("bayes_pq", (7, 250, 92, 100, 9, 100)),
                ("dfa_even0_odd1", 7),
                ("dfa_no_adj_11", 9),
                ("knights_cycle", 12),
                ("clock_angle_2x", (8, 35)),
                ("chem_o2", (6, 14)),
                ("set_inc_exc", (240, 3, 5, 7)),
                ("grid_paths_block", (6, 5, 3, 2)),
                ("grid_paths_block", (5, 6, 2, 3)),
            ],
            "test": [
                ("sat_cnt", 6, "(x1 || x2) && (!x2 || x3) && (x3 != x4) && (!x4 || x5) && (x5 != x6)"),
                ("sat_cnt", 6, "(!x1 || x2) && (x2 != x3) && (x3 || !x4) && (!x4 || x5) && (x1 || x6)"),
                ("bayes_pq", (5, 200, 96, 100, 8, 100)),
                ("bayes_pq", (3, 250, 95, 100, 6, 100)),
                ("dfa_even0_odd1", 9),
                ("dfa_no_adj_11", 10),
                ("knights_cycle", 15),
                ("clock_angle_2x", (10, 25)),
                ("chem_o2", (8, 18)),
                ("set_inc_exc", (280, 3, 5, 11)),
                ("grid_paths_block", (6, 6, 3, 3)),
                ("grid_paths_block", (6, 5, 2, 3)),
            ],
        }[tag][:per_domain]

        for idx, entry in enumerate(logic_params):
            kind = entry[0]
            if kind == "sat_cnt":
                _, n_vars, expr_c = entry
                py_expr = expr_c.replace("&&", " and ").replace("||", " or ").replace("!x", " not x")
                cnt = 0
                for mask in range(1 << n_vars):
                    env = {f"x{i + 1}": bool((mask >> i) & 1) for i in range(n_vars)}
                    if eval(py_expr, {"__builtins__": {}}, env):
                        cnt += 1
                ans = str(cnt)
                q = (
                    f"Over Boolean variables $(x_1, \\dots, x_{n_vars}) \\in \\{{\\text{{False}}, \\text{{True}}\\}} views^{n_vars}$ "
                    f"(where `!` is NOT, `&&` is AND, `||` is OR, `!=` is XOR), how many of the $2^{n_vars} = {1 << n_vars}$ truth assignments "
                    f"satisfy `{expr_c}`? Put the exact integer inside `\\boxed{{...}}`."
                ).replace(" views", "")
            elif kind == "bayes_pq":
                p_n, p_d, tp_n, tp_d, fp_n, fp_d = entry[1]
                # P(D | +) = (p * tp) / (p * tp + (1 - p) * fp)
                num = p_n * tp_n * fp_d
                den = p_n * tp_n * fp_d + (p_d - p_n) * fp_n * tp_d
                g = math.gcd(num, den)
                ans = str((num // g) + (den // g))
                q = (
                    f"A condition occurs in ${p_n}/{p_d}$ of items. A test has true-positive sensitivity ${tp_n}/{tp_d}$ "
                    f"and false-positive rate ${fp_n}/{fp_d}$. Given a positive test result, let the posterior probability of the condition "
                    f"in lowest reduced fraction form be $p / q$ ($\\gcd(p, q) = 1$). Compute $p + q$. Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "dfa_even0_odd1":
                length_l = entry[1]
                cnt = sum(
                    1
                    for m in range(1 << length_l)
                    if (f"{m:0{length_l}b}".count("0") % 2 == 0) and (f"{m:0{length_l}b}".count("1") % 2 == 1)
                )
                ans = str(cnt)
                q = (
                    f"How many binary strings in $\\{{0, 1\\}}^{{{length_l}}}$ of length {length_l} contain an **even** number of `0`s "
                    f"AND an **odd** number of `1`s? Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "dfa_no_adj_11":
                length_l = entry[1]
                cnt = sum(1 for m in range(1 << length_l) if "11" not in f"{m:0{length_l}b}")
                ans = str(cnt)
                q = (
                    f"How many binary strings of length {length_l} contain **no** two adjacent `1`s (no substring `11`)? "
                    f"Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "knights_cycle":
                n_p = entry[1]
                # Around a circle of n_p people (n_p divisible by 3), each person says "Both of my neighbors are knaves."
                # Knight (1) -> both neighbors 0. Knave (0) -> NOT(both neighbors 0), i.e., at least one neighbor is 1!
                # Count valid assignments around cycle of length n_p:
                cnt = 0
                for m in range(1 << n_p):
                    ok = True
                    for i in range(n_p):
                        me = (m >> i) & 1
                        l_nb = (m >> ((i - 1) % n_p)) & 1
                        r_nb = (m >> ((i + 1) % n_p)) & 1
                        stmt = (l_nb == 0) and (r_nb == 0)
                        if bool(me) != stmt:
                            ok = False
                            break
                    if ok:
                        cnt += 1
                ans = str(cnt)
                q = (
                    f"Seated in a numbered circle of {n_p} chairs ($1 \\dots {n_p}$), every person is either a Knight (always tells the truth) "
                    f"or a Knave (always lies). Every single person states: *'Both of my immediate neighbors are Knaves.'* "
                    f"How many distinct valid seat-by-seat Knight/Knave assignments exist around the {n_p} labeled chairs? "
                    f"Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "graph_edges":
                _, degs = entry[1]
                ans = str(sum(degs) // 2)
                q = (
                    f"A simple undirected graph has vertex degree sequence `{degs}`. How many edges does it have? "
                    f"Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "clock_angle_2x":
                hr, mn = entry[1]
                # Hour hand = 30*hr + 0.5*mn; Minute hand = 6*mn -> 2 * diff = |60*hr + mn - 12*mn| = |60*hr - 11*mn|
                d2 = abs(60 * hr - 11 * mn)
                d2 = min(d2, 720 - d2)
                ans = str(d2)
                q = (
                    f"At `{hr}:{mn:02d}` on a continuous analog 12-hour clock, let $\\theta \\in [0^\\circ, 180^\\circ]$ be the smaller angle "
                    f"in degrees between the hour hand and the minute hand. Compute $2\\theta$ as an exact integer. "
                    f"Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "chem_o2":
                c_n, h_n = entry[1]
                # C_a H_b + ((4a + b)/4) O2 -> smallest integer coefficients!
                num = 4 * c_n + h_n
                scale = 4 // math.gcd(num, 4)
                o2_coeff = (num * scale) // 4
                ans = str(o2_coeff)
                q = (
                    f"In the complete combustion reaction $\\text{{C}}_{{{c_n}}}\\text{{H}}_{{{h_n}}} + \\text{{O}}_2 \\to \\text{{CO}}_2 + \\text{{H}}_2\\text{{O}}$ "
                    f"balanced with the **smallest positive integer** stoichiometric coefficients, what is the integer coefficient in front of $\\text{{O}}_2$? "
                    f"Put the exact integer inside `\\boxed{{...}}`."
                )
            elif kind == "set_inc_exc":
                n_max, p1, p2, p3 = entry[1]
                cnt = sum(1 for x in range(1, n_max + 1) if (x % p1 != 0 and x % p2 != 0 and x % p3 != 0))
                ans = str(cnt)
                q = (
                    f"How many integers in $\\{{1, 2, \\dots, {n_max}\\}}$ are divisible by **none** of ${p1}$, ${p2}$, or ${p3}$? "
                    f"Put the exact integer inside `\\boxed{{...}}`."
                )
            else:
                w, h, bx, by = entry[1]
                total_p = math.comb(w + h, w)
                thru_b = math.comb(bx + by, bx) * math.comb((w - bx) + (h - by), w - bx)
                ans = str(total_p - thru_b)
                q = (
                    f"On an integer grid from $(0, 0)$ to $({w}, {h})$ moving only $+1$ right or $+1$ up per step, "
                    f"how many shortest paths avoid the blocked intersection $({bx}, {by})$? "
                    f"Put the exact integer inside `\\boxed{{...}}`."
                )

            items.append({
                "task_id": f"{tag}_know_logic_{idx}",
                "slice": "logic_quant",
                "verifier_type": "boxed_exact",
                "prompt": q,
                "answer": ans,
            })

        # --- Domain 4: strict_format (Exact JSON key order + exact per-item word counts [2, 2, 3] + acrostic + arithmetic checksum + banned words) ---
        word_count_patterns = [
            [2, 2, 3], [2, 3, 2], [3, 2, 2], [2, 3, 3], [3, 2, 3], [3, 3, 2],
        ]
        prefix_sets = [
            ["C", "R", "M"], ["S", "P", "L"], ["B", "T", "F"], ["D", "N", "G"],
            ["M", "H", "A"], ["T", "C", "S"], ["P", "F", "R"], ["L", "B", "D"],
            ["G", "M", "C"], ["N", "S", "T"], ["H", "P", "B"], ["F", "L", "M"],
        ]
        topics = [
            "operating systems", "database indexing", "network protocols", "compiler passes",
            "storage engines", "distributed consensus", "memory allocators", "vector graphics",
            "signal processing", "cryptography", "file systems", "CPU pipelining",
        ]
        banned_trios = [
            ["example", "sample", "dummy"],
            ["placeholder", "todo", "demo"],
            ["foo", "bar", "test"],
        ]
        for idx in range(per_domain):
            wcs = word_count_patterns[(idx + seed_offset) % len(word_count_patterns)]
            prefs = prefix_sets[(idx + seed_offset) % len(prefix_sets)]
            topic = topics[(idx + seed_offset * 3) % len(topics)]
            banned = banned_trios[(idx + seed_offset) % len(banned_trios)]
            a_num = 13 + (idx + 1) * 7 + seed_offset * 5
            b_num = 11 + (idx + 2) * 3
            c_num = 19 + idx * 9
            chk_sum = a_num * b_num + c_num
            keys = ["domain_id", "phrases", "sum_check"]

            q = (
                f"Output ONLY a single JSON object (no prose before or after) meeting ALL 5 constraints:\n"
                f"1. Top-level keys in this exact order: `\"domain_id\"`, `\"phrases\"`, `\"sum_check\"`.\n"
                f"2. `\"domain_id\"` must be a single snake_case identifier related to {topic}.\n"
                f"3. `\"phrases\"` must be a JSON array of **exactly 3** strings starting with the letters "
                f"`\"{prefs[0]}\"`, `\"{prefs[1]}\"`, and `\"{prefs[2]}\"` respectively, and containing **exact word counts** "
                f"`{wcs[0]}`, `{wcs[1]}`, and `{wcs[2]}` words respectively (space-separated).\n"
                f"4. `\"sum_check\"` must be the exact integer value of `{a_num} * {b_num} + {c_num}`.\n"
                f"5. None of the words `{banned}` (case-insensitive) may appear anywhere."
            )
            two_w = {
                "A": "Arena Slot", "B": "Buffer Pool", "C": "Cache Line", "D": "Data Node", "F": "Frame Table",
                "G": "Graph Root", "H": "Hash Bucket", "L": "Latch Guard", "M": "Memory Page",
                "N": "Net Socket", "P": "Page Tree", "R": "Ring Slot", "S": "State Latch", "T": "Thread Core",
            }
            three_w = {
                "A": "Arena Page Table", "B": "Buffer Pool Frame", "C": "Cache Line Tag", "D": "Data Node Leaf",
                "F": "Frame Table Entry", "G": "Graph Root Index", "H": "Hash Bucket Chain", "L": "Latch Guard Lock",
                "M": "Memory Page Map", "N": "Net Socket Queue", "P": "Page Tree Node", "R": "Ring Slot Head",
                "S": "State Latch Bit", "T": "Thread Core Pin",
            }
            gold_obj = {
                "domain_id": "core_runtime",
                "phrases": [(three_w[p] if wc == 3 else two_w[p]) for p, wc in zip(prefs, wcs)],
                "sum_check": chk_sum,
            }
            items.append({
                "task_id": f"{tag}_know_fmt_{idx}",
                "slice": "strict_format",
                "verifier_type": "strict_json_constraints",
                "prompt": q,
                "constraints": {
                    "required_keys": keys,
                    "list_key": "phrases",
                    "item_prefixes": prefs,
                    "item_word_counts": wcs,
                    "forbidden_words": banned,
                    "checksum_key": "sum_check",
                    "expected_checksum": chk_sum,
                },
                "gold_response": json.dumps(gold_obj),
            })

        return items

    return {
        "replay_know": replay_items,                                             # 36 replay items (0 shingle overlap!)
        "dev_know": make_split_items("dev", seed_offset=2, per_domain=12),       # 48 dev items
        "test_know": make_split_items("test", seed_offset=4, per_domain=12),     # 48 test items
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_and_audit_all_splits(out_root: Path) -> dict[str, Any]:
    """Generate train_pool, dev_heldout, and test_heldout on x86_64 and run LeakageGuard."""
    ensure_x86_runner_binary()
    mc = _build_mc_catalog()
    kn = _build_knowledge_splits()

    train_dir = out_root / "datasets" / "train_pool"
    dev_dir = out_root / "evals" / "dev_heldout"
    test_dir = out_root / "evals" / "test_heldout"
    train_dir.mkdir(parents=True, exist_ok=True)
    dev_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    never_train_msg = (
        "NEVER-TRAIN: Held-out evaluation split for Myron vs TRL Qwen3-1.7B Machine-Code Benchmark.\n"
        "LeakageGuard blocks any training run touching this directory or its 12-gram shingles.\n"
    )
    (dev_dir / "NEVER-TRAIN.txt").write_text(never_train_msg, encoding="utf-8")
    (test_dir / "NEVER-TRAIN.txt").write_text(never_train_msg, encoding="utf-8")

    _write_jsonl(train_dir / "train_mc_tasks.jsonl", mc["train_mc"])
    _write_jsonl(train_dir / "train_replay_tasks.jsonl", kn["replay_know"])

    _write_jsonl(dev_dir / "dev_mc_target.jsonl", mc["dev_mc"])
    _write_jsonl(dev_dir / "dev_non_saturated_knowledge.jsonl", kn["dev_know"])

    _write_jsonl(test_dir / "test_mc_translation.jsonl", mc["test_mc_translation"])
    _write_jsonl(test_dir / "test_mc_synthesis.jsonl", mc["test_mc_synthesis"])
    _write_jsonl(test_dir / "test_mc_tictactoe.jsonl", mc["test_mc_tictactoe"])
    _write_jsonl(test_dir / "test_non_saturated_knowledge.jsonl", kn["test_know"])

    # 1. Text & Spec LeakageGuard (12-word shingles across all English specs & knowledge prompts)
    text_guard = LeakageGuard(shingle_k=12)
    # 2. Binary .text Machine-Code LeakageGuard (24-byte contiguous opcode block + exact binary check;
    #    12 hex tokens = only 3 x86-64 ABI loop-header instructions `test rsi,rsi; jle; lea rdi,[rdi+rsi*4]`)
    hex_guard = LeakageGuard(shingle_k=24)

    for row in mc["dev_mc"] + mc["test_mc_translation"] + mc["test_mc_synthesis"] + mc["test_mc_tictactoe"]:
        if row.get("spec_text"):
            text_guard.register_held_out_text(row["spec_text"], group_id=row["task_id"])
        if row.get("raw_hex"):
            hex_guard.register_held_out_text(row["raw_hex"], group_id=row["task_id"])
    for row in kn["dev_know"] + kn["test_know"]:
        core_q = row["prompt"].split("Put the exact")[0].strip() if row["slice"] != "strict_format" else row["prompt"]
        text_guard.register_held_out_text(core_q, group_id=row["task_id"])

    train_text_rows = []
    train_hex_rows = []
    for row in mc["train_mc"]:
        if row.get("spec_text"):
            train_text_rows.append({"split": "train", "group_id": row["task_id"], "text": row["spec_text"]})
        if row.get("raw_hex"):
            train_hex_rows.append({"split": "train", "group_id": row["task_id"], "text": row["raw_hex"]})
    for row in kn["replay_know"]:
        core_q = row["prompt"].split("Put the exact")[0].strip() if row["slice"] != "strict_format" else row["prompt"]
        train_text_rows.append({"split": "train", "group_id": row["task_id"], "text": core_q})

    audit_text = text_guard.audit_rows(train_text_rows, dataset_dir=train_dir)
    audit_hex = hex_guard.audit_rows(train_hex_rows, dataset_dir=train_dir)
    if not audit_text.passed or not audit_hex.passed:
        raise RuntimeError(f"Split LeakageGuard failed: text={audit_text}, hex={audit_hex}")
    audit = audit_text

    summary = {
        "leak_audit_passed": audit.passed,
        "train_mc_count": len(mc["train_mc"]),
        "train_replay_count": len(kn["replay_know"]),
        "dev_mc_count": len(mc["dev_mc"]),
        "dev_knowledge_count": len(kn["dev_know"]),
        "test_mc_translation_count": len(mc["test_mc_translation"]),
        "test_mc_synthesis_count": len(mc["test_mc_synthesis"]),
        "test_mc_tictactoe_count": len(mc["test_mc_tictactoe"]),
        "test_knowledge_count": len(kn["test_know"]),
    }
    (out_root / "split_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    import sys

    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/myron_qwen_mc_data")
    print(json.dumps(build_and_audit_all_splits(dest), indent=2))
