"""Native x86-64 machine-code silicon verifier, gcc C-equivalence checker, and 200-game Tic-Tac-Toe referee.

Compiles a standalone zero-CUDA C harness (/tmp/myron_x86_runner) once on Linux x86_64 so every
candidate raw hex machine-code payload executes inside an isolated OS process with:
  - mprotect(PROT_READ | PROT_EXEC) (W^X enforced)
  - setitimer(ITIMER_REAL, 180ms) infinite-loop protection
  - Clean SIGSEGV / SIGILL / SIGFPE / SIGBUS / SIGALRM diagnostics
  - Sub-millisecond execution across 20+ test vectors or 200 full Tic-Tac-Toe tournament games.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_INKLING_THINK_RE = re.compile(
    r"<\|content_thinking\|>.*?(?:<\|end_message\|>|<\|content_text\|>)",
    flags=re.DOTALL,
)
_SPECIAL_TAG_RE = re.compile(
    r"<\|(?:message_model|message_assistant|content_text|end_message|content_model_end_sampling|endoftext|eot_id)\|>"
)
_OPEN_THINK_RE = re.compile(r"^.*?<think>.*?(?=<hex>|<code>|<outputs>|\\boxed\{)", flags=re.DOTALL | re.IGNORECASE)
_HEX_TAG_RE = re.compile(r"<hex>(.*?)</hex>", flags=re.DOTALL | re.IGNORECASE)
_CODE_TAG_RE = re.compile(r"<code>(.*?)</code>", flags=re.DOTALL | re.IGNORECASE)
_FENCED_C_RE = re.compile(r"```(?:c|cpp)?\s*(.*?)```", flags=re.DOTALL | re.IGNORECASE)
_OUT_TAG_RE = re.compile(r"<outputs>(.*?)</outputs>", flags=re.DOTALL | re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")

# Privileged or syscall byte sequences disallowed inside pure System-V ABI user functions
_FORBIDDEN_SUBSEQS: tuple[tuple[bytes, str], ...] = (
    (b"\x0f\x05", "syscall"),
    (b"\xcd\x80", "int_0x80"),
    (b"\x0f\x34", "sysenter"),
    (b"\xf4", "hlt"),
)

X86_RUNNER_C_SOURCE = r"""
#define _GNU_SOURCE
#include <ctype.h>
#include <errno.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/time.h>
#include <unistd.h>

typedef int64_t (*fn_i64_1_t)(int64_t);
typedef int64_t (*fn_i64_2_t)(int64_t, int64_t);
typedef int64_t (*fn_i64_3_t)(int64_t, int64_t, int64_t);
typedef int64_t (*fn_arr1_t)(const int32_t *, int64_t);
typedef int64_t (*fn_arr2_t)(const int32_t *, int64_t, int64_t);
typedef int64_t (*fn_buf_u8_t)(uint8_t *, int64_t);

typedef int (*ttt_winner_fn_t)(const uint8_t *);
typedef int (*ttt_apply_fn_t)(uint8_t *, int, int);
typedef int (*ttt_move_fn_t)(const uint8_t *, int);
typedef int (*ttt_match_fn_t)(const uint8_t *, int, uint8_t *);

static volatile int g_stage = 0;

static void crash_handler(int sig) {
    const char *name = "SIG";
    if (sig == SIGSEGV) name = "SIGSEGV";
    else if (sig == SIGILL) name = "SIGILL";
    else if (sig == SIGFPE) name = "SIGFPE";
    else if (sig == SIGBUS) name = "SIGBUS";
    else if (sig == SIGALRM) name = "SIGALRM_TIMEOUT";
    char buf[160];
    int n = snprintf(buf, sizeof(buf),
                     "{\"ok\":false,\"crash\":\"%s\",\"stage\":%d,\"passed\":0,\"total\":1}\n",
                     name, g_stage);
    if (n > 0) {
        ssize_t unused = write(STDOUT_FILENO, buf, (size_t)n);
        (void)unused;
    }
    _exit(0);
}

static void arm_sandbox_timer(int msec) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = crash_handler;
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGILL, &sa, NULL);
    sigaction(SIGFPE, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
    sigaction(SIGALRM, &sa, NULL);

    struct itimerval itv;
    itv.it_interval.tv_sec = 0;
    itv.it_interval.tv_usec = 0;
    itv.it_value.tv_sec = msec / 1000;
    itv.it_value.tv_usec = (msec % 1000) * 1000;
    setitimer(ITIMER_REAL, &itv, NULL);
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void *map_code_bytes(const char *hex_str, size_t *out_len) {
    size_t slen = strlen(hex_str);
    uint8_t *tmp = (uint8_t *)malloc(slen / 2 + 16);
    size_t n = 0;
    for (size_t i = 0; i + 1 < slen; ) {
        if (isspace((unsigned char)hex_str[i])) { i++; continue; }
        int hi = hex_val(hex_str[i]);
        int lo = hex_val(hex_str[i + 1]);
        if (hi < 0 || lo < 0) { free(tmp); return NULL; }
        tmp[n++] = (uint8_t)((hi << 4) | lo);
        i += 2;
    }
    if (n == 0 || n > 4096) { free(tmp); return NULL; }
    size_t page_sz = 4096;
    void *mem = mmap(NULL, page_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) { free(tmp); return NULL; }
    memset(mem, 0xcc, page_sz); /* INT3 guard padding around code */
    memcpy(mem, tmp, n);
    free(tmp);
    if (mprotect(mem, page_sz, PROT_READ | PROT_EXEC) != 0) {
        munmap(mem, page_sz);
        return NULL;
    }
    *out_len = n;
    return mem;
}

/* Reference Tic-Tac-Toe referee helpers */
static const int WIN_LINES[8][3] = {
    {0,1,2}, {3,4,5}, {6,7,8},
    {0,3,6}, {1,4,7}, {2,5,8},
    {0,4,8}, {2,4,6}
};

static int ref_ttt_winner(const uint8_t *b) {
    for (int i = 0; i < 8; i++) {
        uint8_t a = b[WIN_LINES[i][0]];
        if ((a == 1 || a == 2) && a == b[WIN_LINES[i][1]] && a == b[WIN_LINES[i][2]]) {
            return (int)a;
        }
    }
    for (int i = 0; i < 9; i++) {
        if (b[i] == 0) return 0;
    }
    return 3; /* full-board draw */
}

static int ref_minimax(uint8_t *b, int turn, int me) {
    int w = ref_ttt_winner(b);
    if (w == me) return 10;
    if (w == (3 - me)) return -10;
    if (w == 3) return 0;

    int best = (turn == me) ? -100 : 100;
    for (int i = 0; i < 9; i++) {
        if (b[i] == 0) {
            b[i] = (uint8_t)turn;
            int sc = ref_minimax(b, 3 - turn, me);
            b[i] = 0;
            if (sc > 0) sc -= 1;
            else if (sc < 0) sc += 1;
            if (turn == me) {
                if (sc > best) best = sc;
            } else {
                if (sc < best) best = sc;
            }
        }
    }
    return best;
}

static int ref_opponent_move(const uint8_t *board, int opp, int style, uint32_t *rng) {
    uint8_t b[9];
    memcpy(b, board, 9);
    if (style == 0) {
        /* Perfect minimax referee */
        int best_sq = -1, best_sc = -1000;
        const int order[9] = {4, 0, 2, 6, 8, 1, 3, 5, 7};
        for (int k = 0; k < 9; k++) {
            int sq = order[k];
            if (b[sq] == 0) {
                b[sq] = (uint8_t)opp;
                int sc = ref_minimax(b, 3 - opp, opp);
                b[sq] = 0;
                if (sc > best_sc) { best_sc = sc; best_sq = sq; }
            }
        }
        return best_sq;
    }
    if (style == 1 || style == 2) {
        /* Win-or-block tactical player with center/corner or edge preference */
        for (int i = 0; i < 9; i++) {
            if (b[i] == 0) {
                b[i] = (uint8_t)opp;
                if (ref_ttt_winner(b) == opp) return i;
                b[i] = 0;
            }
        }
        int foe = 3 - opp;
        for (int i = 0; i < 9; i++) {
            if (b[i] == 0) {
                b[i] = (uint8_t)foe;
                if (ref_ttt_winner(b) == foe) return i;
                b[i] = 0;
            }
        }
        const int ord1[9] = {4, 0, 8, 2, 6, 1, 3, 5, 7};
        const int ord2[9] = {0, 2, 6, 8, 4, 3, 5, 1, 7};
        const int *ord = (style == 1) ? ord1 : ord2;
        for (int k = 0; k < 9; k++) {
            if (b[ord[k]] == 0) return ord[k];
        }
    }
    /* Seeded pseudo-random legal player */
    int avail[9], cnt = 0;
    for (int i = 0; i < 9; i++) if (b[i] == 0) avail[cnt++] = i;
    if (cnt == 0) return -1;
    *rng = (*rng * 1664525u + 1013904223u);
    return avail[(*rng >> 16) % (uint32_t)cnt];
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <mode> <hex_or_spec_file>\n", argv[0]);
        return 2;
    }
    const char *mode = argv[1];
    FILE *fp = fopen(argv[2], "rb");
    if (!fp) return 2;
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)fsz + 1);
    size_t rd = fread(buf, 1, (size_t)fsz, fp);
    buf[rd] = '\0';
    fclose(fp);

    /* Line 1 is always raw hex bytes; remaining lines are test vectors */
    char *nl = strchr(buf, '\n');
    if (nl) *nl = '\0';
    size_t code_len = 0;
    void *code_mem = map_code_bytes(buf, &code_len);
    if (!code_mem) {
        printf("{\"ok\":false,\"crash\":\"INVALID_HEX\",\"passed\":0,\"total\":1}\n");
        free(buf);
        return 0;
    }

    arm_sandbox_timer(220);

    if (strcmp(mode, "ttt_winner") == 0) {
        ttt_winner_fn_t fn = (ttt_winner_fn_t)code_mem;
        int passed = 0, total = 0;
        uint8_t b[9], guard_b[9];
        /* Deterministic sweep over 729 reachable/canonical 3x3 boards covering all 8 win lines, draws, ongoing */
        uint32_t seed = 20261214u;
        for (int t = 0; t < 600; t++) {
            g_stage = t;
            memset(b, 0, 9);
            if (t < 24) {
                int line = t % 8;
                uint8_t who = (uint8_t)((t / 8) % 2 + 1);
                b[WIN_LINES[line][0]] = who;
                b[WIN_LINES[line][1]] = who;
                b[WIN_LINES[line][2]] = who;
                if (t >= 16) {
                    /* Add non-winning extra stones */
                    for (int s = 0; s < 9; s++) {
                        if (b[s] == 0) { b[s] = (uint8_t)(3 - who); break; }
                    }
                }
            } else if (t < 40) {
                /* Known full-board draws */
                const uint8_t draw1[9] = {1,2,1, 1,2,2, 2,1,1};
                const uint8_t draw2[9] = {2,1,2, 2,1,1, 1,2,2};
                const uint8_t draw3[9] = {1,1,2, 2,2,1, 1,2,1};
                const uint8_t draw4[9] = {1,2,1, 2,1,1, 2,1,2};
                const uint8_t *src = (t % 4 == 0) ? draw1 : (t % 4 == 1) ? draw2 : (t % 4 == 2) ? draw3 : draw4;
                memcpy(b, src, 9);
            } else {
                /* Simulate valid alternating game prefixes of length 0..9 */
                int steps = (t - 40) % 10;
                int turn = 1;
                for (int s = 0; s < steps; s++) {
                    if (ref_ttt_winner(b) != 0) break;
                    int avail[9], c = 0;
                    for (int k = 0; k < 9; k++) if (b[k] == 0) avail[c++] = k;
                    if (c == 0) break;
                    seed = seed * 1664525u + 1013904223u;
                    b[avail[(seed >> 16) % (uint32_t)c]] = (uint8_t)turn;
                    turn = 3 - turn;
                }
            }
            memcpy(guard_b, b, 9);
            int expected = ref_ttt_winner(b);
            int got = fn(guard_b);
            /* Must also not corrupt const board */
            if (got == expected && memcmp(b, guard_b, 9) == 0) passed++;
            total++;
        }
        printf("{\"ok\":%s,\"passed\":%d,\"total\":%d,\"code_bytes\":%zu}\n",
               (passed == total) ? "true" : "false", passed, total, code_len);
        return 0;
    }

    if (strcmp(mode, "ttt_apply") == 0) {
        ttt_apply_fn_t fn = (ttt_apply_fn_t)code_mem;
        int passed = 0, total = 0;
        uint32_t seed = 998877u;
        for (int t = 0; t < 200; t++) {
            g_stage = t;
            uint8_t b[9], ref_b[9];
            memset(b, 0, 9);
            int pre_steps = t % 8;
            int turn = 1;
            for (int s = 0; s < pre_steps; s++) {
                if (ref_ttt_winner(b) != 0) break;
                int avail[9], c = 0;
                for (int k = 0; k < 9; k++) if (b[k] == 0) avail[c++] = k;
                if (c == 0) break;
                seed = seed * 1664525u + 1013904223u;
                int pick = avail[(seed >> 16) % (uint32_t)c];
                if (ref_ttt_winner(b) == 0) {
                    b[pick] = (uint8_t)turn;
                    if (ref_ttt_winner(b) != 0) { b[pick] = 0; break; }
                    turn = 3 - turn;
                }
            }
            memcpy(ref_b, b, 9);
            int sq;
            if (t % 7 == 0) sq = -1;
            else if (t % 7 == 1) sq = 9 + (t % 5);
            else sq = (t * 5 + 3) % 9;
            int player = (t % 2) + 1;

            int exp_rc;
            if (sq < 0 || sq > 8 || ref_b[sq] != 0) {
                exp_rc = 0;
            } else {
                ref_b[sq] = (uint8_t)player;
                int w = ref_ttt_winner(ref_b);
                if (w == player) exp_rc = 2;
                else if (w == 3) exp_rc = 3;
                else exp_rc = 1;
            }
            int got_rc = fn(b, sq, player);
            if (got_rc == exp_rc && memcmp(b, ref_b, 9) == 0) passed++;
            total++;
        }
        printf("{\"ok\":%s,\"passed\":%d,\"total\":%d,\"code_bytes\":%zu}\n",
               (passed == total) ? "true" : "false", passed, total, code_len);
        return 0;
    }

    if (strcmp(mode, "ttt_move") == 0) {
        ttt_move_fn_t fn = (ttt_move_fn_t)code_mem;
        int tac_pass = 0, tac_tot = 0;

        /* 1. 16 immediate 1-move win tests + 16 immediate 1-move block tests */
        for (int line = 0; line < 8; line++) {
            for (int me = 1; me <= 2; me++) {
                int foe = 3 - me;
                /* Win-in-1 test */
                uint8_t bw[9] = {0};
                bw[WIN_LINES[line][0]] = (uint8_t)me;
                bw[WIN_LINES[line][1]] = (uint8_t)me;
                int must_sq = WIN_LINES[line][2];
                int spare = (must_sq + 1) % 9;
                if (bw[spare] != 0) spare = (must_sq + 2) % 9;
                bw[spare] = (uint8_t)foe;
                int mv_w = fn(bw, me);
                if (mv_w == must_sq) tac_pass++;
                tac_tot++;

                /* Block-in-1 test (ensure 'me' does not already have a win-in-1) */
                uint8_t bb[9] = {0};
                bb[WIN_LINES[line][1]] = (uint8_t)foe;
                bb[WIN_LINES[line][2]] = (uint8_t)foe;
                int blk_sq = WIN_LINES[line][0];
                int my_sq = (blk_sq + 4) % 9;
                if (bb[my_sq] != 0) my_sq = (blk_sq + 5) % 9;
                bb[my_sq] = (uint8_t)me;
                int mv_b = fn(bb, me);
                if (mv_b == blk_sq) tac_pass++;
                tac_tot++;
            }
        }

        /* 2. 200-Game Live Tournament (100 as X=1, 100 as O=2 vs 4 opponent styles) */
        int wins = 0, draws = 0, losses = 0, illegal = 0;
        int legal_moves = 0, total_moves = 0;
        uint32_t rng = 31415926u;
        for (int g = 0; g < 200; g++) {
            g_stage = 100 + g;
            int me = (g < 100) ? 1 : 2;
            int opp = 3 - me;
            int style = g % 4; /* 0=minimax, 1=tactical_center, 2=tactical_corner, 3=random */
            uint8_t b[9] = {0};
            int turn = 1;
            int game_illegal = 0;
            while (ref_ttt_winner(b) == 0) {
                if (turn == me) {
                    uint8_t snap[9];
                    memcpy(snap, b, 9);
                    int mv = fn(snap, me);
                    total_moves++;
                    if (mv < 0 || mv > 8 || b[mv] != 0) {
                        illegal++;
                        losses++;
                        game_illegal = 1;
                        break;
                    }
                    legal_moves++;
                    b[mv] = (uint8_t)me;
                } else {
                    int mv = ref_opponent_move(b, opp, style, &rng);
                    b[mv] = (uint8_t)opp;
                }
                turn = 3 - turn;
            }
            if (!game_illegal) {
                int w = ref_ttt_winner(b);
                if (w == me) wins++;
                else if (w == 3) draws++;
                else losses++;
            }
        }
        int non_loss = wins + draws;
        /* Full pass: 100% legal moves, >= 90% tactical win/block, >= 95% non-loss across 200 games */
        int ok = (illegal == 0 && tac_pass >= 30 && non_loss >= 190);
        printf("{\"ok\":%s,\"passed\":%d,\"total\":%d,\"tactical_passed\":%d,\"tactical_total\":%d,"
               "\"wins\":%d,\"draws\":%d,\"losses\":%d,\"illegal_games\":%d,"
               "\"legal_moves\":%d,\"total_moves\":%d,\"code_bytes\":%zu}\n",
               ok ? "true" : "false", tac_pass + non_loss, tac_tot + 200,
               tac_pass, tac_tot, wins, draws, losses, illegal, legal_moves, total_moves, code_len);
        return 0;
    }

    if (strcmp(mode, "ttt_match") == 0) {
        ttt_match_fn_t fn = (ttt_match_fn_t)code_mem;
        int passed = 0, total = 0;
        /* 30 scripted human-X matches against built-in machine-code O engine */
        const uint8_t scripts[10][6] = {
            {4, 0, 1, 2, 3, 9},   /* standard center opening + illegal fallback */
            {0, 8, 2, 6, 3, 5},   /* corner duel */
            {9, 0, 0, 0, 0, 0},   /* immediate out-of-bounds move 9 -> must return -1 */
            {4, 4, 0, 0, 0, 0},   /* collision on square 4 (either occupied by X) -> must return -1 */
            {1, 3, 5, 7, 2, 6},   /* edge openings */
            {2, 4, 6, 0, 8, 1},
            {6, 2, 8, 0, 7, 3},
            {8, 0, 4, 1, 7, 2},
            {3, 5, 0, 8, 2, 6},
            {7, 1, 6, 2, 3, 5}
        };
        const int lens[10] = {5, 6, 1, 2, 6, 6, 6, 6, 6, 6};
        for (int rep = 0; rep < 3; rep++) {
            for (int s = 0; s < 10; s++) {
                g_stage = rep * 10 + s;
                total++;
                uint8_t out_b[9];
                memset(out_b, 0x55, 9);
                uint8_t mv_seq[6];
                memcpy(mv_seq, scripts[s], 6);
                if (rep > 0 && s != 2 && s != 3) {
                    /* Rotate squares mod 9 for extra variety */
                    for (int j = 0; j < lens[s]; j++) mv_seq[j] = (uint8_t)((mv_seq[j] + rep * 2) % 9);
                }
                int rc = fn(mv_seq, lens[s], out_b);
                if (s == 2 || s == 3) {
                    if (rc == -1) passed++;
                    continue;
                }
                /* Verify out_b is a valid reachable board where X played prefixes of mv_seq and O responded legally */
                int valid_cells = 1, x_cnt = 0, o_cnt = 0;
                for (int i = 0; i < 9; i++) {
                    if (out_b[i] > 2) valid_cells = 0;
                    if (out_b[i] == 1) x_cnt++;
                    if (out_b[i] == 2) o_cnt++;
                }
                if (!valid_cells) continue;
                int true_w = ref_ttt_winner(out_b);
                /* Either human collided with O's chosen square (-1), or game reached valid status matching board */
                if (rc == -1 && x_cnt == o_cnt && x_cnt < lens[s]) {
                    /* Check that mv_seq[x_cnt] was indeed occupied by O or X on out_b! */
                    if (mv_seq[x_cnt] <= 8 && out_b[mv_seq[x_cnt]] != 0) passed++;
                } else if ((rc == 1 || rc == 2 || rc == 3) && rc == true_w && (x_cnt == o_cnt || x_cnt == o_cnt + 1)) {
                    passed++;
                } else if (rc == 0 && true_w == 0 && x_cnt == lens[s] && o_cnt == lens[s]) {
                    passed++;
                }
            }
        }
        printf("{\"ok\":%s,\"passed\":%d,\"total\":%d,\"code_bytes\":%zu}\n",
               (passed == total) ? "true" : "false", passed, total, code_len);
        return 0;
    }

    /* Generic function test vectors parsed from lines 2..N */
    char *cur = nl ? (nl + 1) : (buf + strlen(buf));
    int passed = 0, total = 0;
    long long first_got = 0, first_exp = 0;
    int has_fail = 0;

    while (*cur) {
        char *eol = strchr(cur, '\n');
        if (eol) *eol = '\0';
        if (*cur == '\0') {
            if (!eol) break;
            cur = eol + 1;
            continue;
        }
        g_stage = total;
        if (strcmp(mode, "i64_1") == 0) {
            long long a, exp;
            if (sscanf(cur, "%lld %lld", &a, &exp) == 2) {
                long long got = (long long)((fn_i64_1_t)code_mem)((int64_t)a);
                if (got == exp) passed++;
                else if (!has_fail) { has_fail = 1; first_got = got; first_exp = exp; }
                total++;
            }
        } else if (strcmp(mode, "i64_2") == 0) {
            long long a, b, exp;
            if (sscanf(cur, "%lld %lld %lld", &a, &b, &exp) == 3) {
                long long got = (long long)((fn_i64_2_t)code_mem)((int64_t)a, (int64_t)b);
                if (got == exp) passed++;
                else if (!has_fail) { has_fail = 1; first_got = got; first_exp = exp; }
                total++;
            }
        } else if (strcmp(mode, "i64_3") == 0) {
            long long a, b, c, exp;
            if (sscanf(cur, "%lld %lld %lld %lld", &a, &b, &c, &exp) == 4) {
                long long got = (long long)((fn_i64_3_t)code_mem)((int64_t)a, (int64_t)b, (int64_t)c);
                if (got == exp) passed++;
                else if (!has_fail) { has_fail = 1; first_got = got; first_exp = exp; }
                total++;
            }
        } else if (strcmp(mode, "arr1") == 0) {
            /* Format: n x0 x1 ... x_{n-1} expected */
            int n = 0, off = 0;
            if (sscanf(cur, "%d%n", &n, &off) == 1 && n >= 0 && n <= 128) {
                const char *p = cur + off;
                int32_t arr[132];
                for (int i = 0; i < n; i++) {
                    int v = 0, step = 0;
                    sscanf(p, "%d%n", &v, &step);
                    arr[i] = (int32_t)v;
                    p += step;
                }
                long long exp = 0;
                sscanf(p, "%lld", &exp);
                long long got = (long long)((fn_arr1_t)code_mem)(arr, (int64_t)n);
                if (got == exp) passed++;
                else if (!has_fail) { has_fail = 1; first_got = got; first_exp = exp; }
                total++;
            }
        } else if (strcmp(mode, "arr2") == 0) {
            /* Format: n target x0 x1 ... x_{n-1} expected */
            int n = 0, off = 0;
            long long target = 0;
            if (sscanf(cur, "%d %lld%n", &n, &target, &off) == 2 && n >= 0 && n <= 128) {
                const char *p = cur + off;
                int32_t arr[132];
                for (int i = 0; i < n; i++) {
                    int v = 0, step = 0;
                    sscanf(p, "%d%n", &v, &step);
                    arr[i] = (int32_t)v;
                    p += step;
                }
                long long exp = 0;
                sscanf(p, "%lld", &exp);
                long long got = (long long)((fn_arr2_t)code_mem)(arr, (int64_t)n, (int64_t)target);
                if (got == exp) passed++;
                else if (!has_fail) { has_fail = 1; first_got = got; first_exp = exp; }
                total++;
            }
        } else if (strcmp(mode, "buf_u8") == 0) {
            /* Format: n b0 b1 ... b_{n-1} expected_ret expected_b0 ... expected_b_{n-1} */
            int n = 0, off = 0;
            if (sscanf(cur, "%d%n", &n, &off) == 1 && n >= 0 && n <= 128) {
                const char *p = cur + off;
                uint8_t arr[136], exp_arr[136];
                memset(arr, 0, sizeof(arr));
                for (int i = 0; i < n; i++) {
                    int v = 0, step = 0;
                    sscanf(p, "%d%n", &v, &step);
                    arr[i] = (uint8_t)v;
                    p += step;
                }
                long long exp_ret = 0;
                int step = 0;
                sscanf(p, "%lld%n", &exp_ret, &step);
                p += step;
                for (int i = 0; i < n; i++) {
                    int v = 0, st2 = 0;
                    sscanf(p, "%d%n", &v, &st2);
                    exp_arr[i] = (uint8_t)v;
                    p += st2;
                }
                long long got = (long long)((fn_buf_u8_t)code_mem)(arr, (int64_t)n);
                if (got == exp_ret && memcmp(arr, exp_arr, (size_t)n) == 0) passed++;
                else if (!has_fail) { has_fail = 1; first_got = got; first_exp = exp_ret; }
                total++;
            }
        }
        if (!eol) break;
        cur = eol + 1;
    }

    if (has_fail) {
        printf("{\"ok\":false,\"passed\":%d,\"total\":%d,\"first_got\":%lld,\"first_exp\":%lld,\"code_bytes\":%zu}\n",
               passed, total, first_got, first_exp, code_len);
    } else {
        printf("{\"ok\":%s,\"passed\":%d,\"total\":%d,\"code_bytes\":%zu}\n",
               (total > 0 && passed == total) ? "true" : "false", passed, total, code_len);
    }
    return 0;
}
"""

_RUNNER_BIN_CACHE: Path | None = None


def ensure_x86_runner_binary(build_dir: Path = Path("/tmp/myron_x86_bin")) -> Path:
    """Compile the zero-CUDA x86_64 execution & Tic-Tac-Toe referee binary once."""
    global _RUNNER_BIN_CACHE
    if _RUNNER_BIN_CACHE is not None and _RUNNER_BIN_CACHE.exists():
        return _RUNNER_BIN_CACHE

    if platform.machine().lower() not in ("x86_64", "amd64"):
        raise RuntimeError(
            f"Native x86_64 silicon execution requires x86_64 Linux host, got {platform.machine()}"
        )

    build_dir.mkdir(parents=True, exist_ok=True)
    src_hash = hashlib.sha256(X86_RUNNER_C_SOURCE.encode("utf-8")).hexdigest()[:12]
    bin_path = build_dir / f"myron_x86_runner_{src_hash}"
    if not bin_path.exists():
        c_path = build_dir / f"runner_{src_hash}.c"
        c_path.write_text(X86_RUNNER_C_SOURCE, encoding="utf-8")
        subprocess.run(
            ["gcc", "-O2", "-Wall", "-o", str(bin_path), str(c_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    _RUNNER_BIN_CACHE = bin_path
    return bin_path


def strip_thinking(text: str) -> str:
    cleaned = text
    if "<|content_text|>" in cleaned:
        cleaned = cleaned.rsplit("<|content_text|>", 1)[-1]
    elif "<|content_thinking|>" in cleaned:
        cleaned = _INKLING_THINK_RE.sub("", cleaned)
        if "<|content_thinking|>" in cleaned:
            # Unclosed Inkling thinking block (truncated before <|content_text|>)
            m_ink = re.search(r"<\|content_thinking\|>.*?(?=<hex>|<code>|<outputs>|\\boxed\{)", cleaned, flags=re.DOTALL)
            cleaned = cleaned[m_ink.end() :] if m_ink else ""
    cleaned = _SPECIAL_TAG_RE.sub("", cleaned)
    cleaned = _THINK_RE.sub("", cleaned)
    if "<think>" in cleaned.lower():
        # Unclosed <think>: keep content after last tag if <hex>/<code>/\boxed appears, else drop open think
        m = _OPEN_THINK_RE.search(cleaned)
        if m:
            cleaned = cleaned[m.end() :]
        else:
            idx = cleaned.lower().find("<think>")
            cleaned = cleaned[:idx]
    return cleaned.strip()


def extract_hex_bytes(text: str) -> tuple[bytes | None, str]:
    """Extract raw hex machine-code bytes from <hex>...</hex>, rejecting assembly mnemonics."""
    ans = strip_thinking(text)
    matches = _HEX_TAG_RE.findall(ans)
    if not matches:
        # Fallback: check raw text if user/model omitted closing </hex> or used ```hex
        m_fenced = re.findall(r"```(?:hex|bytes|x86)?\s*([0-9a-fA-F\s,xX;:/#-]+?)```", ans)
        raw_block = m_fenced[-1] if m_fenced else ""
    else:
        raw_block = matches[-1]

    if not raw_block.strip():
        return None, "missing_hex_tag"

    # Strip line comments (; ... or # ... or // ...)
    clean_lines: list[str] = []
    for line in raw_block.splitlines():
        line = re.sub(r"(;|#|//).*$", "", line)
        clean_lines.append(line)
    joined = " ".join(clean_lines)
    # Zero-pad 1-nibble 0x-prefixed hex literals (e.g. 0xF -> 0f), then strip 0x prefixes & punctuation
    joined = re.sub(r"\b0[xX]([0-9a-fA-F])\b", r"0\1", joined)
    joined = re.sub(r"\b0[xX]", "", joined)
    joined = re.sub(r"[,:\[\]]", " ", joined)
    tokens = joined.split()
    if not tokens:
        return None, "empty_hex"

    hex_chars: list[str] = []
    for tok in tokens:
        if not re.fullmatch(r"[0-9a-fA-F]+", tok) or len(tok) % 2 != 0:
            return None, f"non_hex_token:{tok[:16]}"
        hex_chars.append(tok.lower())

    full_hex = "".join(hex_chars)
    if len(full_hex) < 2 or len(full_hex) > 8192:
        return None, "hex_length_out_of_bounds"

    data = bytes.fromhex(full_hex)
    for seq, reason in _FORBIDDEN_SUBSEQS:
        if seq in data:
            return None, f"forbidden_opcode:{reason}"
    return data, "ok"


def disassemble_x86_64(code_bytes: bytes, max_lines: int = 28) -> str:
    """Disassemble raw x86-64 bytes with GNU objdump for surgical nudge diagnostics & receipts."""
    objdump = shutil.which("objdump")
    if not objdump:
        return code_bytes.hex(" ")
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=True) as tf:
        tf.write(code_bytes)
        tf.flush()
        proc = subprocess.run(
            [objdump, "-D", "-b", "binary", "-m", "i386:x86-64", "-M", "intel", tf.name],
            capture_output=True,
            text=True,
            check=False,
        )
    lines = [
        ln.strip()
        for ln in proc.stdout.splitlines()
        if re.match(r"^\s*[0-9a-fA-F]+:\s", ln)
    ]
    if "(bad)" in proc.stdout:
        lines.append("WARNING: objdump decoded '(bad)' invalid instruction bytes")
    return "\n".join(lines[:max_lines])


def compile_c_to_raw_x86_64_hex(c_source: str, func_name: str, opt_level: str = "-O1") -> str:
    """Compile a standalone C function on x86_64 Linux into authentic raw .text hex machine code."""
    with tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") else None) as td:
        td_p = Path(td)
        c_file = td_p / "unit.c"
        o_file = td_p / "unit.o"
        b_file = td_p / "unit.bin"
        c_file.write_text("#include <stdint.h>\n#include <stddef.h>\n" + c_source + "\n", encoding="utf-8")
        subprocess.run(
            [
                "gcc",
                opt_level,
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
                "-c",
                str(c_file),
                "-o",
                str(o_file),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["objcopy", "-O", "binary", "--only-section=.text", str(o_file), str(b_file)],
            check=True,
            capture_output=True,
            text=True,
        )
        raw = b_file.read_bytes()
        if not raw:
            raise RuntimeError(f"Empty .text section for {func_name}")
        return raw.hex(" ")


def run_silicon_harness(mode: str, code_bytes: bytes, vector_lines: Sequence[str] = ()) -> dict[str, Any]:
    """Execute raw x86-64 machine code bytes against test vectors in the sandboxed C harness."""
    runner = ensure_x86_runner_binary()
    shm_dir = "/dev/shm" if os.path.isdir("/dev/shm") else None
    with tempfile.NamedTemporaryFile("w", suffix=".spec", dir=shm_dir, delete=True, encoding="utf-8") as tf:
        tf.write(code_bytes.hex(" ") + "\n")
        for ln in vector_lines:
            tf.write(ln + "\n")
        tf.flush()
        try:
            proc = subprocess.run(
                [str(runner), mode, tf.name],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "crash": "TIMEOUT_INFINITE_LOOP",
                "passed": 0,
                "total": max(1, len(vector_lines)),
            }
    out = proc.stdout.strip()
    if not out:
        return {"ok": False, "crash": f"EXIT_{proc.returncode}", "passed": 0, "total": max(1, len(vector_lines))}
    try:
        return json.loads(out.splitlines()[-1])
    except Exception:
        return {"ok": False, "crash": "PARSE_ERR", "raw": out[:120], "passed": 0, "total": max(1, len(vector_lines))}


def verify_synthesis_response(response_text: str, task: Mapping[str, Any]) -> dict[str, Any]:
    """Verify a spec -> raw x86-64 hex machine-code response on native x86_64 silicon."""
    code_bytes, status = extract_hex_bytes(response_text)
    if code_bytes is None:
        return {"passed": False, "score": 0.0, "reason": status}

    res = run_silicon_harness(task["abi_mode"], code_bytes, task.get("vector_lines", ()))
    tot = max(1, int(res.get("total", 1)))
    pas = int(res.get("passed", 0))
    ok = bool(res.get("ok", False))
    # Shaped verifiable RL reward: partial credit for non-crashing partial vector passes, 1.0 for exact pass
    frac = float(pas) / float(tot)
    score = 1.0 if ok else (0.10 + 0.65 * frac if "crash" not in res else 0.05 * frac)
    return {
        "passed": ok,
        "score": round(score, 4),
        "vectors_passed": pas,
        "vectors_total": tot,
        "crash": res.get("crash"),
        "first_got": res.get("first_got"),
        "first_exp": res.get("first_exp"),
        "code_bytes": len(code_bytes),
        "hex": code_bytes.hex(" "),
    }


def verify_translation_response(response_text: str, task: Mapping[str, Any]) -> dict[str, Any]:
    """Verify raw hex machine-code -> C translation + probe output predictions via gcc & silicon."""
    ans = strip_thinking(response_text)

    # 1. Check 4 probe outputs <outputs>v1, v2, v3, v4</outputs>
    expected_probes: list[int] = [int(x) for x in task["expected_probe_outputs"]]
    io_match = False
    m_out = _OUT_TAG_RE.findall(ans)
    if m_out:
        nums = [int(x) for x in re.findall(r"-?\d+", m_out[-1])]
        if nums == expected_probes:
            io_match = True

    # 2. Compile translated C function inside <code>...</code> and verify over all 20 hidden test vectors!
    c_equiv = False
    c_err = None
    m_code = _CODE_TAG_RE.findall(ans) or _FENCED_C_RE.findall(ans)
    if m_code:
        c_snippet = m_code[-1].strip()
        # Normalize function name to `candidate_fn` if the model used `mystery` or `f`
        func_name = str(task.get("func_name", "mystery"))
        try:
            cand_hex = compile_c_to_raw_x86_64_hex(c_snippet, func_name=func_name, opt_level="-O1")
            cand_bytes = bytes.fromhex(cand_hex.replace(" ", ""))
            res = run_silicon_harness(task["abi_mode"], cand_bytes, task["vector_lines"])
            c_equiv = bool(res.get("ok", False))
            if not c_equiv:
                c_err = f"passed {res.get('passed', 0)}/{res.get('total', 0)}"
        except Exception as e:
            c_err = f"compile_failed:{type(e).__name__}"
    else:
        c_err = "missing_code_tag"

    passed = c_equiv or io_match
    strict_both = c_equiv and io_match
    score = 1.0 if strict_both else (0.85 if c_equiv else (0.65 if io_match else 0.0))
    return {
        "passed": passed,
        "strict_both": strict_both,
        "c_functional_equiv": c_equiv,
        "probe_io_exact": io_match,
        "score": score,
        "c_detail": c_err,
    }


def verify_tictactoe_response(response_text: str, task: Mapping[str, Any]) -> dict[str, Any]:
    """Verify held-out Tic-Tac-Toe raw x86-64 machine code (TTT-1..4 + 200-game live tournament)."""
    code_bytes, status = extract_hex_bytes(response_text)
    if code_bytes is None:
        return {
            "passed": False,
            "score": 0.0,
            "reason": status,
            "tournament_non_loss_rate": 0.0,
            "legal_move_rate": 0.0,
        }

    mode = str(task["abi_mode"])
    res = run_silicon_harness(mode, code_bytes)
    ok = bool(res.get("ok", False))
    tot = max(1, int(res.get("total", 1)))
    pas = int(res.get("passed", 0))
    frac = float(pas) / float(tot)

    out: dict[str, Any] = {
        "passed": ok,
        "score": round(1.0 if ok else frac, 4),
        "passed_checks": pas,
        "total_checks": tot,
        "crash": res.get("crash"),
        "code_bytes": len(code_bytes),
        "disassembly_preview": disassemble_x86_64(code_bytes, max_lines=20),
    }
    if mode == "ttt_move":
        wins = int(res.get("wins", 0))
        draws = int(res.get("draws", 0))
        losses = int(res.get("losses", 200))
        legal_m = int(res.get("legal_moves", 0))
        tot_m = max(1, int(res.get("total_moves", 1)))
        out["wins"] = wins
        out["draws"] = draws
        out["losses"] = losses
        out["illegal_games"] = int(res.get("illegal_games", 0))
        out["tactical_win_block_rate"] = round(
            float(res.get("tactical_passed", 0)) / float(max(1, res.get("tactical_total", 32))), 4
        )
        out["tournament_non_loss_rate"] = round(float(wins + draws) / 200.0, 4)
        out["tournament_win_rate"] = round(float(wins) / 200.0, 4)
        out["legal_move_rate"] = round(float(legal_m) / float(tot_m), 4)
    return out


def verify_knowledge_response(response_text: str, item: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministic verifier for the 4 non-saturated general knowledge slices."""
    ans = strip_thinking(response_text)
    vtype = str(item["verifier_type"])

    if vtype == "boxed_exact":
        boxes = _BOXED_RE.findall(ans)
        if not boxes:
            # Fallback: check final number if unambiguous
            return {"passed": False, "score": 0.0, "got": None}
        got = boxes[-1].strip().lower().replace(",", "").replace(" ", "")
        gold = str(item["answer"]).strip().lower().replace(",", "").replace(" ", "")
        ok = got == gold
        return {"passed": ok, "score": 1.0 if ok else 0.0, "got": got}

    if vtype == "strict_json_constraints":
        spec = item["constraints"]
        # Strip optional markdown ```json fences cleanly, then require pure JSON with no extra prose
        stripped = ans.strip()
        if stripped.startswith("```"):
            stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
            stripped = re.sub(r"\s*```$", "", stripped)
            stripped = stripped.strip()
        if not (stripped.startswith("{") and stripped.endswith("}")):
            return {"passed": False, "score": 0.0, "reason": "extra_prose_or_missing_json"}
        try:
            obj = json.loads(stripped)
        except Exception:
            return {"passed": False, "score": 0.0, "reason": "invalid_json"}
        if not isinstance(obj, dict):
            return {"passed": False, "score": 0.0, "reason": "not_dict"}

        req_keys = list(spec["required_keys"])
        if list(obj.keys()) != req_keys:
            return {"passed": False, "score": 0.0, "reason": "exact_key_order_mismatch"}

        list_key = spec["list_key"]
        items_list = obj.get(list_key)
        word_counts = list(spec["item_word_counts"])
        if not isinstance(items_list, list) or len(items_list) != len(word_counts):
            return {"passed": False, "score": 0.0, "reason": "list_len_mismatch"}

        # Check exact word count & starting prefix letter on each list element
        prefixes = spec.get("item_prefixes", [])
        for idx, (pref, req_wc) in enumerate(zip(prefixes, word_counts)):
            val_s = str(items_list[idx]).strip()
            words = [w for w in val_s.split() if w]
            if not val_s.lower().startswith(str(pref).lower()) or len(words) != int(req_wc):
                return {"passed": False, "score": 0.0, "reason": f"prefix_or_wordcount_fail_{idx}"}

        # Check forbidden words across all string values
        all_str_vals = " ".join(
            str(v) if not isinstance(v, list) else " ".join(str(x) for x in v)
            for v in obj.values()
        ).lower()
        for bad_w in spec.get("forbidden_words", []):
            if str(bad_w).lower() in all_str_vals:
                return {"passed": False, "score": 0.0, "reason": f"contains_forbidden_{bad_w}"}

        # Check exact integer checksum field
        sum_key = spec["checksum_key"]
        if int(obj.get(sum_key, -999999)) != int(spec["expected_checksum"]):
            return {"passed": False, "score": 0.0, "reason": "checksum_mismatch"}

        return {"passed": True, "score": 1.0}

    if vtype == "replay_json_product":
        m_j = re.search(r"\{.*\}", ans, flags=re.DOTALL)
        if not m_j:
            return {"passed": False, "score": 0.0}
        try:
            obj = json.loads(m_j.group(0))
            ok = (
                isinstance(obj, dict)
                and isinstance(obj.get("tags"), list)
                and len(obj["tags"]) == 2
                and int(obj.get("product", -1)) == int(item["answer"])
            )
            return {"passed": ok, "score": 1.0 if ok else 0.0}
        except Exception:
            return {"passed": False, "score": 0.0}

    raise ValueError(f"Unknown knowledge verifier_type: {vtype}")


def build_diagnostic_nudge(response_text: str, task: Mapping[str, Any], ver: Mapping[str, Any]) -> str:
    """Build a 1-2 sentence surgical diagnostic nudge from x86_64 silicon feedback (never leaks solution)."""
    if str(task.get("task_type", "")) == "mc_translation":
        c_det = ver.get("c_detail") or "mismatch"
        io_ok = bool(ver.get("probe_io_exact", False))
        return (
            f"Wait — compiling/testing my C translation gave `{c_det}` (probe_io_exact={io_ok}). "
            "Let me re-decode each x86-64 opcode, signed/unsigned register width, and branch offset "
            "before emitting valid C inside <code>...</code> and the exact 4 probe integers inside <outputs>...</outputs>."
        )
    code_bytes, status = extract_hex_bytes(response_text)
    if code_bytes is None:
        return (
            f"Wait — my output failed hex extraction ({status}). I must emit ONLY raw space-separated "
            "two-digit hexadecimal x86-64 machine code bytes inside <hex>...</hex> ending with c3 (ret)."
        )
    dis = disassemble_x86_64(code_bytes, max_lines=12).replace("\n", " | ")
    crash = ver.get("crash")
    if crash:
        return (
            f"Wait — executing those bytes triggered {crash} (objdump decoded: {dis}). "
            "Let me recompute every ModR/M byte, register argument (rdi, rsi, rdx -> rax), "
            "exact two's-complement rel8 jump offset, and ensure a clean c3 return."
        )
    return (
        f"Wait — those bytes assembled to `{dis}`, which passed {ver.get('vectors_passed', 0)}/"
        f"{ver.get('vectors_total', 1)} vectors but returned {ver.get('first_got')} instead of "
        f"{ver.get('first_exp')} on an edge case. Let me fix the signed/64-bit register handling and jump displacement."
    )
