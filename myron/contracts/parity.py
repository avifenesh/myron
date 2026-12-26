"""Pre-step-1 training-vs-serving numerical and greedy near-tie parity gate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from myron.protocol import ParityReport


@dataclass(frozen=True)
class ParityProbe:
    hidden_or_state: np.ndarray  # float32[...]
    top5_ids: np.ndarray  # int64[T, 5]
    top5_logprobs: np.ndarray  # float32[T, 5]


def _failed(detail: str) -> ParityReport:
    return ParityReport(
        passed=False,
        max_state_abs_err=float("nan"),
        max_top5_logprob_err=float("nan"),
        greedy_match_rate=0.0,
        max_mismatch_tie_margin=float("nan"),
        detail=detail,
    )


def verify_serving_parity(
    train_probe: ParityProbe,
    serve_probe: ParityProbe,
    max_state_tol: float = 1e-3,
    max_logprob_tol: float = 0.05,
    min_greedy_match: float = 0.98,
    allowed_tie_margin_nats: float = 0.08,
) -> ParityReport:
    """Compare training-mode forward against live serving engine (vLLM, SGLang, oMLX).

    Fails on an empty probe or mismatched shapes. The logprob error is the max absolute
    difference over every token id that appears in both top-k lists at a position, so a
    tail-mass mismatch (temperature, softcap) fails even when rank 1 agrees.
    """
    t_st = np.asarray(train_probe.hidden_or_state, dtype=np.float32)
    s_st = np.asarray(serve_probe.hidden_or_state, dtype=np.float32)
    t_ids = np.asarray(train_probe.top5_ids, dtype=np.int64)
    s_ids = np.asarray(serve_probe.top5_ids, dtype=np.int64)
    t_lp = np.asarray(train_probe.top5_logprobs, dtype=np.float32)
    s_lp = np.asarray(serve_probe.top5_logprobs, dtype=np.float32)

    if t_st.shape != s_st.shape:
        return _failed(f"state shape mismatch: train {t_st.shape} vs serve {s_st.shape}")
    if t_ids.ndim != 2 or t_ids.shape[0] == 0 or t_ids.shape[1] < 2:
        return _failed(f"top-k ids must be [T>=1, k>=2], got {t_ids.shape}")
    for name, arr in (("serve ids", s_ids), ("train logprobs", t_lp), ("serve logprobs", s_lp)):
        if arr.shape != t_ids.shape:
            return _failed(f"{name} shape {arr.shape} != train ids shape {t_ids.shape}")
    if not (np.all(np.isfinite(t_st)) and np.all(np.isfinite(s_st))
            and np.all(np.isfinite(t_lp)) and np.all(np.isfinite(s_lp))):
        return _failed("non-finite value in probe state or logprobs")

    state_err = float(np.max(np.abs(t_st - s_st))) if t_st.size else 0.0

    greedy_eq = t_ids[:, 0] == s_ids[:, 0]
    greedy_rate = float(np.mean(greedy_eq))

    # Logprob error on shared ids: same token, same position, any rank.
    shared = t_ids[:, :, None] == s_ids[:, None, :]
    lp_diff = np.abs(t_lp[:, :, None] - s_lp[:, None, :])
    shared_lp_err = float(np.max(np.where(shared, lp_diff, 0.0)))

    mismatches = np.where(~greedy_eq)[0]
    max_tie_margin = 0.0
    unexplained_swap = False
    for idx in mismatches:
        margin_t = float(t_lp[idx, 0] - t_lp[idx, 1])
        margin_s = float(s_lp[idx, 0] - s_lp[idx, 1])
        worst_margin = max(margin_t, margin_s)
        max_tie_margin = max(max_tie_margin, worst_margin)
        # Serve's top-1 should still appear in train's top-2 on genuine bf16/quantized near-ties
        if s_ids[idx, 0] not in t_ids[idx, :2] or worst_margin > allowed_tie_margin_nats:
            unexplained_swap = True

    passed = (
        state_err <= max_state_tol
        and shared_lp_err <= max_logprob_tol
        and greedy_rate >= min_greedy_match
        and not unexplained_swap
    )
    detail = (
        "OK"
        if passed
        else (
            f"state_err={state_err:.5f}, lp_err={shared_lp_err:.4f}, "
            f"greedy={greedy_rate:.3f}, max_tie_margin={max_tie_margin:.4f}, "
            f"unexplained_swap={unexplained_swap}"
        )
    )
    return ParityReport(
        passed=passed,
        max_state_abs_err=state_err,
        max_top5_logprob_err=shared_lp_err,
        greedy_match_rate=greedy_rate,
        max_mismatch_tie_margin=max_tie_margin,
        detail=detail,
    )
