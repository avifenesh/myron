from __future__ import annotations

from typing import List, Sequence

from .contracts import KillTestVerdict


def kendall_tau(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Pure-Python Kendall rank correlation tau-a for Kill Test 2 proxy verification."""
    n = len(xs)
    if n != len(ys) or n < 2:
        raise ValueError("Need matched sequences of length >= 2")
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            prod = dx * dy
            if prod > 0:
                concordant += 1
            elif prod < 0:
                discordant += 1
    denom = concordant + discordant
    return (concordant - discordant) / float(denom) if denom > 0 else 0.0


def eval_headroom_killtest(
    best_goodput_gain_pct: float,
    best_kl_reduction_pct: float,
    min_goodput_pct: float = 8.0,
    min_kl_red_pct: float = 12.0,
) -> KillTestVerdict:
    passed = (best_goodput_gain_pct >= min_goodput_pct) or (best_kl_reduction_pct >= min_kl_red_pct)
    return KillTestVerdict(
        test_id="KT1",
        name="Headroom Existence over Static Baseline",
        passed=passed,
        metric_name="max(goodput_gain_%, kl_reduction_%)",
        measured_value=max(best_goodput_gain_pct, best_kl_reduction_pct),
        threshold=min(min_goodput_pct, min_kl_red_pct),
        action_on_result=(
            "KEEP recursive stratum + per-expert allocation"
            if passed
            else "KILL fine-grained search in this regime; emit deterministic Tier-0 rule"
        ),
        details={"goodput_gain_pct": best_goodput_gain_pct, "kl_reduction_pct": best_kl_reduction_pct},
    )


def eval_proxy_rank_killtest(
    proxy_scores: Sequence[float],
    ground_truth_scores: Sequence[float],
    min_tau: float = 0.70,
) -> KillTestVerdict:
    tau = kendall_tau(proxy_scores, ground_truth_scores)
    passed = tau >= min_tau
    return KillTestVerdict(
        test_id="KT2",
        name="Fast Proxy vs End-to-End Serving Kendall-Tau",
        passed=passed,
        metric_name="kendall_tau",
        measured_value=tau,
        threshold=min_tau,
        action_on_result=(
            "KEEP fast Tier-1 proxy for recursive pruning"
            if passed
            else "KILL proxy; switch Tier-1 to full-model 64-prefix streamed forward KL + CoT length probe"
        ),
    )


def eval_fusion_tax_killtest(
    sub_fusion_step_ms: float,
    stratum_aligned_step_ms: float,
) -> KillTestVerdict:
    speedup_pct = ((stratum_aligned_step_ms - sub_fusion_step_ms) / max(1e-9, stratum_aligned_step_ms)) * 100.0
    passed = speedup_pct >= 2.0
    return KillTestVerdict(
        test_id="KT3",
        name="Sub-Fusion / Multi-Bucket Launch Overhead Gate",
        passed=passed,
        metric_name="sub_fusion_speedup_%",
        measured_value=speedup_pct,
        threshold=2.0,
        action_on_result=(
            "KEEP per-matrix / multi-bucket granularity"
            if passed
            else "KILL sub-fusion splitting; lock QKV, gate+up, and rare K-buckets together"
        ),
        details={"sub_fusion_ms": sub_fusion_step_ms, "stratum_ms": stratum_aligned_step_ms},
    )
