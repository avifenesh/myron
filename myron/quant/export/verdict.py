"""PASS / WARN / FAIL for an export, from its gate numbers.

The thresholds are Myron's proposals, not a published standard: no quantization tool publishes
formal 8-bit pass marks. GGUF limits sit around llama.cpp's own reference KL figures
(Llama-3-8B Q8_0 mean KLD 0.00136, Q6_K 0.00545; tools/perplexity README, PR #7412). vLLM limits are
relative to the noise floor measured in the same run: the BF16 model scored twice with different
batching. Every receipt records the limits it was judged against.
"""

# (pass, warn) bounds; above warn is FAIL.
GGUF_LIMITS = {
    "Q8_0": dict(kl_mean=(0.004, 0.015), kl_p99=(0.04, 0.2), kl_max=(1.5, 5.0)),
    "Q6_K": dict(kl_mean=(0.012, 0.04), kl_p99=(0.12, 0.5), kl_max=(3.0, 8.0)),
    "Q5_K_M": dict(kl_mean=(0.02, 0.06), kl_p99=(0.2, 0.8), kl_max=(5.0, 10.0)),
    "Q4_K_M": dict(kl_mean=(0.045, 0.12), kl_p99=(0.45, 1.5), kl_max=(7.0, 12.0)),
}

# Allowed drop of top-1 agreement below the noise floor (percentage points) and perplexity ratio.
VLLM_LIMITS = {
    8: dict(top1_drop_pp=(4.0, 8.0), ppl_ratio=(1.02, 1.05), p999_abs_delta_logprob=(1.5, 3.0)),
    4: dict(top1_drop_pp=(10.0, 18.0), ppl_ratio=(1.06, 1.12), p999_abs_delta_logprob=(3.0, 5.0)),
}

EIGHT_BIT = {"fp8", "w8a8-int8"}


def judge(fmt, gate, noise=None):
    """Return dict(verdict, reasons, limits)."""
    if not gate or "skipped" in gate:
        return dict(verdict="UNGATED", reasons=[gate.get("skipped", "no gate") if gate else "no gate"], limits={})
    reasons, worst = [], "PASS"

    def check(name, value, bounds):
        nonlocal worst
        ok, warn = bounds
        if value is None:
            return
        level = "PASS" if value <= ok else "WARN" if value <= warn else "FAIL"
        if level != "PASS":
            reasons.append(f"{name} {value:.4g} above {'pass' if level == 'WARN' else 'warn'} limit "
                           f"{ok if level == 'WARN' else warn}")
        worst = max(worst, level, key=["PASS", "WARN", "FAIL"].index)

    if fmt.kind == "gguf":
        limits = GGUF_LIMITS.get(fmt.scheme, GGUF_LIMITS["Q4_K_M"])
        for key, bounds in limits.items():
            check(key, gate.get(key), bounds)
    else:
        limits = VLLM_LIMITS[8 if fmt.name in EIGHT_BIT else 4]
        floor = noise["top1_agreement_pct"] if noise else 100.0
        check("top1_drop_pp", floor - gate["top1_agreement_pct"], limits["top1_drop_pp"])
        check("ppl_ratio", gate["ppl_quant"] / gate["ppl_base"], limits["ppl_ratio"])
        check("p999_abs_delta_logprob", gate.get("p999_abs_delta_logprob"), limits["p999_abs_delta_logprob"])
    return dict(verdict=worst, reasons=reasons, limits=limits)
