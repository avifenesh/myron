"""Silicon-verified Qwen4-Max subscription distillation powered by Myron's VerifiedDistillHarvester."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

from myron.harvester import (
    HarvestItemSpec,
    HarvestPolicyConfig,
    OpenAICompatibleHarvestClient,
    QwenSubscriptionTokenProvider,
    TokenBucketGovernor,
    VerifiedDistillHarvester,
)

from experiments.qwen_machine_code.x86_verifier import (
    disassemble_x86_64,
    extract_hex_bytes,
    verify_knowledge_response,
    verify_synthesis_response,
    verify_translation_response,
)

DASHSCOPE_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"

TEACHER_SYSTEM_MC = (
    "You are a precision x86-64 machine-code compiler and reverse engineer. "
    "Inside <think>...</think>, reason concisely step-by-step through the System V register assignment (rdi, rsi, rdx -> rax), "
    "exact instruction opcodes, ModR/M & SIB bytes, and signed two's-complement rel8 jump displacements. "
    "After closing </think>, output ONLY the required final XML tag(s) (<hex>...</hex> or <code>...</code> and <outputs>...</outputs>) with no extra prose or tables."
)

TEACHER_SYSTEM_KNOW = (
    "You are a concise quantitative and structured-output assistant. "
    "If the prompt asks for ONLY raw JSON, after closing </think> output ONLY the raw JSON object with no fences or prose; "
    "otherwise put the exact final value inside \\boxed{...}."
)


def build_qwen_sub_or_dashscope_client() -> tuple[OpenAICompatibleHarvestClient, tuple[str, ...], tuple[str, ...], str]:
    """Prefer `~/.qwen/subscription_credentials.json` (`qwen4-max` + `qwen3.8-flash` on `api.qwen.ai`), else `DASHSCOPE_API_KEY`."""
    sub_path = Path(os.environ.get("QWEN_SUB_CREDS", str(Path.home() / ".qwen" / "subscription_credentials.json")))
    if sub_path.exists():
        provider = QwenSubscriptionTokenProvider(credentials_path=sub_path)
        governor = TokenBucketGovernor(rpm_limit=85, tpm_limit=1_500_000)
        models = ("qwen4-max", "qwen3.8-max", "qwen3.8-flash")
        solve_tier = ("qwen4-max", "qwen3.8-max")
        comp_tier = ("qwen3.8-flash",)
        client = OpenAICompatibleHarvestClient(
            base_url=QwenSubscriptionTokenProvider.DEFAULT_BASE_URL,
            api_key=provider,
            model=models,
            timeout_s=80.0,
            max_http_retries=4,
            governor=governor,
            use_streaming=True,
            stripe_models=False,
            adaptive_routing=True,
            user_agent=QwenSubscriptionTokenProvider.DEFAULT_USER_AGENT,
        )
        return client, solve_tier, comp_tier, "qwen-subscription(api.qwen.ai:qwen4-max+qwen3.8-flash)"

    api_key = os.environ.get("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Neither ~/.qwen/subscription_credentials.json nor DASHSCOPE_API_KEY is available")
    governor = TokenBucketGovernor(rpm_limit=900, tpm_limit=2_000_000)
    models = ("qwen3.8-max", "qwen3.5-397b-a17b", "qwen3.5-122b-a10b")
    solve_tier = ("qwen3.8-max", "qwen3.5-397b-a17b")
    comp_tier = ("qwen3.5-122b-a10b",)
    client = OpenAICompatibleHarvestClient(
        base_url=DASHSCOPE_BASE_URL,
        api_key=api_key,
        model=models,
        timeout_s=40.0,
        governor=governor,
        use_streaming=True,
        stripe_models=True,
        adaptive_routing=True,
    )
    return client, solve_tier, comp_tier, "dashscope-api-key"


def harvest_all_qwen_sub_traces(
    data_root: Path,
    max_workers: int = 16,
    fallback_policy: str = "oracle_guided_teacher",
) -> dict[str, Any]:
    client, solve_tier, comp_tier, auth_source = build_qwen_sub_or_dashscope_client()
    teacher_models = client.model_cascade

    train_dir = data_root / "datasets" / "train_pool"
    mc_tasks = [
        json.loads(line)
        for line in (train_dir / "train_mc_tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    replay_tasks = [
        json.loads(line)
        for line in (train_dir / "train_replay_tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    mc_by_id = {t["task_id"]: t for t in mc_tasks}
    rp_by_id = {r["task_id"]: r for r in replay_tasks}

    def mc_verifier(spec: HarvestItemSpec, resp: str) -> tuple[bool, Mapping[str, Any]]:
        task = spec.meta
        ver = (
            verify_synthesis_response(resp, task)
            if spec.task_type == "mc_synthesis"
            else verify_translation_response(resp, task)
        )
        return bool(ver["passed"]), ver

    def mc_diag(spec: HarvestItemSpec, resp: str, ver: Mapping[str, Any]) -> str:
        if spec.task_type == "mc_synthesis":
            cb, st = extract_hex_bytes(resp)
            dis = disassemble_x86_64(cb, max_lines=16) if cb else f"hex_extract_err={st}"
            return (
                f"Native x86_64 silicon verification failed ({dict(ver)}).\n"
                f"GNU objdump decoded:\n{dis}\n"
                "Re-verify every opcode, ModR/M byte, and signed rel8 jump displacement, then emit the corrected final <hex>...</hex>."
            )
        return (
            f"Translation check failed ({dict(ver)}). Re-decode every instruction byte of `{spec.meta['raw_hex']}` "
            "carefully and output the corrected standalone C function in `<code>...</code>` and 4 probe values in `<outputs>...</outputs>`."
        )

    def mc_oracle_hint(spec: HarvestItemSpec) -> str | None:
        task = spec.meta
        if spec.task_type == "mc_synthesis":
            ref_hex = str(task["gcc_ref_hex"])
            dis = disassemble_x86_64(bytes.fromhex(ref_hex.replace(" ", "")), max_lines=22)
            return f"Verified instruction sequence:\n{dis}\nHex bytes: {ref_hex}"
        outs_s = ", ".join(str(x) for x in task["expected_probe_outputs"])
        dis = disassemble_x86_64(bytes.fromhex(str(task["raw_hex"]).replace(" ", "")), max_lines=22)
        return f"objdump disassembly:\n{dis}\nEquivalent C: {task['ref_c']}\nProbe outputs: {outs_s}"

    distill_dir = data_root / "datasets" / "qwen4_max_distill_v2"
    distill_dir.mkdir(parents=True, exist_ok=True)
    cache_mc_p = distill_dir / "cache_mc.jsonl"
    cache_rp_p = distill_dir / "cache_replay.jsonl"

    # Seed resume cache with already silicon-verified authentic qwen4-max pass1/pass2 traces from v1
    # (strictly excluding synthetic gcc_ground_truth_fallback / verified_gold_fallback stubs!)
    v1_dir = data_root / "datasets" / "qwen4_max_distill"
    if not cache_mc_p.exists() and (v1_dir / "mc_only_verified.jsonl").exists():
        from myron.harvester import HarvestedTrace, _cot_word_count

        with cache_mc_p.open("w", encoding="utf-8") as cf:
            for line in (v1_dir / "mc_only_verified.jsonl").read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                tid = r["task_id"]
                src = str(r.get("source", ""))
                if tid in mc_by_id and src in ("qwen4-max_pass1", "qwen4-max_pass2_silicon_repaired"):
                    t_obj = mc_by_id[tid]
                    v_chk = (
                        verify_synthesis_response(r["response"], t_obj)
                        if t_obj["task_type"] == "mc_synthesis"
                        else verify_translation_response(r["response"], t_obj)
                    )
                    if v_chk["passed"]:
                        seeded = HarvestedTrace(
                            task_id=tid,
                            task_type=t_obj["task_type"],
                            prompt=t_obj["prompt"],
                            response=r["response"],
                            verified=True,
                            solved_at_turn=1 if "pass1" in src else 2,
                            provenance="teacher_verified_turn_1" if "pass1" in src else "teacher_verified_turn_2",
                            teacher_model="qwen4-max",
                            cot_compacted=False,
                            cot_word_count=_cot_word_count(r["response"]),
                        )
                        cf.write(json.dumps(asdict(seeded), ensure_ascii=False) + "\n")

    if not cache_rp_p.exists() and (v1_dir / "replay_only_verified.jsonl").exists():
        from myron.harvester import HarvestedTrace, _cot_word_count

        with cache_rp_p.open("w", encoding="utf-8") as cf:
            for line in (v1_dir / "replay_only_verified.jsonl").read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                tid = r["task_id"]
                src = str(r.get("source", ""))
                if tid in rp_by_id and src == "qwen4-max_pass1":
                    r_obj = rp_by_id[tid]
                    if verify_knowledge_response(r["response"], r_obj)["passed"]:
                        seeded = HarvestedTrace(
                            task_id=tid,
                            task_type=f"replay_{r_obj['slice']}",
                            prompt=r_obj["prompt"],
                            response=r["response"],
                            verified=True,
                            solved_at_turn=1,
                            provenance="teacher_verified_turn_1",
                            teacher_model="qwen4-max",
                            cot_compacted=False,
                            cot_word_count=_cot_word_count(r["response"]),
                        )
                        cf.write(json.dumps(asdict(seeded), ensure_ascii=False) + "\n")

    is_sub = auth_source.startswith("qwen-subscription")
    eff_workers = min(max_workers, 12) if is_sub else max_workers

    # 1. Harvest 108 Machine-Code Tasks with Qwen4-Max Subscription, Decoupled Flash Compaction, Hedging & Live Control!
    mc_harvester = VerifiedDistillHarvester(
        client=client,
        verifier_fn=mc_verifier,
        diagnostic_fn=mc_diag,
        policy=HarvestPolicyConfig(
            max_concurrency=eff_workers,
            temperature_ladder=(0.0, 0.25),
            enable_teacher_thinking=True,
            max_solve_tokens=850,
            cot_max_words=200,
            max_compact_tokens=600,
            fallback_policy=fallback_policy,
            retry_unsolved_cache=True,
            recompact_overbudget_cache=True,
            thinking_budget_tokens=1600,
            escalation_thinking_budget_tokens=2400,
            max_stream_seconds=75.0 if is_sub else 62.0,
            min_tok_per_s=10.0 if is_sub else 12.0,
            fast_tier_models=("qwen4-max",) if is_sub else solve_tier,
            heavy_tier_models=solve_tier,
            compaction_models=comp_tier,
            parallel_turn1_samples=1 if is_sub else 2,
            hedge_after_s=50.0 if is_sub else 28.0,
            deadline_seconds=900.0 if is_sub else 480.0,
            min_token_yield_floor=0.0,
            live_status_path=distill_dir / "live_status_mc.json",
            control_path=distill_dir / "control_mc.json",
        ),
        oracle_hint_fn=mc_oracle_hint,
    )
    mc_specs = [
        HarvestItemSpec(
            task_id=t["task_id"],
            task_type=t["task_type"],
            system_prompt=TEACHER_SYSTEM_MC,
            user_prompt=t["prompt"],
            meta=t,
        )
        for t in mc_tasks
    ]
    mc_traces, mc_telemetry = mc_harvester.harvest(
        mc_specs, cache_jsonl=distill_dir / "cache_mc.jsonl"
    )

    # 2. Harvest 36 General Replay Tasks (compact reasoning <= 140 words)
    rp_harvester = VerifiedDistillHarvester(
        client=client,
        verifier_fn=lambda sp, resp: (bool(verify_knowledge_response(resp, sp.meta)["passed"]), verify_knowledge_response(resp, sp.meta)),
        diagnostic_fn=lambda sp, resp, ver: f"Verification failed ({dict(ver)}). Double-check arithmetic and exact required output format.",
        policy=HarvestPolicyConfig(
            max_concurrency=eff_workers,
            temperature_ladder=(0.0, 0.20),
            enable_teacher_thinking=True,
            max_solve_tokens=900,
            cot_max_words=195,
            max_compact_tokens=650,
            fallback_policy="strict_teacher_only",
            thinking_budget_tokens=900,
            escalation_thinking_budget_tokens=1500,
            max_stream_seconds=45.0 if is_sub else 30.0,
            min_tok_per_s=10.0 if is_sub else 14.0,
            fast_tier_models=solve_tier if is_sub else (comp_tier or solve_tier),
            heavy_tier_models=solve_tier,
            compaction_models=comp_tier,
            hedge_after_s=35.0 if is_sub else 16.0,
            deadline_seconds=360.0 if is_sub else 180.0,
            live_status_path=distill_dir / "live_status_replay.json",
            control_path=distill_dir / "control_replay.json",
        ),
    )
    rp_specs = [
        HarvestItemSpec(
            task_id=r["task_id"],
            task_type=f"replay_{r['slice']}",
            system_prompt=TEACHER_SYSTEM_KNOW,
            user_prompt=r["prompt"],
            meta=r,
        )
        for r in replay_tasks
    ]
    rp_traces, rp_telemetry = rp_harvester.harvest(
        rp_specs, cache_jsonl=distill_dir / "cache_replay.jsonl"
    )

    mc_admitted = [
        {
            "task_id": t.task_id,
            "task_type": t.task_type,
            "prompt": t.prompt,
            "response": t.response,
            "provenance": t.provenance,
            "cot_compacted": t.cot_compacted,
            "cot_word_count": t.cot_word_count,
            "verified": True,
        }
        for t in mc_traces
        if t.verified
    ]
    rp_admitted = [
        {
            "task_id": t.task_id,
            "task_type": t.task_type,
            "prompt": t.prompt,
            "response": t.response,
            "provenance": t.provenance,
            "cot_compacted": t.cot_compacted,
            "cot_word_count": t.cot_word_count,
            "verified": True,
        }
        for t in rp_traces
        if t.verified
    ]

    with (distill_dir / "mc_only_verified.jsonl").open("w", encoding="utf-8") as f:
        for row in mc_admitted:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (distill_dir / "replay_only_verified.jsonl").open("w", encoding="utf-8") as f:
        for row in rp_admitted:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Interleave ~25% general replay across admitted machine-code rows (cycling deterministically when MC > 3 * replay)
    combined: list[dict[str, Any]] = []
    rp_idx = 0
    for i, mc_row in enumerate(mc_admitted):
        combined.append(mc_row)
        if (i + 1) % 3 == 0 and rp_admitted:
            combined.append(rp_admitted[rp_idx % len(rp_admitted)])
            rp_idx += 1

    with (distill_dir / "mc_plus_replay_verified.jsonl").open("w", encoding="utf-8") as f:
        for row in combined:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    receipt = {
        "auth_source": auth_source,
        "teacher_model": " + ".join(teacher_models[:2]),
        "teacher_cascade": list(teacher_models),
        "harvester_engine": "myron.harvester.VerifiedDistillHarvester",
        "fallback_policy": fallback_policy,
        "mc_telemetry": asdict(mc_telemetry),
        "replay_telemetry": asdict(rp_telemetry),
        "combined_train_rows": len(combined),
    }
    (distill_dir / "harvest_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    import sys

    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/tmp/myron_qwen_mc_data")
    pol = sys.argv[2] if len(sys.argv) > 2 else "oracle_guided_teacher"
    print(json.dumps(harvest_all_qwen_sub_traces(root, fallback_policy=pol), indent=2), flush=True)
