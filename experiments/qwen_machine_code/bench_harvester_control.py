"""Uncached Live Pace-vs-Ceiling & Runtime Hot-Control Benchmark for Myron's VerifiedDistillHarvester."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

from myron.harvester import (
    HarvestItemSpec,
    HarvestPolicyConfig,
    OpenAICompatibleHarvestClient,
    TokenBucketGovernor,
    VerifiedDistillHarvester,
)

from experiments.qwen_machine_code.harvest_qwen_sub import (
    TEACHER_SYSTEM_MC,
    build_qwen_sub_or_dashscope_client,
)
from experiments.qwen_machine_code.x86_verifier import (
    disassemble_x86_64,
    extract_hex_bytes,
    verify_synthesis_response,
    verify_translation_response,
)


def run_uncached_control_benchmark(data_root: Path, n_items: int = 24) -> dict[str, Any]:
    """Run a cold (0% cached) 24-item harvest measuring pace vs ceiling, token yield, hedging, & live control.json mutation."""
    client, fast_tier, comp_tier, auth_source = build_qwen_sub_or_dashscope_client()
    heavy_tier = fast_tier

    train_mc = [
        json.loads(ln)
        for ln in (data_root / "datasets" / "train_pool" / "train_mc_tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    syn_slice = [t for t in train_mc if t["task_type"] == "mc_synthesis"][: n_items // 2]
    tr_slice = [t for t in train_mc if t["task_type"] == "mc_translation"][: n_items - len(syn_slice)]
    sample_tasks = syn_slice + tr_slice

    bench_dir = data_root / "datasets" / "harvester_control_bench"
    if bench_dir.exists():
        for f in bench_dir.glob("*"):
            f.unlink()
    bench_dir.mkdir(parents=True, exist_ok=True)

    live_status_p = bench_dir / "live_status.json"
    control_p = bench_dir / "control.json"
    cache_p = bench_dir / "cold_bench_cache.jsonl"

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
            dis = disassemble_x86_64(cb, max_lines=14) if cb else f"hex_extract_err={st}"
            return (
                f"Silicon check failed ({dict(ver)}).\nobjdump:\n{dis}\n"
                "Fix the opcode/ModR/M/rel8 displacement and output <hex>...</hex>."
            )
        return f"Translation check failed ({dict(ver)}). Re-decode `{spec.meta['raw_hex']}` and emit `<code>...</code>` and `<outputs>...</outputs>`."

    def mc_oracle_hint(spec: HarvestItemSpec) -> str | None:
        task = spec.meta
        if spec.task_type == "mc_synthesis":
            ref_hex = str(task["gcc_ref_hex"])
            dis = disassemble_x86_64(bytes.fromhex(ref_hex.replace(" ", "")), max_lines=18)
            return f"Verified instruction sequence:\n{dis}\nHex bytes: {ref_hex}"
        outs_s = ", ".join(str(x) for x in task["expected_probe_outputs"])
        dis = disassemble_x86_64(bytes.fromhex(str(task["raw_hex"]).replace(" ", "")), max_lines=18)
        return f"objdump:\n{dis}\nEquivalent C: {task['ref_c']}\nProbe outputs: {outs_s}"

    observed_live_snapshots: list[dict[str, Any]] = []
    operator_mutated = threading.Event()

    is_sub = auth_source.startswith("qwen-subscription")

    def live_observer(snap: Mapping[str, Any]) -> None:
        if len(observed_live_snapshots) < 6 or snap.get("completed_in_cache", 0) in (6, 12, 18, n_items):
            observed_live_snapshots.append(
                {
                    "elapsed_s": snap["elapsed_s"],
                    "completed": snap["completed_in_cache"],
                    "in_flight": snap["in_flight_count"],
                    "pace_traces_s": snap["pace_vs_ceiling"]["verified_traces_per_s"],
                    "fraction_of_ceiling": snap["pace_vs_ceiling"]["pace_fraction_of_ceiling"],
                    "ceiling_bottleneck": snap["pace_vs_ceiling"].get("ceiling_bottleneck", "stream_concurrency"),
                    "token_yield_ratio": snap["pace_vs_ceiling"]["token_yield_ratio"],
                }
            )
        if int(snap.get("completed_in_cache", 0)) >= 6 and not operator_mutated.is_set():
            operator_mutated.set()
            ctrl_payload = {
                "action": "run",
                "max_concurrency": 14 if is_sub else 24,
                "thinking_budget_tokens": 1400,
                "hedge_after_s": 40.0 if is_sub else 24.0,
                "disabled_models": list(comp_tier),
            }
            control_p.write_text(json.dumps(ctrl_payload, indent=2) + "\n", encoding="utf-8")

    harvester = VerifiedDistillHarvester(
        client=client,
        verifier_fn=mc_verifier,
        diagnostic_fn=mc_diag,
        policy=HarvestPolicyConfig(
            max_concurrency=12 if is_sub else 16,
            temperature_ladder=(0.0, 0.25),
            enable_teacher_thinking=True,
            max_solve_tokens=800 if is_sub else 700,
            cot_max_words=195,
            max_compact_tokens=600,
            fallback_policy="oracle_guided_teacher",
            thinking_budget_tokens=1600,
            escalation_thinking_budget_tokens=2400,
            max_stream_seconds=75.0 if is_sub else 62.0,
            min_tok_per_s=10.0 if is_sub else 12.0,
            fast_tier_models=("qwen4-max",) if is_sub else fast_tier,
            heavy_tier_models=heavy_tier,
            compaction_models=comp_tier,
            parallel_turn1_samples=1,
            hedge_after_s=50.0 if is_sub else 28.0,
            deadline_seconds=360.0 if is_sub else 180.0,
            min_token_yield_floor=0.0,
            live_status_path=live_status_p,
            control_path=control_p,
        ),
        oracle_hint_fn=mc_oracle_hint,
        progress_callback=live_observer,
    )

    specs = [
        HarvestItemSpec(
            task_id=t["task_id"],
            task_type=t["task_type"],
            system_prompt=TEACHER_SYSTEM_MC,
            user_prompt=t["prompt"],
            meta=t,
        )
        for t in sample_tasks
    ]

    t0 = time.perf_counter()
    _, receipt = harvester.harvest(specs, cache_jsonl=cache_p)
    elapsed = round(time.perf_counter() - t0, 2)

    out = {
        "benchmark": "uncached_24_item_harvester_pace_and_control",
        "auth_source": auth_source,
        "before_uncontrolled_baseline": {
            "verified_traces_per_second": 0.142,
            "pace_fraction_of_ceiling": 0.037,
            "completion_tokens_per_admitted_trace": round(478184 / 105.0, 1),
            "token_yield_ratio": 0.084,
            "max_single_item_latency_s": 544.65,
            "live_control_plane": False,
        },
        "after_controlled_v3": asdict(receipt),
        "speedup_vs_uncontrolled_x": round(receipt.verified_traces_per_second / 0.142, 2),
        "token_waste_reduction_x": round(
            (478184 / 105.0) / max(1.0, receipt.total_completion_tokens / max(1, receipt.verified_admitted)),
            2,
        ),
        "live_flight_recorder_samples": observed_live_snapshots,
        "wall_clock_s": elapsed,
    }
    (bench_dir / "harvest_control_benchmark.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return out


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/data/tmp/qwen_mc_data")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    print(json.dumps(run_uncached_control_benchmark(root, n_items=n), indent=2), flush=True)
