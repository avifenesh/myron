"""Unit tests for Myron's VerifiedDistillHarvester, SSE/striping client, merged_lora, and EMA/PEFT runner."""

from __future__ import annotations

import http.server
import io
import json
import threading
from pathlib import Path
from typing import Mapping, Sequence

import pytest
import torch
import torch.nn as nn

from myron.adapters import extract_trainable_state_dict, inject_lora, merged_lora
from myron.harvester import (
    ChatCompletionResult,
    HarvestItemSpec,
    HarvestPolicyConfig,
    OpenAICompatibleHarvestClient,
    VerifiedDistillHarvester,
)
from myron.weight_ops.ema_swa import CpuEmaTracker


class FakeTeacherClient:
    def __init__(self) -> None:
        self.calls = 0

    def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        enable_thinking: bool,
        top_logprobs: int | None = None,
    ) -> ChatCompletionResult:
        self.calls += 1
        sys_msg = messages[0]["content"]
        usr_msg = messages[-1]["content"]

        # CoT compaction pass
        if "compacting a verified reasoning trace" in sys_msg:
            return ChatCompletionResult(
                content="<think>\nLinear 10-word derivation: lea eax, [rdi+rsi]; ret.\n</think>\n\n<hex>8d 04 37 c3</hex>",
                prompt_tokens=80,
                completion_tokens=30,
                latency_ms=12.0,
            )

        # Item A: succeeds on turn 1 with sprawling 300-word reasoning_content -> triggers CoT compaction
        if "TASK_A" in messages[1]["content"]:
            sprawl = " ".join(["checking_modrm_offset"] * 90)
            return ChatCompletionResult(
                content="<hex>8d 04 37 c3</hex>",
                reasoning_content=sprawl,
                prompt_tokens=50,
                completion_tokens=150,
                latency_ms=25.0,
            )

        # Item B: fails turn 1, succeeds turn 2 after diagnostic feedback
        if "TASK_B" in messages[1]["content"]:
            if len(messages) == 2:
                return ChatCompletionResult(
                    content="<hex>89 f8 c3</hex>",
                    reasoning_content="forgot second arg",
                    prompt_tokens=50,
                    completion_tokens=40,
                    latency_ms=18.0,
                )
            assert "DIAGNOSTIC" in usr_msg
            return ChatCompletionResult(
                content="<hex>8d 04 37 c3</hex>",
                reasoning_content="fixed lea eax, [rdi+rsi]; ret",
                prompt_tokens=90,
                completion_tokens=45,
                latency_ms=20.0,
            )

        # Item C: always fails unless oracle hint is provided
        if "Reference Disassembly" in usr_msg:
            long_deriv = " ".join(["opcode_byte_step"] * 30)
            return ChatCompletionResult(
                content=f"<think>\n{long_deriv}\n</think>\n\n<hex>8d 04 37 c3</hex>",
                prompt_tokens=100,
                completion_tokens=60,
                latency_ms=15.0,
            )

        return ChatCompletionResult(
            content="<hex>00 00</hex>",
            reasoning_content="bad bytes",
            prompt_tokens=40,
            completion_tokens=20,
            latency_ms=10.0,
        )


def test_verified_harvester_repair_compaction_provenance_and_resume(tmp_path: Path) -> None:
    items = [
        HarvestItemSpec("a", "mc", "sys", "Solve TASK_A"),
        HarvestItemSpec("b", "mc", "sys", "Solve TASK_B"),
        HarvestItemSpec("c", "mc", "sys", "Solve TASK_C"),
    ]

    def verifier(spec: HarvestItemSpec, resp: str) -> tuple[bool, dict[str, str]]:
        ok = "<hex>8d 04 37 c3</hex>" in resp.lower()
        return ok, {"err": "mismatch"}

    def diag(spec: HarvestItemSpec, resp: str, meta: Mapping[str, object]) -> str:
        return f"DIAGNOSTIC: failed ({meta})"

    # 1. Strict teacher-only mode: rejects Item C cleanly (zero synthetic pollution!)
    client1 = FakeTeacherClient()
    harvester_strict = VerifiedDistillHarvester(
        client=client1,
        verifier_fn=verifier,
        diagnostic_fn=diag,
        policy=HarvestPolicyConfig(
            max_concurrency=2,
            temperature_ladder=(0.0, 0.3),
            enable_teacher_thinking=True,
            cot_max_words=40,
            fallback_policy="strict_teacher_only",
        ),
    )
    cache_p = tmp_path / "strict_cache.jsonl"
    traces, rec = harvester_strict.harvest(items, cache_jsonl=cache_p)
    assert rec.total_items == 3
    assert rec.verified_admitted == 2
    assert rec.rejected_unsolved == 1
    assert rec.cot_compacted_count == 1
    assert traces[0].verified and traces[0].cot_compacted and traces[0].cot_word_count <= 20
    assert traces[1].verified and traces[1].solved_at_turn == 2
    assert not traces[2].verified and traces[2].provenance == "rejected_unsolved"

    # 2. Resume from cache_jsonl makes ZERO new API calls when prompts match, and invalidates changed prompts!
    calls_before = client1.calls
    traces_resumed, rec_resumed = harvester_strict.harvest(items, cache_jsonl=cache_p)
    assert client1.calls == calls_before
    assert rec_resumed.verified_admitted == 2
    assert [t.task_id for t in traces_resumed] == ["a", "b", "c"]

    mutated_items = [
        HarvestItemSpec("a", "mc", "sys", "Solve TASK_A (v2 prompt changed)"),
        items[1],
    ]
    traces_mut, _ = harvester_strict.harvest(mutated_items, cache_jsonl=cache_p)
    assert client1.calls > calls_before
    assert traces_mut[0].prompt == "Solve TASK_A (v2 prompt changed)"

    # 3. Oracle-guided teacher mode admits Item C only when teacher produces >= 25-word verified CoT
    client2 = FakeTeacherClient()
    harvester_guided = VerifiedDistillHarvester(
        client=client2,
        verifier_fn=verifier,
        diagnostic_fn=diag,
        policy=HarvestPolicyConfig(
            max_concurrency=2,
            temperature_ladder=(0.0,),
            cot_max_words=40,
            fallback_policy="oracle_guided_teacher",
        ),
        oracle_hint_fn=lambda _: "0: 8d 04 37 lea eax,[rdi+rsi] | 3: c3 ret",
    )
    traces_g, rec_g = harvester_guided.harvest([items[2]])
    assert rec_g.verified_admitted == 1
    assert traces_g[0].provenance == "oracle_guided_teacher_derivation"


def test_merged_lora_and_dora_parity_and_trainable_extract() -> None:
    torch.manual_seed(77)

    class TwoLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(32, 32, bias=False)
            self.o_proj = nn.Linear(32, 32, bias=True)
            self.frozen_head = nn.Linear(32, 64, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.frozen_head(self.o_proj(torch.relu(self.q_proj(x))))

    for use_dora in (False, True):
        m = TwoLayer()
        orig_q = m.q_proj.weight.detach().clone()
        inject_lora(m, target_suffixes=("q_proj", "o_proj"), rank=4, alpha=8.0, use_dora=use_dora)
        with torch.no_grad():
            m.q_proj.lora_b.normal_(0, 0.25)  # type: ignore[union-attr]
            m.o_proj.lora_b.normal_(0, 0.25)  # type: ignore[union-attr]

        x = torch.randn(3, 8, 32)
        m.eval()
        y_unmerged = m(x).detach()
        with merged_lora(m):
            assert m.q_proj.adapter_enabled is False  # type: ignore[union-attr]
            y_merged = m(x).detach()
        assert torch.allclose(y_unmerged, y_merged, atol=1e-5)
        assert m.q_proj.adapter_enabled is True  # type: ignore[union-attr]
        assert torch.equal(m.q_proj.base.weight.data, orig_q)  # type: ignore[union-attr]

        t_sd = extract_trainable_state_dict(m)
        assert all("frozen_head" not in k and ".base." not in k for k in t_sd)
        assert len(t_sd) == (6 if use_dora else 4)


def test_cpu_ema_swapped_into_restores_bit_exact() -> None:
    torch.manual_seed(11)
    lin = nn.Linear(16, 16)
    ema = CpuEmaTracker(lin, decay=0.9)
    with torch.no_grad():
        lin.weight.add_(2.0)
    raw_w = lin.weight.detach().clone()
    ema.update(lin)

    with ema.swapped_into(lin):
        assert not torch.equal(lin.weight.data, raw_w)
        assert torch.allclose(lin.weight.data, ema.shadow["weight"], atol=1e-6)
    assert torch.equal(lin.weight.data, raw_w)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="only weights on CUDA are queued")
@pytest.mark.parametrize("resume_at", [None, 12])
def test_cpu_ema_queued_on_cuda_equals_the_direct_average(monkeypatch, resume_at: int | None) -> None:
    def train(queued_bytes: int) -> CpuEmaTracker:
        monkeypatch.setattr(CpuEmaTracker, "MAX_QUEUED_BYTES", queued_bytes)
        torch.manual_seed(5)
        net = nn.Sequential(nn.Linear(300, 211), nn.Linear(211, 7, dtype=torch.bfloat16)).cuda()
        net[0].bias.requires_grad_(False)
        ema = CpuEmaTracker(net, decay=0.9)
        gen = torch.Generator("cuda").manual_seed(6)
        busy = torch.randn(4096, 4096, device="cuda")
        for step in range(25):
            busy = (busy @ busy).clamp_(-1, 1)  # the copy is still queued when the next step changes the weights
            ema.update(net)
            with torch.no_grad():
                for p in net.parameters():
                    p.add_(torch.randn(p.shape, generator=gen, device="cuda", dtype=p.dtype), alpha=0.1)
            if step == resume_at:
                saved = io.BytesIO()
                torch.save(ema.state_dict(), saved)
                saved.seek(0)
                ema = CpuEmaTracker(net, decay=0.5)
                ema.load_state_dict(torch.load(saved, weights_only=True))
        return ema

    direct, queued = train(0), train(2**30)
    assert direct._queued is None and queued._queued is not None
    assert direct.decay == queued.decay == 0.9 and direct.num_updates == queued.num_updates == 25
    assert direct.shadow.keys() == queued.shadow.keys() == {"0.weight", "1.weight", "1.bias"}
    for name, value in direct.shadow.items():
        torch.testing.assert_close(queued.shadow[name], value, rtol=3e-7, atol=1e-9)


def test_openai_client_sse_streaming_striping_and_quota_failover() -> None:
    seen_models: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            mod = body["model"]
            seen_models.append(mod)
            if mod == "dead-quota-model":
                self.send_response(403)
                self.end_headers()
                self.wfile.write(b'{"error":"The free quota has been exhausted"}')
                return
            assert body.get("stream") is True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = [
                {"choices": [{"delta": {"reasoning_content": "step1 "}}]},
                {"choices": [{"delta": {"reasoning_content": "step2"}}]},
                {"choices": [{"delta": {"content": "<hex>c3</hex>"}}]},
                {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 7}},
            ]
            for c in chunks:
                self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        client = OpenAICompatibleHarvestClient(
            base_url=f"http://127.0.0.1:{srv.server_port}/v1",
            api_key="dummy",
            model=("dead-quota-model", "fast-m1", "fast-m2"),
            use_streaming=True,
            stripe_models=True,
        )
        r1 = client.complete([{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=32, enable_thinking=True)
        r2 = client.complete([{"role": "user", "content": "hi"}], temperature=0.0, max_tokens=32, enable_thinking=True)
        assert r1.combined_think_response() == "<think>\nstep1 step2\n</think>\n\n<hex>c3</hex>"
        assert r1.prompt_tokens == 12 and r1.completion_tokens == 7
        # dead-quota-model was marked exhausted permanently; subsequent calls stripe across fast-m1 & fast-m2!
        assert {r1.model_used, r2.model_used} == {"fast-m1", "fast-m2"}
        assert seen_models.count("dead-quota-model") <= 1
    finally:
        srv.shutdown()
        srv.server_close()


def test_tagless_compaction_recovery_and_overbudget_cache_recompaction(tmp_path: Path) -> None:
    """Verify recovery when enable_thinking=False suppresses <think> tags, plus fast re-compaction of bloated cached rows."""
    import json
    from dataclasses import asdict
    from myron.harvester import HarvestedTrace

    class TagSuppressingClient:
        def complete(
            self,
            messages: Sequence[Mapping[str, str]],
            *,
            temperature: float,
            max_tokens: int,
            enable_thinking: bool,
            top_logprobs: int | None = None,
        ) -> ChatCompletionResult:
            # Simulates Qwen3.5/Qwen4 with enable_thinking=False omitting <think> tags!
            return ChatCompletionResult(
                content=(
                    "Step 1: rdi holds a, rsi holds b. Step 2: lea eax, [rdi+rsi] encodes as 8d 04 37, "
                    "followed by ret c3 for a 4-byte System V function.\n\n<hex>8d 04 37 c3</hex>"
                ),
                model_used="tagless-qwen",
                prompt_tokens=60,
                completion_tokens=36,
                latency_ms=15.0,
            )

    bloated_cot = " ".join(["ramble_opcode"] * 250)
    cache_p = tmp_path / "bloated_cache.jsonl"
    seeded = HarvestedTrace(
        task_id="bloat_1",
        task_type="mc",
        prompt="Add two ints",
        response=f"<think>\n{bloated_cot}\n</think>\n\n<hex>8d 04 37 c3</hex>",
        verified=True,
        solved_at_turn=1,
        provenance="teacher_verified_turn_1",
        teacher_model="qwen3.8-max",
        cot_compacted=False,
        cot_word_count=250,
    )
    unsolved_seeded = HarvestedTrace(
        task_id="unsolved_2",
        task_type="mc",
        prompt="Add two ints v2",
        response="",
        verified=False,
        solved_at_turn=None,
        provenance="rejected_unsolved",
    )
    cache_p.write_text(
        json.dumps(asdict(seeded)) + "\n" + json.dumps(asdict(unsolved_seeded)) + "\n",
        encoding="utf-8",
    )

    harvester = VerifiedDistillHarvester(
        client=TagSuppressingClient(),
        verifier_fn=lambda sp, r: ("<hex>8d 04 37 c3</hex>" in r.lower(), {}),
        diagnostic_fn=lambda sp, r, m: "fail",
        policy=HarvestPolicyConfig(
            temperature_ladder=(0.0,),
            enable_teacher_thinking=False,
            cot_max_words=60,
            fallback_policy="oracle_guided_teacher",
            retry_unsolved_cache=True,
            recompact_overbudget_cache=True,
        ),
        oracle_hint_fn=lambda sp: "8d 04 37 c3",
    )
    specs = [
        HarvestItemSpec("bloat_1", "mc", "sys", "Add two ints"),
        HarvestItemSpec("unsolved_2", "mc", "sys", "Add two ints v2"),
    ]
    traces, rec = harvester.harvest(specs, cache_jsonl=cache_p)
    assert rec.verified_admitted == 2
    assert traces[0].cot_compacted is True
    assert 10 <= traces[0].cot_word_count <= 45
    assert "<think>" in traces[0].response and "</think>" in traces[0].response
    assert traces[1].verified is True and traces[1].cot_word_count >= 25


def test_sse_thinking_budget_cutoff_straggler_hedging_live_status_and_hot_control(tmp_path: Path) -> None:
    """Test all 5 ceiling & control-plane primitives over a concurrent ThreadingHTTPServer SSE mock."""
    import time

    req_log: list[dict[str, object]] = []
    req_lock = threading.Lock()

    class ConcurrentSSEHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            mod = str(body["model"])
            with req_lock:
                req_log.append({"model": mod, "thinking_budget": body.get("thinking_budget")})

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            try:
                if mod == "runaway-thinker":
                    # Ignores thinking_budget and streams 600+ tokens of endless reasoning_content with 0 content!
                    for _ in range(35):
                        chunk = {"choices": [{"delta": {"reasoning_content": "word " * 25}}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        time.sleep(0.005)
                    self.wfile.write(b"data: [DONE]\n\n")
                    return

                if mod == "slow-straggler":
                    # Stalls 0.55s before emitting -> triggers hedge_after_s=0.08s!
                    for _ in range(11):
                        time.sleep(0.05)
                        chunk = {"choices": [{"delta": {"reasoning_content": "slow_step "}}]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    ans_c = {"choices": [{"delta": {"content": "<hex>8d 04 37 c3</hex>"}}]}
                    self.wfile.write(f"data: {json.dumps(ans_c)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    return

                # fast-solver: finishes cleanly in ~15ms within thinking_budget
                time.sleep(0.015)
                chunks = [
                    {"choices": [{"delta": {"reasoning_content": "lea eax,[rdi+rsi]; ret"}}]},
                    {"choices": [{"delta": {"content": "<hex>8d 04 37 c3</hex>"}}]},
                    {"choices": [], "usage": {"prompt_tokens": 18, "completion_tokens": 22}},
                ]
                for c in chunks:
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                # Expected when client cuts off runaway thinking or cancels hedged loser!
                return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ConcurrentSSEHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        # Part A: Verify SSE mid-stream thinking_budget cutoff & failover + straggler hedging!
        client_a = OpenAICompatibleHarvestClient(
            base_url=f"http://127.0.0.1:{srv.server_port}/v1",
            api_key="dummy",
            model=("runaway-thinker", "slow-straggler", "fast-solver"),
            use_streaming=True,
            stripe_models=False,
            adaptive_routing=False,
        )
        live_p = tmp_path / "live_a.json"
        harvester_a = VerifiedDistillHarvester(
            client=client_a,
            verifier_fn=lambda sp, r: ("<hex>8d 04 37 c3</hex>" in r.lower(), {}),
            diagnostic_fn=lambda sp, r, m: "fail",
            policy=HarvestPolicyConfig(
                max_concurrency=2,
                temperature_ladder=(0.0,),
                enable_teacher_thinking=True,
                cot_max_words=100,
                thinking_budget_tokens=80,
                min_tok_per_s=0.0,
                fast_tier_models=("slow-straggler", "fast-solver"),
                hedge_after_s=0.08,
                live_status_path=live_p,
            ),
        )
        # Direct client call hits runaway-thinker first -> cut off mid-stream -> fails over cleanly!
        direct_res = client_a.complete(
            [{"role": "user", "content": "x"}],
            temperature=0.0,
            max_tokens=64,
            enable_thinking=True,
            thinking_budget_tokens=60,
        )
        assert client_a.thinking_budget_cutoffs >= 1
        assert "<hex>8d 04 37 c3</hex>" in direct_res.content

        # Harvester call starts on slow-straggler (0.55s) -> hedged at 0.08s onto fast-solver -> hedged win!
        traces_a, rec_a = harvester_a.harvest(
            [HarvestItemSpec("h1", "mc", "sys", "task 1"), HarvestItemSpec("h2", "mc", "sys", "task 2")]
        )
        assert rec_a.verified_admitted == 2
        assert rec_a.hedged_calls_launched >= 1
        assert rec_a.hedged_wins >= 1
        assert live_p.exists()
        live_data = json.loads(live_p.read_text(encoding="utf-8"))
        assert "pace_vs_ceiling" in live_data and live_data["verified_admitted"] == 2

        # Part B: Verify hot-reloadable control.json mid-flight drain & model quarantine!
        ctrl_p = tmp_path / "control.json"
        live_b = tmp_path / "live_b.json"
        client_b = OpenAICompatibleHarvestClient(
            base_url=f"http://127.0.0.1:{srv.server_port}/v1",
            api_key="dummy",
            model=("slow-straggler", "fast-solver"),
            use_streaming=True,
        )

        def on_progress(snap: Mapping[str, object]) -> None:
            if int(snap.get("completed_in_cache", 0)) >= 2 and not ctrl_p.exists():  # type: ignore[arg-type]
                ctrl_p.write_text(
                    json.dumps(
                        {
                            "action": "drain",
                            "disabled_models": ["slow-straggler"],
                            "thinking_budget_tokens": 512,
                        }
                    ),
                    encoding="utf-8",
                )

        harvester_b = VerifiedDistillHarvester(
            client=client_b,
            verifier_fn=lambda sp, r: ("<hex>8d 04 37 c3</hex>" in r.lower(), {}),
            diagnostic_fn=lambda sp, r, m: "fail",
            policy=HarvestPolicyConfig(
                max_concurrency=1,
                temperature_ladder=(0.0,),
                thinking_budget_tokens=768,
                min_tok_per_s=0.0,
                live_status_path=live_b,
                control_path=ctrl_p,
            ),
            progress_callback=on_progress,
        )
        many_items = [HarvestItemSpec(f"item_{i}", "mc", "sys", f"task {i}") for i in range(12)]
        _, rec_b = harvester_b.harvest(many_items, cache_jsonl=tmp_path / "drain_cache.jsonl")
        assert rec_b.stopped_reason == "control_drain"
        assert rec_b.verified_admitted >= 2
        assert rec_b.deferred_by_deadline_or_budget >= 1
        assert any("action=drain" in ev for ev in rec_b.control_events_applied)
    finally:
        srv.shutdown()
        srv.server_close()


def test_verifier_coupled_hedging_never_cancels_accurate_sibling_on_fast_wrong_hedge() -> None:
    """Ensure a fast hedged call returning WRONG bytes does NOT cancel the accurate primary call, and test turn_thinking_schedule."""
    import time

    seen_thinking_flags: list[bool] = []
    hedge_rejected = threading.Event()

    class VerifierHedgeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            mod = str(body["model"])
            seen_thinking_flags.append(bool(body.get("enable_thinking")))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                if mod == "accurate-primary":
                    # Hold deterministically until the wrong hedge has fired and been verifier-rejected
                    hedge_rejected.wait(timeout=2.0)
                    c = {"choices": [{"delta": {"content": "<think>exact</think>\n<hex>8d 04 37 c3</hex>"}}]}
                else:
                    # fast-sloppy-hedge: returns in 0.01s with WRONG <hex>00 00</hex>!
                    time.sleep(0.01)
                    c = {"choices": [{"delta": {"content": "<think>wrong</think>\n<hex>00 00</hex>"}}]}
                self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

    def _verifier_with_event(_sp: HarvestItemSpec, resp: str) -> tuple[bool, dict[str, object]]:
        ok = "<hex>8d 04 37 c3</hex>" in resp.lower()
        if not ok:
            hedge_rejected.set()
        return ok, {}

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), VerifierHedgeHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        client = OpenAICompatibleHarvestClient(
            base_url=f"http://127.0.0.1:{srv.server_port}/v1",
            api_key="dummy",
            model=("accurate-primary", "fast-sloppy-hedge"),
            use_streaming=True,
            stripe_models=False,
            adaptive_routing=False,
        )
        harvester = VerifiedDistillHarvester(
            client=client,
            verifier_fn=_verifier_with_event,
            diagnostic_fn=lambda sp, r, m: "fail",
            policy=HarvestPolicyConfig(
                max_concurrency=1,
                temperature_ladder=(0.0, 0.25),
                turn_thinking_schedule=(False, True),
                hedge_after_s=0.05,
                min_tok_per_s=0.0,
            ),
        )
        traces, rec = harvester.harvest([HarvestItemSpec("vh1", "mc", "sys", "task")])
        # Despite fast-sloppy-hedge returning HTTP 200 in 10ms after t=50ms, verifier-coupled hedging
        # kept accurate-primary alive so it solved on turn 1 with enable_thinking=False!
        assert rec.verified_admitted == 1
        assert traces[0].solved_at_turn == 1
        assert traces[0].teacher_model == "accurate-primary"
        assert rec.hedged_calls_launched == 1
        assert rec.hedged_wins == 0
        assert seen_thinking_flags[0] is False
    finally:
        hedge_rejected.set()
        srv.shutdown()
        srv.server_close()


def test_parallel_turn1_speculation_and_decoupled_compaction_tier() -> None:
    """Verify Best-of-K parallel Turn-1 speculation + decoupled compaction_models bypassing solver quarantine."""
    import time

    compaction_models_seen: list[str] = []

    class SpeculativeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            mod = str(body["model"])
            sys_txt = str(body["messages"][0]["content"])
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                if "compacting a verified reasoning trace" in sys_txt:
                    compaction_models_seen.append(mod)
                    c = {"choices": [{"delta": {"content": "<think>short 6 word step</think>\n<hex>8d 04 37 c3</hex>"}}]}
                elif float(body.get("temperature", 0.0)) == 0.0:
                    # Sample 0 (T=0.0) fails slowly
                    time.sleep(0.12)
                    c = {"choices": [{"delta": {"content": "<think>wrong</think>\n<hex>00</hex>"}}]}
                else:
                    # Sample 1 (T>0.0) succeeds quickly in 15ms with long CoT -> triggers fast compaction!
                    time.sleep(0.015)
                    long_cot = " ".join(["step_word"] * 60)
                    c = {"choices": [{"delta": {"reasoning_content": long_cot, "content": "<hex>8d 04 37 c3</hex>"}}]}
                self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SpeculativeHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        client = OpenAICompatibleHarvestClient(
            base_url=f"http://127.0.0.1:{srv.server_port}/v1",
            api_key="dummy",
            model=("heavy-solver", "fast-compactor"),
            use_streaming=True,
        )
        # Quarantine fast-compactor from SOLVING, while keeping it active for COMPACTION!
        client.set_disabled_models(["fast-compactor"])
        harvester = VerifiedDistillHarvester(
            client=client,
            verifier_fn=lambda sp, r: ("<hex>8d 04 37 c3</hex>" in r.lower(), {}),
            diagnostic_fn=lambda sp, r, m: "fail",
            policy=HarvestPolicyConfig(
                max_concurrency=2,
                temperature_ladder=(0.0,),
                cot_max_words=25,
                fast_tier_models=("heavy-solver",),
                compaction_models=("fast-compactor",),
                parallel_turn1_samples=2,
                min_tok_per_s=0.0,
            ),
        )
        traces, rec = harvester.harvest([HarvestItemSpec("sp1", "mc", "sys", "task")])
        assert rec.verified_admitted == 1
        assert traces[0].solved_at_turn == 1
        assert traces[0].cot_compacted is True
        assert rec.hedged_wins == 1
        assert compaction_models_seen == ["fast-compactor"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_http_401_oauth_refresh_429_quota_word_preservation_and_rpm_roofline(tmp_path: Path) -> None:
    """Verify 401 triggers callable OAuth refresh, 429 mentioning 'quota' retries without marking exhausted, and RPM roofline ceiling."""
    from myron.harvester import TokenBucketGovernor

    calls_seen = {"count": 0, "refreshes": 0}

    def token_provider(force_refresh: bool = False) -> str:
        if force_refresh:
            calls_seen["refreshes"] += 1
            return "fresh_oauth_token"
        return "fresh_oauth_token" if calls_seen["refreshes"] > 0 else "stale_oauth_token"

    class AuthAndRateLimitHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            ln = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(ln)
            calls_seen["count"] += 1
            auth = self.headers.get("Authorization", "")
            if auth == "Bearer stale_oauth_token":
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b'{"error":"invalid_token"}')
                return
            if calls_seen["count"] == 2:
                # Transient 429 containing the word 'quota' must retry on qwen4-max, NOT mark it exhausted!
                self.send_response(429)
                self.send_header("Retry-After", "0.05")
                self.end_headers()
                self.wfile.write(b'{"error":"Per-minute rate quota exceeded, retry shortly"}')
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            c = {
                "choices": [{"delta": {"content": "<think>ok</think>\n<hex>8d 04 37 c3</hex>"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 12},
            }
            self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), AuthAndRateLimitHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        gov = TokenBucketGovernor(rpm_limit=120, tpm_limit=500_000)
        client = OpenAICompatibleHarvestClient(
            base_url=f"http://127.0.0.1:{srv.server_port}/v1",
            api_key=token_provider,
            model=("qwen4-max", "qwen3.8-max"),
            max_http_retries=4,
            governor=gov,
            use_streaming=True,
        )
        res = client.complete([{"role": "user", "content": "x"}], temperature=0.0, max_tokens=32, enable_thinking=False)
        assert res.model_used == "qwen4-max"
        assert calls_seen["refreshes"] == 1
        assert "qwen4-max" not in client._exhausted_models

        # Verify 3-constraint Roofline ceiling detects rpm_governor when total items exceed 60s RPM bucket!
        gov.update_limits(rpm_limit=2)
        live_p = tmp_path / "live_rpm.json"
        harvester = VerifiedDistillHarvester(
            client=client,
            verifier_fn=lambda sp, r: ("<hex>8d 04 37 c3</hex>" in r.lower(), {}),
            diagnostic_fn=lambda sp, r, m: "fail",
            policy=HarvestPolicyConfig(
                max_concurrency=2,
                temperature_ladder=(0.0,),
                enable_teacher_thinking=False,
                cot_max_words=0,
                min_tok_per_s=0.0,
                live_status_path=live_p,
                deadline_seconds=1.0,
            ),
        )
        # 5 of 11 items are in the cache. The 6 that are left > rpm_limit=2 trigger the rpm_governor roofline, and the
        # deadline ends the wait for the bucket.
        from dataclasses import asdict
        from myron.harvester import HarvestedTrace

        cache_p = tmp_path / "rpm_cache.jsonl"
        with cache_p.open("w", encoding="utf-8") as cf:
            for i in range(5):
                tr = HarvestedTrace(
                    task_id=f"r{i}",
                    task_type="mc",
                    prompt=f"p{i}",
                    response="<think>ok</think>\n<hex>8d 04 37 c3</hex>",
                    verified=True,
                    solved_at_turn=1,
                    provenance="teacher_verified_turn_1",
                    teacher_model="qwen4-max",
                    api_calls=1,
                    prompt_tokens=10,
                    completion_tokens=12,
                )
                cf.write(json.dumps(asdict(tr)) + "\n")
        specs = [HarvestItemSpec(f"r{i}", "mc", "sys", f"p{i}") for i in range(11)]
        _, _ = harvester.harvest(specs, cache_jsonl=cache_p)
        snap = json.loads(live_p.read_text(encoding="utf-8"))
        assert snap["pace_vs_ceiling"]["ceiling_bottleneck"] == "rpm_governor"
    finally:
        srv.shutdown()
        srv.server_close()


def test_unified_thinking_plus_answer_max_tokens_and_stale_stop_guard(tmp_path: Path) -> None:
    """Verify HTTP max_tokens adds thinking_budget_tokens when thinking is enabled, and stale pre-existing action=stop is ignored."""
    seen_max_tokens: list[int] = []

    class BudgetCheckHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            seen_max_tokens.append(int(body["max_tokens"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            c = {
                "choices": [{"delta": {"reasoning_content": "ok", "content": "<hex>8d 04 37 c3</hex>"}}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 10},
            }
            self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), BudgetCheckHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        client = OpenAICompatibleHarvestClient(
            base_url=f"http://127.0.0.1:{srv.server_port}/v1",
            api_key="dummy",
            model=("qwen4-max",),
            use_streaming=True,
        )
        stale_ctrl = tmp_path / "stale_control.json"
        stale_ctrl.write_text('{"action": "stop"}\n', encoding="utf-8")

        harvester = VerifiedDistillHarvester(
            client=client,
            verifier_fn=lambda sp, r: ("<hex>8d 04 37 c3</hex>" in r.lower(), {}),
            diagnostic_fn=lambda sp, r, m: "fail",
            policy=HarvestPolicyConfig(
                max_concurrency=1,
                temperature_ladder=(0.0,),
                enable_teacher_thinking=True,
                max_solve_tokens=300,
                thinking_budget_tokens=600,
                cot_max_words=100,
                min_tok_per_s=0.0,
                control_path=stale_ctrl,
            ),
        )
        traces, rec = harvester.harvest([HarvestItemSpec("u1", "mc", "sys", "add")])
        assert rec.verified_admitted == 1
        assert rec.stopped_reason == "completed"
        assert seen_max_tokens == [900]
    finally:
        srv.shutdown()
        srv.server_close()



def test_harvester_isolates_verifier_timeout_exception_without_dropping_siblings(tmp_path: Path) -> None:
    """Ensure an unhandled TimeoutExpired/RuntimeError in verifier_fn never crashes sibling workers."""
    import subprocess as _sp

    class _FakeClient:
        model_cascade = ("qwen4-max",)

        def complete(self, messages, **kwargs) -> ChatCompletionResult:
            usr = messages[-1]["content"]
            return ChatCompletionResult(
                content=f"<think>ok</think><hex>89f8c3</hex><!--{usr}-->",
                reasoning_content="",
                model_used="qwen4-max",
                prompt_tokens=20,
                completion_tokens=15,
                latency_ms=5.0,
            )

    def _flaky_verifier(spec: HarvestItemSpec, resp: str):
        if spec.task_id == "infinite_loop_task" and "turn2" not in resp:
            raise _sp.TimeoutExpired(cmd=["x86_runner"], timeout=2.0)
        return True, {"ok": True}

    harvester = VerifiedDistillHarvester(
        client=_FakeClient(),  # type: ignore[arg-type]
        verifier_fn=_flaky_verifier,
        diagnostic_fn=lambda sp, r, m: f"retry:{m.get('reason')}",
        policy=HarvestPolicyConfig(
            max_concurrency=4,
            temperature_ladder=(0.0,),
            fallback_policy="strict_teacher_only",
            min_tok_per_s=0.0,
        ),
    )
    items = [
        HarvestItemSpec("good_1", "mc", "sys", "p1"),
        HarvestItemSpec("infinite_loop_task", "mc", "sys", "p_hang"),
        HarvestItemSpec("good_2", "mc", "sys", "p2"),
    ]
    traces, rec = harvester.harvest(items, cache_jsonl=tmp_path / "cache.jsonl")
    assert len(traces) == 3
    assert rec.verified_admitted == 2
    assert rec.rejected_unsolved == 1
    assert [t.verified for t in traces] == [True, False, True]
