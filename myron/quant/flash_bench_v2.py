"""Comprehensive 2x DGX Spark qualification & hardware-ceiling benchmark suite for Mistral 5 Flash v2.

Measures and records machine-readable receipts for:
1. Single-stream decode & TTFT (short, 8K, 64K, 256K, and 1M context needle retrieval).
2. Multi-user concurrency (c=1, 2, 4, 8): per-user median/worst tok/s and aggregate tok/s.
3. Pixtral Vision multimodal QA (multi-resolution PNGs via base64 data URI).
4. Tool calling & reasoning_effort (low/high/max) with Mistral's recommended sampling
   (temperature=1.0, top_p=1.0, min_p=0.005).
5. Hardware roofline efficiency vs. GB10 LPDDR5X 273 GB/s spec (2x = 546 GB/s aggregate).
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import itertools
import json
import re
import secrets
import statistics
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openai import AsyncOpenAI

_NONCE_COUNTER = itertools.count(1)
_KNOWN_COLORS = frozenset(
    {
        "red",
        "blue",
        "green",
        "yellow",
        "orange",
        "purple",
        "violet",
        "pink",
        "black",
        "white",
        "gray",
        "grey",
        "brown",
        "cyan",
        "magenta",
    }
)
_NEUTRAL_LABEL_PATTERN = re.compile(
    r"\b(?:(?:black|white)\s+(?:text|label|box|background|border|canvas)|(?:text|label|box|background|border|canvas)\s+(?:in\s+)?(?:black|white))\b"
)
_NEGATION_PATTERN = re.compile(r"\b(?:not|no|neither|nor|(?:isn|aren|wasn|weren|doesn|don)['\u2019]t)\b")


def _field(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    val = getattr(obj, name, None)
    if val is not None:
        return val
    extra = getattr(obj, "model_extra", None)
    if isinstance(extra, dict):
        return extra.get(name)
    if isinstance(obj, dict):
        return obj.get(name)
    return None


def _make_test_png_b64(width: int, height: int, *, color: tuple[int, int, int], text: str) -> str:
    """Create a deterministic labeled test PNG (requires Pillow) for Pixtral vision qualification."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), color)
    draw = ImageDraw.Draw(img)
    # High-contrast white box + dark text/shapes so vision reading is unambiguous
    pad = max(12, width // 16)
    draw.rectangle([pad, pad, width - pad, height - pad], fill=(255, 255, 255), outline=(0, 0, 0), width=4)
    # Draw distinct geometric bars + text label
    draw.rectangle([pad * 2, pad * 2, pad * 2 + width // 5, height // 2], fill=(220, 40, 40))
    draw.rectangle([width // 2, pad * 2, width // 2 + width // 5, height // 2], fill=(30, 90, 220))
    draw.text((pad * 2, height // 2 + 24), text, fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _check_side_colors(reply: str, left_color: str, right_color: str) -> bool:
    """Verify whole-word color assignments bound explicitly to left and right sides."""
    palette = _KNOWN_COLORS | {left_color.lower(), right_color.lower()}
    color_re = re.compile(r"\b(" + "|".join(re.escape(c) for c in sorted(palette)) + r")\b")
    left_re = re.compile(r"\bleft\b")
    right_re = re.compile(r"\bright\b")

    left_seen: set[str] = set()
    right_seen: set[str] = set()
    for raw_clause in re.split(r"[\n.;]+", reply.lower()):
        cleaned = _NEUTRAL_LABEL_PATTERN.sub(" ", raw_clause)
        has_l = bool(left_re.search(cleaned))
        has_r = bool(right_re.search(cleaned))
        clause_colors = set(color_re.findall(cleaned))
        if not has_l and not has_r:
            if clause_colors:
                return False
            continue
        if _NEGATION_PATTERN.search(cleaned):
            return False
        subclauses = re.split(r"\b(?:and|while|whereas|but)\b", cleaned) if (has_l and has_r) else [cleaned]
        expanded: list[str] = []
        for piece in subclauses:
            if left_re.search(piece) and right_re.search(piece) and "," in piece:
                expanded.extend(piece.split(","))
            else:
                expanded.append(piece)
        for seg in expanded:
            seg_l = bool(left_re.search(seg))
            seg_r = bool(right_re.search(seg))
            found = set(color_re.findall(seg))
            if not seg_l and not seg_r:
                if found:
                    return False
                continue
            if seg_l and seg_r:
                return False
            if seg_l:
                left_seen.update(found)
            else:
                right_seen.update(found)
    return left_seen == {left_color.lower()} and right_seen == {right_color.lower()}


async def _stream_one(
    client: AsyncOpenAI,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 256,
    reasoning_effort: str = "high",
    seed: int = 2026,
    tools: list[dict[str, Any]] | None = None,
    cache_salt: str | None = None,
    return_token_ids: bool = True,
    return_token_timestamps: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    first_ans_t: float | None = None
    reasoning_chunks: list[str] = []
    content_chunks: list[str] = []
    tool_calls: dict[int, dict[str, Any]] = {}
    deliveries: list[tuple[float, int]] = []
    saw_token_ids = False
    usage = None
    finish_reason = None
    reused_tokens: int | None = None

    extra_body: dict[str, Any] = {
        "reasoning_effort": reasoning_effort,
        "min_p": 0.005,
    }
    if return_token_ids:
        extra_body["return_token_ids"] = True
    if return_token_timestamps:
        extra_body["return_token_timestamps"] = True
    if cache_salt is not None:
        extra_body["cache_salt"] = cache_salt

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "top_p": 1.0,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "extra_body": extra_body,
    }
    if tools is not None:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    stream = await client.chat.completions.create(**kwargs)
    chunk_count = 0
    async for chunk in stream:
        chunk_usage = _field(chunk, "usage")
        if chunk_usage is not None:
            usage = chunk_usage
        chunk_reused = _field(chunk, "reused_prompt_tokens")
        if chunk_reused is not None:
            reused_tokens = int(chunk_reused)
        choices = _field(chunk, "choices")
        if not choices:
            continue
        choice0 = choices[0]
        finish_reason = _field(choice0, "finish_reason") or finish_reason
        token_ids = _field(choice0, "token_ids")
        delta = _field(choice0, "delta")
        rc = (_field(delta, "reasoning") or _field(delta, "reasoning_content")) if delta is not None else None
        cc = _field(delta, "content") if delta is not None else None
        tcs = _field(delta, "tool_calls") if delta is not None else None
        now = time.perf_counter()

        has_ids = isinstance(token_ids, (list, tuple))
        if has_ids:
            saw_token_ids = True
            if len(token_ids) > 0:
                deliveries.append((now, len(token_ids)))
                if first_tok_t is None:
                    first_tok_t = now
        elif (rc or cc or tcs) and not saw_token_ids:
            deliveries.append((now, 1))

        if rc or cc or tcs:
            chunk_count += 1
            if first_tok_t is None:
                first_tok_t = now
        if rc:
            reasoning_chunks.append(rc)
        if cc:
            if first_ans_t is None:
                first_ans_t = now
            content_chunks.append(cc)
        for tc in tcs or []:
            slot = tool_calls.setdefault(tc.index, {"id": tc.id, "name": "", "arguments": ""})
            if tc.id:
                slot["id"] = tc.id
            if tc.function:
                if tc.function.name:
                    slot["name"] = tc.function.name
                if tc.function.arguments:
                    slot["arguments"] += tc.function.arguments

    t_end = time.perf_counter()
    if reused_tokens is None and usage is not None:
        details = _field(usage, "prompt_tokens_details")
        cached = _field(details, "cached_tokens")
        if cached is not None:
            reused_tokens = int(cached)

    delivered_tokens = sum(k for _, k in deliveries)
    usage_comp = _field(usage, "completion_tokens")
    usage_prompt = _field(usage, "prompt_tokens")
    usage_reported = usage_comp is not None
    comp_tokens = int(usage_comp) if usage_reported else (delivered_tokens if saw_token_ids else chunk_count)
    prompt_tokens = int(usage_prompt) if usage_prompt is not None else 0
    ttft = (first_tok_t - t0) if first_tok_t is not None else (t_end - t0)
    decode_s = max(1e-6, (t_end - first_tok_t)) if first_tok_t is not None else max(1e-6, t_end - t0)
    total_s = max(1e-6, t_end - t0)
    decode_tps = max(0, comp_tokens - 1) / decode_s if comp_tokens > 1 else comp_tokens / total_s

    delivery_decode_tps: float | None = None
    if (
        len(deliveries) >= 2
        and deliveries[-1][0] > deliveries[0][0]
        and (saw_token_ids or (usage_reported and comp_tokens == delivered_tokens))
    ):
        tokens_after_first = sum(k for _, k in deliveries[1:])
        delivery_decode_tps = tokens_after_first / (deliveries[-1][0] - deliveries[0][0])

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "reused_prompt_tokens": reused_tokens,
        "finish_reason": finish_reason,
        "usage_reported": usage_reported,
        "ttft_s": ttft,
        "ttfa_s": (first_ans_t - t0) if first_ans_t is not None else None,
        "decode_s": decode_s,
        "total_s": total_s,
        "decode_tps": decode_tps,
        "delivery_decode_tps": delivery_decode_tps,
        "delivery_count": len(deliveries),
        "e2e_tps": comp_tokens / total_s,
        "content": "".join(content_chunks),
        "reasoning_chars": sum(len(x) for x in reasoning_chunks),
        "tool_calls": list(tool_calls.values()),
    }


async def timed_reply(request, origin: float) -> dict[str, Any]:
    """Measure completion offsets from batch launch, including client start skew."""
    start = time.perf_counter()
    row = await request
    end = time.perf_counter()
    return row | {"start_s": start - origin, "end_s": end - origin}


async def run_concurrency_bench(
    client: AsyncOpenAI,
    model: str,
    concurrency: int,
    *,
    prompt_words: int = 1200,
    max_tokens: int = 192,
    reasoning_effort: str = "low",
    repeat_prefixes: bool = False,
    include_replies: bool = False,
) -> dict[str, Any]:
    """Run ``concurrency`` simultaneous requests (cold unique nonces + cache_salt by default, or warm repeats)."""
    filler = "The telemetry subsystem logs memory bandwidth, router balance, and RoCE queue depth. "
    reps = max(1, prompt_words // 12)
    coros = []
    for i in range(concurrency):
        if repeat_prefixes:
            header = f"[Session-{i:02d}-Seed-{202600 + i}] "
            salt = None
        else:
            nonce = f"{next(_NONCE_COUNTER):06x}-{secrets.token_hex(8)}"
            header = f"[Nonce-{nonce}-Session-{i:02d}] "
            salt = f"cold-{nonce}"
        prompt = (
            header
            + (filler * reps)
            + f"\nQuestion {i}: Compute the sum of squares from 1 to {10 + i} and return the exact integer."
        )
        coros.append(
            _stream_one(
                client,
                model,
                [{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                seed=2026 + i,
                cache_salt=salt,
            )
        )
    t_wall0 = time.perf_counter()
    if include_replies:
        coros = [timed_reply(coro, t_wall0) for coro in coros]
    results = await asyncio.gather(*coros)
    t_wall = time.perf_counter() - t_wall0
    tot_gen = sum(r["completion_tokens"] for r in results)
    tps_list = [r["decode_tps"] for r in results]
    delivery_rates = [r["delivery_decode_tps"] for r in results if r.get("delivery_decode_tps") is not None]
    ttft_list = [r["ttft_s"] for r in results]
    reused_vals = [r.get("reused_prompt_tokens") for r in results]
    all_reused_known = all(v is not None for v in reused_vals)

    summary: dict[str, Any] = {
        "concurrency": concurrency,
        "cache_mode": "warm" if repeat_prefixes else "cold",
        "wall_s": t_wall,
        "total_generated_tokens": tot_gen,
        "aggregate_e2e_tps": tot_gen / max(1e-6, t_wall),
        "per_user_median_decode_tps": statistics.median(tps_list),
        "per_user_min_decode_tps": min(tps_list),
        "per_user_max_decode_tps": max(tps_list),
        "per_user_median_delivery_decode_tps": statistics.median(delivery_rates) if delivery_rates else None,
        "per_user_min_delivery_decode_tps": min(delivery_rates) if delivery_rates else None,
        "per_user_max_delivery_decode_tps": max(delivery_rates) if delivery_rates else None,
        "single_delivery_replies": len(results) - len(delivery_rates),
        "ttft_median_s": statistics.median(ttft_list),
        "ttft_max_s": max(ttft_list),
        "prompt_tokens_avg": statistics.mean(r["prompt_tokens"] for r in results),
        "reused_prompt_tokens_total": sum(int(v) for v in reused_vals if v is not None) if all_reused_known else None,
        "reused_prompt_tokens_max": (
            max((int(v) for v in reused_vals if v is not None), default=None) if all_reused_known else None
        ),
    }
    if include_replies:
        if not all(r["usage_reported"] for r in results):
            raise ValueError("Missing token usage for concurrency trial")
        summary["requests"] = [
            {
                key: r[key]
                for key in (
                    "prompt_tokens",
                    "completion_tokens",
                    "reused_prompt_tokens",
                    "ttft_s",
                    "decode_s",
                    "decode_tps",
                    "delivery_decode_tps",
                    "content",
                    "reasoning_chars",
                    "finish_reason",
                    "start_s",
                    "end_s",
                )
            }
            for r in results
        ]
    return summary


async def run_long_context_needle(
    client: AsyncOpenAI,
    model: str,
    target_tokens: int,
    *,
    needle_code: str = "COBALT-7491-SPARK",
    depth_fraction: float = 0.52,
    repeat_prefixes: bool = False,
) -> dict[str, Any]:
    """Verify exact needle retrieval at target_tokens (e.g. 65536, 262144, or 1000000)."""
    # Exact Tekken v15 accounting: 20 tokens per record line + 41 framing/question tokens.
    line_tpl = "Record {:06d}: sector alpha-{:03d} reported nominal thermal margin and stable RDMA credit count.\n"
    approx_lines = max(20, (target_tokens - 41) // 20)
    insert_at = int(approx_lines * depth_fraction)
    parts = []
    for i in range(approx_lines):
        if i == insert_at:
            parts.append(f"CRITICAL PASSKEY RECORD: The verified archive passkey is {needle_code}. Remember it exactly.\n")
        else:
            parts.append(line_tpl.format(i, i % 997))
    prompt = "".join(parts) + "\nWhat is the exact verified archive passkey mentioned in the records? Reply with ONLY the passkey."
    salt = None if repeat_prefixes else f"needle-{target_tokens}-{next(_NONCE_COUNTER):06x}-{secrets.token_hex(8)}"
    res = await _stream_one(
        client,
        model,
        [{"role": "user", "content": prompt}],
        max_tokens=128,
        reasoning_effort="low",
        seed=9001,
        cache_salt=salt,
    )
    found = needle_code in res["content"]
    return {
        "target_tokens": target_tokens,
        "actual_prompt_tokens": res["prompt_tokens"],
        "reused_prompt_tokens": res.get("reused_prompt_tokens"),
        "needle_found": found,
        "reply": res["content"].strip()[:120],
        "ttft_s": res["ttft_s"],
        "decode_tps": res["decode_tps"],
        "delivery_decode_tps": res.get("delivery_decode_tps"),
        "completion_tokens": res["completion_tokens"],
    }


async def run_vision_qual(client: AsyncOpenAI, model: str) -> dict[str, Any]:
    """Qualify Pixtral Vision at two resolutions (512x384 and 1024x768) with side-bound color+label checks."""
    cases = [
        ("vis_512", 512, 384, (240, 240, 240), "CODE-42", "red", "blue"),
        ("vis_1024", 1024, 768, (235, 245, 235), "SPARK-V2", "red", "blue"),
    ]
    out = []
    for cid, w, h, bg, label, c1, c2 in cases:
        b64 = _make_test_png_b64(w, h, color=bg, text=label)
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {
                        "type": "text",
                        "text": "Give the color of the left rectangle and the right rectangle, and transcribe the exact black text label below them.",
                    },
                ],
            }
        ]
        res = await _stream_one(client, model, msgs, max_tokens=256, reasoning_effort="low", seed=404)
        low = res["content"].lower()
        ok = _check_side_colors(res["content"], c1, c2)
        out.append(
            {
                "id": cid,
                "resolution": f"{w}x{h}",
                "passed_colors": ok,
                "passed_label": label.lower() in low,
                "ttft_s": res["ttft_s"],
                "decode_tps": res["decode_tps"],
                "prompt_tokens": res["prompt_tokens"],
                "reply": res["content"].strip()[:200],
            }
        )
    return {"passed": all(x["passed_colors"] and x["passed_label"] for x in out), "cases": out}


async def run_tool_qual(client: AsyncOpenAI, model: str) -> dict[str, Any]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_gpu_stats",
                "description": "Fetch live GPU utilization and DRAM bandwidth",
                "parameters": {
                    "type": "object",
                    "properties": {"host": {"type": "string"}},
                    "required": ["host"],
                },
            },
        }
    ]
    res = await _stream_one(
        client,
        model,
        [{"role": "user", "content": "Call get_gpu_stats for host spark-cb33 right now."}],
        max_tokens=256,
        reasoning_effort="low",
        seed=505,
        tools=tools,
    )
    ok = any(tc["name"] == "get_gpu_stats" and "spark-cb33" in tc["arguments"] for tc in res["tool_calls"])
    return {"passed": ok, "tool_calls": res["tool_calls"], "ttft_s": res["ttft_s"], "decode_tps": res["decode_tps"]}


def _write_receipt(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


async def run_concurrency_trials(
    client: AsyncOpenAI,
    model: str,
    concurrency: int,
    *,
    trials: int = 3,
    prompt_words: int = 1200,
    max_tokens: int = 192,
    reasoning_effort: str = "low",
    repeat_prefixes: bool = False,
) -> dict[str, Any]:
    """Run ``trials`` concurrency waves (cold by default) and report medians and bests."""
    if trials < 1:
        raise ValueError("trials must be >= 1")
    runs = [
        await run_concurrency_bench(
            client,
            model,
            concurrency,
            prompt_words=prompt_words,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            repeat_prefixes=repeat_prefixes,
        )
        for _ in range(trials)
    ]
    agg = [r["aggregate_e2e_tps"] for r in runs]
    per_user = [r["per_user_median_decode_tps"] for r in runs]
    delivery = [
        r["per_user_median_delivery_decode_tps"]
        for r in runs
        if r.get("per_user_median_delivery_decode_tps") is not None
    ]
    return {
        "concurrency": concurrency,
        "cache_mode": "warm" if repeat_prefixes else "cold",
        "trials": len(runs),
        "median_agg_e2e_tps": statistics.median(agg),
        "best_agg_e2e_tps": max(agg),
        "median_per_user_decode_tps": statistics.median(per_user),
        "median_per_user_delivery_decode_tps": statistics.median(delivery) if delivery else None,
        "runs": runs,
    }


async def run_suite(args) -> dict[str, Any]:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key)
    models = await client.models.list()
    model = args.model or models.data[0].id
    report: dict[str, Any] = {"model": model, "base_url": args.base_url, "timestamp": time.time()}
    _write_receipt(args.out, report)

    if not args.skip_vision:
        report["vision"] = await run_vision_qual(client, model)
        _write_receipt(args.out, report)
        print("[bench] vision:", report["vision"]["passed"], flush=True)

    report["tool_calling"] = await run_tool_qual(client, model)
    _write_receipt(args.out, report)
    print("[bench] tool_calling:", report["tool_calling"]["passed"], flush=True)

    trials = getattr(args, "trials", 1)
    if trials < 1:
        raise ValueError("trials must be >= 1")
    repeat_prefixes = getattr(args, "repeat_prefixes", False)
    report["concurrency"] = []
    for c in args.concurrencies:
        if trials > 1:
            r = await run_concurrency_trials(
                client,
                model,
                c,
                trials=trials,
                prompt_words=args.prompt_words,
                max_tokens=args.max_tokens,
                repeat_prefixes=repeat_prefixes,
            )
            report["concurrency"].append(r)
            _write_receipt(args.out, report)
            print(
                f"[bench] c={c} ({r['cache_mode']}, {trials} trials): "
                f"median_per_user={r['median_per_user_decode_tps']:.2f} tok/s "
                f"median_agg={r['median_agg_e2e_tps']:.2f} tok/s best_agg={r['best_agg_e2e_tps']:.2f} tok/s",
                flush=True,
            )
        else:
            r = await run_concurrency_bench(
                client,
                model,
                c,
                prompt_words=args.prompt_words,
                max_tokens=args.max_tokens,
                repeat_prefixes=repeat_prefixes,
            )
            report["concurrency"].append(r)
            _write_receipt(args.out, report)
            print(
                f"[bench] c={c} ({r['cache_mode']}): median={r['per_user_median_decode_tps']:.2f} tok/s "
                f"min={r['per_user_min_decode_tps']:.2f} agg={r['aggregate_e2e_tps']:.2f} tok/s "
                f"ttft={r['ttft_median_s']:.2f}s",
                flush=True,
            )

    report["long_context"] = []
    for ctx_len in args.context_lengths:
        r = await run_long_context_needle(client, model, ctx_len, repeat_prefixes=repeat_prefixes)
        report["long_context"].append(r)
        _write_receipt(args.out, report)
        print(
            f"[bench] ctx={ctx_len} (actual {r['actual_prompt_tokens']}): "
            f"found={r['needle_found']} ttft={r['ttft_s']:.2f}s decode={r['decode_tps']:.2f} tok/s",
            flush=True,
        )

    _write_receipt(args.out, report)
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument("--model", default=None)
    p.add_argument("--concurrencies", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--context-lengths", type=int, nargs="+", default=[65536, 262144, 1000000])
    p.add_argument("--prompt-words", type=int, default=1200)
    p.add_argument("--max-tokens", type=int, default=192)
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--repeat-prefixes", action="store_true", help="Send deterministic repeated prefixes (warm cache)")
    p.add_argument("--skip-vision", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.trials < 1:
        p.error("--trials must be >= 1")
    asyncio.run(run_suite(args))


if __name__ == "__main__":
    main()
