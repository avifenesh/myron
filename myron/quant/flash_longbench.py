"""Measure 12 cold LongBench requests of exactly 8,192 tokens on an isolated Flash server."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import http.client
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import secrets
import statistics
import string
import time
import zipfile

ARCHIVE = "cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64"
TEMPLATES = "56d22ad4f382169c2b8a11ff4c982a4a1bea096c8152b0f0b85b64686b157c30"
SELECTION = "281bb4a63c121bee5457ef254aef05044a607206172b628dc4b6c53a2340ace7"
MODEL = "NemoChonk-Flash-422B-A24B-Preview"
SAMPLING = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
LIMIT = 2048


def digest(data):
    return hashlib.sha256(data).hexdigest()


def cases(archive, templates, selection):
    """Rebuild the frozen texts from the upstream archive without extracting the ZIP."""
    config, prompts = selection.read_bytes(), templates.read_bytes()
    if digest(config) != SELECTION or digest(prompts) != TEMPLATES:
        raise ValueError("unexpected LongBench selection or template revision")
    specs, formats = json.loads(config)["cases"], json.loads(prompts)
    selected = {(x["task"], x["id"]) for x in specs}
    records = {}
    with archive.open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
        if sha.hexdigest() != ARCHIVE:
            raise ValueError("unexpected LongBench data revision")
        with zipfile.ZipFile(stream) as z:
            for task in sorted({x["task"] for x in specs}):
                with z.open(f"data/{task}.jsonl") as lines:
                    for line in lines:
                        row = json.loads(line)
                        key = task, row["_id"]
                        if key in selected:
                            if key in records:
                                raise ValueError("duplicate LongBench item")
                            records[key] = row
    if len(records) != 12:
        raise ValueError("incomplete LongBench selection")
    for spec in specs:
        task = spec["task"]
        row = records[task, spec["id"]]
        a, b = spec["remove_chars"]
        context = row["context"]
        text = formats[task].format(context=context[:a] + context[b:], input=row["input"])
        if not 0 < a < b < len(context) or digest(text.encode()) != spec["text_sha256"]:
            raise ValueError("source changed at the selected context cut")
        yield spec, text, row["answers"]


def score(task, prediction, references):
    """LongBench English QA token F1 or GovReport ROUGE-L, best of the reference answers."""
    if not prediction.strip():
        return 0.0
    if task == "gov_report":
        from rouge import Rouge
        return max(Rouge().get_scores([prediction], [ref], avg=True)["rouge-l"]["f"] for ref in references)
    if task not in ("multifieldqa_en", "2wikimqa"):
        raise ValueError("unknown LongBench metric")

    def words(text):
        text = text.lower().translate(str.maketrans("", "", string.punctuation))
        return re.sub(r"\b(a|an|the)\b", " ", text).split()

    actual = words(prediction)
    best = 0.0
    for ref in references:
        expected = words(ref)
        common = sum((Counter(actual) & Counter(expected)).values())
        if common:
            best = max(best, 2 * common / (len(actual) + len(expected)))
    return best


def request_body(text, index):
    return dict(model=MODEL, messages=[dict(role="user", content=text)], reasoning_effort="high",
                **SAMPLING, seed=7810 + index, max_tokens=LIMIT, stream=True, stream_options={"include_usage": True},
                return_token_ids=True, return_token_timestamps=True)


def read_stream(response, start):
    for _ in range(8192):
        line = response.readline(1 << 20)
        if not line.endswith(b"\n"):
            break
        if line.startswith(b"data:"):
            stamp = time.perf_counter_ns() - start
            payload = line[5:].strip()
            if payload == b"[DONE]":
                yield stamp, None
                return
            yield stamp, json.loads(payload)
    raise ValueError("incomplete Flash token stream")


def measure(events, prompt_sha):
    """Use client delivery timestamps for throughput, including tokens delivered in a burst."""
    prompt, reuse, usage, ends, tokens, stamps, core, content = [], [], [], [], [], [], [], []
    elapsed = None
    for stamp, event in events:
        if event is None:
            elapsed = stamp
            break
        if "error" in event:
            raise ValueError("Flash stream reported a request error")
        if event.get("prompt_token_ids") is not None:
            prompt.append(event["prompt_token_ids"])
        if event.get("usage") is not None:
            usage.append(event["usage"])
        if "reused_prompt_tokens" in event:
            reuse.append(event["reused_prompt_tokens"])
        for choice in event.get("choices", []):
            if choice["index"] != 0:
                raise ValueError("unexpected simultaneous completion")
            ids = choice.get("token_ids") or []
            tokens.extend(ids)
            stamps.extend([stamp] * len(ids))
            core.extend(choice.get("token_timestamps_ns") or [])
            text = (choice.get("delta") or {}).get("content")
            if text:
                content.append((stamp, text))
            if choice.get("finish_reason"):
                ends.append(choice["finish_reason"])
    n = len(tokens)
    if (len(prompt) != 1 or len(prompt[0]) != 8192 or digest(json.dumps(prompt[0]).encode()) != prompt_sha
            or reuse != [0] or len(usage) != 1 or usage[0]["prompt_tokens"] != 8192
            or usage[0]["completion_tokens"] != n or usage[0]["total_tokens"] != 8192 + n
            or not 0 < n <= LIMIT or ends not in (["stop"], ["length"]) or (ends == ["length"] and n != LIMIT)
            or any(type(x) is not int or not 0 <= x < 262144 for x in tokens)
            or elapsed is None or not 0 < stamps[0] <= stamps[-1] <= elapsed or len(core) != n
            or any(type(t) is not int or t < 0 for t in core + stamps)
            or any(a > b for seq in (core, stamps) for a, b in zip(seq, seq[1:]))):
        raise ValueError("inconsistent Flash prompt, reuse, finish, token counts or timestamps")
    return "".join(x for _, x in content), dict(
        prompt_tokens=8192, tokens=n, finish=ends[0], ttft_ns=stamps[0], elapsed_ns=elapsed,
        decode_ns=stamps[-1] - stamps[0], core_decode_ns=core[-1] - core[0],
        first_content_ms=next((t / 1e6 for t, part in content if part.strip()), None),
        reasoning_end_tokens=tokens.index(35) + 1 if 35 in tokens else None)


def summary(rows):
    if not rows or sum(r["decode_ns"] for r in rows) <= 0:
        raise ValueError("no measured decode intervals")
    count = len(rows)
    generated = sum(r["tokens"] for r in rows)
    elapsed = sum(r["elapsed_ns"] for r in rows)
    return dict(count=count, generated=generated, stopped=sum(r["finish"] == "stop" for r in rows),
                median_ttft_s=statistics.median(r["ttft_ns"] for r in rows) / 1e9,
                decode_tps=(generated - count) * 1e9 / sum(r["decode_ns"] for r in rows),
                inclusive_tps=generated * 1e9 / elapsed, elapsed_s=elapsed / 1e9)


def run(args):
    if version("rouge") != "1.0.1":
        raise ValueError("install rouge==1.0.1 for the GovReport scorer")
    inputs = list(cases(args.archive, args.templates, args.selection))
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + args.key_file.read_text().strip()}

    def request(path, body=None, sha=None):
        conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=360)
        try:
            payload = json.dumps(dict(body, cache_salt=secrets.token_hex(16))) if body else None
            conn.connect()
            start = time.perf_counter_ns()
            conn.request("POST" if body else "GET", path, payload, headers)
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"Flash returned HTTP {response.status}")
            if body:
                return measure(read_stream(response, start), sha)
            return response.read().decode()
        finally:
            conn.close()

    def counters():
        raw = request("/metrics")
        if not re.search(rf"^flare_speculative_draft_tokens {args.depth}$", raw, re.M):
            raise ValueError("unexpected draft depth")
        prefixes = ("flare_requests_completed_total ", "flare_requests_failed_total ", "flare_prefill_tokens_total ",
                    "flare_cache_reused_tokens_total ", "flare_sampling_parameter_clamped_total{")
        return {k: int(v) for line in raw.splitlines() if line.startswith(prefixes) for k, v in [line.rsplit(" ", 1)]}

    model, = json.loads(request("/v1/models"))["data"]
    defaults = model["flare"]["sampling_defaults"]
    if (model["id"] != MODEL or not all(math.isclose(defaults[k], v, rel_tol=1e-6) for k, v in SAMPLING.items())
            or defaults["top_k"] != -1 or defaults["repetition_penalty"] != 1
            or defaults["presence_penalty"] != 0 or defaults["frequency_penalty"] != 0):
        raise ValueError("expected Flash with Mistral sampling defaults")
    rows = []
    with args.output.open("x") as output:
        for index, (item, text, refs) in enumerate(inputs):
            before = counters()
            body = request_body(text, index)
            prediction, result = request("/v1/chat/completions", body, item["token_sha256"])
            after = counters()
            changes = {k: v - before.get(k, 0) for k, v in after.items() if v != before.get(k, 0)}
            if changes != {"flare_requests_completed_total": 1, "flare_prefill_tokens_total": 8192}:
                raise ValueError("expected one isolated cold request with no sampling overrides")
            result.update(task=item["task"], id=item["id"], score=score(item["task"], prediction, refs),
                          request_sha256=digest(json.dumps(body, sort_keys=True).encode()), depth=args.depth)
            rows.append(result)
            print(json.dumps(result, allow_nan=False), file=output, flush=True)
    print(json.dumps(summary(rows)))
    for task in sorted({r["task"] for r in rows}):
        subset = [r for r in rows if r["task"] == task]
        print(task, json.dumps(dict(**summary(subset), percent=100 * statistics.mean(r["score"] for r in subset))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "templates", "selection", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--key-file", type=Path, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--depth", type=int, choices=(0, 1, 3), required=True)
    run(p.parse_args())
