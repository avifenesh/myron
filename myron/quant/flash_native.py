"""Compare a local Flare text core with held-out Flash teacher likelihoods at exact prefixes."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import http.client
import json
import math
from pathlib import Path
import statistics


def _id(value):
    return type(value) is int and 0 <= value < 262144


def _lp(value):
    return type(value) in (int, float) and math.isfinite(value) and -9999 < value <= 1e-5


def validate_reference(reference):
    """Label archived answer boundaries by content, independent of row ordering."""
    if reference.get("held_out") is not True or reference.get("never_train") is not True:
        raise ValueError("expected a held-out, never-train reference")
    positions = {}
    for item in reference["records"]:
        row, offset = key = item["row"], item["offset"]
        prompt = item["prompt"]
        if (type(row) is not int or row < 0 or type(offset) is not int or offset not in (0, 16, 32)
                or key in positions or not prompt or not all(map(_id, prompt)) or not _id(item["gold"])
                or not _lp(item["gold_lp"]) or len(item["ids"]) != 20 or len(set(item["ids"])) != 20
                or not all(map(_id, item["ids"])) or len(item["lps"]) != 20 or not all(map(_lp, item["lps"]))
                or item["lps"] != sorted(item["lps"], reverse=True)):
            raise ValueError("invalid or duplicate Flash teacher position")
        positions[key] = item
    rows = {row for row, _ in positions}
    if not rows or rows != set(range(len(rows))) or len(positions) != 3 * len(rows):
        raise ValueError("missing Flash reference positions")
    segments = {}
    prompts = set()
    for row in rows:
        first = positions[row, 0]
        prompt = tuple(first["prompt"])
        if prompt in prompts or prompt[:2] != (1, 36) or prompt[-1] != 4 or first["ids"][0] != 34:
            raise ValueError("expected a unique Flash instruction with a reasoning opener as teacher mode")
        prompts.add(prompt)
        segments[row] = "reasoning" if first["gold"] == 34 else "direct_answer"
        for start in (0, 16):
            a, b = positions[row, start], positions[row, start + 16]
            if (a["domain"] != b["domain"] or len(b["prompt"]) != len(a["prompt"]) + 16
                    or b["prompt"][:-15] != a["prompt"] + [a["gold"]]):
                raise ValueError("held-out prefixes disagree on history or gold token")
    return segments


def score_position(item, segment, query):
    """Fetch explicit IDs when either the gold or teacher mode is outside the returned top 20."""
    prompt = item["prompt"]
    gold, mode = item["gold"], item["ids"][0]

    def scores(extra=None):
        response = query(prompt, extra)
        choice, = response["choices"]
        usage = response["usage"]
        if (usage["prompt_tokens"] != len(prompt) or usage["completion_tokens"] != 1
                or choice["finish_reason"] != "length"):
            raise ValueError("native completion did not score the requested prefix")
        alternatives, = choice["logprobs"]["top_logprobs"]
        values = {int(k.removeprefix("token_id:")): v for k, v in alternatives.items()}
        if (len(values) != len(alternatives) or not all(map(_id, values))
                or not all(map(_lp, values.values())) or (extra is None and not 20 <= len(values) <= 21)):
            raise ValueError("invalid native token likelihoods")
        return values

    values = scores()
    predicted = max(values, key=values.get)
    if gold not in values or mode not in values:
        extra = scores(list(dict.fromkeys([gold, mode, predicted])))
        if (not {gold, mode, predicted} <= extra.keys() or abs(extra[predicted] - values[predicted]) > .01):
            raise ValueError("explicit-ID replay changed the target distribution or omitted a requested token")
        for token, lp in extra.items():
            values.setdefault(token, lp)
    return dict(row=item["row"], domain=item["domain"], offset=item["offset"], tokens=len(prompt),
                segment=segment, skipped_opener=segment == "direct_answer" and item["offset"] == 0,
                top1=predicted == mode, near_tie=abs(item["lps"][0] - item["lps"][1]) < .05,
                top_logprob_error=abs(values[mode] - item["lps"][0]),
                native_nll=-values[gold], teacher_nll=-item["gold_lp"])


def summarize(rows):
    def metrics(group):
        return dict(count=len(group), **{k: statistics.mean(x[k] for x in group)
                                        for k in ("top1", "native_nll", "teacher_nll", "top_logprob_error")})

    def grouped(key):
        return {str(k): metrics([r for r in rows if r[key] == k]) for k in sorted({r[key] for r in rows})}

    return dict(overall=metrics(rows), by_offset=grouped("offset"), by_domain=grouped("domain"),
                by_segment=grouped("segment"), by_skipped_opener=grouped("skipped_opener"))


def run(reference, sha256, key_file, port, output):
    raw = reference.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("verification reference changed")
    data = json.loads(raw)
    segments = validate_reference(data)
    if len(segments) != 48 or sorted(Counter(x["domain"] for x in data["records"]).values()) != [36] * 4:
        raise ValueError("expected 48 verification prompts across four balanced domains")
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key_file.read_text().strip()}

    def request(path, body=None):
        client = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
        try:
            client.request("POST" if body else "GET", path, json.dumps(body) if body else None, headers)
            response = client.getresponse()
            if response.status != 200:
                raise RuntimeError(f"native likelihood request failed: {response.status}")
            return json.loads(response.read())
        finally:
            client.close()

    model, = request("/v1/models")["data"]
    if model["id"] != "NemoChonk-Flash-422B-A24B-Preview":
        raise ValueError("expected the full Flash text core")
    results = []
    with output.with_suffix(".jsonl").open("x") as stream:
        for item in data["records"]:
            def query(prompt, extra, *, key=(item["row"], item["offset"])):
                body = dict(model=model["id"], prompt=prompt, max_tokens=1, ignore_eos=True,
                            cache_salt=f"teacher-{key[0]}-{key[1]}", logprobs=20,
                            return_tokens_as_token_ids=True, seed=1220)
                if extra is not None:
                    body["logprob_token_ids"] = extra
                return request("/v1/completions", body)

            result = score_position(item, segments[item["row"]], query)
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            stream.flush()
            results.append(result)
    report = dict(model=model["id"], source=data["source"], reference_sha256=sha256, **summarize(results))
    with output.with_suffix(".json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(report["overall"], report["by_skipped_opener"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--key-file", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    run(args.reference, args.sha256, args.key_file, args.port, args.output)
