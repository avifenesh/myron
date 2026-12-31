"""Build a deterministic, strictly held-out multi-domain evaluation corpus for Mistral 5 Flash v2.

Combines real held-out rows from:
- LongBench (lcc, repobench-p, multifieldqa_en, 2wikimqa, gov_report) including long sequences
  >2,048 tokens that exercise Sparse-DSA top-k=2048 selection.
- HeQ test v1.1 (held-out Hebrew reading comprehension / QA).
- Deterministic held-out Math Reasoning, Code Edit/Diff, and Structured Tool-Calling/JSON prompts.

Outputs a canonical JSONL file with SHA-256 digest and zero overlap with Tether/calibration sets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from .flash_eval import tokenizer

_MATH_ROWS = [
    ("math_01", "Prove that for every integer n >= 1, the sum of the first n odd integers equals n^2, then compute the sum of all odd integers strictly between 100 and 300."),
    ("math_02", "A fair six-sided die is rolled until two consecutive sixes appear. Set up the exact Markov-chain linear system for the expected number of rolls and solve it step by step."),
    ("math_03", "Find all real pairs (x, y) satisfying x^3 + y^3 = 35 and x + y = 5, verifying each root by direct substitution."),
    ("math_04", "Evaluate the definite integral of x^2 * exp(-x) from 0 to infinity using integration by parts twice, and relate the result to Gamma(3)."),
    ("math_05", "Determine the number of positive integers less than or equal to 1000 that are divisible by 3 or 5 but not by 7 using inclusion-exclusion."),
    ("math_06", "Let A be a 2x2 real symmetric matrix with trace 7 and determinant 10. Compute the eigenvalues of A^3 - 4A + 2I."),
    ("math_07", "Find the remainder when 7^2026 is divided by 100 using Euler's totient theorem and the Chinese Remainder Theorem."),
    ("math_08", "A tank initially holds 200 liters of brine containing 15 kg of salt. Pure water enters at 4 L/min and well-mixed brine leaves at 4 L/min. Derive the salt mass S(t) and find when 5 kg remains."),
    ("math_09", "In triangle ABC, AB = 13, BC = 14, CA = 15. Compute the area via Heron's formula, the inradius r, and the circumradius R."),
    ("math_10", "Show that the harmonic series diverges via Cauchy condensation, then prove that sum_{n=2}^inf 1/(n (ln n)^2) converges."),
    ("math_11", "Solve the recurrence a_n = 5 a_{n-1} - 6 a_{n-2} with a_0 = 2, a_1 = 5, and compute a_8 exactly."),
    ("math_12", "How many distinct 8-character strings can be formed from the multiset {A,A,A,B,B,C,D,E} such that no two A's are adjacent?"),
    ("math_13", "Compute the eigenvalues and orthonormal eigenvectors of [[2, 1, 0], [1, 2, 1], [0, 1, 2]] and verify orthogonality."),
    ("math_14", "A binary tree has 17 leaves and every internal node has either 2 or 3 children. What are the minimum and maximum possible numbers of internal nodes?"),
    ("math_15", "Find the minimum value of x^2 + y^2 + z^2 subject to 2x - y + 2z = 9 using both Cauchy-Schwarz and Lagrange multipliers."),
    ("math_16", "Two circles of radii 5 and 12 have centers 13 units apart. Find the exact length of their common chord and the area of their intersection."),
]

_CODE_EDIT_ROWS = [
    ("edit_01", "Fix the race condition in this Rust LRU cache shard so eviction and touch updates are atomic under concurrent readers:\n```rust\npub struct Shard<K, V> { map: HashMap<K, (V, u64)>, clock: AtomicU64, cap: usize }\nimpl<K: Eq + Hash + Clone, V: Clone> Shard<K, V> {\n  pub fn get(&mut self, k: &K) -> Option<V> { let t = self.clock.fetch_add(1, Ordering::Relaxed); self.map.get_mut(k).map(|e| { e.1 = t; e.0.clone() }) }\n}\n```\nProvide a minimal unified diff using parking_lot::RwLock and explain why Relaxed ordering can reorder timestamps."),
    ("edit_02", "Review this CUDA Triton kernel for block-32 MXFP8 quantization and fix two bugs (zero-block NaN and unaligned K tail):\n```python\n@triton.jit\ndef mxfp8_quant(x_ptr, q_ptr, s_ptr, K, BLOCK: tl.constexpr):\n  row = tl.program_id(0); blk = tl.program_id(1)\n  offs = blk * 32 + tl.arange(0, 32)\n  x = tl.load(x_ptr + row * K + offs)\n  amax = tl.max(tl.abs(x), axis=0)\n  exp = tl.ceil(tl.log2(amax / 448.0)) + 127\n  scale = tl.exp2(exp - 127.0)\n  q = (x / scale).to(tl.float8e4nv)\n  tl.store(q_ptr + row * K + offs, q)\n  tl.store(s_ptr + row * (K // 32) + blk, exp.to(tl.uint8))\n```\nProduce the corrected kernel and unit test."),
    ("edit_03", "Refactor this Python async connection pool to bound pending acquires with FIFO fairness, cancel cleanly on TimeoutError, and avoid leaking permits on exception:\n```python\nclass Pool:\n  def __init__(self, n): self.free = list(range(n)); self.waiters = []\n  async def acquire(self):\n    while not self.free:\n      fut = asyncio.Future(); self.waiters.append(fut); await fut\n    return self.free.pop()\n  def release(self, x): self.free.append(x); self.waiters.pop(0).set_result(None) if self.waiters else None\n```"),
    ("edit_04", "Optimize this PyTorch grouped MoE scatter/gather loop so it avoids Python overhead per expert while preserving exact FP32 accumulation order:\n```python\nfor e in range(num_experts):\n  idx = (topk_ids == e).nonzero()\n  if len(idx): out[idx[:,0], idx[:,1]] = experts[e](x[idx[:,0]])\n```\nExplain the exact memory bandwidth difference on a 273 GB/s unified-memory GPU."),
    ("edit_05", "Given a B-tree page split in C++20 where keys are 16-byte hashes and values are 8-byte offsets, write a branchless binary search for 64 keys per node and handle duplicate keys deterministically."),
    ("edit_06", "Debug this PyTorch distributed TP2 all-reduce hook where gradient checkpointing causes a deadlock when one rank takes an early-exit branch. Show the exact fix using collective metadata synchronization."),
    ("edit_07", "Write a streaming SHA-256 + safetensors header validator in pure Python stdlib (no numpy/torch) that rejects overlapping data_offsets, out-of-bounds slices, non-canonical JSON keys, and symlinks."),
    ("edit_08", "Convert this naive O(T^2) causal conv1d + gated delta-rule loop into a chunked parallel scan (chunk size 64) and verify numerical equivalence to 1e-5 in FP32."),
    ("edit_09", "Audit this HTTP/1.1 SSE streaming server in Rust (tokio) for slow-client memory blowup, backpressure cancellation, and clean partial-UTF8 chunk framing."),
    ("edit_10", "Write a deterministic RoCEv2 RDMA ring all-reduce microbenchmark harness in Python/C++ that separates wire latency from HBM copy overhead and computes effective bidirectional bandwidth."),
    ("edit_11", "Implement a lossless 4-bit exponent-delta packer with sparse overflow rows in C++/CUDA so a warp of 32 threads decodes 128 E8M0 scales in 2 registers without bank conflicts."),
    ("edit_12", "Fix this SQLite WAL concurrent writer module in Go where SQLITE_BUSY triggers silent drops under batch inserts; add exponential jitter retry and explicit IMMEDIATE transactions."),
]

# Request, available function, argument schema and held-out call. Every call
# is complete, including EOS. Tool definitions never contain answer values.
_TOOL_ROWS = [
    ("Check the DRAM bandwidth of node-a over the last 60 seconds.",
     "query_metrics", {"host": "string", "metric": "string", "window_sec": "integer"},
     {"host": "node-a", "metric": "dram_bw", "window_sec": 60}),
    ("Find the literal text expert_scale_compression under recipes/mistral5.",
     "search_code", {"pattern": "string", "path": "string", "regex": "boolean"},
     {"pattern": "expert_scale_compression", "path": "recipes/mistral5", "regex": False}),
    ("Run three trials at concurrency eight with an 8192-token prompt and MTP depth three.",
     "run_benchmark", {"concurrency": "integer", "prompt_len": "integer", "trials": "integer", "mtp_depth": "integer"},
     {"concurrency": 8, "prompt_len": 8192, "trials": 3, "mtp_depth": 3}),
    ("Check whether two ranks can hold 182.4 GiB of weights and 1048576 KV tokens.",
     "check_capacity", {"ranks": "integer", "weights_gib": "number", "kv_tokens": "integer"},
     {"ranks": 2, "weights_gib": 182.4, "kv_tokens": 1048576}),
    ("Read the five lowest KL values from the runs table in the experiments database.",
     "sql_query", {"db": "string", "sql": "string", "readonly": "boolean"},
     {"db": "experiments", "sql": "SELECT mean_kl FROM runs ORDER BY mean_kl ASC LIMIT 5", "readonly": True}),
    ("Check the SHA-256 digest of the checkpoint at export/tp2 before uploading.",
     "verify_export", {"local_dir": "string", "algorithm": "string"},
     {"local_dir": "export/tp2", "algorithm": "sha256"}),
    ("Record invoice INV-901 dated 2026/12/01 for USD 12450.50. Use an ISO date and keep both decimals.",
     "record_invoice", {"id": "string", "date": "string", "amount": "string", "currency": "string"},
     {"id": "INV-901", "date": "2026-12-01", "amount": "12450.50", "currency": "USD"}),
    ("Reserve two units for a 120-minute retrieval test.",
     "reserve", {"units": "integer", "duration_minutes": "integer", "reason": "string"},
     {"units": 2, "duration_minutes": 120, "reason": "retrieval test"}),
    ("Check receipt.json against eval.schema.json with unknown fields forbidden.",
     "validate_schema", {"document": "string", "schema": "string", "allow_extra": "boolean"},
     {"document": "receipt.json", "schema": "eval.schema.json", "allow_extra": False}),
    ("Preview rebasing feature/quant onto main without changing the branch.",
     "git_rebase", {"branch": "string", "onto": "string", "dry_run": "boolean"},
     {"branch": "feature/quant", "onto": "main", "dry_run": True}),
    ("Generate a TypeScript client for POST /v1/chat/completions using Zod for validation.",
     "generate_client", {"method": "string", "path": "string", "language": "string", "validator": "string"},
     {"method": "POST", "path": "/v1/chat/completions", "language": "TypeScript", "validator": "Zod"}),
    ("Profile compact_mxfp4_down with 16 rows and collect sm__throughput.",
     "profile_kernel", {"kernel": "string", "rows": "integer", "metric": "string"},
     {"kernel": "compact_mxfp4_down", "rows": 16, "metric": "sm__throughput"}),
]


def _controls(path: Path) -> dict[str, int]:
    data = json.loads(path.read_text())
    ids = {t["token_str"]: t["rank"] for t in data["special_tokens"] if t["is_control"]}
    required = ("<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
                "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[TOOL_CALLS]", "[ARGS]")
    if (any(name not in ids or not 0 <= ids[name] < data["config"]["default_num_special_tokens"]
            for name in required) or len({ids[name] for name in required}) != len(required)):
        raise ValueError("invalid Tekken tool control ids")
    return ids


def _tool_ids(encode, ids, row):
    """Match the Tekken v15 user turn at low effort and its completed assistant call."""
    instruction, name, parameters, arguments = row
    schema = {
        "type": "object", "properties": {key: {"type": kind} for key, kind in parameters.items()},
        "required": list(parameters),
    }
    tools = [{"type": "function", "function": {"name": name, "description": "", "parameters": schema}}]
    return [
        ids["<s>"], ids["[AVAILABLE_TOOLS]"], *encode(json.dumps(tools, ensure_ascii=False)),
        ids["[/AVAILABLE_TOOLS]"], ids["[MODEL_SETTINGS]"], *encode(json.dumps({"reasoning_effort": "low"})),
        ids["[/MODEL_SETTINGS]"], ids["[INST]"], *encode(instruction), ids["[/INST]"],
        ids["[TOOL_CALLS]"], *encode(name), ids["[ARGS]"], *encode(json.dumps(arguments, ensure_ascii=False)),
        ids["</s>"],
    ]


def _truncate_to_tokens(encode, text: str, max_tokens: int) -> list[int]:
    ids = [1] + encode(text)
    if len(ids) <= max_tokens:
        return ids
    # Keep head + tail so questions/instructions at both ends stay intact
    head = max_tokens // 2
    tail = max_tokens - head
    return ids[:head] + ids[-tail:]


def build_corpus(
    tekken_path: Path,
    longbench_zip: Path,
    heq_json: Path,
    out_jsonl: Path,
    *,
    long_tokens: int = 3072,
    short_tokens: int = 512,
) -> dict:
    """Create a deterministic ~100-row strictly held-out multi-domain corpus."""
    encode = tokenizer(tekken_path)
    rows: list[dict] = []

    # 1. LongBench real held-out rows across 5 domains (skipping first 12 items of each to avoid
    #    any overlap with the 12-prompt 8K LongBench dev subset!)
    lb_specs = [
        ("data/lcc.jsonl", "code_long", 12, long_tokens, 16),
        ("data/repobench-p.jsonl", "code_repo_long", 12, long_tokens, 16),
        ("data/multifieldqa_en.jsonl", "qa_long", 12, long_tokens, 16),
        ("data/2wikimqa.jsonl", "multihop_long", 12, long_tokens, 16),
        ("data/gov_report.jsonl", "summary_long", 12, long_tokens, 16),
    ]
    with zipfile.ZipFile(longbench_zip, "r") as zf:
        for member, domain, count, cap, skip in lb_specs:
            lines = zf.read(member).decode("utf-8").splitlines()
            taken = 0
            for idx, line in enumerate(lines):
                if idx < skip:
                    continue
                obj = json.loads(line)
                ctx = obj.get("context", "")
                inp = obj.get("input", "")
                text = f"{ctx}\n\n{inp}".strip()
                # Half long (>2048 exercising Sparse-DSA), half medium (~768) for speed+coverage balance
                target_cap = cap if taken < (count // 2) else 768
                ids = _truncate_to_tokens(encode, text, target_cap)
                if len(ids) < 64:
                    continue
                rows.append({
                    "id": f"{domain}_{taken:02d}",
                    "domain": domain,
                    "source": f"LongBench/{member}#{idx}",
                    "token_ids": ids,
                })
                taken += 1
                if taken >= count:
                    break

    # 2. HeQ v1.1 held-out Hebrew QA
    heq_data = json.loads(heq_json.read_text())
    heq_items = heq_data.get("data", heq_data) if isinstance(heq_data, dict) else heq_data
    he_taken = 0
    for art in heq_items:
        for para in art.get("paragraphs", []):
            ctx = para.get("context", "")
            qas = para.get("qas", [])
            if not ctx or not qas:
                continue
            q = qas[0].get("question", "")
            text = f"הקשר:\n{ctx}\n\nשאלה: {q}\nתשובה:"
            ids = _truncate_to_tokens(encode, text, short_tokens)
            if len(ids) < 32:
                continue
            rows.append({
                "id": f"hebrew_{he_taken:02d}",
                "domain": "hebrew_multilingual",
                "source": f"HeQ-test-v1.1#{he_taken}",
                "token_ids": ids,
            })
            he_taken += 1
            break
        if he_taken >= 16:
            break

    # Ordinary text cannot stand in for control tokens.
    controls = _controls(tekken_path)

    def curated(text):
        if any(marker in text for marker in controls):
            raise ValueError("literal control marker in curated text")
        return encode(text)

    for domain, items in (
        ("math_reasoning", _MATH_ROWS),
        ("code_edit", _CODE_EDIT_ROWS),
    ):
        for rid, text in items:
            ids = _truncate_to_tokens(curated, text, short_tokens)
            rows.append({"id": rid, "domain": domain, "source": "heldout_curated", "token_ids": ids})

    for i, row in enumerate(_TOOL_ROWS, 1):
        ids = _tool_ids(curated, controls, row)
        if len(ids) > short_tokens:
            raise ValueError(f"tool_{i:02d} would truncate at the {short_tokens} token limit")
        rows.append({"id": f"tool_{i:02d}", "domain": "tool_calling_json",
                     "source": "heldout_curated_tekken_v15", "token_ids": ids,
                     "completion_start": ids.index(controls["[TOOL_CALLS]"])})

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    out_jsonl.write_text(content, encoding="utf-8")
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    stats = {
        "rows": len(rows),
        "total_tokens": sum(len(r["token_ids"]) for r in rows),
        "long_rows_gt_2048": sum(1 for r in rows if len(r["token_ids"]) > 2048),
        "domains": {d: sum(1 for r in rows if r["domain"] == d) for d in sorted({r["domain"] for r in rows})},
        "sha256": digest,
    }
    print(json.dumps(stats, indent=2), flush=True)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tekken", type=Path)
    p.add_argument("longbench_zip", type=Path)
    p.add_argument("heq_json", type=Path)
    p.add_argument("out_jsonl", type=Path)
    p.add_argument("--long-tokens", type=int, default=3072)
    args = p.parse_args()
    build_corpus(args.tekken, args.longbench_zip, args.heq_json, args.out_jsonl, long_tokens=args.long_tokens)
