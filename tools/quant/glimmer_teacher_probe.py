#!/usr/bin/env python3
"""Top-k next-token log-probabilities of a Glimmer checkpoint on the KL panel, with vLLM.

The windows are built exactly as tools/quant/glimmer_gate.py builds them (same panel, tokenizer,
windows per domain and length), so positions line up with the MLX runs on the Mac.

    python glimmer_teacher_probe.py MODEL_DIR PANEL.jsonl OUT.npz --windows 4 --length 4096 --topk 20

A glimmer_affine_export.py checkpoint (quant_method mlx_affine) is detected from its config.json.
"""
import argparse
import json
import time

import numpy as np

BOS = 200000


def panel_ids(path, tokenizer_file, per_domain, length):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_file))
    texts = {}
    with open(path, encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            row = json.loads(line)
            texts.setdefault(row["domain"], []).append(row["text"])
    ids, domains = [], []
    for domain, items in texts.items():
        stream = []
        for text in items:
            stream += tok.encode(text, add_special_tokens=False).ids
            if len(stream) >= per_domain * (length - 1):
                break
        if len(stream) < per_domain * (length - 1):
            raise ValueError(f"{domain}: only {len(stream)} tokens")
        for w in range(per_domain):
            ids.append([BOS] + stream[w * (length - 1):(w + 1) * (length - 1)])
            domains.append(domain)
    return np.array(ids, dtype=np.int32), domains


def sglang_probe(args, ids, domains):
    import sglang as sgl
    engine = sgl.Engine(model_path=args.model, context_length=args.length + 8, mem_fraction_static=0.85,
                        disable_radix_cache=True, quantization=args.quantization)
    started = time.time()
    n, L, k = len(ids), ids.shape[1], args.topk
    top_ids = np.zeros((n, L - 1, k), dtype=np.int32)
    top_lp = np.full((n, L - 1, k), -np.inf, dtype=np.float32)
    outs = engine.generate(input_ids=[row.tolist() for row in ids], sampling_params={"max_new_tokens": 1},
                           return_logprob=True, logprob_start_len=0, top_logprobs_num=k)
    for i, o in enumerate(outs):
        # input_top_logprobs[j] scores token j given tokens < j; entry 0 is empty (the BOS).
        rows = o["meta_info"]["input_top_logprobs"][1:]
        for j, best in enumerate(rows[:L - 1]):
            best = sorted(best, key=lambda x: -x[0])[:k]
            top_ids[i, j, :len(best)] = [int(t) for _, t, *_ in best]
            top_lp[i, j, :len(best)] = [float(lp) for lp, *_ in best]
    engine.shutdown()
    np.savez_compressed(args.out, ids=ids, top_ids=top_ids, top_lp=top_lp, domains=np.array(domains))
    print(json.dumps({"model": args.model, "engine": "sglang", "windows": n, "positions": int(n * (L - 1)),
                      "seconds": round(time.time() - started, 1)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("panel")
    ap.add_argument("out")
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--engine", choices=("vllm", "sglang"), default="vllm")
    args = ap.parse_args()
    from pathlib import Path
    ids, domains = panel_ids(args.panel, Path(args.model) / "tokenizer.json", args.windows, args.length)
    if args.engine == "sglang":
        return sglang_probe(args, ids, domains)
    quant = json.loads((Path(args.model) / "config.json").read_text()).get("quantization_config", {})
    if quant.get("quant_method") == "mlx_affine":
        # glimmer_affine_export.py checkpoint: the method is registered in this process, so the engine runs here too.
        import os
        import sys
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from myron.quant.vllm_mlx_affine import register
        register()
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, max_model_len=args.length + 8, gpu_memory_utilization=0.9,
              enable_prefix_caching=False, quantization=args.quantization, limit_mm_per_prompt={"image": 0})
    sp = SamplingParams(max_tokens=1, prompt_logprobs=args.topk, temperature=1.0)
    started = time.time()
    outs = llm.generate([{"prompt_token_ids": row.tolist()} for row in ids], sp)
    n, L, k = len(ids), ids.shape[1], args.topk
    top_ids = np.zeros((n, L - 1, k), dtype=np.int32)
    top_lp = np.full((n, L - 1, k), -np.inf, dtype=np.float32)
    for i, o in enumerate(outs):
        # prompt_logprobs[j] scores token j given tokens < j; position j-1 predicts token j.
        for j, lp in enumerate(o.prompt_logprobs[1:]):
            best = sorted(lp.items(), key=lambda kv: -kv[1].logprob)[:k]
            top_ids[i, j, :len(best)] = [t for t, _ in best]
            top_lp[i, j, :len(best)] = [v.logprob for _, v in best]
    np.savez_compressed(args.out, ids=ids, top_ids=top_ids, top_lp=top_lp, domains=np.array(domains))
    print(json.dumps({"model": args.model, "windows": n, "positions": int(n * (L - 1)),
                      "seconds": round(time.time() - started, 1)}))


if __name__ == "__main__":
    main()
