"""Run inside a vLLM environment: prompt log-probs for fixed token windows.

Usage: python vllm_worker.py MODEL WINDOWS.json OUT.npz TOPK [MAX_NUM_SEQS]
Writes, per scored position, the log-prob of the actual next token and the top-K ids and
log-probs, plus one greedy sample. Imports nothing from Myron, so it runs under vLLM's pins.
"""
import json
import sys

import numpy as np


def main():
    model, windows_path, out_path, k = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    # A different batch size changes kernel tiling; the noise-floor run uses it to measure how far
    # the same BF16 model drifts from itself.
    extra = {"max_num_seqs": int(sys.argv[5])} if len(sys.argv) > 5 else {}
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    windows = json.load(open(windows_path))
    length = len(windows[0])
    llm = LLM(model=model, max_model_len=length + 32, gpu_memory_utilization=0.85, max_logprobs=k,
              enforce_eager=False, seed=0, **extra)
    params = SamplingParams(max_tokens=1, prompt_logprobs=k, temperature=0.0)
    outs = llm.generate([TokensPrompt(prompt_token_ids=w) for w in windows], params)
    actual, top_ids, top_lp = [], [], []
    for w, o in zip(windows, outs):
        for pos in range(1, length):
            entry = o.prompt_logprobs[pos]
            tok = w[pos]
            actual.append(entry[tok].logprob)
            ranked = sorted(entry.items(), key=lambda kv: kv[1].rank if kv[1].rank is not None else 1 << 30)
            ranked = [kv for kv in ranked if kv[1].rank is not None][:k]
            ids = [t for t, _ in ranked] + [-1] * (k - len(ranked))
            lps = [v.logprob for _, v in ranked] + [-np.inf] * (k - len(ranked))
            top_ids.append(ids)
            top_lp.append(lps)
    gen = llm.generate(["The capital of France is"], SamplingParams(max_tokens=24, temperature=0.0))
    np.savez_compressed(out_path, actual=np.array(actual, np.float32), top_ids=np.array(top_ids, np.int64),
                        top_lp=np.array(top_lp, np.float32), sample=np.array(gen[0].outputs[0].text))
    import vllm
    print(json.dumps({"vllm": vllm.__version__, "positions": len(actual)}))


if __name__ == "__main__":
    main()
