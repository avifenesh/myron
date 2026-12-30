"""Quality gate: compare an export with its BF16 source inside the serving engine."""

import json
from pathlib import Path
import re
import subprocess

import numpy as np

WORKER = Path(__file__).with_name("vllm_worker.py")


def vllm_scores(python, model, windows, out_npz, topk=20, max_num_seqs=None):
    """Prompt log-probs from vLLM, run with `python` (a vLLM environment) in its own process.

    Every call scores `model`: `out_npz` is where the worker writes, not a cache. The key `vllm` holds the version
    that scored."""
    out_npz = Path(out_npz)
    out_npz.unlink(missing_ok=True)
    wfile = out_npz.with_suffix(".windows.json")
    wfile.write_text(json.dumps(windows))
    extra = [str(max_num_seqs)] if max_num_seqs else []
    proc = subprocess.run([str(python), str(WORKER), str(model), str(wfile), str(out_npz), str(topk), *extra],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"vLLM scoring failed for {model}:\n{(proc.stdout + proc.stderr)[-4000:]}")
    # The worker prints its report last. It can follow a line that vLLM or one of its processes left unfinished.
    reported = [json.loads(found) for found in re.findall(r'\{"vllm": [^{}]*\}', proc.stdout)]
    with np.load(out_npz, allow_pickle=False) as scores:
        return dict(scores, vllm=reported[-1]["vllm"] if reported else None)


def compare(base, quant):
    """Perplexity, top-1 agreement, top-k overlap and the change in the actual token's log-prob."""
    if base["actual"].shape != quant["actual"].shape:
        raise ValueError("Base and quantized runs scored different positions")
    if base.get("vllm") != quant.get("vllm"):
        raise ValueError(f"Base and quantized runs used vLLM {base.get('vllm')} and {quant.get('vllm')}")
    k = base["top_ids"].shape[1]
    top1 = float((base["top_ids"][:, 0] == quant["top_ids"][:, 0]).mean())
    overlap = np.mean([len(set(a) & set(b) - {-1}) / k for a, b in zip(base["top_ids"], quant["top_ids"])])
    delta = np.abs(quant["actual"] - base["actual"])
    flips = base["top_ids"][:, 0] != quant["top_ids"][:, 0]
    # A top-1 flip where the base model's two best tokens were nearly tied is noise-like; a flip
    # with a wide base margin is a real change of prediction.
    margin = base["top_lp"][:, 0] - base["top_lp"][:, 1]
    near_tie = margin < 0.1
    return dict(note="vLLM prompt log-probs on the same token windows for both models; top-k is vLLM's top-k",
                positions=int(base["actual"].size),
                ppl_base=float(np.exp(-base["actual"].mean())), ppl_quant=float(np.exp(-quant["actual"].mean())),
                top1_agreement_pct=100 * top1, topk=k, topk_overlap_pct=100 * float(overlap),
                mean_abs_delta_logprob=float(delta.mean()),
                p99_abs_delta_logprob=float(np.quantile(delta, 0.99)),
                p999_abs_delta_logprob=float(np.quantile(delta, 0.999)),
                max_abs_delta_logprob=float(delta.max()),
                near_tie_positions_pct=100 * float(near_tie.mean()),
                flips_at_near_ties_pct=100 * float((flips & near_tie).sum() / max(1, flips.sum())),
                flips_with_margin_over_1_pct=100 * float((flips & (margin > 1.0)).mean()),
                sample=str(quant["sample"]))
