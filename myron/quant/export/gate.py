"""Quality gate: compare an export with its BF16 source inside the serving engine."""

import json
from pathlib import Path
import subprocess

import numpy as np

WORKER = Path(__file__).with_name("vllm_worker.py")


def vllm_scores(python, model, windows, out_npz, topk=20):
    """Prompt log-probs from vLLM, run with `python` (a vLLM environment) in its own process."""
    out_npz = Path(out_npz)
    if not out_npz.exists():
        wfile = out_npz.with_suffix(".windows.json")
        wfile.write_text(json.dumps(windows))
        proc = subprocess.run([str(python), str(WORKER), str(model), str(wfile), str(out_npz), str(topk)],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"vLLM scoring failed for {model}:\n{(proc.stdout + proc.stderr)[-4000:]}")
    return dict(np.load(out_npz, allow_pickle=False))


def compare(base, quant):
    """Perplexity, top-1 agreement, top-k overlap and the change in the actual token's log-prob."""
    if base["actual"].shape != quant["actual"].shape:
        raise ValueError("Base and quantized runs scored different positions")
    k = base["top_ids"].shape[1]
    top1 = float((base["top_ids"][:, 0] == quant["top_ids"][:, 0]).mean())
    overlap = np.mean([len(set(a) & set(b) - {-1}) / k for a, b in zip(base["top_ids"], quant["top_ids"])])
    delta = quant["actual"] - base["actual"]
    return dict(note="vLLM prompt log-probs on the same token windows for both models; top-k is vLLM's top-k",
                positions=int(base["actual"].size),
                ppl_base=float(np.exp(-base["actual"].mean())), ppl_quant=float(np.exp(-quant["actual"].mean())),
                top1_agreement_pct=100 * top1, topk=k, topk_overlap_pct=100 * float(overlap),
                mean_abs_delta_logprob=float(np.abs(delta).mean()),
                sample=str(quant["sample"]))
