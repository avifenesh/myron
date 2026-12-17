from __future__ import annotations

import json
import os
import struct
import time
from typing import Dict, List, Tuple


def inspect_dsv41_checkpoint(ckpt_dir: str) -> Dict:
    """Fast header-only audit of a DeepSeek-V4.1-Flash-1214 directory (reads 0 tensor payload bytes)."""
    idx_path = os.path.join(ckpt_dir, "model.safetensors.index.json")
    cfg_path = os.path.join(ckpt_dir, "config.json")
    if not os.path.exists(idx_path) or not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Missing config.json or model.safetensors.index.json in {ckpt_dir}")

    cfg = json.load(open(cfg_path))
    idx = json.load(open(idx_path))
    wmap: Dict[str, str] = idx["weight_map"]
    shards = sorted(set(wmap.values()))
    present_shards = [s for s in shards if os.path.exists(os.path.join(ckpt_dir, s))]

    routed_keys = [k for k in wmap if ".ffn.experts." in k and k.startswith("layers.")]
    engram_keys = [k for k in wmap if "engram" in k.lower() or wmap[k] in ("model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors")]

    # Inspect special decision tokens for RTAQ (</think> and parallel tool-call markers)
    decision_tokens: Dict[str, int] = {}
    tok_cfg_path = os.path.join(ckpt_dir, "tokenizer.json")
    if os.path.exists(tok_cfg_path):
        tok_data = json.load(open(tok_cfg_path))
        for tok_entry in tok_data.get("added_tokens", []):
            content = tok_entry.get("content", "")
            if "place" not in content.lower() and any(tag in content.lower() for tag in ("think", "tool", "call", "sentence", "dsml", "action", "answer")):
                decision_tokens[content] = tok_entry.get("id")

    return {
        "model_type": cfg.get("model_type"),
        "quantization_config": cfg.get("quantization_config"),
        "total_keys": len(wmap),
        "routed_expert_keys": len(routed_keys),
        "engram_keys": len(engram_keys),
        "total_shards": len(shards),
        "present_shards": len(present_shards),
        "total_bytes_indexed": idx.get("metadata", {}).get("total_size"),
        "decision_tokens": decision_tokens,
    }


def probe_dsv41_layer_exl3_eps(
    ckpt_dir: str,
    layer: int = 0,
    sample_experts: Tuple[int, ...] = (0, 1, 2, 3),
    ks: Tuple[float, ...] = (2.0, 2.5, 3.0, 4.0, 5.0),
    work_dir: str = "",
) -> Dict:
    """Real GPU empirical probe: dequantizes actual DeepSeek-V4.1-Flash-1214 MXFP4 routed experts,
    encodes them with ExLlamaV3 across K, and measures true relative output MSE eps(K) and encode sec/expert."""
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from exllamav3.modules.quant.exl3 import LinearEXL3
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3, quantize_exl3_batch

    import tempfile
    work_dir = work_dir or os.path.join(tempfile.gettempdir(), "drinkme_probe")
    os.makedirs(work_dir, exist_ok=True)
    fp4_lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32, device="cuda")

    def mxfp4_deq(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        b = w.to("cuda").view(torch.uint8)
        vals = torch.stack([fp4_lut[(b & 15).long()], fp4_lut[(b >> 4).long()]], -1).flatten(-2)
        sc = (s.to("cuda").view(torch.uint8).int() << 23).view(torch.float32)
        return vals * sc.repeat_interleave(32, -1)

    wmap = json.load(open(os.path.join(ckpt_dir, "model.safetensors.index.json")))["weight_map"]
    torch.manual_seed(1214)
    # Synthetic representative pre-expert hidden states (2048 tokens x 5120 hidden) for rapid baseline eps(K) curve
    x_cal = torch.randn(2048, 5120, device="cuda", dtype=torch.float32) * 0.45
    x_eval = torch.randn(1024, 5120, device="cuda", dtype=torch.float32) * 0.45
    H_gu_mat = x_cal.t() @ x_cal

    eps_by_k: Dict[str, List[float]] = {str(k): [] for k in ks}
    sec_by_k: Dict[str, List[float]] = {str(k): [] for k in ks}

    for e in sample_experts:
        tensors = {}
        for proj in ("w1", "w2", "w3"):
            for suf in ("weight", "weight_scale_inv"):
                key = f"layers.{layer}.ffn.experts.{e}.{proj}.{suf}"
                if key not in wmap:
                    key_alt = f"layers.{layer}.ffn.experts.{e}.{proj}.scale"
                    key = key_alt if key_alt in wmap else key
                shard = os.path.join(ckpt_dir, wmap[key])
                with safe_open(shard, framework="pt", device="cpu") as sf:
                    tensors[(proj, suf)] = sf.get_tensor(key)

        w1 = mxfp4_deq(tensors[("w1", "weight")], tensors[("w1", "weight_scale_inv")])
        w3 = mxfp4_deq(tensors[("w3", "weight")], tensors[("w3", "weight_scale_inv")])
        w2 = mxfp4_deq(tensors[("w2", "weight")], tensors[("w2", "weight_scale_inv")])

        with torch.no_grad():
            g_cal = F.linear(x_cal, w1).clamp(max=10.0)
            u_cal = F.linear(x_cal, w3).clamp(-10.0, 10.0)
            h_cal = F.silu(g_cal) * u_cal
            H_d_mat = h_cal.t() @ h_cal

            g_ev = F.linear(x_eval.half(), w1.half()).float().clamp(max=10.0)
            u_ev = F.linear(x_eval.half(), w3.half()).float().clamp(-10.0, 10.0)
            y_ref = F.linear((F.silu(g_ev) * u_ev).half(), w2.half()).float()
            ref_norm = (y_ref ** 2).sum().item()

        for k_val in ks:
            t0 = time.perf_counter()
            h_gu_1 = {"H": H_gu_mat.clone(), "count": 2048, "finalized": False, "num_total": 2048 * 5120,
                      "inf_nan": torch.zeros(2, dtype=torch.long, device="cuda"), "device": torch.device("cuda"), "first_key": "w1"}
            h_gu_3 = {"H": H_gu_mat.clone(), "count": 2048, "finalized": False, "num_total": 2048 * 5120,
                      "inf_nan": torch.zeros(2, dtype=torch.long, device="cuda"), "device": torch.device("cuda"), "first_key": "w3"}
            h_d = {"H": H_d_mat.clone(), "count": 2048, "finalized": False, "num_total": 2048 * 2304,
                   "inf_nan": torch.zeros(2, dtype=torch.long, device="cuda"), "device": torch.device("cuda"), "first_key": "w2"}

            def qargs(seed_i: int) -> dict:
                return {"K": k_val, "seed": seed_i, "devices": [0], "device_ratios": None,
                        "apply_out_scales": None, "debug_dir": os.path.join(work_dir, "dbg"), "mul1": True}

            (_, t1), (_, t3) = quantize_exl3_batch([w1.t().contiguous(), w3.t().contiguous()], [h_gu_1, h_gu_3], [qargs(1), qargs(2)])
            _, _, t2 = quantize_exl3(w2.t().contiguous(), h_d, qargs(3), return_weight_q=False)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0

            def recon(td: dict, inf: int, outf: int) -> torch.Tensor:
                lin = LinearEXL3(None, inf, outf, suh=td["suh"], svh=td["svh"], trellis=td["trellis"], mcg=td.get("mcg"), mul1=td.get("mul1"))
                return lin.get_weight_tensor().t()

            rw1 = recon(t1, 5120, 2304)
            rw3 = recon(t3, 5120, 2304)
            rw2 = recon(t2, 2304, 5120)
            with torch.no_grad():
                gq = F.linear(x_eval.half(), rw1).float().clamp(max=10.0)
                uq = F.linear(x_eval.half(), rw3).float().clamp(-10.0, 10.0)
                yq = F.linear((F.silu(gq) * uq).half(), rw2).float()
                rel_mse = ((yq - y_ref) ** 2).sum().item() / max(ref_norm, 1e-12)

            eps_by_k[str(k_val)].append(rel_mse)
            sec_by_k[str(k_val)].append(dt)

    return {
        "layer": layer,
        "experts_sampled": list(sample_experts),
        "mean_eps": {k: sum(v) / len(v) for k, v in eps_by_k.items()},
        "mean_encode_sec_per_expert": {k: sum(v) / len(v) for k, v in sec_by_k.items()},
    }
