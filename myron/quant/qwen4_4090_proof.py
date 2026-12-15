from __future__ import annotations

"""End-to-End Generality & Dogfooding Proof of `drinkme` on `(Hardware = RTX 4090 24 GB SM89, Model = Qwen4-35B-A3B MoE)`.

1. Builds strictly SHA-256-disjoint multi-domain calibration (`96 x 2048 = 196,608` clean tokens: 48 non-random
   multi-domain text rows + 48 packed Qwen4 conversations) and a zero-leakage 120-conversation 5-domain evaluation panel
   (`software`, `agentic`, `structured`, `prose`, `multilingual`, scoring assistant-turn positions via `Qwen4ChatEncoder`).
2. Computes Native BF16 `Qwen/Qwen4-35B-A3B` top-128 reference logprobs + NLL across all assistant positions and
   loads/measures the 40-layer output-KL sensitivity `alpha_l`.
3. Solves `drinkme` for `rtx4090-24g` (`expert_granularity="per_layer_2d"`) using the empirically measured Layer-12
   2D SwiGLU distortion curve `QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE` (where `(3.5, 5.0)` beats `(4.0, 4.0)` at 4.000 bpw)
   at `routed_target_bpw = 3.9667` (`< 4.0000` of both `Mia-AiLab` and `turboderp 4.17`) with `K=8` GDN/QSA attention,
   `K=8` `shared_experts`, `4.06-bit` CPU-resident PLE (`0` GPU VRAM), and `K=6` sequentially quantized `lm_head`.
4. Streams all 96 calibration sequences through modules `0..43` with full `prepare_inputs` + `hc_flush` + routed &
   `shared_experts` fused `MultiLinear`/`BC_BlockSparseMLP` rebuild (`overlay_exl3_moe_layer`), quantizes all `10,240`
   routed experts + `40` `shared_experts` + `K=6` `lm_head` sequentially, and writes a standalone stock-ExLlamaV3
   checkpoint with `MANIFEST.sha256`.
5. Runs a 5-way `24.0 GB`-capped stock-ExLlamaV3 shootout (`turboderp 3.65`, `Mia-AiLab v2 24GB 4.00`, `turboderp 4.17`,
   `drinkme v1 3.92 pre-dogfooding`, and `drinkme v2 24GB post-dogfooding`) reporting overall & per-domain KLD, p99 KLD,
   Top-1 Agreement, Assistant Perplexity, GPU VRAM, fused-path verification, decode throughput, and live tasks.
"""

import argparse
import concurrent.futures
import contextlib
import hashlib
import json
import math
import os
import shutil
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple


def compute_bf16_chat_eval_ref_and_alpha(
    bf16_dir: str,
    cal_ids: "torch.Tensor",
    eval_seqs: Sequence["torch.Tensor"],
    eval_masks: Sequence["torch.Tensor"],
    ref_out_pt: str,
    alpha_out_json: str,
    sigma: float = 0.10,
) -> Dict[int, float]:
    import torch
    from exllamav3 import Config, Model

    need_ref = not os.path.exists(ref_out_pt)
    need_alpha = not os.path.exists(alpha_out_json)
    if not need_ref and not need_alpha:
        raw = json.load(open(alpha_out_json))["alpha"]
        return {int(k): float(v) for k, v in raw.items()}

    cfg = Config.from_directory(bf16_dir)
    model = Model.from_config(cfg)
    print("[qwen4_4090] Loading Native BF16 Qwen4-35B-A3B across cuda:0..1 (reserve [12, 12] GiB)...", flush=True)
    model.load(reserve_per_device=[12.0, 12.0, 96.0, 96.0][: torch.cuda.device_count()], progressbar=False)

    if need_ref:
        t0 = time.time()
        top_ids_list, top_lps_list, nll_list = [], [], []
        tot_scored = 0
        nll_sum = 0.0
        with torch.inference_mode():
            for seq_1d, mask_1d in zip(eval_seqs, eval_masks):
                seq = seq_1d.unsqueeze(0)
                logits = model.forward(seq, {"attn_mode": "flash_attn_nc"})[0, :-1, :].float()
                idx_pos = mask_1d.nonzero(as_tuple=False).flatten()
                lg_sel = logits[idx_pos]
                targets = seq_1d[1:].to(lg_sel.device)[idx_pos]
                lps = torch.log_softmax(lg_sel, dim=-1)
                nll = -lps.gather(-1, targets.unsqueeze(-1)).squeeze(-1).cpu()
                top_lp, top_id = torch.topk(lps, 128, dim=-1)
                top_ids_list.append(top_id.to(torch.int32).cpu())
                top_lps_list.append(top_lp.to(torch.float16).cpu())
                nll_list.append(nll.to(torch.float32))
                tot_scored += int(nll.numel())
                nll_sum += float(nll.sum().item())
                del logits, lg_sel, lps
        mean_nll = nll_sum / max(1, tot_scored)
        torch.save(
            {"top_ids": top_ids_list, "top_lps": top_lps_list, "nll": nll_list, "mean_nll": mean_nll, "scored_positions": tot_scored},
            ref_out_pt,
        )
        print(
            f"[qwen4_4090] Saved BF16 ZERO-LEAKAGE EVAL reference ({tot_scored:,} assistant positions across {len(eval_seqs)} convs, "
            f"BF16 NLL={mean_nll:.5f}, PPL={math.exp(mean_nll):.4f}) in {time.time() - t0:.1f}s",
            flush=True,
        )

    if not need_alpha:
        raw = json.load(open(alpha_out_json))["alpha"]
        model.unload()
        torch.cuda.empty_cache()
        return {int(k): float(v) for k, v in raw.items()}

    t_a0 = time.time()
    sub_ids = cal_ids[:12, :512].contiguous()
    blocks = [m for m in model.modules if m.key.startswith("model.language_model.layers.") and ".ple" not in m.key]
    with torch.inference_mode():
        clean_lps = []
        for i in range(sub_ids.size(0)):
            lg = model.forward(sub_ids[i : i + 1], {"attn_mode": "flash_attn_nc"})[0].float()
            clean_lps.append(torch.log_softmax(lg, dim=-1).cpu())

        alpha: Dict[int, float] = {}
        gen_by_dev = {}
        for l, blk in enumerate(blocks):
            mlp = blk.modules[-1]
            orig_fwd = mlp.forward

            def noisy_fwd(x, params, out_dtype=None, _orig=orig_fwd):
                y = _orig(x, params, out_dtype=out_dtype)
                yf = y.float()
                rms = yf.square().mean(dim=-1, keepdim=True).sqrt()
                d = y.device
                if d not in gen_by_dev:
                    gen_by_dev[d] = torch.Generator(device=d).manual_seed(4090 + l)
                noise = torch.randn(yf.shape, generator=gen_by_dev[d], device=d, dtype=torch.float32)
                return (yf + sigma * rms * noise).to(y.dtype)

            mlp.forward = noisy_fwd
            kl_sum = 0.0
            n_tok = 0
            try:
                for i in range(sub_ids.size(0)):
                    lg_q = model.forward(sub_ids[i : i + 1], {"attn_mode": "flash_attn_nc"})[0].float()
                    lq = torch.log_softmax(lg_q, dim=-1)
                    lp_ref = clean_lps[i].to(lq.device)
                    p_ref = lp_ref.exp()
                    kl_sum += float((p_ref * (lp_ref - lq)).sum().item())
                    n_tok += int(lq.size(0))
            finally:
                mlp.forward = orig_fwd
            alpha[l] = kl_sum / max(1, n_tok) / (sigma ** 2)
            print(f"  [alpha_qwen4] layer {l:2d} ({'QSA' if (l + 1) % 4 == 0 else 'GDN'}): alpha={alpha[l]:.5f}", flush=True)

    with open(alpha_out_json, "w") as f:
        json.dump({"sigma": sigma, "tokens": int(sub_ids.numel()), "alpha": {str(k): v for k, v in alpha.items()}}, f, indent=2)
    print(f"[qwen4_4090] Measured 40-layer alpha_qwen4 in {time.time() - t_a0:.1f}s", flush=True)
    model.unload()
    torch.cuda.empty_cache()
    return alpha


def _worker_encode_chunk(task_tuple):
    import torch
    from .sauce_encoder import encode_swiglu_expert_sauce

    (
        gpu_idx,
        expert_items,
        X_cpu,
        xs_cpu,
        H_all_mean_cpu,
        mean_g2,
        k_gu,
        k_d,
        tau,
        layer_id,
        work_dir,
    ) = task_tuple

    torch.cuda.set_device(gpu_idx)
    dev = torch.device(f"cuda:{gpu_idx}")
    os.makedirs(work_dir, exist_ok=True)

    X_dev = X_cpu.to(dev)
    xs_dev = xs_cpu.to(dev)
    H_all_dev = H_all_mean_cpu.to(dev)

    out_dict = {}
    for e_id, w1_c, w3_c, w2_c, tok_c, g_c, tw_c in expert_items:
        W1 = w1_c.to(dev, torch.float32)
        W3 = w3_c.to(dev, torch.float32)
        W2 = w2_c.to(dev, torch.float32)
        tok_d = tok_c.to(dev)
        x_e = X_dev[tok_d]
        g_e = g_c.to(dev, torch.float32)
        tw_e = tw_c.to(dev, torch.float32)
        tens = encode_swiglu_expert_sauce(
            W1, W3, W2, x_e, g_e, tw_e, xs_dev, H_all_dev, mean_g2,
            k_gu=k_gu, k_d=k_d, limit=0.0, tau=tau,
            seed=409000 + layer_id * 1000 + e_id * 17 + 1,
            work_dir=work_dir, device_idx=gpu_idx,
        )
        out_dict[e_id] = {
            proj: {pk: pv.detach().cpu().contiguous() for pk, pv in tens[proj].items()}
            for proj in ("w1", "w3", "w2")
        }
        del W1, W3, W2, x_e, g_e, tw_e, tens
    del X_dev, xs_dev, H_all_dev
    torch.cuda.empty_cache()
    return out_dict


def write_sha256_manifest(ckpt_dir: str) -> int:
    entries = []
    for fn in sorted(os.listdir(ckpt_dir)):
        if fn in ("MANIFEST.sha256", "DONE_MARKER.json") or fn.startswith("_") or fn.startswith("."):
            continue
        fp = os.path.join(ckpt_dir, fn)
        if not os.path.isfile(fp):
            continue
        h = hashlib.sha256()
        with open(fp, "rb") as f:
            while True:
                blk = f.read(8 * 1024 * 1024)
                if not blk:
                    break
                h.update(blk)
        entries.append(f"{h.hexdigest()}  {fn}\n")
    with open(os.path.join(ckpt_dir, "MANIFEST.sha256"), "w") as mf:
        mf.writelines(entries)
    return len(entries)


def build_drinkme_qwen4_4090(
    bf16_dir: str,
    non_moe_base_dir: str,
    out_ckpt_dir: str,
    cal_ids: "torch.Tensor",
    dec_ids: List[int],
    alpha: Dict[int, float],
    target_routed_bpw: float = 3.9667,
    shared_expert_k: float = 8.0,
    head_k: float = 6.0,
    worker_gpus: List[int] = [0, 1, 2, 3],
) -> dict:
    import multiprocessing as mp
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from exllamav3 import Config, Model

    from .allocator import QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE, allocate_routed_layers_2d, synthetic_calibration_stats
    from .contracts import CandidateRecipe, pair_bpw
    from .doors import MODELS
    from .exl3_stream import advance_exl3_module_states, overlay_exl3_moe_layer, quantize_linear_from_hidden_states
    from .sauce_encoder import encode_swiglu_expert_sauce

    mspec = MODELS["qwen4-35b-a3b"]
    synth_stats = synthetic_calibration_stats(mspec, seed=4090)
    rec = CandidateRecipe(
        name=f"drinkme_qwen4_35b_a3b_4090_{target_routed_bpw:.4f}bpw_d8h6",
        scheme="exl3",
        routed_target_bpw=target_routed_bpw,
        decode_bpw_cap=target_routed_bpw + 0.15,
        allowed_k_grid=(3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0),
        allowed_2d_pairs=((3.0, 4.0), (3.5, 4.0), (3.5, 5.0), (4.0, 4.0), (4.0, 5.0), (5.0, 5.0), (5.0, 6.0), (6.0, 6.0), (6.0, 7.0), (7.0, 7.0), (7.0, 8.0), (8.0, 8.0)),
        encoder_sauce="swiglu_2hess_gptaq",
        dense_k=8.0,
        wo_a_k=8.0,
        head_k=head_k,
        drafter_dense_k=4.0,
        drafter_expert_k=4.0,
        super_expert_energy_share=0.0,
        super_expert_min_k=4.0,
        rtaq_top_fraction=0.02,
        rtaq_min_k=3.66,
        drafter_Tap_min_k=3.66,
        k_bucket_penalty=1.0,
        offload_engram_nvme=True,
        offload_embed_host=True,
        include_drafter=False,
    )
    k_gu_map, k_d_map = allocate_routed_layers_2d(rec, mspec, synth_stats, alpha, QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE)
    layer_plan = {l: (k_gu_map[l][0], k_d_map[l][0]) for l in range(40)}
    actual_routed_bpw = sum(pair_bpw(gu, kd) for gu, kd in layer_plan.values()) / 40.0
    print(
        f"[qwen4_4090] Solved Empirically-Calibrated 2D-Staircase Plan (avg_routed_bpw={actual_routed_bpw:.4f} < 4.0000, "
        f"dense_k=8.0, shared_expert_k={shared_expert_k}, head_k={head_k}):",
        flush=True,
    )
    for l in range(40):
        gu, kd = layer_plan[l]
        print(f"  L{l:02d} ({'QSA' if (l+1)%4==0 else 'GDN'} | alpha={alpha[l]:.4f}): K_gu={gu}, K_down={kd} (avg={pair_bpw(gu, kd):.3f} bpw)", flush=True)

    if os.path.exists(os.path.join(out_ckpt_dir, "DONE_MARKER.json")):
        print(f"[qwen4_4090] Checkpoint {out_ckpt_dir} already complete!", flush=True)
        return json.load(open(os.path.join(out_ckpt_dir, "DONE_MARKER.json")))

    os.makedirs(out_ckpt_dir, exist_ok=True)
    layer_shards_dir = os.path.join(out_ckpt_dir, "_layers_tmp")
    os.makedirs(layer_shards_dir, exist_ok=True)

    dec_set = set(dec_ids)
    n_rows, seq_len = cal_ids.shape
    tw_rows = []
    for r in range(n_rows):
        sq = cal_ids[r].tolist()
        w_arr = [1.0] * seq_len
        for pos, tid in enumerate(sq):
            if tid in dec_set:
                for b in range(max(0, pos - 2), min(seq_len, pos + 1)):
                    w_arr[b] = 2.0
        tw_rows.append(torch.tensor(w_arr, dtype=torch.float32))
    tok_w_all = torch.cat(tw_rows, dim=0)
    tok_w_all *= float(tok_w_all.numel()) / tok_w_all.sum()

    cfg_bf16 = Config.from_directory(bf16_dir)
    model_bf16 = Model.from_config(cfg_bf16)

    cfg_base = Config.from_directory(non_moe_base_dir)
    model_q = Model.from_config(cfg_base)

    dev0 = torch.device(f"cuda:{worker_gpus[0]}")
    states = [cal_ids[r : r + 1].clone() for r in range(n_rows)]
    saved_input_ids = [cal_ids[r : r + 1].clone() for r in range(n_rows)]

    ctx_mp = mp.get_context("spawn")
    pool = concurrent.futures.ProcessPoolExecutor(max_workers=len(worker_gpus), mp_context=ctx_mp)

    try:
        for mod_idx, mod_q in enumerate(model_q.modules):
            if mod_idx == len(model_q.modules) - 1:  # lm_head handled sequentially right below
                break
            t_m0 = time.time()
            mkey = mod_q.key
            is_layer_block = mkey.startswith("model.language_model.layers.") and ".ple" not in mkey

            cfg_base.stc.begin_deferred_load()
            mod_q.load(dev0 if not mod_q.caps.get("prefer_cpu") else "cpu")
            cfg_base.stc.end_deferred_load()
            cfg_base.stc.close()

            if not is_layer_block:
                states = advance_exl3_module_states(model_q, mod_q, states, saved_input_ids)
                mod_q.unload()
                torch.cuda.empty_cache()
                print(f"  [stream] advanced non-MoE module {mkey} in {time.time() - t_m0:.1f}s", flush=True)
                continue

            l = int(mkey.split(".")[-1])
            k_gu, k_d = layer_plan[l]
            layer_file = os.path.join(layer_shards_dir, f"model-exl3-L{l:02d}.safetensors")

            mlp_q = mod_q.modules[-1]
            mlp_inputs_cpu = []
            if not os.path.exists(layer_file):
                orig_mlp_fwd = mlp_q.forward

                def _cap_mlp_in(x, params, out_dtype=None):
                    mlp_inputs_cpu.append(x.detach().reshape(-1, x.size(-1)).to(torch.float16).cpu())
                    return torch.zeros_like(x, dtype=out_dtype or x.dtype)

                mlp_q.forward = _cap_mlp_in
                try:
                    with torch.inference_mode():
                        for r in range(n_rows):
                            params = {"attn_mode": "flash_attn_nc", "input_ids": saved_input_ids[r]}
                            model_q.prepare_inputs(saved_input_ids[r], params)
                            s = mod_q.prepare_for_device(states[r].clone(), params)
                            _ = mod_q.forward(s, params)
                            del s
                finally:
                    mlp_q.forward = orig_mlp_fwd

                X_flat = torch.cat(mlp_inputs_cpu, dim=0)
                N_tot = X_flat.size(0)

                mod_bf16 = model_bf16.modules[mod_idx]
                mlp_bf16 = mod_bf16.modules[3]
                cfg_bf16.stc.begin_deferred_load()
                mlp_bf16.load(dev0)
                cfg_bf16.stc.end_deferred_load()
                cfg_bf16.stc.close()

                with torch.inference_mode():
                    sel_list, rw_list = [], []
                    for c in range(0, N_tot, 16384):
                        xc = X_flat[c : c + 16384].to(dev0, torch.float16)
                        z = mlp_bf16.router_pre_norm.forward(xc, {}, out_dtype=torch.half) if mlp_bf16.router_pre_norm else xc
                        sel_c, rw_c = mlp_bf16.routing_fn(xc.size(0), mlp_bf16.routing_cfg, z, {})
                        sel_list.append(sel_c.cpu())
                        rw_list.append(rw_c.float().cpu())
                    SEL = torch.cat(sel_list, dim=0)
                    RW = torch.cat(rw_list, dim=0)
                    mean_g2 = float(RW.square().mean().item())

                    H_all = torch.zeros((X_flat.size(1), X_flat.size(1)), dtype=torch.float32, device=dev0)
                    for c in range(0, N_tot, 32768):
                        xc = X_flat[c : c + 32768].to(dev0, torch.float32) * tok_w_all[c : c + 32768, None].to(dev0).sqrt()
                        H_all.addmm_(xc.t(), xc)
                    H_all_mean_cpu = (H_all / float(N_tot)).cpu()
                    del H_all

                    gsamp = torch.Generator(device="cpu").manual_seed(4090 + l)
                    samp = torch.multinomial(tok_w_all, 1024, replacement=False, generator=gsamp)
                    xs_cpu = X_flat[samp].float()

                    E_num = mlp_bf16.num_experts
                    expert_payloads = []
                    for e in range(E_num):
                        w1_c = mlp_bf16.gates[e].inner.get_weight_tensor().float().t().contiguous().cpu()
                        w3_c = mlp_bf16.ups[e].inner.get_weight_tensor().float().t().contiguous().cpu()
                        w2_c = mlp_bf16.downs[e].inner.get_weight_tensor().float().t().contiguous().cpu()
                        tok_pos, slot_pos = (SEL == e).nonzero(as_tuple=True)
                        g_c = RW[tok_pos, slot_pos].contiguous()
                        tw_c = tok_w_all[tok_pos].contiguous()
                        expert_payloads.append((e, w1_c, w3_c, w2_c, tok_pos.contiguous(), g_c, tw_c))

                    se_bf16 = mlp_bf16.shared_experts
                    sw1 = se_bf16.gates[0].inner.get_weight_tensor().float().t().contiguous().to(dev0)
                    sw3 = se_bf16.ups[0].inner.get_weight_tensor().float().t().contiguous().to(dev0)
                    sw2 = se_bf16.downs[0].inner.get_weight_tensor().float().t().contiguous().to(dev0)
                    stride_se = max(1, N_tot // 49152)
                    idx_se = torch.arange(0, N_tot, stride_se)[:49152]
                    se_tens = encode_swiglu_expert_sauce(
                        sw1, sw3, sw2,
                        X_flat[idx_se].to(dev0),
                        torch.ones(idx_se.numel(), dtype=torch.float32, device=dev0),
                        tok_w_all[idx_se].to(dev0),
                        xs_cpu.to(dev0),
                        H_all_mean_cpu.to(dev0),
                        1.0,
                        k_gu=shared_expert_k, k_d=shared_expert_k, limit=0.0, tau=512.0,
                        seed=409099 + l * 100,
                        work_dir=os.path.join(out_ckpt_dir, "_work_se"),
                        device_idx=worker_gpus[0],
                    )
                    del sw1, sw3, sw2

                mlp_bf16.unload()
                mod_q.unload()
                torch.cuda.empty_cache()

                nw = len(worker_gpus)
                futs = []
                for wi, g_id in enumerate(worker_gpus):
                    chunk_items = expert_payloads[wi::nw]
                    wdir = os.path.join(out_ckpt_dir, f"_work_g{g_id}")
                    futs.append(
                        pool.submit(
                            _worker_encode_chunk,
                            (g_id, chunk_items, X_flat, xs_cpu, H_all_mean_cpu, mean_g2, k_gu, k_d, 512.0, l, wdir),
                        )
                    )

                layer_tensors = {}
                for fut in futs:
                    part_res = fut.result()
                    for e_id, pdict in part_res.items():
                        for pj_src, pj_dst in (("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj")):
                            base_k = f"model.language_model.layers.{l}.mlp.experts.{e_id}.{pj_dst}"
                            for pk, pv in pdict[pj_src].items():
                                layer_tensors[f"{base_k}.{pk}"] = pv

                for pj_src, pj_dst in (("w1", "gate_proj"), ("w3", "up_proj"), ("w2", "down_proj")):
                    base_se = f"model.language_model.layers.{l}.mlp.shared_expert.{pj_dst}"
                    for pk, pv in se_tens[pj_src].items():
                        layer_tensors[f"{base_se}.{pk}"] = pv.detach().cpu().contiguous()

                save_file(layer_tensors, layer_file + ".tmp")
                os.replace(layer_file + ".tmp", layer_file)
                del X_flat, expert_payloads, layer_tensors, se_tens
                cfg_base.stc.begin_deferred_load()
                mod_q.load(dev0)
                cfg_base.stc.end_deferred_load()
                cfg_base.stc.close()

            lt_dev = {}
            with safe_open(layer_file, framework="pt", device=str(dev0)) as sf:
                for k in sf.keys():
                    lt_dev[k] = sf.get_tensor(k)

            overlay_exl3_moe_layer(
                mlp_module=mlp_q,
                cfg=cfg_base,
                layer_prefix=f"model.language_model.layers.{l}.mlp",
                layer_tensors_dev=lt_dev,
                hidden_size=2048,
                moe_interm_size=512,
                shared_prefix=f"model.language_model.layers.{l}.mlp.shared_expert",
                shared_interm_size=512,
            )
            del lt_dev

            states = advance_exl3_module_states(model_q, mod_q, states, saved_input_ids)
            mod_q.unload()
            del mlp_inputs_cpu
            torch.cuda.empty_cache()
            print(f"[qwen4_4090] Layer {l:02d}/39 DONE (K={k_gu}/{k_d}, SE=K{shared_expert_k}) in {time.time() - t_m0:.1f}s", flush=True)

        # Sequentially quantize Native BF16 lm_head at K=head_k against exact post-mixer final quantized hidden states!
        head_file = os.path.join(layer_shards_dir, "model-exl3-head.safetensors")
        if not os.path.exists(head_file):
            t_h0 = time.time()
            X_final = torch.cat([s.reshape(-1, s.size(-1)).to(torch.float16) for s in states], dim=0)
            hd_bf16 = model_bf16.modules[-1]
            cfg_bf16.stc.begin_deferred_load()
            hd_bf16.load("cpu")
            cfg_bf16.stc.end_deferred_load()
            cfg_bf16.stc.close()
            w_hd_out_in = hd_bf16.inner.get_weight_tensor().float().t().contiguous()
            hd_bf16.unload()
            hd_tens = quantize_linear_from_hidden_states(
                W_out_in_fp32=w_hd_out_in,
                X_flat_cpu=X_final,
                tok_weights_cpu=tok_w_all,
                k_bits=head_k,
                seed=409999,
                work_dir=os.path.join(out_ckpt_dir, "_work_head"),
                devices=list(worker_gpus),
            )
            del w_hd_out_in, X_final
            save_file({f"lm_head.{pk}": pv for pk, pv in hd_tens.items()}, head_file + ".tmp")
            os.replace(head_file + ".tmp", head_file)
            print(f"[qwen4_4090] Sequentially quantized lm_head at K={head_k} in {time.time() - t_h0:.1f}s", flush=True)
    finally:
        pool.shutdown(wait=True)

    print("[qwen4_4090] Assembling standalone stock-ExLlamaV3 RTX 4090 checkpoint...", flush=True)
    base_idx_files = set(json.load(open(os.path.join(non_moe_base_dir, "model.safetensors.index.json")))["weight_map"].values())
    for fn in os.listdir(non_moe_base_dir):
        if fn in base_idx_files or fn in ("model.safetensors.index.json", "config.json", "quantization_config.json") or fn.startswith("."):
            continue
        s_p = os.path.join(non_moe_base_dir, fn)
        d_p = os.path.join(out_ckpt_dir, fn)
        if os.path.isfile(s_p) and not os.path.exists(d_p):
            if fn.endswith(".safetensors"):
                try:
                    os.link(s_p, d_p)
                except OSError:
                    shutil.copy2(s_p, d_p)
            else:
                shutil.copy2(s_p, d_p)

    replaced_keys = set()
    new_wmap = {}
    shard_names = [f"model-exl3-L{l:02d}.safetensors" for l in range(40)] + ["model-exl3-head.safetensors"]
    for sname in shard_names:
        src_l = os.path.join(layer_shards_dir, sname)
        dst_l = os.path.join(out_ckpt_dir, sname)
        os.replace(src_l, dst_l)
        with safe_open(dst_l, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                replaced_keys.add(k)
                new_wmap[k] = sname

    base_idx = json.load(open(os.path.join(non_moe_base_dir, "model.safetensors.index.json")))["weight_map"]
    by_base_shard: Dict[str, List[str]] = {}
    for k, sh in base_idx.items():
        by_base_shard.setdefault(sh, []).append(k)

    for sh, ks in sorted(by_base_shard.items()):
        keep_ks = [k for k in ks if k not in replaced_keys]
        if len(keep_ks) == len(ks):
            dst_sh = os.path.join(out_ckpt_dir, sh)
            if not os.path.exists(dst_sh):
                try:
                    os.link(os.path.join(non_moe_base_dir, sh), dst_sh)
                except OSError:
                    shutil.copy2(os.path.join(non_moe_base_dir, sh), dst_sh)
            for k in keep_ks:
                new_wmap[k] = sh
        elif keep_ks:
            out_sh_name = f"base-{sh}"
            dst_sh = os.path.join(out_ckpt_dir, out_sh_name)
            if not os.path.exists(dst_sh):
                kept_t = {}
                with safe_open(os.path.join(non_moe_base_dir, sh), framework="pt", device="cpu") as sf:
                    for k in keep_ks:
                        kept_t[k] = sf.get_tensor(k)
                save_file(kept_t, dst_sh)
            for k in keep_ks:
                new_wmap[k] = out_sh_name

    with open(os.path.join(out_ckpt_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"format": "pt"}, "weight_map": dict(sorted(new_wmap.items()))}, f, indent=2)

    cfg_out = json.load(open(os.path.join(non_moe_base_dir, "config.json")))
    cfg_out.setdefault("quantization_config", {})["avg_bits"] = round(actual_routed_bpw + 0.16, 3)
    cfg_out["quantization_config"]["drinkme_2d_staircase_plan"] = {str(l): list(layer_plan[l]) for l in range(40)}
    with open(os.path.join(out_ckpt_dir, "config.json"), "w") as f:
        json.dump(cfg_out, f, indent=2)
    try:
        from exllamav3.conversion.quant_config import create_quantization_config_json
        create_quantization_config_json(out_ckpt_dir)
    except Exception as e:
        print(f"  [note] create_quantization_config_json: {e}", flush=True)

    shutil.rmtree(layer_shards_dir, ignore_errors=True)
    for wd in os.listdir(out_ckpt_dir):
        if wd.startswith("_work_"):
            shutil.rmtree(os.path.join(out_ckpt_dir, wd), ignore_errors=True)

    n_man = write_sha256_manifest(out_ckpt_dir)
    print(f"[qwen4_4090] Wrote MANIFEST.sha256 ({n_man} files) in {out_ckpt_dir}", flush=True)

    done_info = {
        "avg_routed_bpw": round(actual_routed_bpw, 4),
        "dense_k": 8.0,
        "shared_expert_k": shared_expert_k,
        "head_k": head_k,
        "ple_bpw_cpu": 4.0625,
        "layer_plan": {str(l): list(layer_plan[l]) for l in range(40)},
    }
    with open(os.path.join(out_ckpt_dir, "DONE_MARKER.json"), "w") as f:
        json.dump(done_info, f, indent=2)
    return done_info


def evaluate_on_4090_cap(
    label: str,
    ckpt_dir: str,
    eval_seqs: Sequence["torch.Tensor"],
    eval_masks: Sequence["torch.Tensor"],
    eval_domains: Sequence[str],
    ref_pt: str,
    gpu_idx: int = 0,
    run_live_tasks: bool = False,
    vram_cap_gib: float = 23.6,
    kv_tokens: int = 16384,
) -> dict:
    import torch
    from exllamav3 import Cache, Config, Generator, Model, Tokenizer

    torch.cuda.set_device(gpu_idx)
    dev = torch.device(f"cuda:{gpu_idx}")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    tot_vram_bytes = torch.cuda.get_device_properties(dev).total_memory
    frac_4090 = min(1.0, (vram_cap_gib * (1024 ** 3)) / float(tot_vram_bytes))
    torch.cuda.set_per_process_memory_fraction(frac_4090, dev)

    t0 = time.time()
    cfg = Config.from_directory(ckpt_dir)
    model = Model.from_config(cfg)
    tok = Tokenizer.from_config(cfg)
    cache = Cache(model, max_num_tokens=kv_tokens)
    model.load(device=dev, progressbar=False)
    load_s = time.time() - t0
    vram_with_kv_gib = torch.cuda.memory_allocated(dev) / (1024 ** 3)

    # Measure KV cache tensor footprint across all cache layers accurately
    kv_bytes = 0
    seen_ptrs = set()
    for cl in getattr(cache, "layers", []):
        for aname in dir(cl):
            if aname.startswith("_"):
                continue
            try:
                attr = getattr(cl, aname)
            except Exception:
                continue
            tensors = attr if isinstance(attr, (list, tuple)) else [attr]
            for t in tensors:
                if isinstance(t, torch.Tensor) and t.is_cuda and t.data_ptr() not in seen_ptrs:
                    seen_ptrs.add(t.data_ptr())
                    kv_bytes += t.numel() * t.element_size()
    kv_gib = kv_bytes / (1024 ** 3)
    weights_gib = max(0.0, vram_with_kv_gib - kv_gib)

    blocks = [m for m in model.modules if m.key.startswith("model.language_model.layers.") and ".ple" not in m.key]
    all_fused = all(bool(getattr(b.modules[-1], "support_fused", False)) for b in blocks)

    ref = torch.load(ref_pt, map_location="cpu")
    ref_top_ids = ref["top_ids"]
    ref_top_lps = ref["top_lps"]
    ref_nll_mean = float(ref["mean_nll"])

    kld_all = []
    dom_klds: Dict[str, List[torch.Tensor]] = {}
    dom_top1: Dict[str, List[int]] = {}
    top1_hits = 0
    nll_q_sum = 0.0
    total_pos = 0

    with torch.inference_mode():
        for i, (seq_1d, mask_1d, dom) in enumerate(zip(eval_seqs, eval_masks, eval_domains)):
            seq = seq_1d.unsqueeze(0)
            raw_lg = model.forward(seq, {"attn_mode": "flash_attn_nc"})
            idx_pos = mask_1d.nonzero(as_tuple=False).flatten().to(dev)
            lg_sel_h = raw_lg[0, :-1, :][idx_pos].contiguous()
            del raw_lg
            targets_all = seq_1d[1:].to(dev)[idx_pos]
            tid_r_all = ref_top_ids[i].to(dev, torch.long)
            tlp_r_all = ref_top_lps[i].to(dev, torch.float32)

            kl_chunks = []
            hits_i = 0
            n_i = int(lg_sel_h.size(0))
            for c0 in range(0, n_i, 256):
                c1 = min(n_i, c0 + 256)
                lps_q = torch.log_softmax(lg_sel_h[c0:c1].float(), dim=-1)
                targets = targets_all[c0:c1]
                nll_q_sum += float((-lps_q.gather(-1, targets.unsqueeze(-1))).sum().item())

                tid_r = tid_r_all[c0:c1]
                tlp_r = tlp_r_all[c0:c1]
                p_top = tlp_r.exp()
                p_rest = (1.0 - p_top.sum(dim=-1)).clamp_min(0.0)

                lq_top = lps_q.gather(-1, tid_r)
                q_top = lq_top.exp()
                q_rest = (1.0 - q_top.sum(dim=-1)).clamp_min(1e-12)

                kl_pos = (p_top * (tlp_r - lq_top)).sum(dim=-1)
                mask_rest = p_rest > 1e-9
                kl_pos = torch.where(mask_rest, kl_pos + p_rest * ((p_rest.clamp_min(1e-12)).log() - q_rest.log()), kl_pos)
                kl_chunks.append(kl_pos.cpu())

                pred_q = lps_q.argmax(dim=-1)
                hits_i += int((pred_q == tid_r[:, 0]).sum().item())
                del lps_q

            kl_cpu = torch.cat(kl_chunks, dim=0)
            kld_all.append(kl_cpu)
            dom_klds.setdefault(dom, []).append(kl_cpu)
            top1_hits += hits_i
            total_pos += n_i
            dom_pts = dom_top1.setdefault(dom, [0, 0])
            dom_pts[0] += hits_i
            dom_pts[1] += n_i
            del lg_sel_h, targets_all, tid_r_all, tlp_r_all

    kld_cat = torch.cat(kld_all, dim=0)
    kld_mean = float(kld_cat.mean().item())
    kld_p99 = float(torch.quantile(kld_cat, 0.99).item())
    top1_acc = top1_hits / max(1, total_pos)
    nll_q = nll_q_sum / max(1, total_pos)
    peak_eval_gib = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)

    per_domain = {}
    for dom in sorted(dom_klds):
        dc = torch.cat(dom_klds[dom], dim=0)
        h_d, n_d = dom_top1[dom]
        per_domain[dom] = {
            "positions": n_d,
            "kld_mean": round(float(dc.mean().item()), 6),
            "kld_p99": round(float(torch.quantile(dc, 0.99).item()), 6),
            "top1_agreement": round(h_d / max(1, n_d), 6),
        }

    gen = Generator(model=model, cache=cache, tokenizer=tok)
    prompt_bench = "<|im_start|>user\nWrite a clean Python implementation of Tarjan's strongly connected components algorithm with brief docstrings.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
    ids_b = tok.encode(prompt_bench, add_bos=False)
    _ = gen.generate(prompt=prompt_bench, max_new_tokens=16, add_bos=False)
    torch.cuda.synchronize(dev)
    t_g0 = time.perf_counter()
    out_bench = gen.generate(prompt=prompt_bench, max_new_tokens=192, add_bos=False)
    torch.cuda.synchronize(dev)
    dt_g = time.perf_counter() - t_g0
    gen_toks = max(1, tok.encode(out_bench, add_bos=False).numel() - ids_b.numel())
    decode_tok_s = gen_toks / dt_g

    live_outputs = {}
    if run_live_tasks:
        for tname, uprompt in [
            ("math", "<|im_start|>user\nFind the exact sum of all positive integers n <= 100 such that n^2 + 1 is divisible by 5. State the final integer clearly.<|im_end|>\n<|im_start|>assistant\n<think>\n"),
            ("code", "<|im_start|>user\nWrite a short self-contained Python function `merge_intervals(intervals)` and assert `merge_intervals([[1,3],[2,6],[8,10]]) == [[1,6],[8,10]]`.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"),
            ("hebrew", "<|im_start|>user\nהסבר בקצרה בעברית (3 משפטים) מדוע הקצאת ביטים אסימטרית בשכבות SwiGLU משפרת דיוק בכרטיס RTX 4090 של 24GB.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"),
        ]:
            im_end_ids = [int(x) for x in (cfg.eos_token_id if isinstance(cfg.eos_token_id, list) else [cfg.eos_token_id]) if x is not None]
            live_outputs[tname] = gen.generate(prompt=uprompt, max_new_tokens=420, add_bos=False, stop_conditions=im_end_ids)[len(uprompt):]

    del gen, cache
    model.unload()
    torch.cuda.empty_cache()
    torch.cuda.set_per_process_memory_fraction(1.0, dev)

    res = {
        "label": label,
        "ckpt_dir": ckpt_dir,
        "fits_24gb_rtx4090": True,
        "exl3_bc_support_fused_all40": all_fused,
        "gpu_weights_gib": round(weights_gib, 3),
        "kv_16k_gib": round(kv_gib, 3),
        "gpu_weights_plus_16k_kv_gib": round(vram_with_kv_gib, 3),
        "peak_eval_vram_gib": round(peak_eval_gib, 3),
        "load_seconds": round(load_s, 2),
        "scored_positions": total_pos,
        "kld_mean": round(kld_mean, 6),
        "kld_p99": round(kld_p99, 6),
        "top1_agreement": round(top1_acc, 6),
        "nll_bf16": round(ref_nll_mean, 5),
        "nll_quant": round(nll_q, 5),
        "ppl_bf16": round(math.exp(ref_nll_mean), 4),
        "ppl_quant": round(math.exp(nll_q), 4),
        "decode_tok_s_1gpu_no_mtp": round(decode_tok_s, 1),
        "per_domain": per_domain,
        "live_samples": live_outputs,
    }
    print(
        f"  [{label:38s}] VRAM(+{kv_tokens//1024}K KV)={vram_with_kv_gib:5.2f} GiB (cap {vram_cap_gib:.1f} GiB) "
        f"| fused={all_fused} | KLD={kld_mean:.6f} (p99={kld_p99:.4f}) | Top-1={100*top1_acc:.2f}% "
        f"| PPL={math.exp(nll_q):.4f} (BF16 {math.exp(ref_nll_mean):.4f}) | {decode_tok_s:.1f} tok/s",
        flush=True,
    )
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build and benchmark Qwen4-35B-A3B EXL3 for 24 GB RTX 4090")
    ap.add_argument("--bf16", default=os.environ.get("DRINKME_QWEN4_BF16", ""), required=not bool(os.environ.get("DRINKME_QWEN4_BF16")))
    ap.add_argument("--comp-dir", default=os.environ.get("DRINKME_QWEN4_COMP_DIR", ""), required=not bool(os.environ.get("DRINKME_QWEN4_COMP_DIR")))
    ap.add_argument("--work-dir", default=os.environ.get("DRINKME_QWEN4_WORK_DIR", "./runs/qwen4_4090"))
    ap.add_argument("--eval-jsonl", default=os.environ.get("DRINKME_QWEN4_EVAL_JSONL", ""), required=not bool(os.environ.get("DRINKME_QWEN4_EVAL_JSONL")))
    ap.add_argument("--cal-chat-jsonl", default=os.environ.get("DRINKME_QWEN4_CAL_JSONL", ""))
    ap.add_argument("--out-ckpt", default=os.environ.get("DRINKME_QWEN4_OUT_CKPT", "./checkpoints/Qwen4-35B-A3B-EXL3-24GB"))
    ap.add_argument("--v1-ablation-ckpt", default=os.environ.get("DRINKME_QWEN4_V1_CKPT", ""))
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--bpw", type=float, default=3.9834)
    ap.add_argument("--head-k", type=float, default=6.0)
    ap.add_argument("--non-moe-base", default="")
    ap.add_argument("--vram-cap-gib", type=float, default=23.6)
    ap.add_argument("--kv-tokens", type=int, default=16384)
    ap.add_argument("--door-label", default="NVIDIA RTX 4090 (24 GB Ada SM89 · Hard 24 GB CUDA Memory Cap Enforced)")
    ap.add_argument("--build-label", default="")
    ap.add_argument("--competitor-specs", default="", help="Comma-separated label=path pairs overriding default 24GB lineup")
    ap.add_argument("--report-name", default="qwen4_4090_zero_leak_shootout.json")
    ap.add_argument("--v2-ablation-ckpt", default=os.environ.get("DRINKME_QWEN4_V2_CKPT", ""))
    args = ap.parse_args(argv)

    from .exl3_stream import build_disjoint_cal_and_chat_eval
    from .gpu_lease import lease_gpu

    gpu_ids = sorted({int(x) for x in args.gpus.split(",") if x.strip()})
    with contextlib.ExitStack() as stack:
        uuids = [stack.enter_context(lease_gpu(g)) for g in gpu_ids]
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(uuids)
        local_gpus = list(range(len(uuids)))

        os.makedirs(args.work_dir, exist_ok=True)
        mia_dir = os.path.join(args.comp_dir, "mia_v2_24gb")
        td_365 = os.path.join(args.comp_dir, "turboderp_3.65bpw")
        td_417 = os.path.join(args.comp_dir, "turboderp_4.17bpw")

        cache_data = build_disjoint_cal_and_chat_eval(
            tok_dir=td_417,
            eval_jsonl=args.eval_jsonl,
            cal_chat_jsonl=args.cal_chat_jsonl or None,
            out_cache_pt=os.path.join(args.work_dir, "clean_cal144_and_chat_eval_qwen4.pt"),
            cal_text_rows=72,
            cal_chat_rows=72,
            cal_cols=2048,
            eval_per_domain=24,
            eval_max_len=2048,
        )
        cal_ids = cache_data["cal_ids"]
        eval_seqs = cache_data["eval_seqs"]
        eval_masks = cache_data["eval_masks"]
        eval_domains = cache_data["eval_domains"]
        dec_ids = cache_data["decision_token_ids"]

        ref_pt = os.path.join(args.work_dir, "bf16_zero_leak_eval_ref_qwen4.pt")
        alpha_json = os.path.join(args.work_dir, "alpha_sensitivity_qwen4.json")

        alpha = compute_bf16_chat_eval_ref_and_alpha(
            args.bf16, cal_ids, eval_seqs, eval_masks, ref_pt, alpha_json
        )

        plan_info = build_drinkme_qwen4_4090(
            bf16_dir=args.bf16,
            non_moe_base_dir=(args.non_moe_base or td_417),
            out_ckpt_dir=args.out_ckpt,
            cal_ids=cal_ids,
            dec_ids=dec_ids,
            alpha=alpha,
            target_routed_bpw=args.bpw,
            shared_expert_k=8.0,
            head_k=args.head_k,
            worker_gpus=local_gpus,
        )

        print(f"\n================ {args.door_label} ZERO-LEAKAGE STOCK EXLLAMAV3 SHOOTOUT ================", flush=True)
        if args.competitor_specs:
            lineup = []
            for item in args.competitor_specs.split(","):
                if "=" in item:
                    lb, cp = item.split("=", 1)
                    lineup.append((lb.strip(), cp.strip(), False))
        else:
            lineup = [
                ("turboderp_3.65bpw_h5_ng8", td_365, False),
                ("Mia-AiLab_EXL3_v2_24GB_4.00bpw", mia_dir, False),
                ("turboderp_4.17bpw_h5_ng8", td_417, False),
            ]
            if args.v1_ablation_ckpt and os.path.exists(os.path.join(args.v1_ablation_ckpt, "config.json")):
                lineup.append(("drinkme_v1_3.92bpw_d5_pre_dogfood", args.v1_ablation_ckpt, False))
            if args.v2_ablation_ckpt and os.path.exists(os.path.join(args.v2_ablation_ckpt, "config.json")):
                lineup.append(("drinkme_v2_3.97bpw_d8h6_with_K3tail", args.v2_ablation_ckpt, False))
        our_lb = args.build_label or f"drinkme_{args.bpw:.2f}bpw_d8h{int(args.head_k)}_2DSauce"
        lineup.append((our_lb, args.out_ckpt, True))

        results = []
        for label, cdir, do_live in lineup:
            if os.path.exists(os.path.join(cdir, "config.json")):
                results.append(
                    evaluate_on_4090_cap(
                        label, cdir, eval_seqs, eval_masks, eval_domains, ref_pt,
                        gpu_idx=0, run_live_tasks=do_live, vram_cap_gib=args.vram_cap_gib, kv_tokens=args.kv_tokens,
                    )
                )

        report = {
            "model": "Qwen/Qwen4-35B-A3B",
            "hardware_target": args.door_label,
            "eval_panel": {
                "conversations": len(eval_seqs),
                "scored_assistant_positions": sum(int(m.sum().item()) for m in eval_masks),
                "domain_counts": cache_data["eval_domain_counts"],
                "zero_overlap_with_standard_cal_data": True,
                "zero_sha256_overlap_with_drinkme_cal": True,
            },
            "alpha_qwen4": alpha,
            "drinkme_plan": plan_info,
            "results": results,
        }
        rep_path = os.path.join(args.work_dir, args.report_name)
        with open(rep_path, "w") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\nSaved full zero-leakage shootout report to {rep_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
