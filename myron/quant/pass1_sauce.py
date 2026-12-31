from __future__ import annotations

"""4-GPU Parallel Secret-Sauce EXL3 Pass-1 + Fused Dense + Head Encoder for DeepSeek-V4.1-Flash-1214.

Runs `--part P/N` (e.g., 0/4 .. 3/4 across parallel leased GPUs):
  1. Streams layers 0..39 sequentially through the already-quantized routed MoE stream.
  2. Balances experts across parts by descending (2*K_gu + K_d) so all 4 GPUs finish within ~1s of each other.
  3. Encodes every routed expert with `encode_swiglu_expert_sauce` (zero-sync batched Schur-Kronecker
     `ldlq_2hess_pair` + scaled_ldl + two-sided refit + quantized H_qq + prior-damped SwiGLU-GPTAQ +
     Cross-Hessian w2 suh/svh refit + domain-balanced & 2x RTAQ decision-token Hessians).
  4. In the same pass (when `--dense-out` is set), part `l % nparts` captures attention Hessians during `phase_a`
     and encodes `dense_L{l:02d}.safetensors` (by default wq_a+wkv K5, wq_b K5, wo_a.0..7 K6, wo_b K5, plus
     shared_experts K5/5 with full SwiGLU Secret Sauce, plus engram.wkv K5 at L1/L14 with `--encode-engram`), and at
     L39 part 0 encodes `dense_head.safetensors` (K6) and `mtp_head.safetensors` (K4), each one that is missing and
     has a rate above 0, and writes `model.safetensors.index.json`.

A restarted part takes over the files that are on disk. The settings that decide what those files hold are recorded in
`.pass1_experts` (in --out) and `.pass1_dense` (in --dense-out): a part with other settings stops before any work.
Files without a record are used with a warning. When no part runs any more, a build can go on with fewer parts, as after a
GPU is lost, or with more: finished layers stay, and the part files of the unfinished layer have to be deleted.

While a part runs it holds an flock on `work_pP/alive` in --out, and its host is in that file, so that the others can tell
a slow part from a dead one. A part that ends in order, by SIGTERM too, empties the file. After a SIGKILL on another
machine, or on a file system without locks, nothing here shows whether the part still runs. The others wait for it without
a limit, and a start with other settings or another number of parts is refused until that file is deleted.
"""

import argparse
import contextlib
import fcntl
import glob
import json
import os
import signal
import socket
import sys
import time
import uuid
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from .allocator import KCHAR, MAX_K_GROUPS, k_to_char
from .pass0_1214 import checkpoint_digest, file_digest, short_digest

DECISION_IDS_1214 = {1, 128806, 128807, 128808, 128809, 128814, 128821, 128822, 128825, 128829, 128838}
_RATES = {code: int(k) if k.is_integer() else k for k, code in KCHAR.items()}

# Seconds: how long to go on waiting for a part that ran here and is gone, and how often a waiting part says so.
GONE_LIMIT = 600
LOG_EVERY = 60

BOOT_ID = "/proc/sys/kernel/random/boot_id"  # Linux: one for all containers of a machine, until that starts again


def kval(c) -> int | float:
    code = c if isinstance(c, str) else k_to_char(c)
    if code not in _RATES:
        raise ValueError(f"Unsupported EXL3 rate: {c!r}")
    return _RATES[code]


def expert_rates(entry, count):
    gu = entry["k"]
    down = entry.get("k_down", gu)
    if not all(isinstance(row, (str, list, tuple)) and len(row) == count for row in (gu, down)):
        raise ValueError("Incomplete expert plan")
    rates = [(kval(a), kval(b)) for a, b in zip(gu, down)]
    if len(set(rates)) > MAX_K_GROUPS:
        raise ValueError(f"Expert plan exceeds MAX_K_GROUPS={MAX_K_GROUPS}")
    return rates


def check_trellis(proj, shape, rates, layer, expert):
    rate = rates[1 if proj == "w2" else 0]
    expected = (144, 320) if proj == "w2" else (320, 144)
    if tuple(shape) != (*expected, int(16 * rate)):
        raise ValueError(f"Layer {layer} expert {expert} {proj}: shape {tuple(shape)} disagrees with K={rate}")


def parse_domain_weights(spec: str) -> Dict[str, float]:
    weights = {}
    for item in filter(None, map(str.strip, spec.split(","))):
        name, given, value = item.partition("=")
        if not given:
            raise ValueError(f"--domain-weights: {item!r} is not name=weight")
        weights[name.strip()] = float(value)
    return weights


def build_token_weights(
    seqs: List[List[int]],
    index_path: str,
    domain_spec: str,
    decision_boost: float,
    dev,
    quant_scripts_dir: str,
):
    import torch

    sys.path.insert(0, quant_scripts_dir)
    from p4_pass0 import coarse  # noqa: E402

    ix = json.load(open(index_path))[: len(seqs)]
    if len(ix) != len(seqs) or any(r["length"] != len(x) for r, x in zip(ix, seqs)):
        raise RuntimeError(f"{index_path} does not match {len(seqs)} calibration sequences")

    doms = [coarse(r["domain"]) for r in ix]
    n_by_dom: Dict[str, int] = {}
    for d_name, sq in zip(doms, seqs):
        n_by_dom[d_name] = n_by_dom.get(d_name, 0) + len(sq)

    if domain_spec:
        w_dom = parse_domain_weights(domain_spec)
    else:
        # Equal weight across all real domains, mild 0.25x weight on random noise sequences
        w_dom = {d_name: (0.25 if d_name == "random" else 1.0) for d_name in n_by_dom}

    per_tok_list = []
    n_dec = 0
    for d_name, sq in zip(doms, seqs):
        base_w = w_dom.get(d_name, 0.0) / max(1, n_by_dom[d_name])
        arr = [base_w] * len(sq)
        if decision_boost > 1.0:
            fl = [False] * len(sq)
            for pos, tid in enumerate(sq):
                if tid in DECISION_IDS_1214:
                    for b in range(max(0, pos - 2), min(len(sq), pos + 1)):
                        fl[b] = True
            for pos, is_d in enumerate(fl):
                if is_d:
                    arr[pos] *= decision_boost
                    n_dec += 1
        per_tok_list.append(torch.tensor(arr, dtype=torch.float32))

    per_tok = torch.cat(per_tok_list)
    per_tok *= float(per_tok.numel()) / per_tok.sum().clamp_min(1e-12)
    tot_w = sum(w_dom.get(d_name, 0.0) for d_name in n_by_dom)
    shares = {d_name: round(w_dom.get(d_name, 0.0) / max(tot_w, 1e-12), 4) for d_name in sorted(n_by_dom)}
    return per_tok.to(dev), shares, n_dec


def install_attn_capture(blk):
    """Capture attention & engram input Hessians during phase_a without touching shared_experts."""
    import torch

    H: Dict[str, torch.Tensor] = {}
    n: Dict[str, int] = {}

    def add(key: str, x: torch.Tensor):
        xf = x.reshape(-1, x.shape[-1]).float()
        if key not in H:
            H[key] = torch.zeros((xf.shape[-1], xf.shape[-1]), dtype=torch.float32, device=xf.device)
            n[key] = 0
        H[key].addmm_(xf.t(), xf)
        n[key] += int(xf.shape[0])

    hooks = []

    def pre(key: str):
        def _hk(_mod, inputs):
            add(key, inputs[0])
        return _hk

    hooks.append(blk.attn.wq_a.register_forward_pre_hook(pre("attn.wqa_wkv")))
    hooks.append(blk.attn.wq_b.register_forward_pre_hook(pre("attn.wq_b")))
    hooks.append(blk.attn.wo_b.register_forward_pre_hook(pre("attn.wo_b")))
    if getattr(blk, "engram", None) is not None and hasattr(blk.engram, "wkv"):
        hooks.append(blk.engram.wkv.register_forward_pre_hook(pre("engram.wkv")))

    orig_einsum = torch.einsum

    def einsum_wrap(eq, *ops):
        if eq == "bsgd,grd->bsgr":
            o = ops[0]
            for g in range(o.shape[2]):
                add(f"attn.wo_a.slice.{g}", o[:, :, g, :])
        return orig_einsum(eq, *ops)

    torch.einsum = einsum_wrap

    def remove():
        for h in hooks:
            h.remove()
        torch.einsum = orig_einsum

    return H, n, remove


def encode_dense_layer_sauce(
    blk,
    l: int,
    H_attn: Dict[str, "torch.Tensor"],
    n_attn: Dict[str, int],
    flat_moe_in: "torch.Tensor",
    tok_w: Optional["torch.Tensor"],
    x_prior: "torch.Tensor",
    H_all_mean: "torch.Tensor",
    limit: float,
    dense_out: str,
    k_dense: int = 5,
    k_wqb: int = 5,
    k_woa: int = 6,
    encode_engram: bool = False,
    seed_base: int = 91400,
) -> dict:
    import torch
    from safetensors.torch import save_file
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3, quantize_exl3_batch
    from dsv41q.exl3 import h_data, reconstruct
    from dsv41q.refmodel import _dequant_block_fp8, drop_page_cache
    from .sauce_encoder import encode_swiglu_expert_sauce

    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        work = os.path.join(dense_out, "work_dense")
        os.makedirs(work, exist_ok=True)
        out_t = {}
        metrics = {}
        H0 = {k: (v / max(1, n_attn[k])).clone() for k, v in H_attn.items()}

        def fp32_w(mod) -> torch.Tensor:
            w = mod.weight
            if w.dtype == torch.float8_e4m3fn:
                return _dequant_block_fp8(w, mod.scale).float()
            return w.float()

        def h_err(w, wq, Hm) -> float:
            d = wq.float() - w
            return float(((d @ Hm) * d).sum().div(((w @ Hm) * w).sum().clamp_min(1e-30)).sqrt().item())

        def qa_s(k_bit: int, sd: int) -> dict:
            return {
                "K": int(k_bit),
                "seed": sd,
                "devices": [0],
                "device_ratios": None,
                "apply_out_scales": None,
                "debug_dir": work,
                "mul1": True,
                "scaled_hessian": True,
            }

        def put(name: str, td: dict, w: torch.Tensor, hk: str, kb: int):
            kin, nout = w.shape[1], w.shape[0]
            for piece, v in td.items():
                out_t[f"layers.{l}.{name}.{piece}"] = v.contiguous().cpu()
            metrics[name] = {"k": kb, "rel_err": h_err(w, reconstruct(td, kin, nout), H0[hk])}

        seed = seed_base + l * 100
        # 1. Fused wq_a + wkv at K5
        wq_a, wkv = fp32_w(blk.attn.wq_a), fp32_w(blk.attn.wkv)
        Hq = h_data(H_attn["attn.wqa_wkv"].clone(), n_attn["attn.wqa_wkv"], f"L{l}.wqa_wkv")
        (_, tqa), (_, tkv) = quantize_exl3_batch(
            [wq_a.t().contiguous(), wkv.t().contiguous()],
            [Hq, Hq],
            [qa_s(k_dense, seed + 20), qa_s(k_dense, seed + 21)],
        )
        put("attn.wq_a", tqa, wq_a, "attn.wqa_wkv", k_dense)
        put("attn.wkv", tkv, wkv, "attn.wqa_wkv", k_dense)

        # 2. wq_b at K4
        wqb = fp32_w(blk.attn.wq_b)
        _, _, tqb = quantize_exl3(
            wqb.t().contiguous(),
            h_data(H_attn["attn.wq_b"].clone(), n_attn["attn.wq_b"], f"L{l}.wq_b"),
            qa_s(k_wqb, seed),
            return_weight_q=False,
        )
        put("attn.wq_b", tqb, wqb, "attn.wq_b", k_wqb)

        # 3. wo_a 8 slices at k_woa (default K6: +78 MiB/rank cuts wo_a MSE 4x!)
        wo_a = fp32_w(blk.attn.wo_a)
        r = wo_a.shape[0] // 8
        for g in range(8):
            wg = wo_a[g * r : (g + 1) * r].contiguous()
            hk = f"attn.wo_a.slice.{g}"
            _, _, tg = quantize_exl3(
                wg.t().contiguous(),
                h_data(H_attn[hk].clone(), n_attn[hk], f"L{l}.{hk}"),
                qa_s(k_woa, seed + 1 + g),
                return_weight_q=False,
            )
            put(hk, tg, wg, hk, k_woa)

        # 4. wo_b at K5
        wob = fp32_w(blk.attn.wo_b)
        _, _, tob = quantize_exl3(
            wob.t().contiguous(),
            h_data(H_attn["attn.wo_b"].clone(), n_attn["attn.wo_b"], f"L{l}.wo_b"),
            qa_s(k_dense, seed + 9),
            return_weight_q=False,
        )
        put("attn.wo_b", tob, wob, "attn.wo_b", k_dense)

        # 5. Optional engram.wkv at K5
        if encode_engram and "engram.wkv" in H_attn:
            weng = fp32_w(blk.engram.wkv)
            _, _, teng = quantize_exl3(
                weng.t().contiguous(),
                h_data(H_attn["engram.wkv"].clone(), n_attn["engram.wkv"], f"L{l}.engram.wkv"),
                qa_s(k_dense, seed + 30),
                return_weight_q=False,
            )
            put("engram.wkv", teng, weng, "engram.wkv", k_dense)

        # 6. Shared expert (w1, w3, w2) at K5/5 using full SwiGLU Secret Sauce on 65,536 strided calibration tokens
        se = blk.ffn.shared_experts
        sw1, sw3, sw2 = fp32_w(se.w1), fp32_w(se.w3), fp32_w(se.w2)
        N_tot = flat_moe_in.size(0)
        stride = max(1, N_tot // 65536)
        sub_idx = torch.arange(0, N_tot, stride, device=flat_moe_in.device)[:65536]
        x_se = flat_moe_in[sub_idx]
        g_se = torch.ones(x_se.size(0), dtype=torch.float32, device=flat_moe_in.device)
        tw_se = tok_w[sub_idx] if tok_w is not None else None
        se_tens = encode_swiglu_expert_sauce(
            sw1, sw3, sw2, x_se, g_se, tw_se, x_prior, H_all_mean, 1.0,
            k_gu=k_dense, k_d=k_dense, limit=limit, tau=512.0, seed=seed + 40, work_dir=work
        )
        for pj, w_ref in (("w1", sw1), ("w3", sw3), ("w2", sw2)):
            for piece, v in se_tens[pj].items():
                out_t[f"layers.{l}.ffn.shared_experts.{pj}.{piece}"] = v.contiguous().cpu()
        metrics["ffn.shared_experts"] = {"k": k_dense, "sauce": "E6_2hess_gptaq"}

        dpath = os.path.join(dense_out, f"dense_L{l:02d}.safetensors")
        save_file(out_t, dpath + ".tmp")
        os.chmod(dpath + ".tmp", 0o644)
        os.replace(dpath + ".tmp", dpath)
        drop_page_cache(dpath)
        write_json(os.path.join(dense_out, f"dense_L{l:02d}.json"), metrics)
        return metrics
    finally:
        torch.set_default_dtype(prev_dt)


def encode_heads_sauce(s, last_blk, dense_out: str, head_k: int = 5, mtp_head_k: int = 4, seed: int = 9999, log=print):
    import torch
    from safetensors.torch import save_file
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3
    from dsv41q.exl3 import h_data, reconstruct

    prev_dt = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        t0 = time.time()
        work = os.path.join(dense_out, "work_head")
        os.makedirs(work, exist_ok=True)
        norm_w = s.ckpt.get("norm.weight", s.device).float()
        H = None
        n = 0
        for st in s.states:
            x = last_blk.hc_pre(st.h, st.pre_mix).float()
            x = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + s.args.norm_eps) * norm_w).to(torch.bfloat16)
            x = x.reshape(-1, x.shape[-1]).float()
            H = x.t() @ x if H is None else H.addmm_(x.t(), x)
            n += int(x.shape[0])
        w = s.ckpt.get("head.weight", s.device).float()
        H0 = (H / max(1, n)).clone()
        torch.save({"H": H.cpu(), "rows": n}, os.path.join(dense_out, "head_H.pt"))

        for tag, prefix, kb, fname in (
            ("target_head", "head", head_k, "dense_head.safetensors"),
            ("drafter_head", "mtp.head", mtp_head_k, "mtp_head.safetensors"),
        ):
            if kb <= 0:
                continue
            t1 = time.time()
            qa = {
                "K": int(kb),
                "seed": seed + kb,
                "devices": [0],
                "device_ratios": None,
                "apply_out_scales": None,
                "debug_dir": work,
                "mul1": True,
                "scaled_hessian": True,
            }
            _, _, td = quantize_exl3(w.t().contiguous(), h_data(H.clone(), n, tag), qa, return_weight_q=False)
            wq = reconstruct(td, w.shape[1], w.shape[0]).float()
            d = wq - w
            rel = float(((d @ H0) * d).sum().div(((w @ H0) * w).sum().clamp_min(1e-30)).sqrt().item())
            p = os.path.join(dense_out, fname)
            save_file({f"{prefix}.{piece}": v.contiguous().cpu() for piece, v in td.items()}, p + ".tmp")
            os.chmod(p + ".tmp", 0o644)
            os.replace(p + ".tmp", p)
            write_json(p.replace(".safetensors", ".json"),
                       {"k": kb, "rel_err": rel, "tokens": n, "seconds": round(time.time() - t1, 1)})
            log(f"[head] {prefix} K{kb} -> {fname}, rel_err={rel:.4f} in {time.time() - t1:.1f}s")
        log(f"[head] all heads done in {time.time() - t0:.1f}s")
    finally:
        torch.set_default_dtype(prev_dt)


def missing_heads(dense_out: str, head_k: int, mtp_head_k: int) -> List[int]:
    """Rates of the target and the MTP head that are still to be encoded: 0 for one that is there or not asked for."""
    rates = []
    for name, k in (("dense_head", head_k), ("mtp_head", mtp_head_k)):
        path = os.path.join(dense_out, name)
        if k > 0 and os.path.exists(path + ".safetensors"):
            if (saved := read_json(path + ".json").get("k", k)) != k:
                raise ValueError(f"{path}.safetensors has K{saved} and this run asks for K{k}: ask for K{saved}, or "
                                 "delete the file to encode it again")
            k = 0
        rates.append(max(k, 0))
    return rates


def write_json(path: str, value) -> None:
    tmp = f"{path}.{uuid.uuid4().hex}.tmp"  # parts that start together write the same record
    with open(tmp, "w") as f:
        json.dump(value, f, indent=1)
    os.replace(tmp, path)


def read_json(path: str) -> dict:
    """The contents of a file, or {} when it is missing or was cut short. Older versions wrote metrics in place."""
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, ValueError):
        return {}


def try_lock(f, mode: int) -> Optional[bool]:
    """Lock an open file, without waiting, until it is closed or this process dies.

    False when another process has the lock, None when the file system has no locks (NFS without its lock service, Lustre
    with noflock). Over NFS a shared lock needs a readable file, and an exclusive one a writable file.
    """
    try:
        fcntl.flock(f, mode | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    except OSError:
        return None
    return True


def open_to_lock(path: str):
    """Open a file, or make it. Another account that works in this directory may only be allowed to read it."""
    try:
        return open(path, "a+")
    except PermissionError:
        return open(path)


def stated_settings(path: str) -> dict:
    """The settings that a file names: all of them in a record, else the token count or the rates in its metrics."""
    found = read_json(path)
    for name, tensor in (("dense_k", "attn.wq_a"), ("wqb_k", "attn.wq_b"), ("woa_k", "attn.wo_a.slice.0")):
        if tensor in found:
            found[name] = found[tensor]["k"]
    return found


def bind_settings(records, alive, held: contextlib.ExitStack, log=print):
    """Tie each output directory to the settings of this run, or refuse it.

    `records` lists (record path, settings, names of the files made with them), and `alive` is the file of this part, from
    hold_part. The first part writes the record, with a list of the files that were there before it. It counts while a
    part runs under it, or may run where this host cannot see it, and once a part has written a file under it. So a start
    that wrote nothing can be corrected. The number of parts counts only while a part runs or may run: a build can go on
    with fewer GPUs, or more, see check_split.
    """
    with contextlib.ExitStack() as mutexes:
        for path, _, _ in records:
            with contextlib.suppress(OSError):  # no locks here, as hold_part has said
                fcntl.flock(mutexes.enter_context(open_to_lock(path + ".lock")), fcntl.LOCK_EX)
        out_dir, own = os.path.split(os.path.dirname(alive.name))
        unseen = unseen_parts(alive)  # before the records are read: a part writes its record first and then its host
        unrecorded, new_parts = [], []
        for path, settings, patterns in records:
            directory = os.path.dirname(path)
            names = [n for p in patterns for n in sorted(glob.glob(p + ".*", root_dir=directory))
                     if n.endswith((".json", ".safetensors"))]
            files = {n: [(st := os.stat(os.path.join(directory, n))).st_size, st.st_mtime_ns] for n in names}
            record, in_use = read_json(path), ""
            if record:
                with open_to_lock(path) as f:
                    free = try_lock(f, fcntl.LOCK_EX)  # a part that runs under it has a shared lock
                if free is None:  # no locks here, or a file of another account over NFS
                    free = not any(part_state(out_dir, p) == "is running" for p in parts_in(out_dir) if own != f"work_p{p}")
                in_use = unseen if free else ". A part runs there now"
            idle = bool(record) and not in_use
            if idle and all(record.get("older_files", {}).get(n) == state for n, state in files.items()):
                record = {}
            elif idle and record.get("parts") != settings.get("parts"):
                record["parts"] = settings["parts"]
                new_parts.append((path, record))
            for name in [os.path.basename(path)] if record else [n for n in names if n.endswith(".json")]:
                source = os.path.join(directory, name)
                saved = record or stated_settings(source)
                if changed := [f"{k} {saved[k]}, now {v}" for k, v in settings.items() if saved.get(k, v) != v]:
                    hint = "" if not record else in_use or (
                        f". If the files there were made with the settings of this run, delete {path}")
                    raise ValueError(f"{source} comes from a run with other settings: {'; '.join(changed)}. All parts "
                                     f"and restarts need the same ones: use those, or another output directory{hint}")
            if not record:
                unrecorded.append((path, settings, files))
        for path, settings, files in unrecorded:
            if files:
                log(f"WARNING: {os.path.dirname(path)} has files but no record of their settings (older versions wrote "
                    "none). This run uses them. It compared their token counts and dense rates, and nothing else")
            write_json(path, {**settings, "older_files": files})
        for path, record in new_parts:
            write_json(path, record)
        for path, _, _ in records:
            try_lock(held.enter_context(open(path)), fcntl.LOCK_SH)
        held.enter_context(name_host(alive))


def finished_parts(out_dir: str, l: int) -> Dict[int, int]:
    """How many experts of a layer each part has encoded. There may have been more parts than now, or fewer."""
    found = {}
    for name in glob.glob(f"layer_{l:02d}.part*.safetensors", root_dir=out_dir):
        stem = name.removesuffix(".safetensors")
        found[int(stem.split(".part")[1])] = len(read_json(os.path.join(out_dir, stem + ".json")).get("experts", ()))
    return found


def layer_done(out_dir: str, l: int) -> bool:
    experts = finished_parts(out_dir, l).values()
    return all(experts) and sum(experts) == 384


def check_split(out_dir: str, layers: int, nparts: int):
    """Refuse a layer that another number of parts has left unfinished: its files would be written over, or overlap."""
    for l in range(layers):
        if layer_done(out_dir, l):
            continue
        for p, have in sorted(finished_parts(out_dir, l).items()):
            if p >= nparts or have not in (0, len(range(p, 384, nparts))):
                raise ValueError(f"layer_{l:02d}.part{p} in {out_dir} has {have} of the 384 experts and was not written by "
                                 f"one of {nparts} parts, and the layer is not finished: use as many parts as before, or "
                                 f"delete the part files of layer {l} to encode it again")


def alive_file(out_dir: str, part: int) -> str:
    return os.path.join(out_dir, f"work_p{part}", "alive")


def parts_in(out_dir: str) -> list[int]:
    """The parts that ever started in this directory."""
    names = (os.path.dirname(n).removeprefix("work_p") for n in glob.glob("work_p*/alive", root_dir=out_dir))
    return sorted(int(n) for n in names if n.isdigit())


def this_host(alive) -> str:
    """The name of this host. On Linux also the id of its running kernel, with the number of the file system that the open
    `alive` file is on."""
    try:
        with open(BOOT_ID) as f:
            return f"{socket.gethostname()} {f.read().strip()}:{os.fstat(alive.fileno()).st_dev}"
    except OSError:
        return socket.gethostname()


def same_machine(host: str, alive) -> bool:
    """Whether the `host` that the open `alive` file names is this machine, which shows all its own locks.

    One match is enough. A new container has another name than the one before, and a machine that was restarted has
    another kernel id. Containers that mount a volume each for itself do not see each other's locks, and the file system
    has another number in each.
    """
    return not set(host.split()).isdisjoint(this_host(alive).split())


@contextlib.contextmanager
def hold_part(out_dir: str, part: int, log=print):
    """Show that `part` runs in this directory, with a lock on its file until the block ends or the process dies.

    The file still names the host of an earlier start that was killed, or of one that runs where this host cannot see its
    lock. See name_host for when that changes.
    """
    path = alive_file(out_dir, part)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a+") as f:
        for _ in range(50):  # a waiting part holds the lock for a moment when it looks
            if (locked := try_lock(f, fcntl.LOCK_EX)) is not False:
                break
            time.sleep(0.1)
        else:
            raise RuntimeError(f"Part {part} already runs in {out_dir}. A second one would write the same files")
        f.seek(0)
        earlier = f.read()
        if locked is None:
            log(f"WARNING: {out_dir} is on a file system with no file locks. This run cannot see whether another start of "
                f"part {part} works there too, and it waits without a limit for a part that was killed")
        elif earlier and not same_machine(earlier, f):
            log(f"WARNING: part {part} was started on {earlier.split()[0]} before, and did not end in order. If it still runs "
                "there, stop it: both write the same files")
        yield f


@contextlib.contextmanager
def name_host(alive):
    """Name this host in the file of its part. The file is empty when the block has ended, with an error too."""
    alive.truncate(0)
    alive.write(this_host(alive))
    alive.flush()
    with contextlib.suppress(OSError):
        os.fsync(alive.fileno())  # NFS sends it to the other hosts now, and not some time later
    try:
        yield
    finally:
        alive.truncate(0)


_seen_running = set()  # (alive file, host in it) whose lock another process held, so this host sees the locks from there


def state_of(alive, mode: int) -> str:
    """Whether the part of an open `alive` file runs."""
    locked = try_lock(alive, mode)
    alive.seek(0)
    host = alive.read()
    if locked is False:
        _seen_running.add((alive.name, host))
        return "is running"
    if host and (alive.name, host) not in _seen_running and (locked is None or not same_machine(host, alive)):
        return f"may be running on {host.split()[0]}"
    return "is not running"


def part_state(out_dir: str, part: int) -> str:
    try:
        with open(alive_file(out_dir, part)) as f:
            return state_of(f, fcntl.LOCK_SH)
    except FileNotFoundError:
        return "has not started"
    except OSError as exc:  # one failed look on a network file system should not end a part
        return f"cannot be seen ({exc.strerror})"


def unseen_parts(alive) -> str:
    """The parts that may run in the directory of this one where no lock shows them, and what to do about each.

    The lock of a file that names another machine is no answer, whoever holds it. A new part takes it first, and puts its
    own host there when its settings are accepted.
    """
    out_dir = os.path.dirname(os.path.dirname(alive.name))
    no_locks = try_lock(alive, fcntl.LOCK_EX) is None
    found = []
    for part in parts_in(out_dir):
        path = alive_file(out_dir, part)
        try:
            with open(path) as f:
                host = f.read()
                seen = same_machine(host, f) and not no_locks
        except OSError as exc:
            state = f"cannot be seen ({exc.strerror})"
        else:
            if not host or seen:
                continue
            state = f"may be running on {host.split()[0]}"
        found.append(f". Part {part} {state}: if it has ended, delete {path}")
    return "".join(found)


def look_at_parts(out_dir: str, part: int, nparts: int):
    """Look at the locks of the other parts while they run. Only a lock that was seen once can be missed on another host."""
    for p in range(nparts):
        if p != part:
            part_state(out_dir, p)


def wait_for(path: str, out_dir: str, part: int, log=print):
    """Wait for a file that another part writes.

    There is no limit while that part runs or may run, or if it never started here: parts may be started by hand, one by
    one. A part that ran here and is gone has GONE_LIMIT seconds to come back.
    """
    gone = logged = None
    while not os.path.exists(path):
        now, state = time.monotonic(), part_state(out_dir, part)
        if state != "is not running":
            gone = None
        elif gone is None:
            gone = now
        elif now - gone >= GONE_LIMIT:
            raise RuntimeError(f"Part {part} ended without writing {path} and did not come back in {GONE_LIMIT} s. "
                               "Its log says why. Start it again, then this part")
        if logged is None or now - logged >= LOG_EVERY:
            left = "" if gone is None else f", giving up in {GONE_LIMIT - (now - gone):.0f} s unless it comes back"
            log(f"  waiting for {path}: part {part} {state}{left}")
            logged = now
        time.sleep(1.0)


def wait_parts(out_dir: str, l: int, part: int, nparts: int, log=print):
    for p in range(nparts):
        if p == part:
            continue
        mpath = os.path.join(out_dir, f"layer_{l:02d}.part{p}.json")
        wait_for(mpath, out_dir, p, log)
        for name in json.load(open(mpath)).get("files", []):
            wait_for(os.path.join(out_dir, name), out_dir, p, log)


def fast_replay_layer(s, blk, l: int, out_dir: str, limit: float, moe_chunk: int = 262144, *, rates):
    """Fast argsort-grouped replay_layer reconstructing each active expert once per 262K-token chunk."""
    import torch
    from safetensors.torch import load_file
    from dsv41q.exl3 import expert_forward_dense, reconstruct
    from dsv41q.refmodel import drop_page_cache

    tens = {}
    files = sorted(glob.glob(os.path.join(out_dir, f"layer_{l:02d}.part*.safetensors")))
    for f in files:
        part = load_file(f, device=str(s.device))
        if tens.keys() & part.keys():
            raise ValueError(f"Overlapping expert parts at layer {l}")
        tens.update(part)
        del part
        drop_page_cache(f)
    have = {int(k.split(".")[4]) for k in tens if ".ffn.experts." in k}
    if len(have) != 384:
        raise RuntimeError(f"replay layer {l}: found {len(have)}/384 experts across {len(files)} part files")

    by_ep: Dict[Tuple[int, str], dict] = {}
    for k, v in tens.items():
        parts = k.split(".")
        if len(parts) == 7 and parts[1] == str(l) and parts[3] == "experts":
            by_ep.setdefault((int(parts[4]), parts[5]), {})[parts[6]] = v
    for e, rates_e in enumerate(rates):
        for proj in ("w1", "w3", "w2"):
            check_trellis(proj, by_ep[e, proj]["trellis"].shape, rates_e, l, e)

    @torch.inference_mode()
    def moe(x, b):
        T_c = x.size(0)
        E_num = b.ffn.n_routed_experts
        w, idx = b.ffn.gate(x, None)
        y = b.ffn.shared_experts(x).float()

        flat_e = idx.flatten().long()
        flat_w = w.flatten().float()
        tok_rep = torch.arange(T_c, device=x.device).unsqueeze(1).expand(T_c, idx.size(1)).reshape(-1)
        order = torch.argsort(flat_e)
        sorted_e = flat_e[order]
        sorted_tok = tok_rep[order]
        sorted_w = flat_w[order]
        ecounts = torch.bincount(sorted_e, minlength=E_num).tolist()

        cur = 0
        for e, cnt in enumerate(ecounts):
            if cnt == 0:
                continue
            tok_e = sorted_tok[cur : cur + cnt]
            w_e = sorted_w[cur : cur + cnt]
            cur += cnt
            q1 = reconstruct(by_ep[(e, "w1")], 5120, 2304)  # noqa: F821 (closure; the enclosing function deletes it later)
            q3 = reconstruct(by_ep[(e, "w3")], 5120, 2304)  # noqa: F821 (closure; the enclosing function deletes it later)
            q2 = reconstruct(by_ep[(e, "w2")], 2304, 5120)  # noqa: F821 (closure; the enclosing function deletes it later)
            y.index_add_(0, tok_e, expert_forward_dense(x[tok_e], w_e, q1, q3, q2, limit))
            del q1, q3, q2
        return y.to(torch.bfloat16)

    s.run_layer(blk, moe=moe, moe_chunk_tokens=moe_chunk)
    del tens, by_ep
    torch.cuda.empty_cache()


def run_part(args) -> int:
    part, nparts = (int(x) for x in args.part.split("/"))
    if not 0 <= part < nparts:
        raise ValueError(f"--part {args.part}: the parts of {nparts} are 0/{nparts} to {nparts - 1}/{nparts}")
    with contextlib.ExitStack() as held:
        alive = held.enter_context(hold_part(args.out, part))
        return _run_part(args, part, nparts, alive, held)


def _run_part(args, part: int, nparts: int, alive, held: contextlib.ExitStack) -> int:
    import torch
    from safetensors.torch import save_file

    os.environ.setdefault("DSV41_CUDA_MEM_FRACTION", "0.90")
    sys.path.insert(0, args.scripts)
    from dsv41q.exl3 import mxfp4_dequant, reconstruct  # noqa: E402
    from dsv41q.refmodel import drop_page_cache  # noqa: E402
    from dsv41q.stream import Streamer  # noqa: E402
    from p4_dense import write_index  # noqa: E402
    from p4_pass1 import chunked_err, load_seqs  # noqa: E402
    from .sauce_encoder import encode_swiglu_expert_sauce

    lo, hi = (int(x) for x in args.layers.split("-"))
    for flag, path in (("--ckpt", args.ckpt), ("--index", args.index)):  # read only after the model is loaded
        if not os.path.exists(path):
            raise FileNotFoundError(f"{flag} {path} does not exist")
    if args.dense_out:
        os.makedirs(args.dense_out, exist_ok=True)
    work_dir = os.path.join(args.out, f"work_p{part}")

    plan = json.load(open(args.plan))
    logf = open(os.path.join(args.out, f"pass1_sauce.part{part}.log"), "a")

    def log(msg: str):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    torch.set_default_dtype(torch.bfloat16)
    seqs = load_seqs(args.cal, args.max_seqs)

    # Only what must be equal in all parts and restarts. Part 0 alone encodes the heads, see missing_heads.
    settings = {
        "plan": short_digest({l: [entry["k"], entry.get("k_down", entry["k"])] for l, entry in plan["layers"].items()}),
        "calibration": file_digest(args.cal),
        "index": file_digest(args.index),
        "tokens": sum(map(len, seqs)),
        "checkpoint": checkpoint_digest(args.ckpt),
        "tau": args.tau,
        "decision_boost": args.decision_boost,
        "domain_weights": dict(sorted(parse_domain_weights(args.domain_weights).items())),
    }
    records = [(os.path.join(args.out, ".pass1_experts"), {**settings, "parts": nparts}, ["layer_*.part*"])]
    if args.dense_out:
        rates = {name: getattr(args, name) for name in ("dense_k", "wqb_k", "woa_k", "encode_engram")}
        records.append((os.path.join(args.dense_out, ".pass1_dense"), {**settings, **rates},
                        ["dense_*", "mtp_head"]))
    bind_settings(records, alive, held, log)
    check_split(args.out, hi + 1, nparts)

    s = Streamer(args.ckpt, seqs)
    tok_w, shares, n_dec = build_token_weights(seqs, args.index, args.domain_weights, args.decision_boost, s.device, args.scripts)
    log(
        f"[pass1_sauce] part {part}/{nparts}: {len(seqs)} seqs, {sum(map(len, seqs)):,} toks "
        f"({n_dec:,} RTAQ decision-boosted), layers {lo}-{hi}, shares={shares}"
    )

    limit = float(s.args.swiglu_limit)
    writes_heads = bool(args.dense_out) and part == 0 and hi == s.args.n_layers - 1
    head_k, mtp_head_k = missing_heads(args.dense_out, args.head_k, args.mtp_head_k) if writes_heads else (0, 0)
    for l in range(0, hi + 1):
        rates = expert_rates(plan["layers"][str(l)], 384)
        look_at_parts(args.out, part, nparts)
        t0 = time.time()
        torch.set_default_dtype(torch.bfloat16)
        blk = s.load(l)

        # Resume check: if all experts are encoded already (+ dense_LXX if enabled), replay fast!
        all_parts_done = layer_done(args.out, l)
        dense_done = (not args.dense_out) or os.path.exists(os.path.join(args.dense_out, f"dense_L{l:02d}.safetensors"))
        if all_parts_done and not dense_done and (l % nparts == part):
            # Routed experts already done; capture & encode dense_LXX during replay!
            H_attn_r, n_attn_r, rm_r = install_attn_capture(blk)
            with torch.inference_mode():
                flat_r, _ = s.phase_a(blk, keep_pend=False)
                rm_r()
                N_r = flat_r.size(0)
                H_all_r = torch.zeros((5120, 5120), dtype=torch.float32, device=flat_r.device)
                for c in range(0, N_r, 32768):
                    xc = flat_r[c : c + 32768].float() * tok_w[c : c + 32768, None].sqrt()
                    H_all_r.addmm_(xc.t(), xc)
                gsamp = torch.Generator(device="cpu").manual_seed(1000 + l)
                samp = torch.multinomial(tok_w.cpu(), 1024, replacement=False, generator=gsamp).to(flat_r.device)
                encode_dense_layer_sauce(
                    blk, l, H_attn_r, n_attn_r, flat_r, tok_w, flat_r[samp].float(), H_all_r / float(N_r), limit,
                    dense_out=args.dense_out, k_dense=args.dense_k, k_wqb=args.wqb_k, k_woa=args.woa_k,
                    encode_engram=args.encode_engram,
                )
                del flat_r, H_all_r, H_attn_r
            dense_done = True
            log(f"  layer {l:2d}: encoded missing dense_L{l:02d}.safetensors on top of existing experts")
        if l < lo or (all_parts_done and (dense_done or (l % nparts != part))):
            if all_parts_done and not dense_done:
                wait_for(os.path.join(args.dense_out, f"dense_L{l:02d}.safetensors"), args.out, l % nparts, log)
            fast_replay_layer(s, blk, l, args.out, limit, rates=rates)
            log(f"layer {l:2d}: replayed existing quantized tensors in {time.time() - t0:.1f}s")
            if l != hi or not (head_k or mtp_head_k):
                del blk
                torch.cuda.empty_cache()
            continue

        do_dense_here = bool(args.dense_out) and (l % nparts == part) and not os.path.exists(
            os.path.join(args.dense_out, f"dense_L{l:02d}.safetensors")
        )
        H_attn, n_attn, rm_hooks = ({}, {}, None)
        if do_dense_here:
            H_attn, n_attn, rm_hooks = install_attn_capture(blk)

        with torch.inference_mode():
            flat, _ = s.phase_a(blk, keep_pend=False)
            if rm_hooks is not None:
                rm_hooks()

            N = flat.size(0)
            t_a = time.time()
            W_, I_ = [], []
            for c in range(0, N, 65536):
                w, idx = blk.ffn.gate(flat[c : c + 65536], None)
                W_.append(w.float())
                I_.append(idx)
            Wr, Ir = torch.cat(W_), torch.cat(I_)
            del W_, I_

            H_all = torch.zeros((5120, 5120), dtype=torch.float32, device=flat.device)
            for c in range(0, N, 32768):
                xc = flat[c : c + 32768].float() * tok_w[c : c + 32768, None].sqrt()
                H_all.addmm_(xc.t(), xc)
            H_all_mean = H_all / float(N)
            del H_all

            mean_g2 = float(Wr.square().mean().item())
            gsamp = torch.Generator(device="cpu").manual_seed(1000 + l)
            samp = torch.multinomial(tok_w.cpu(), 1024, replacement=False, generator=gsamp).to(flat.device)
            xs = flat[samp].float()

            dense_sec = 0.0
            if do_dense_here:
                td0 = time.time()
                encode_dense_layer_sauce(
                    blk, l, H_attn, n_attn, flat, tok_w, xs, H_all_mean, limit,
                    dense_out=args.dense_out, k_dense=args.dense_k, k_wqb=args.wqb_k, k_woa=args.woa_k,
                    encode_engram=args.encode_engram,
                )
                dense_sec = time.time() - td0
                del H_attn, n_attn
                log(f"  layer {l:2d}: encoded dense_L{l:02d}.safetensors in {dense_sec:.1f}s")

            # Load-balance across parts by descending bit-cost (2*K_gu + K_d)
            order = sorted(range(384), key=lambda e: (-(2 * rates[e][0] + rates[e][1]), e))
            mine = sorted(order[part::nparts])

            tensors = {}
            metrics = {"layer": l, "part": part, "experts": {}}
            t_enc = t_fwd = 0.0

            for idx_m, e in enumerate(mine):
                ex = blk.ffn.experts[e]
                W1 = mxfp4_dequant(ex.w1.weight, ex.w1.scale)
                W3 = mxfp4_dequant(ex.w3.weight, ex.w3.scale)
                W2 = mxfp4_dequant(ex.w2.weight, ex.w2.scale)

                tok, slot = (Ir == e).nonzero(as_tuple=True)
                n_e = int(tok.numel())
                x_e = flat[tok]
                g_e = Wr[tok, slot]
                tw_e = tok_w[tok]

                K_gu, K_d = rates[e]
                te0 = time.time()
                tens = encode_swiglu_expert_sauce(
                    W1, W3, W2, x_e, g_e, tw_e, xs, H_all_mean, mean_g2,
                    k_gu=K_gu, k_d=K_d, limit=limit, tau=args.tau,
                    seed=l * 1000 + e * 17 + 1, work_dir=work_dir,
                )
                for name in ("w1", "w3", "w2"):
                    check_trellis(name, tens[name]["trellis"].shape, rates[e], l, e)
                te1 = time.time()
                t_enc += te1 - te0

                Wq1 = reconstruct(tens["w1"], 5120, 2304)
                Wq3 = reconstruct(tens["w3"], 5120, 2304)
                Wq2 = reconstruct(tens["w2"], 2304, 5120)
                err, energy = chunked_err(flat, Wr, tok, slot, (Wq1, Wq3, Wq2), (W1.half(), W3.half(), W2.half()), limit)
                t_fwd += time.time() - te1

                for proj in ("w1", "w3", "w2"):
                    for pk, pv in tens[proj].items():
                        tensors[f"layers.{l}.ffn.experts.{e}.{proj}.{pk}"] = pv.contiguous().cpu()
                metrics["experts"][str(e)] = {
                    "n": n_e, "K": K_gu, "K_down": K_d, "out_err": err, "out_energy": energy,
                }
                del x_e, g_e, tw_e, tens, Wq1, Wq3, Wq2, W1, W3, W2

                done = idx_m + 1
                if done % 24 == 0 or done == len(mine):
                    look_at_parts(args.out, part, nparts)
                    e_err = sum(m["out_err"] for m in metrics["experts"].values())
                    e_en = sum(m["out_energy"] for m in metrics["experts"].values())
                    log(
                        f"  layer {l:2d}: {done:2d}/{len(mine)} experts ({time.time() - t0:.0f}s), "
                        f"rel_rmse={(e_err / max(e_en, 1e-12)) ** 0.5:.4f}"
                    )

            tname = f"layer_{l:02d}.part{part}.safetensors"
            tpath = os.path.join(args.out, tname)
            save_file(tensors, tpath + ".tmp")
            os.chmod(tpath + ".tmp", 0o644)
            os.replace(tpath + ".tmp", tpath)
            drop_page_cache(tpath)

            del flat, Wr, Ir, H_all_mean, xs, tensors
            torch.cuda.empty_cache()

            tot_err = sum(m["out_err"] for m in metrics["experts"].values())
            tot_en = sum(m["out_energy"] for m in metrics["experts"].values())
            metrics.update(
                tokens=N,
                files=[tname],
                routed_out_rel_err=(tot_err / max(tot_en, 1e-12)) ** 0.5,
                seconds={
                    "phase_a": round(t_a - t0, 1),
                    "dense": round(dense_sec, 1),
                    "encode": round(t_enc, 1),
                    "fwd": round(t_fwd, 1),
                    "total_encode": round(time.time() - t0, 1),
                },
            )
            mpath = os.path.join(args.out, f"layer_{l:02d}.part{part}.json")
            with open(mpath + ".tmp", "w") as f:
                json.dump(metrics, f)
            os.chmod(mpath + ".tmp", 0o644)
            os.replace(mpath + ".tmp", mpath)

        t_w = time.time()
        if nparts > 1:
            wait_parts(args.out, l, part, nparts, log)
        t_s = time.time()
        torch.set_default_dtype(torch.bfloat16)
        fast_replay_layer(s, blk, l, args.out, limit, rates=rates)
        log(
            f"layer {l:2d} DONE part {part}/{nparts}: rel_rmse={metrics['routed_out_rel_err']:.4f}, "
            f"sec={metrics['seconds']}, wait={t_s - t_w:.1f}s, replay={time.time() - t_s:.1f}s"
        )
        if l != hi or not (head_k or mtp_head_k):
            del blk
            torch.cuda.empty_cache()

    if writes_heads:
        if head_k or mtp_head_k:
            encode_heads_sauce(s, blk, args.dense_out, head_k=head_k, mtp_head_k=mtp_head_k, log=log)
        # Wait until all 40 dense_LXX.safetensors files are visible before writing index
        for dl in range(s.args.n_layers):
            wait_for(os.path.join(args.dense_out, f"dense_L{dl:02d}.safetensors"), args.out, dl % nparts, log)
        write_index(args.dense_out)
        log(f"[dense] wrote {args.dense_out}/model.safetensors.index.json")

    log("ALL DONE")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("DRINKME_DSV41_CKPT", "./models/DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--cal", default=os.environ.get("DRINKME_DSV41_CAL", "./cal/cal_v3.safetensors"))
    ap.add_argument("--index", default=os.environ.get("DRINKME_DSV41_CAL_INDEX", "./cal/cal_v3_index.json"))
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dense-out", default="")
    ap.add_argument("--scripts", default=os.environ.get("DRINKME_DSV41_SCRIPTS", "./dsv41_quant"))
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--part", required=True, help="e.g. 0/4")
    ap.add_argument("--layers", default="0-39")
    ap.add_argument("--tau", type=float, default=512.0)
    ap.add_argument("--max-seqs", type=int, default=0)
    ap.add_argument("--domain-weights", default="")
    ap.add_argument("--decision-boost", type=float, default=2.0)
    ap.add_argument("--dense-k", type=int, default=5)
    ap.add_argument("--wqb-k", type=int, default=5)
    ap.add_argument("--woa-k", type=int, default=6)
    ap.add_argument("--head-k", type=int, default=6)
    ap.add_argument("--mtp-head-k", type=int, default=4)
    ap.add_argument("--encode-engram", action="store_true")
    args = ap.parse_args(argv)

    from .gpu_lease import lease_gpu

    with lease_gpu(args.gpu) as uuid:
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        return run_part(args)


def end_in_order(signum, _):
    """End as Ctrl-C does, so that the files of this part do not say that it may still run.

    Python does this once the main thread is back from a call into a library, so a part that hangs in the driver needs
    SIGKILL. A second signal ends a part at once that is ending in order.
    """
    signal.signal(signum, signal.SIG_DFL)
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    for signum in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(signum) == signal.SIG_DFL:  # nohup ignores SIGHUP
            signal.signal(signum, end_in_order)
    sys.exit(main())
