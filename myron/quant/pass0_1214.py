from __future__ import annotations

"""Fast, bit-exact Pass-0 calibration + RTAQ decision-boundary routing capture for DeepSeek-V4.1-Flash-1214.

Outputs layer_00.json .. layer_39.json 100% compatible with p4_pass0.py / p4_allocate.py, plus:
  - decision_tokens: count of RTAQ decision-window tokens (</think>, parallel tool calls, EOS, DSML, [-2..0])
  - decision_count: per-expert routed count on RTAQ decision tokens
  - decision_tshare: per-expert ||g y_e||^2 / ||r_t||^2 summed over RTAQ decision tokens
  - engram_H (optional): exact input Hessians for layers.{1,14}.engram.wkv saved to <out>/hcap/
  - input_digest: identifies the calibration sequences, their index and the checkpoint the layer was measured on

A run replaces every layer file in <out>. One that stops early leaves layers of two runs there, which the digest tells
apart: load_real_pass0_stats refuses such a directory.
"""

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

from .artifacts import sha


DECISION_IDS_1214 = {1, 128806, 128807, 128808, 128809, 128814, 128821, 128822, 128825, 128829, 128838}


def short_digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def file_digest(path: str) -> Optional[str]:
    return sha(Path(path))[:16] if os.path.isfile(path) else None


def checkpoint_digest(ckpt_dir: str) -> str:
    """Identify a checkpoint by its config, its index, and the size and middle 64 KiB of every shard.

    Config and index are not enough: DeepSeek-V4.1-Flash and its 1017 release have the same two files.
    """
    found = [file_digest(os.path.join(ckpt_dir, name)) for name in ("config.json", "model.safetensors.index.json")]
    for path in sorted(glob.glob(os.path.join(ckpt_dir, "*.safetensors"))):
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(size // 2)
            found.append([os.path.basename(path), size, hashlib.sha256(f.read(65536)).hexdigest()])
    return short_digest(found)


def run_pass0(
    ckpt_dir: str,
    cal_path: str,
    index_path: str,
    out_dir: str,
    quant_scripts_dir: str,
    moe_chunk: int = 65536,
    max_seqs: int = 0,
    capture_engram_h: bool = True,
) -> None:
    import torch

    sys.path.insert(0, quant_scripts_dir)
    from dsv41q.stream import Streamer  # noqa: E402
    from p4_pass0 import LayerStats, domain_tokens, load_seqs, sq  # noqa: E402

    os.makedirs(out_dir, exist_ok=True)
    hcap_dir = os.path.join(out_dir, "hcap")
    if capture_engram_h:
        os.makedirs(hcap_dir, exist_ok=True)

    seqs = load_seqs(cal_path, max_seqs)
    n_tok = sum(len(x) for x in seqs)
    inputs = [file_digest(cal_path), file_digest(index_path), checkpoint_digest(ckpt_dir), len(seqs)]

    dec_flags_list: List[torch.Tensor] = []
    for sq_ids in seqs:
        n = len(sq_ids)
        fl = [False] * n
        for pos, tid in enumerate(sq_ids):
            if tid in DECISION_IDS_1214:
                for b in range(max(0, pos - 2), min(n, pos + 1)):
                    fl[b] = True
        dec_flags_list.append(torch.tensor(fl, dtype=torch.bool))

    torch.set_default_dtype(torch.bfloat16)
    t0 = time.time()
    s = Streamer(ckpt_dir, seqs)
    dev = s.device
    dom_names, dom_tok = domain_tokens(seqs, index_path, "", dev)
    dec_tok = torch.cat(dec_flags_list).to(dev)
    n_dec_total = int(dec_tok.sum().item())
    print(
        f"[pass0_1214] {len(seqs)} seqs, {n_tok:,} tokens ({n_dec_total:,} RTAQ decision tokens), "
        f"domains={dom_names}, streamer ready in {time.time() - t0:.1f}s",
        flush=True,
    )

    n_layers = s.args.n_layers
    for l in range(n_layers):
        t1 = time.time()
        blk = s.load(l)
        t2 = time.time()
        E_num = blk.ffn.n_routed_experts
        st = LayerStats(E_num, dev, dom_names)
        dec_count = torch.zeros(E_num, dtype=torch.float64, device=dev)
        dec_tshare = torch.zeros(E_num, dtype=torch.float64, device=dev)
        off = [0]
        hooks = []

        hooks.append(blk.ffn.shared_experts.register_forward_hook(lambda m, i, o: st.add("shared_out_energy", sq(o))))
        hooks.append(blk.attn.wq_b.register_forward_hook(lambda m, i, o: st.add("wq_b_out_energy", sq(o))))

        def wo_b_hook(m, i, o):
            st.add("wo_a_out_energy", sq(i[0]))
            st.add("wo_b_out_energy", sq(o))

        hooks.append(blk.attn.wo_b.register_forward_hook(wo_b_hook))

        eng_acc = {"H": None, "rows": 0}
        if capture_engram_h and getattr(blk, "engram", None) is not None and hasattr(blk.engram, "wkv"):
            def eng_pre_hook(_mod, inputs):
                x_in = inputs[0].reshape(-1, inputs[0].shape[-1]).float()
                if eng_acc["H"] is None:
                    eng_acc["H"] = torch.zeros((x_in.shape[-1], x_in.shape[-1]), dtype=torch.float32, device=x_in.device)
                eng_acc["H"].addmm_(x_in.t(), x_in)
                eng_acc["rows"] += int(x_in.shape[0])
            hooks.append(blk.engram.wkv.register_forward_pre_hook(eng_pre_hook))

        @torch.inference_mode()
        def moe(x, b):
            T_c = x.size(0)
            w, idx = b.ffn.gate(x, None)
            flat_e = idx.flatten().long()
            flat_w = w.flatten()

            st.count.index_add_(0, flat_e, torch.ones_like(flat_e, dtype=torch.float64))
            st.sum_g.index_add_(0, flat_e, flat_w.double())
            st.sum_g2.index_add_(0, flat_e, flat_w.double().square())

            d_slice = dom_tok[off[0]: off[0] + T_c] if dom_tok is not None else None
            dec_slice = dec_tok[off[0]: off[0] + T_c]
            if bool(dec_slice.any()):
                dec_e = idx[dec_slice].flatten().long()
                dec_count.index_add_(0, dec_e, torch.ones_like(dec_e, dtype=torch.float64))

            if d_slice is not None:
                key = (d_slice[:, None] * st.E + idx.long()).flatten()
                st.d["count"].index_add_(0, key, torch.ones_like(key, dtype=torch.float64))
                st.d["sum_g"].index_add_(0, key, flat_w.double())
                st.d["sum_g2"].index_add_(0, key, flat_w.double().square())
                st.d_tokens.index_add_(0, d_slice, torch.ones_like(d_slice, dtype=torch.float64))
            off[0] += T_c

            K_top = idx.size(1)
            tok_rep = torch.arange(T_c, device=x.device).unsqueeze(1).expand(T_c, K_top).reshape(-1)
            order = torch.argsort(flat_e)
            sorted_e = flat_e[order]
            sorted_tok = tok_rep[order]
            sorted_w = flat_w[order]
            ecounts = torch.bincount(sorted_e, minlength=E_num).tolist()

            routed = torch.zeros(T_c, x.size(1), dtype=torch.float32, device=x.device)
            saved_sq = []
            cur = 0
            for e, cnt in enumerate(ecounts):
                if cnt == 0:
                    continue
                tok_e = sorted_tok[cur: cur + cnt]
                w_e = sorted_w[cur: cur + cnt, None]
                cur += cnt
                ye = b.ffn.experts[e](x[tok_e], w_e).float()
                routed.index_add_(0, tok_e, ye)
                en_sq = ye.square().sum(-1)
                saved_sq.append((e, tok_e, en_sq))
                del ye

            rn = routed.square().sum(-1).clamp_min(1e-30)
            for e, tok_e, en_sq in saved_sq:
                st.out_energy[e] += en_sq.sum().double()
                rel_sh = (en_sq / rn[tok_e]).double()
                st.tshare[e] += rel_sh.sum()
                dec_hit = dec_slice[tok_e]
                if bool(dec_hit.any()):
                    dec_tshare[e] += rel_sh[dec_hit].sum()
                if d_slice is not None:
                    key = d_slice[tok_e] * st.E + e
                    st.d["out_energy"].index_add_(0, key, en_sq.double())
                    st.d["tshare"].index_add_(0, key, rel_sh)

            y = (routed + b.ffn.shared_experts(x).float()).to(x.dtype)
            st.add("moe_out_energy", sq(y))
            st.add("tokens", T_c)
            return y

        def block_hook(i, h_in, h_out):
            st.add("resid_in_energy", sq(h_in) / h_in.size(2))
            st.add("resid_out_energy", sq(h_out) / h_out.size(2))

        s.run_layer(blk, moe=moe, moe_chunk_tokens=moe_chunk, block_hook=block_hook)
        torch.cuda.synchronize()
        assert off[0] == n_tok, (off[0], n_tok)
        for h in hooks:
            h.remove()

        if eng_acc["H"] is not None:
            torch.save(
                {"H": eng_acc["H"].cpu(), "rows": eng_acc["rows"]},
                os.path.join(hcap_dir, f"model.layers.{l}.engram.wkv.rank0.pt"),
            )

        rec = st.to_json()
        rec.update(
            layer=l,
            input_digest=short_digest(inputs),
            decision_tokens=n_dec_total,
            decision_count=dec_count.tolist(),
            decision_tshare=dec_tshare.tolist(),
            load_s=round(t2 - t1, 1),
            run_s=round(time.time() - t2, 1),
        )
        path = os.path.join(out_dir, f"layer_{l:02d}.json")
        with open(path + ".tmp", "w") as f:
            json.dump(rec, f)
        os.replace(path + ".tmp", path)

        c = st.count
        print(
            f"layer {l:2d}: load {t2 - t1:4.1f}s run {time.time() - t2:5.1f}s | used {(c > 0).sum().item()}/{c.numel()} "
            f"| top E-share {max(rec['out_energy']) / max(sum(rec['out_energy']), 1e-30):.3f} "
            f"| top tshare {max(rec['tshare']) / max(rec['tokens'], 1):.4f} "
            f"| top dec_tshare {max(rec['decision_tshare']) / max(n_dec_total, 1):.4f}",
            flush=True,
        )
        del blk
        torch.cuda.empty_cache()

    print(f"[pass0_1214] DONE in {time.time() - t0:.1f}s", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("DRINKME_DSV41_CKPT", "./models/DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--cal", default=os.environ.get("DRINKME_DSV41_CAL", "./cal/cal_v3.safetensors"))
    ap.add_argument("--index", default=os.environ.get("DRINKME_DSV41_CAL_INDEX", "./cal/cal_v3_index.json"))
    ap.add_argument("--scripts", default=os.environ.get("DRINKME_DSV41_SCRIPTS", "./dsv41_quant"))
    ap.add_argument("--out", default="./runs/dsv41_1214/pass0_stats")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--moe-chunk", type=int, default=65536)
    ap.add_argument("--max-seqs", type=int, default=0)
    args = ap.parse_args(argv)

    from .gpu_lease import lease_gpu

    with lease_gpu(args.gpu) as uuid:
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        run_pass0(
            ckpt_dir=args.ckpt,
            cal_path=args.cal,
            index_path=args.index,
            out_dir=args.out,
            quant_scripts_dir=args.scripts,
            moe_chunk=args.moe_chunk,
            max_seqs=args.max_seqs,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
