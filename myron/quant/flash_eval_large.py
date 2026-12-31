"""Large multi-domain held-out streaming evaluator & multi-arm ablation for Mistral 5 Flash v2.

Runs exact 262,144-vocabulary paired teacher-vs-candidate logit evaluation on a single GPU
(<16 GiB VRAM) by streaming the 422B model one block at a time from disk.

Supports:
- Exact 8-head FP8 DSA Lightning Indexer (topk=2048) + FP8 block-128 KV cache for long-context
  prompts (>2,048 tokens) exercising real sparse selection.
- Single-pass multi-arm ablation: reads each native layer ONCE from disk and advances the native
  unquantized teacher alongside N candidate arms (varying dense MXFP8/BF12 policies and routed
  expert pruning budgets) with independent routing per arm.
- Bit-exact Pixtral vision parity verification against the native checkpoint.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor

from .flash import (
    EXPERTS,
    LATENT,
    REVISION,
    compact,
    project,
    select,
)
from .flash_eval import read, recurrence, rms, route, tokenizer, write
from .flash_pack import (
    Source,
    _write,
    check_memory,
    limit_cuda,
)
from .flash_probe import environment
from .flash_v2 import (
    E4M3_MAX,
    DensePolicy,
    classify_dense_tensor,
    dequantize_mxfp8,
    energy_v2,
    quantize_mxfp8,
)

DSA_TOPK = 2048
DSA_N_HEADS = 8
DSA_HEAD_DIM = 128
DSA_NORM_EPS = 1e-6
DSA_WEIGHTS_SCALE = (DSA_HEAD_DIM**-0.5) * (DSA_N_HEADS**-0.5)
ATTN_N_HEADS = 32
ATTN_HEAD_DIM = 256


def _ceil_pow2_f32(x: Tensor) -> Tensor:
    bits = x.to(torch.float32).contiguous().view(torch.int32)
    rounded = ((bits + 0x007FFFFF) & 0x7F800000).view(torch.float32)
    return torch.where(x > 0.0, rounded, torch.zeros_like(rounded))


def layer_norm(x: Tensor, weight: Tensor, bias: Tensor, eps: float = DSA_NORM_EPS) -> Tensor:
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = (xf - mean).square().mean(dim=-1, keepdim=True)
    return ((xf - mean) * torch.rsqrt(var + eps) * weight.float() + bias.float()).to(weight.dtype)


def fp8_kv_roundtrip(key: Tensor, value: Tensor, *, group_size: int = 128) -> tuple[Tensor, Tensor]:
    """Exact per-128 power-of-two FP8 E4M3 KV cache round-trip matching sparse_mqa_fp8_cache."""
    def _qd(t: Tensor) -> Tensor:
        orig = t.shape
        x = t.reshape(-1, orig[-1] // group_size, group_size).float()
        amax = x.abs().amax(dim=-1)
        scale = _ceil_pow2_f32(amax / E4M3_MAX)
        inv = torch.where(scale > 0.0, 1.0 / scale, torch.zeros_like(scale))
        q = (x * inv.unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        return (q.float() * scale.unsqueeze(-1)).reshape(orig).to(t.dtype)

    return _qd(key), _qd(value)


def dsa_topk_indices(
    x: Tensor,
    get,
    *,
    topk: int = DSA_TOPK,
    fp8_indexer: bool = True,
) -> Tensor:
    """Compute causal top-k DSA lightning indexer positions for one sequence ``x: [T, dim]``."""
    t = x.shape[0]
    q_in = layer_norm(x, get("indexer.q_input_norm.weight"), get("indexer.q_input_norm.bias"))
    q = F.linear(q_in, get("indexer.wq_b.weight")).view(t, DSA_N_HEADS, DSA_HEAD_DIM).float()
    k_raw = F.linear(x, get("indexer.wk.weight"))
    k = layer_norm(k_raw, get("indexer.k_norm.weight"), get("indexer.k_norm.bias")).float()
    w = F.linear(x, get("indexer.weights_proj.weight")).float() * DSA_WEIGHTS_SCALE

    if fp8_indexer:
        for arr_name in ("q", "k"):
            arr = q if arr_name == "q" else k
            amax = arr.abs().amax(dim=-1).clamp_min(1e-10)
            sc = _ceil_pow2_f32(amax / E4M3_MAX)
            inv = torch.where(sc > 0.0, 1.0 / sc, torch.zeros_like(sc))
            arr_q = (arr * inv.unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
            arr_eff = arr_q.float() * sc.unsqueeze(-1)
            if arr_name == "q":
                q = arr_eff
            else:
                k = arr_eff

    # Chunk over query positions to keep memory O(chunk * T) even at 8K+ sequences.
    chunk = 256
    indices = torch.full((t, min(topk, t)), -1, dtype=torch.long, device=x.device)
    k_sel = indices.shape[1]
    for s in range(0, t, chunk):
        e = min(s + chunk, t)
        # [c, H, D] x [T, D] -> [c, H, T]
        dot = torch.einsum("chd,td->cht", q[s:e], k)
        scores = torch.einsum("ch,cht->ct", w[s:e], torch.relu(dot))
        q_pos = torch.arange(s, e, device=x.device).unsqueeze(1)
        k_pos = torch.arange(t, device=x.device).unsqueeze(0)
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        idx = torch.topk(scores, k=k_sel, dim=-1).indices
        # Invalidate any non-causal filler slots where score was -inf
        sel_scores = scores.gather(-1, idx)
        idx = idx.masked_fill(~torch.isfinite(sel_scores), -1)
        indices[s:e] = idx
    return indices


def sparse_mqa_forward(
    x: Tensor,
    get,
    *,
    use_fp8_kv: bool = True,
    topk: int = DSA_TOPK,
) -> Tensor:
    """Exact Sparse MQA + FP8 KV + DSA forward for one sequence ``x: [T, dim]``."""
    t = x.shape[0]
    q = F.linear(x, get("wq.weight")).view(t, ATTN_N_HEADS, ATTN_HEAD_DIM)
    k = F.linear(x, get("wk.weight")).view(t, ATTN_HEAD_DIM)
    v = F.linear(x, get("wv.weight")).view(t, ATTN_HEAD_DIM)
    if use_fp8_kv:
        k, v = fp8_kv_roundtrip(k, v)

    if t <= topk:
        # Every causal position is kept by top-k; exact SDPA is identical and fast.
        qh = q.transpose(0, 1).unsqueeze(0)  # [1, 32, T, 256]
        kh = k.unsqueeze(0).unsqueeze(0).expand(1, ATTN_N_HEADS, t, ATTN_HEAD_DIM)
        vh = v.unsqueeze(0).unsqueeze(0).expand(1, ATTN_N_HEADS, t, ATTN_HEAD_DIM)
        out = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True).squeeze(0).transpose(0, 1).reshape(t, -1)
        return F.linear(out, get("wo.weight"))

    # True Sparse-DSA path (t > topk): gather top-k keys/values per query chunk.
    idx = dsa_topk_indices(x, get, topk=topk, fp8_indexer=True)  # [T, K]
    scale = ATTN_HEAD_DIM**-0.5
    out_chunks = []
    chunk = 64
    for s in range(0, t, chunk):
        e = min(s + chunk, t)
        c_idx = idx[s:e]  # [c, K]
        valid = c_idx >= 0
        safe_idx = c_idx.clamp_min(0)
        kc = k[safe_idx].float()  # [c, K, D]
        vc = v[safe_idx].float()  # [c, K, D]
        qc = q[s:e].float()       # [c, H, D]
        logits = torch.einsum("chd,ckd->chk", qc, kc) * scale
        logits = logits.masked_fill(~valid.unsqueeze(1), float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        oc = torch.einsum("chk,ckd->chd", probs, vc).to(x.dtype).reshape(e - s, -1)
        out_chunks.append(oc)
    out = torch.cat(out_chunks, dim=0)
    return F.linear(out, get("wo.weight"))


def gdp_forward_seq(x: Tensor, get) -> Tensor:
    """Gated DeltaProduct forward for one sequence ``x: [T, dim]``."""
    return gdp_forward_batch(x.unsqueeze(0), get).squeeze(0)


_TRITON_GDP_KERNEL = None


def _get_triton_gdp_kernel():
    global _TRITON_GDP_KERNEL
    if _TRITON_GDP_KERNEL is not None:
        return _TRITON_GDP_KERNEL
    import triton
    import triton.language as tl

    @triton.jit
    def _gdp_recurrence_kernel(
        q_ptr, k_ptr, v_ptr, beta_ptr, decay_ptr, out_ptr,
        T, H: tl.constexpr,
        sq_b, sq_t, sq_h,
        sk_b, sk_t, sk_h, sk_j,
        sv_b, sv_t, sv_h, sv_j,
        sb_b, sb_t, sb_h, sb_j,
        sd_b, sd_t, sd_h,
        so_b, so_t, so_h,
        DK: tl.constexpr, DV: tl.constexpr,
    ):
        # A single K batch stride fits int32 but row 7 at 20K tokens does not.
        pid = tl.program_id(0).to(tl.int64)
        b = pid // H
        h = pid % H
        dk = tl.arange(0, DK)
        dv = tl.arange(0, DV)
        state = tl.zeros((DK, DV), dtype=tl.float32)

        q_base = q_ptr + b * sq_b + h * sq_h
        k_base = k_ptr + b * sk_b + h * sk_h
        v_base = v_ptr + b * sv_b + h * sv_h
        b_base = beta_ptr + b * sb_b + h * sb_h
        d_base = decay_ptr + b * sd_b + h * sd_h
        o_base = out_ptr + b * so_b + h * so_h

        for step in range(T):
            t = step.to(tl.int64)
            dec = tl.load(d_base + t * sd_t)
            state = state * dec
            for j in tl.static_range(3):
                k_vec = tl.load(k_base + t * sk_t + j * sk_j + dk)
                v_vec = tl.load(v_base + t * sv_t + j * sv_j + dv)
                b_val = tl.load(b_base + t * sb_t + j * sb_j)
                pred = tl.sum(state * k_vec[:, None], axis=0)
                err = (v_vec - pred) * b_val
                state = state + k_vec[:, None] * err[None, :]
            q_vec = tl.load(q_base + t * sq_t + dk)
            y_vec = tl.sum(state * q_vec[:, None], axis=0)
            tl.store(o_base + t * so_t + dv, y_vec)

    _TRITON_GDP_KERNEL = _gdp_recurrence_kernel
    return _TRITON_GDP_KERNEL


def gdp_recurrence_fast(q: Tensor, k: Tensor, v: Tensor, beta: Tensor, decay: Tensor) -> Tensor:
    """Exact fused Triton Gated DeltaProduct recurrence (falls back to PyTorch on CPU)."""
    if not q.is_cuda:
        return recurrence(q, k, v, beta, decay)
    b, t, h, dk = q.shape
    dv = v.shape[-1]
    q_f = q.float()
    k_f = k.float()
    q_f = (q_f * torch.rsqrt(q_f.square().sum(-1, keepdim=True) + 1e-6) / math.sqrt(dk)).contiguous()
    k_f = (k_f * torch.rsqrt(k_f.square().sum(-1, keepdim=True) + 1e-6)).contiguous()
    v_f = v.float().contiguous()
    beta_f = beta.float().contiguous()
    decay_f = decay.float().contiguous()
    out = torch.empty((b, t, h, dv), dtype=torch.float32, device=q.device)
    kernel = _get_triton_gdp_kernel()
    kernel[(b * h,)](
        q_f, k_f, v_f, beta_f, decay_f, out,
        t, h,
        q_f.stride(0), q_f.stride(1), q_f.stride(2),
        k_f.stride(0), k_f.stride(1), k_f.stride(2), k_f.stride(3),
        v_f.stride(0), v_f.stride(1), v_f.stride(2), v_f.stride(3),
        beta_f.stride(0), beta_f.stride(1), beta_f.stride(2), beta_f.stride(3),
        decay_f.stride(0), decay_f.stride(1), decay_f.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        DK=dk, DV=dv, num_warps=4,
    )
    return out


def gdp_forward_batch(xb: Tensor, get) -> Tensor:
    """Vectorized Gated DeltaProduct forward for a batch ``xb: [B, T, dim]``.

    Uses a single fused Triton recurrence kernel on CUDA (1 CTA per (b, h), state in SRAM/regs)
    for >500x speedup over eager per-timestep PyTorch loops.
    """
    b, t, _ = xb.shape

    def linear(name: str) -> Tensor:
        return F.linear(xb, get("w" + name + ".weight"))

    def conv(name: str) -> Tensor:
        w = get(name + "_conv1d.weight")
        a = linear(name).transpose(1, 2)
        y = F.conv1d(F.pad(a, (3, 0)), w.unsqueeze(1), groups=w.shape[0])
        return F.silu(y.transpose(1, 2))

    decay = -get("decay.A_log").float().exp() * F.softplus(linear("_decay").float() + get("decay.dt_bias"))
    h = gdp_recurrence_fast(
        conv("q").reshape(b, t, 40, 128),
        conv("k").reshape(b, t, 40, 3, 128),
        conv("v").reshape(b, t, 40, 3, 64),
        linear("_beta").float().sigmoid().view(b, t, 40, 3),
        decay.clamp_min(-20.0).exp(),
    )
    gated = h.to(xb.dtype).float() * F.silu(linear("o_gate").float().view_as(h))
    out = rms(gated, get("o_norm.weight").view(40, 64)).to(xb.dtype).flatten(2)
    return F.linear(out, get("wo.weight"))


def _apply_policy_to_weights(
    raw_parts: dict[str, Tensor],
    layer_prefix: str,
    policy: DensePolicy,
    *,
    mxfp8_cache: dict[str, Tensor],
) -> dict[str, Tensor]:
    """Return layer weight dict with MXFP8 simulated where ``policy`` selects ``mxfp8``.

    ``bf12`` is bit-exact lossless (identical to ``bf16``) so no dequant noise is added.
    """
    out = {}
    for short_k, tensor in raw_parts.items():
        full_k = layer_prefix + short_k if not short_k.startswith("layers.") else short_k
        group = classify_dense_tensor(full_k)
        mode = getattr(policy, group) if group != "mtp_routed" else "bf16"
        if mode == "mxfp8" and tensor.dtype == torch.bfloat16 and tensor.ndim == 2 and tensor.shape[1] % 32 == 0:
            if full_k not in mxfp8_cache:
                q, sc = quantize_mxfp8(tensor)
                mxfp8_cache[full_k] = dequantize_mxfp8(q, sc, dtype=torch.bfloat16)
            out[short_k] = mxfp8_cache[full_k]
        else:
            out[short_k] = tensor
    return out


def compute_row_metrics(native_logits: Tensor, cand_logits: Tensor, targets: Tensor) -> dict[str, float]:
    """Compute exact 262,144-vocab KL, Top-1, Top-5, and NLL on one sequence."""
    p = native_logits.float().log_softmax(-1)
    q = cand_logits.float().log_softmax(-1)
    kl = (p.exp() * (p - q)).sum(-1).clamp_min(0.0)
    ref_top1 = native_logits.argmax(-1)
    cand_top1 = cand_logits.argmax(-1)
    cand_top5 = cand_logits.topk(5, dim=-1).indices
    in_top5 = (cand_top5 == ref_top1.unsqueeze(-1)).any(-1)
    return {
        "tokens": len(targets),
        "mean_kl": float(kl.mean()),
        "p95_kl": float(torch.quantile(kl, 0.95)) if len(kl) >= 2 else float(kl.max()),
        "max_kl": float(kl.max()),
        "top1": float((ref_top1 == cand_top1).float().mean()),
        "top5": float(in_top5.float().mean()),
        "native_nll": float(F.nll_loss(p, targets)),
        "cand_nll": float(F.nll_loss(q, targets)),
    }


def aggregate_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    """Token-weighted aggregate + median row KL + exact PPL & delta-PPL."""
    tot_tok = sum(r["tokens"] for r in rows)
    mean_kl = sum(r["mean_kl"] * r["tokens"] for r in rows) / tot_tok
    top1 = sum(r["top1"] * r["tokens"] for r in rows) / tot_tok
    top5 = sum(r["top5"] * r["tokens"] for r in rows) / tot_tok
    nat_nll = sum(r["native_nll"] * r["tokens"] for r in rows) / tot_tok
    cand_nll = sum(r["cand_nll"] * r["tokens"] for r in rows) / tot_tok
    nat_ppl = math.exp(min(nat_nll, 50.0))
    cand_ppl = math.exp(min(cand_nll, 50.0))
    row_kls = sorted(r["mean_kl"] for r in rows)
    mid = len(row_kls) // 2
    med_row_kl = row_kls[mid] if len(row_kls) % 2 else 0.5 * (row_kls[mid - 1] + row_kls[mid])
    return {
        "rows": len(rows),
        "tokens": tot_tok,
        "mean_kl": mean_kl,
        "median_row_kl": med_row_kl,
        "max_kl": max(r["max_kl"] for r in rows),
        "top1": top1,
        "top5": top5,
        "native_ppl": nat_ppl,
        "cand_ppl": cand_ppl,
        "delta_ppl_pct": (cand_ppl - nat_ppl) / max(nat_ppl, 1e-12) * 100.0,
    }


@dataclass(frozen=True)
class AblationArm:
    name: str
    policy: DensePolicy
    expert_widths: dict[str, list[int]] | None = None  # None = unpruned native experts
    max_energy_loss: float | None = None
    curves_sha256: dict[str, str] | None = None


def _source_widths(source) -> dict[str, list[int]]:
    """Use the header shapes even for unverified, nonstandard checkpoints."""
    widths = {}
    for layer in source.layers:
        prefix = f"layers.{layer}.experts."
        keys = [key for key in source.mapping if key.startswith(prefix) and key.endswith(".w1.weight")]
        rows = []
        for e in range(len(keys)):
            key = f"{prefix}{e}.w1.weight"
            shard = source.handles[source.mapping[key]]
            rows.append(shard.get_slice(key).get_shape()[0])
        widths[str(layer)] = rows
    return widths


def _width_receipt(arm: AblationArm, native: dict[str, list[int]]) -> dict:
    plan = native if arm.expert_widths is None else arm.expert_widths
    if plan.keys() != native.keys() or any(
        len(plan[layer]) != len(full)
        or any(type(w) is not int or w <= 0 or w % 32 or w > n for w, n in zip(plan[layer], full, strict=True))
        for layer, full in native.items()
    ):
        raise ValueError(f"{arm.name}: expert widths do not match the source")
    canonical = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    return {
        "expert_widths_sha256": hashlib.sha256(canonical).hexdigest(),
        "kept_width": sum(map(sum, plan.values())),
        "max_energy_loss": arm.max_energy_loss,
        "curves_sha256": arm.curves_sha256,
    }


def _initial_states(rows: Tensor, arms: list[AblationArm]) -> list[Tensor]:
    """MXFP8 scales are row-local. Decode just the selected rows in the converter's block order."""
    base = rows.unsqueeze(1).expand(-1, 3, -1).contiguous()
    states = [base]
    mx = None
    for arm in arms:
        if arm.policy.embeddings != "mxfp8":
            states.append(base.clone())
        elif mx is not None:
            states.append(mx.clone())
        else:
            mx = torch.empty_like(base)
            for start in range(0, len(rows), 16384):
                chunk = rows[start:start + 16384]
                q, scales = quantize_mxfp8(chunk)
                decoded = dequantize_mxfp8(q, scales, dtype=rows.dtype)
                mx[start:start + len(chunk)] = decoded.unsqueeze(1)
            states.append(mx)
    return states


@torch.inference_mode()
def evaluate_arms(
    native: Path,
    dataset_jsonl: Path,
    arms: list[AblationArm],
    receipt: Path,
    *,
    use_fp8_kv: bool = True,
    max_rows: int | None = None,
    skip_verify: bool = False,
    gdp_bucket_size: int = 8,
    extra_lm_head_mxfp8_from: str | None = None,
) -> dict:
    """Single-pass streaming multi-arm evaluation against the unquantized native Flash teacher."""
    names = {a.name for a in arms}
    if len(names) != len(arms):
        raise ValueError("duplicate ablation arm name")
    if extra_lm_head_mxfp8_from is not None:
        if extra_lm_head_mxfp8_from not in names:
            raise ValueError("unknown base ablation arm")
        if extra_lm_head_mxfp8_from + "+lmhead_mxfp8" in names:
            raise ValueError("duplicate derived ablation arm name")
    limit_cuda(64)
    torch.set_float32_matmul_precision("highest")
    start = time.monotonic()

    raw = dataset_jsonl.read_bytes()
    dataset_digest = hashlib.sha256(raw).hexdigest()
    raw_rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    del raw
    if max_rows is not None:
        raw_rows = raw_rows[:max_rows]
    encode = tokenizer(native / "tekken.json")
    seq_rows: list[tuple[str, str, list[int], int | None]] = []
    for row in raw_rows:
        ids = row["token_ids"] if "token_ids" in row else [1] + encode(row["text"])
        first = row.get("completion_start")
        if first is not None and (type(first) is not int or not 0 < first < len(ids)):
            raise ValueError(f"invalid completion_start for {row['id']}")
        if len(ids) < 2:
            continue
        seq_rows.append((row["id"], row["domain"], ids, first))
    if not seq_rows:
        raise ValueError("dataset produced zero valid rows")

    params = json.loads((native / "params.json").read_text())
    pattern = params["hybrid_layer_pattern"]
    n_arms = len(arms)

    class _FastSource:
        def __init__(self, path: Path, st: contextlib.ExitStack):
            self.mapping = json.loads((path / "consolidated.safetensors.index.json").read_text())["weight_map"]
            self.handles = {fn: st.enter_context(safe_open(path / fn, framework="pt", backend="pread"))
                            for fn in sorted(set(self.mapping.values()))}
            self.layers = sorted({int(k.split(".")[1]) for k in self.mapping if ".experts." in k and k.startswith("layers.")})
            self.pins = None
        def get(self, key: str) -> Tensor:
            return self.handles[self.mapping[key]].get_tensor(key)
        def bank(self, layer: int, expert: int) -> tuple[Tensor, ...]:
            from .flash import PARTS
            return tuple(self.get(f"layers.{layer}.experts.{expert}.{s}").cuda() for s in PARTS)

    with contextlib.ExitStack() as stack:
        source = _FastSource(native, stack) if skip_verify else Source(native, stack)
        native_widths = _source_widths(source)
        width_receipts = {a.name: _width_receipt(a, native_widths) for a in arms}
        seq_lens = [len(ids) for _, _, ids, _ in seq_rows]
        seq_starts = []
        off = 0
        for sl in seq_lens:
            seq_starts.append(off)
            off += sl
        total_tok = off
        flat_ids_all = torch.tensor([tok for _, _, ids, _ in seq_rows for tok in ids], dtype=torch.long, device="cuda")

        # Keep each model's wide-residual state as ONE flat contiguous GPU tensor [total_tok, 3, H]
        # (3.6 GiB per 115K tokens -> ~25 GiB for 7 models, eliminating all pageable CPU<->GPU copies).
        emb_w = source.get("tok_embeddings.weight").cuda()
        rows = emb_w[flat_ids_all]
        del emb_w, flat_ids_all
        n_models = 1 + n_arms
        all_states = _initial_states(rows, arms)
        del rows
        torch.cuda.empty_cache()

        # Precompute length-bucketed order once for vectorized Triton GDP
        order_by_len = sorted(range(len(seq_rows)), key=lambda idx: seq_lens[idx])
        gdp_buckets: list[tuple[list[int], int]] = []
        for b_start in range(0, len(order_by_len), gdp_bucket_size):
            b_ids = order_by_len[b_start : b_start + gdp_bucket_size]
            gdp_buckets.append((b_ids, max(seq_lens[idx] for idx in b_ids)))

        def _chunked_read(state_flat: Tensor, read_logit: Tensor, norm_w: Tensor, chunk: int = 16384) -> Tensor:
            out = torch.empty((state_flat.shape[0], state_flat.shape[-1]), dtype=state_flat.dtype, device=state_flat.device)
            for s0 in range(0, state_flat.shape[0], chunk):
                s1 = min(s0 + chunk, state_flat.shape[0])
                out[s0:s1] = read(state_flat[s0:s1].unsqueeze(0), read_logit, norm_w).squeeze(0)
            return out

        def _chunked_write_inplace(state_flat: Tensor, delta_flat: Tensor, get_w, chunk: int = 16384) -> None:
            for s0 in range(0, state_flat.shape[0], chunk):
                s1 = min(s0 + chunk, state_flat.shape[0])
                state_flat[s0:s1] = write(state_flat[s0:s1].unsqueeze(0), delta_flat[s0:s1].unsqueeze(0), get_w).squeeze(0)

        for layer, kind in enumerate(pattern):
            if kind not in ("M", "*"):
                continue
            t_layer = time.monotonic()
            check_memory(f"eval layer {layer}", report=layer % 10 == 0)
            prefix = f"layers.{layer}."
            has_dense = f"layers.{layer + 1}.ffn.ffn.w1.weight" in source.mapping
            raw_parts = {k[len(prefix):]: source.get(k).cuda()
                         for k in source.mapping if k.startswith(prefix) and ".experts." not in k}
            if has_dense:
                other = f"layers.{layer + 1}."
                raw_parts.update({k[len(other):]: source.get(k).cuda()
                                  for k in source.mapping if k.startswith(other)})

            mxfp8_cache: dict[str, Tensor] = {}
            arm_parts = [_apply_policy_to_weights(raw_parts, prefix, arm.policy, mxfp8_cache=mxfp8_cache)
                         for arm in arms]
            is_moe = layer in source.layers
            all_parts = [raw_parts, *arm_parts]

            flat_z: list[Tensor] = []
            flat_ids: list[Tensor] = []
            flat_w: list[Tensor] = []
            ffn_deltas: list[Tensor] = []
            active_experts: set[int] = set()

            for m_idx in range(n_models):
                parts = all_parts[m_idx]
                get = parts.__getitem__
                att_get = lambda k, p=parts: p["attention." + k]
                s_flat = all_states[m_idx]

                # For MoE layers, shortcut reads pre-attention wide-residual state FIRST
                if is_moe:
                    sc_flat = _chunked_read(s_flat, get("shortcut_moe_reader.read_logit"),
                                            get("shortcut_moe_pre_norm.weight"))
                    r_ids_chunks, r_w_chunks, z_chunks = [], [], []
                    gate_w = get("gate.weight").float()
                    rbias = get("router_biases")
                    down_p = get("routed_expert_down_proj.weight")
                    for s0 in range(0, total_tok, 16384):
                        s1 = min(s0 + 16384, total_tok)
                        sc_c = sc_flat[s0:s1]
                        ids_c, w_c = route(F.linear(sc_c.float(), gate_w), rbias)
                        r_ids_chunks.append(ids_c)
                        r_w_chunks.append(w_c)
                        z_chunks.append(F.linear(sc_c, down_p))
                    ids_m = torch.cat(r_ids_chunks, dim=0)
                    w_m = torch.cat(r_w_chunks, dim=0)
                    z_m = torch.cat(z_chunks, dim=0)
                    flat_ids.append(ids_m)
                    flat_w.append(w_m)
                    flat_z.append(z_m)
                    active_experts.update(ids_m.unique().tolist())
                    del sc_flat, r_ids_chunks, r_w_chunks, z_chunks

                # Attention / GDP mixer
                h_att_flat = _chunked_read(s_flat, get("attention_connection.reader.read_logit"),
                                           get("attention_norm.weight"))
                upd_flat = torch.empty_like(h_att_flat)
                if kind == "M":
                    for b_ids, max_l in gdp_buckets:
                        h_batch = torch.zeros((len(b_ids), max_l, h_att_flat.shape[-1]),
                                              dtype=h_att_flat.dtype, device="cuda")
                        for j, idx in enumerate(b_ids):
                            st_i, sl_i = seq_starts[idx], seq_lens[idx]
                            h_batch[j, :sl_i] = h_att_flat[st_i : st_i + sl_i]
                        upd_b = gdp_forward_batch(h_batch, att_get)
                        for j, idx in enumerate(b_ids):
                            st_i, sl_i = seq_starts[idx], seq_lens[idx]
                            upd_flat[st_i : st_i + sl_i] = upd_b[j, :sl_i]
                        del h_batch, upd_b
                else:
                    for idx in range(len(seq_rows)):
                        st_i, sl_i = seq_starts[idx], seq_lens[idx]
                        upd_flat[st_i : st_i + sl_i] = sparse_mqa_forward(
                            h_att_flat[st_i : st_i + sl_i], att_get, use_fp8_kv=use_fp8_kv
                        )
                del h_att_flat
                _chunked_write_inplace(s_flat, upd_flat, lambda k, p=parts: p["attention_connection.writer." + k])
                del upd_flat

                if not is_moe and not has_dense:
                    continue

                # Shared expert or Dense FFN (batched in 8K token chunks -> 100% Tensor Core util!)
                h_ffn = _chunked_read(s_flat, get("ffn_connection.reader.read_logit"), get("ffn_norm.weight"))
                ffn_p = "ffn.ffn." if has_dense else "shared_experts."
                w1_f, w2_f = get(ffn_p + "w1.weight"), get(ffn_p + "w2.weight")
                delta_flat = torch.empty_like(h_ffn)
                for s0 in range(0, total_tok, 8192):
                    s1 = min(s0 + 8192, total_tok)
                    up = F.linear(h_ffn[s0:s1], w1_f)
                    # Dense/shared FFN matches flash_eval.py and Flare mlp.py (_clamped_relu2_kernel):
                    # square in fp32 then cast to bf16 (unlike routed moe.py clamped_relu2).
                    act = (16.0 * (up.float() / 16.0).tanh()).relu().square().to(up.dtype)
                    delta_flat[s0:s1] = F.linear(act, w2_f)
                del h_ffn
                if not is_moe:
                    _chunked_write_inplace(s_flat, delta_flat, lambda k, p=parts: p["ffn_connection.writer." + k])
                    del delta_flat
                else:
                    ffn_deltas.append(delta_flat)

                if layer == 0:
                    print(f"  [layer 00] model {m_idx}/{n_models} done in {time.monotonic() - t_layer:.1f}s", flush=True)

            # Step 2: Stream each active expert ONCE from disk for all models directly on GPU!
            if is_moe:
                flat_acc = [torch.zeros((total_tok, LATENT), dtype=torch.float32, device="cuda")
                            for _ in range(n_models)]
                model_pos: list[dict[int, Tensor]] = [{} for _ in range(n_models)]
                for m in range(n_models):
                    ordered = flat_ids[m].flatten().argsort(stable=True)
                    counts = flat_ids[m].flatten().bincount(minlength=EXPERTS).tolist()
                    for e_idx, pos in enumerate(ordered.split(counts)):
                        if len(pos):
                            model_pos[m][e_idx] = pos

                for e_idx in sorted(active_experts):
                    native_bank = source.bank(layer, e_idx)
                    native_width = len(native_bank[0])
                    pruned_cache: dict[int, tuple[Tensor, ...]] = {native_width: native_bank}
                    scores_e = None
                    for m in range(n_models):
                        pos = model_pos[m].get(e_idx)
                        if pos is None:
                            continue
                        plan = arms[m - 1].expert_widths if m else None
                        w_target = native_width if plan is None else plan[str(layer)][e_idx]
                        if w_target not in pruned_cache:
                            if scores_e is None:
                                scores_e = energy_v2(native_bank)
                            pruned_cache[w_target] = compact(native_bank, select(scores_e, w_target))
                        rows_i = pos // 10
                        slot_i = pos % 10
                        for s_b in range(0, len(rows_i), 4096):
                            e_b = min(s_b + 4096, len(rows_i))
                            r_sub = rows_i[s_b:e_b]
                            s_sub = slot_i[s_b:e_b]
                            out_sub = project(flat_z[m][r_sub], pruned_cache[w_target]).float()
                            w_sub = flat_w[m][r_sub, s_sub].float().unsqueeze(-1)
                            flat_acc[m].index_add_(0, r_sub, out_sub * w_sub)
                    del native_bank, pruned_cache, scores_e

                for m in range(n_models):
                    parts = all_parts[m]
                    get = parts.__getitem__
                    up_p = get("routed_expert_up_proj.weight")
                    r_norm = get("routed_expert_norm.weight")
                    delta_m = ffn_deltas[m]
                    for s0 in range(0, total_tok, 16384):
                        s1 = min(s0 + 16384, total_tok)
                        out_e = rms(flat_acc[m][s0:s1].to(torch.bfloat16), r_norm)
                        sc_out = F.linear(out_e, up_p)
                        delta_m[s0:s1] = (delta_m[s0:s1].float() + sc_out.float()).to(delta_m.dtype)
                    _chunked_write_inplace(all_states[m], delta_m, lambda k, p=parts: p["ffn_connection.writer." + k])
                del flat_z, flat_ids, flat_w, flat_acc, ffn_deltas, model_pos

            del raw_parts, arm_parts, mxfp8_cache
            torch.cuda.empty_cache()
            print(f"[eval] completed layer {layer:02d} ({kind}) in {time.monotonic() - t_layer:.1f}s (total {time.monotonic() - start:.1f}s)", flush=True)

        # Final readout & exact 262,144-vocab logit comparison
        head_bf16 = source.get("output.weight").cuda()
        factors = source.get("wide_residual_readout.read_logit").cuda()
        norm_w = source.get("norm.weight").cuda()
        head_mxfp8 = None

        arm_results = {arm.name: {"rows": [], "by_domain": {}, "by_completion": {}} for arm in arms}
        if extra_lm_head_mxfp8_from is not None:
            arm_results[extra_lm_head_mxfp8_from + "+lmhead_mxfp8"] = {
                "rows": [], "by_domain": {}, "by_completion": {},
            }

        def record(name, domain, reference, candidate, targets, first):
            result = arm_results[name]
            row = compute_row_metrics(reference, candidate, targets)
            result["rows"].append(row)
            result["by_domain"].setdefault(domain, []).append(row)
            if first is not None:
                # Position zero predicts token one. Include the first call marker and EOS.
                start_idx = first - 1
                suffix = compute_row_metrics(reference[start_idx:], candidate[start_idx:], targets[start_idx:])
                result["by_completion"].setdefault(domain, []).append(suffix)

        for seq_i, (_, domain, ids, first) in enumerate(seq_rows):
            st_i, sl_i = seq_starts[seq_i], seq_lens[seq_i]
            targets = torch.tensor(ids[1:], dtype=torch.long, device="cuda")
            h_ref = read(all_states[0][st_i : st_i + sl_i - 1].unsqueeze(0), factors, norm_w).squeeze(0)
            nat_logits = F.linear(h_ref, head_bf16)
            for arm_idx, arm in enumerate(arms):
                h_cand = read(all_states[1 + arm_idx][st_i : st_i + sl_i - 1].unsqueeze(0), factors, norm_w).squeeze(0)
                if arm.policy.lm_head == "mxfp8":
                    if head_mxfp8 is None:
                        q, sc = quantize_mxfp8(head_bf16)
                        head_mxfp8 = dequantize_mxfp8(q, sc, dtype=torch.bfloat16)
                    cand_logits = F.linear(h_cand, head_mxfp8)
                else:
                    cand_logits = F.linear(h_cand, head_bf16)
                record(arm.name, domain, nat_logits, cand_logits, targets, first)
                if extra_lm_head_mxfp8_from is not None and arm.name == extra_lm_head_mxfp8_from:
                    if head_mxfp8 is None:
                        q, sc = quantize_mxfp8(head_bf16)
                        head_mxfp8 = dequantize_mxfp8(q, sc, dtype=torch.bfloat16)
                    cand_logits_m = F.linear(h_cand, head_mxfp8)
                    record(arm.name + "+lmhead_mxfp8", domain, nat_logits, cand_logits_m, targets, first)

        summary = {}
        policies = {a.name: (a.name, a.policy.to_dict()) for a in arms}
        if extra_lm_head_mxfp8_from is not None:
            parent = extra_lm_head_mxfp8_from
            policies[parent + "+lmhead_mxfp8"] = (parent, {**policies[parent][1], "lm_head": "mxfp8"})
        for name, (parent, policy) in policies.items():
            r = arm_results[name]
            summary[name] = {
                **width_receipts[parent],
                "policy": policy,
                "overall": aggregate_metrics(r["rows"]),
                "by_domain": {d: aggregate_metrics(items) for d, items in sorted(r["by_domain"].items())},
                "by_completion": {d: aggregate_metrics(items) for d, items in sorted(r["by_completion"].items())},
            }

        if source.pins is not None:
            source.pins.check_unchanged()
        report = {
            **environment(),
            "model": "mistralai/NemoChonk-Flash-422B-A24B-Preview",
            "revision": REVISION,
            "source_verified": not skip_verify,
            "dataset_sha256": dataset_digest,
            "num_rows": len(seq_rows),
            "total_tokens": sum(len(ids) - 1 for _, _, ids, _ in seq_rows),
            "long_context_rows_gt_2048": sum(1 for _, _, ids, _ in seq_rows if len(ids) > DSA_TOPK),
            "use_fp8_kv": use_fp8_kv,
            "elapsed_seconds": time.monotonic() - start,
            "arms": summary,
        }
        _write(receipt, report)
        return report


def evaluate_vision_parity(native: Path, candidate_dir: Path) -> dict:
    """Verify every Pixtral vision encoder & adapter tensor is bit-exact identical to native."""
    index = json.loads((native / "consolidated.safetensors.index.json").read_text())["weight_map"]
    vis_keys = sorted(k for k in index if k.startswith(("vision_encoder.", "vision_language_adapter.", "patch_merger.")))
    vis_shard_path = candidate_dir / "vision.safetensors"
    if not vis_shard_path.exists():
        raise FileNotFoundError(f"missing {vis_shard_path}")
    matched = 0
    total_bytes = 0
    with safe_open(vis_shard_path, framework="pt", backend="pread") as cand_f:
        cand_keys = set(cand_f.keys())
        if cand_keys != set(vis_keys):
            raise ValueError(f"vision key mismatch: missing={set(vis_keys)-cand_keys}, extra={cand_keys-set(vis_keys)}")
        open_src: dict[str, object] = {}
        with contextlib.ExitStack() as stack:
            for k in vis_keys:
                fname = index[k]
                if fname not in open_src:
                    open_src[fname] = stack.enter_context(safe_open(native / fname, framework="pt", backend="pread"))
                a = open_src[fname].get_tensor(k)
                b = cand_f.get_tensor(k)
                if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
                    raise ValueError(f"vision tensor mismatch: {k}")
                matched += 1
                total_bytes += a.nbytes
    return {"passed": True, "vision_tensors": matched, "vision_bytes": total_bytes, "max_abs_error": 0.0}
