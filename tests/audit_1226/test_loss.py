"""Audit 2026-12-26, area `loss`: tiled giant-vocab heads, top-K + tail KL, ULD, selected logprobs.

References written out in this file (fp64 torch math on the same rounded inputs):
- Cross entropy: F.cross_entropy(z, t, ignore_index) with z = h @ W^T (+ b), Gemma final-logit
  softcap z = c * tanh(z / c) applied to the logits before any temperature (HF Gemma2ForCausalLM
  softcaps in forward; temperature is a generation logits processor applied afterwards).
- Token-weighted mean: sum(w * nll) / sum(w) over valid tokens.
- Top-K + tail KL (Hinton et al. 2015, TRL GKD forward KL): KL(p_T || q_T) * T^2 over the K teacher
  buckets plus one tail bucket, with p_T = softmax(z_teacher / T) and q_T = softmax(z_student / T),
  0 * log 0 = 0 (xlogy), and the student tail mass computed exactly (masked logsumexp).
- selected logprobs: log_softmax(z, fp32).gather(target), argmax first index.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from myron.backends.torch_cuda.kernels.chunked_head import (
    chunked_frozen_head_logprobs,
    chunked_linear_cross_entropy,
    chunked_token_logprobs,
)
from myron.backends.torch_cuda.kernels.selected_logprobs import selected_logprobs
from myron.backends.torch_cuda.kernels.shortlist_kl import fused_shortlist_topk_kl
from myron.backends.torch_cuda.kernels.uld_loss import (
    AlignedSpan,
    align_token_byte_spans,
    hybrid_cross_tokenizer_uld_loss,
)
from myron.protocol import RunConfig
from myron.recipes.distill_offline import OfflineTopKBatch, OfflineTopKDistillRecipe
from myron.recipes.distill_online import OnlineOnPolicyDistillRecipe, OnPolicyDistillBatch

_CUDA_TRITON = (
    torch.cuda.is_available()
    and torch.version.cuda is not None
    and torch.cuda.get_device_capability()[0] >= 8
)
_DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
_REPO = Path(__file__).resolve().parents[2]


def _backends(dev: str) -> list[str]:
    return ["torch", "triton"] if (dev == "cuda" and _CUDA_TRITON) else ["torch"]


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.detach().double().cpu()
    b = b.detach().double().cpu()
    return float((a - b).norm() / b.norm().clamp_min(1e-12))


def _ref_logits(h, w, bias=None, softcap=None):
    z = h @ w.t()
    if bias is not None:
        z = z + bias
    if softcap:
        z = torch.tanh(z / softcap) * softcap
    return z


def _ref_topk_tail_kl(zs: torch.Tensor, ids, lp, pt, temp: float = 1.0) -> torch.Tensor:
    """Exact per-row forward KL over unique K buckets + tail, xlogy convention, fp64."""
    zs = zs.double()
    rows = []
    for r in range(zs.shape[0]):
        logq = (zs[r] / temp).log_softmax(-1)
        seen: list[int] = []
        lps: list[float] = []
        for j in range(ids.shape[1]):
            i = int(ids[r, j])
            if i in seen:
                continue
            # A slot with teacher logprob -inf stays its own zero-mass bucket (xlogy: it adds 0 and
            # its token is not in the tail), which is the partition the kernel's gradient optimises.
            seen.append(i)
            lps.append(float(lp[r, j]))
        idx = torch.tensor(seen, device=zs.device)
        lp_t = torch.tensor(lps, dtype=torch.float64, device=zs.device)
        mask = torch.ones_like(logq, dtype=torch.bool)
        mask[idx] = False
        log_qt = torch.logsumexp(logq[mask], 0)
        ptr = float(pt[r])
        p_t = lp_t.exp()
        kl = torch.where(p_t > 0, p_t * (lp_t - logq[idx]), torch.zeros_like(p_t)).sum()
        if ptr > 0:
            kl = kl + ptr * (torch.log(torch.tensor(ptr, dtype=torch.float64)) - log_qt)
        rows.append(kl * temp * temp)
    return torch.stack(rows)


class _TinyLM(nn.Module):
    def __init__(self, vocab: int, d: int, softcap: float | None = None, scale: float = 1.0):
        super().__init__()
        g = torch.Generator().manual_seed(17)
        self.embed = nn.Embedding(vocab, d)
        self.mix = nn.Linear(d, d, bias=False)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        with torch.no_grad():
            self.embed.weight.copy_(torch.randn(vocab, d, generator=g))
            self.mix.weight.copy_(torch.randn(d, d, generator=g) / d**0.5)
            self.lm_head.weight.copy_(torch.randn(vocab, d, generator=g) * scale)
        self.config = SimpleNamespace(final_logit_softcapping=softcap)

    def backbone(self, ids: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.mix(self.embed(ids)))

    def builder(self):
        return lambda: (self, self.backbone, self.lm_head.weight)


def _trainable_grad_norm(model: nn.Module) -> float:
    return float(
        sum(p.grad.double().pow(2).sum() for p in model.parameters() if p.grad is not None) ** 0.5
    )


# ============================================================================================
# loss01: Triton tiled head overflows int32 offsets once tile_rows * V >= 2**31
# ============================================================================================

_INT32_SCRIPT = textwrap.dedent(
    """
    import sys, torch
    sys.path.insert(0, {repo!r})
    from myron.backends.torch_cuda.kernels.chunked_head import chunked_token_logprobs
    v, rows, d = 524288, 4100, 32  # rows * v = 2_149_580_800 > 2**31 - 1
    torch.manual_seed(0)
    h = (torch.randn(rows, d, device="cuda") * 0.5).to(torch.bfloat16)
    w = (torch.randn(v, d, device="cuda") * 0.2).to(torch.bfloat16)
    t = torch.randint(0, v, (rows,), device="cuda")
    lp = chunked_token_logprobs(h, w, t, chunk_size=rows)  # backend="auto" picks Triton
    torch.cuda.synchronize()
    ref = chunked_token_logprobs(h[-8:], w, t[-8:], chunk_size=8, backend="torch")
    err = float((lp[-8:] - ref).abs().max())
    print("ERR", err)
    sys.exit(0 if err < 1e-3 else 3)
    """
)


@pytest.mark.skipif(not _CUDA_TRITON, reason="needs CUDA SM80+ for the Triton path")
def test_loss01_triton_head_int32_offset_overflow(tmp_path: Path) -> None:
    """chunk_size * V >= 2**31 (e.g. V=262144 with chunk_size >= 8192, or V=524288 with >= 4096).

    Current code: `row * vocab` in _lse_part_kernel / _lse_gold_finish_kernel /
    _softmax_grad_inplace_kernel is int32 -> 'an illegal memory access was encountered'.
    Runs in a subprocess (about 4.3 GB of GPU memory) so the sticky CUDA error cannot poison
    the rest of the session.
    """
    script = tmp_path / "int32_probe.py"
    script.write_text(_INT32_SCRIPT.format(repo=str(_REPO)))
    proc = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=600
    )
    tail = (proc.stdout + proc.stderr)[-600:]
    assert proc.returncode == 0, f"Triton head failed at rows*V >= 2**31:\n{tail}"


# ============================================================================================
# loss02: a target outside [0, V) that is not ignore_index is silently mis-scored
# ============================================================================================


@pytest.mark.parametrize("dev", _DEVICES)
def test_loss02_invalid_target_is_rejected(dev: str) -> None:
    """F.cross_entropy raises for a target outside [0, V) that is not ignore_index.

    Myron torch path clamps -1 to token 0 and trains toward token 0; the Triton path scores the
    row as log p = 0 but still counts it in the mean, and its gradient uses lse = 0
    (prob = exp(z) unnormalised): measured |dH[row]| = 260.6 vs 0.12 on the torch path.
    Reference behaviour: raise (or at minimum treat both paths the same as ignore_index).
    """
    torch.manual_seed(0)
    n, v, d = 8, 5000, 32
    h = torch.randn(n, d, device=dev)
    w = torch.randn(v, d, device=dev) * 0.2
    t = torch.randint(0, v, (n,), device=dev)
    t[3] = -1
    for be in _backends(dev):
        with pytest.raises((ValueError, RuntimeError, IndexError)):
            loss = chunked_linear_cross_entropy(h.clone().requires_grad_(True), w, t, backend=be)
            loss.backward()
        with pytest.raises((ValueError, RuntimeError, IndexError)):
            chunked_token_logprobs(h, w, t, backend=be)


# ============================================================================================
# loss03: one -inf teacher logprob zeroes the whole row's top-K KL value
# ============================================================================================


@pytest.mark.parametrize("dev", _DEVICES)
def test_loss03_neg_inf_teacher_logprob_zeroes_row_kl(dev: str) -> None:
    """exp(clamp(-inf, -80)) * (-inf - logq) = -inf, then `.clamp(min=0.0)` turns the row KL to 0.

    Reference (xlogy, 0 * log 0 = 0): the slot contributes nothing and the row keeps its KL.
    Measured: Myron kl_loss = 0.0 vs reference 2.2339.
    """
    torch.manual_seed(0)
    n, v, d, k = 4, 300, 16, 8
    h = torch.randn(n, d, device=dev)
    w = torch.randn(v, d, device=dev) * 0.5
    t = torch.zeros(n, dtype=torch.long, device=dev)
    tk_lp, tk_ids = (torch.randn(n, v, device=dev) * 2).log_softmax(-1).topk(k, -1)
    tk_lp[:, -1] = -float("inf")
    pt = (1 - tk_lp.exp().sum(-1)).clamp(0, 1)
    out = fused_shortlist_topk_kl(h, w, t, tk_ids, tk_lp, pt, alpha_kl=1.0)
    ref = _ref_topk_tail_kl(h.double() @ w.double().t(), tk_ids, tk_lp, pt).mean()
    assert float(out.kl_loss) == pytest.approx(float(ref), rel=1e-4)


# ============================================================================================
# loss04: offline top-K distillation tempers only the student
# ============================================================================================


@pytest.mark.parametrize("use_uld", [False, True])
def test_loss04_offline_temperature_applied_to_teacher_too(use_uld: bool, tmp_path: Path) -> None:
    """Shards hold teacher log_softmax(z_t) at T=1 (data.capture_topk_shards); the recipe passes
    `temperature` only to the student side of fused_shortlist_topk_kl / ULD.

    Reference (Hinton; TRL GKD/GOLD divide BOTH logits by T): with student == teacher and K = V,
    KL(softmax(z/T) || softmax(z/T)) = 0 and its gradient vanishes for every T. Myron instead
    minimises KL(p_1 || q_T): the optimum is z_student = T * z_teacher, so T=2 trains a student
    twice as sharp as the teacher. A fix may also reject temperature != 1 for T=1 shards.
    """
    v, d, L = 64, 16, 9
    model = _TinyLM(v, d)
    ids = torch.randint(0, v, (1, L), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        z = model.backbone(ids[:, :-1]) @ model.lm_head.weight.t()
        lp_full = z.log_softmax(-1)  # what capture_topk_shards stores (T = 1)
        tk_lp, tk_ids = lp_full.topk(v, dim=-1)
    batch = OfflineTopKBatch(
        input_ids=ids,
        labels=ids.clone(),
        topk_ids=tk_ids,
        topk_logprobs=tk_lp,
        tail_prob=torch.zeros(1, L - 1),
        aligned_spans=tuple(AlignedSpan(i, i + 1, i, i + 1) for i in range(L - 1)) if use_uld else None,
    )
    kw = {}
    if use_uld:
        kw["t2s_vocab_map"] = torch.arange(v)
    try:
        recipe = OfflineTopKDistillRecipe(
            model_builder=model.builder(),
            train_batches=[batch],
            eval_slices={},
            alpha_kl=1.0,
            temperature=2.0,
            **kw,
        )
        state = recipe.build_state(RunConfig(run_dir=tmp_path))
        loss, _ = recipe.forward_and_loss(state, batch)
    except ValueError:
        return  # rejecting T != 1 on T=1 shards is an acceptable fix
    loss.backward()
    if use_uld:
        # ULD total = matched_weight * matched_kl + unmatched_ot_weight * ot; both are 0 at p == q
        assert float(loss) < 1e-5, f"ULD distill loss at student == teacher, T=2: {float(loss):.4e}"
    gnorm = _trainable_grad_norm(model)
    assert gnorm < 1e-4, f"distillation gradient at student == teacher, T=2: {gnorm:.4e}"


# ============================================================================================
# loss05: online distillation ignores final_logit_softcapping (Gemma-2/3 style heads)
# ============================================================================================


def test_loss05_online_distill_applies_logit_softcap(tmp_path: Path) -> None:
    """OnlineOnPolicyDistillRecipe never reads final_logit_softcapping: build_state stores no
    softcap, extract_topk_from_model, greedy_or_sampled_rollout, the fused KL call and
    evaluate_slice all score raw logits. SFT/offline/GRPO recipes do softcap.

    Reference: HF Gemma2ForCausalLM.logits = c * tanh(z / c). An external teacher scorer that
    returns those (correct) logprobs for the same weights must give zero KL and zero gradient at
    student == teacher.
    """
    v, d, P, C, cap = 64, 16, 5, 6, 3.0
    model = _TinyLM(v, d, softcap=cap, scale=4.0)  # logits well outside [-cap, cap]

    def teacher_scorer(full_ids: torch.Tensor, comp_len: int):
        with torch.no_grad():
            z = model.backbone(full_ids[:, :-1]) @ model.lm_head.weight.t()
            z = torch.tanh(z / cap) * cap
            lp = z.log_softmax(-1)[:, -comp_len:, :]
            tk_lp, tk_ids = lp.topk(v, dim=-1)
        return tk_ids, tk_lp, torch.zeros(lp.shape[:2])

    g = torch.Generator().manual_seed(5)
    batch = OnPolicyDistillBatch(
        prompt_ids=torch.randint(0, v, (1, P), generator=g),
        static_completion_ids=torch.randint(0, v, (1, C), generator=g),
    )
    recipe = OnlineOnPolicyDistillRecipe(
        model_builder=model.builder(),
        train_batches=[batch],
        eval_slices={},
        teacher_scorer=teacher_scorer,
        lmbda_on_policy=0.0,
        alpha_kl=1.0,
        temperature=1.0,
        mask_after_eos=False,  # plumbing: _TinyLM has no EOS id and the check is EOS-independent
    )
    state = recipe.build_state(RunConfig(run_dir=tmp_path))
    loss, met = recipe.forward_and_loss(state, batch)
    loss.backward()
    gnorm = _trainable_grad_norm(model)
    assert met["kl_loss"] < 1e-5 and gnorm < 1e-4, (
        f"softcapped teacher == student but kl={met['kl_loss']:.4e}, grad norm={gnorm:.4e}"
    )


# ============================================================================================
# loss06: student tail mass 1 - sum(q_topk) cancels in fp32 and is clamped at 1e-7
# ============================================================================================


def test_loss06_student_tail_mass_precision() -> None:
    """q_tail = (1 - q_topk.sum()).clamp(min=1e-7) loses the tail once it drops below ~1e-7
    (fp32 cancellation, then the clamp). An overconfident student is exactly where the tail
    term matters. Reference computes log q_tail = logsumexp of the non-top-K logits.

    Measured (V=1000, teacher p_tail=1e-3, student top-1 logit gap 25 -> true q_tail=1.39e-8):
    KL Myron 8.2109e-03 vs reference 1.0186e-02 (-19.4 %); d/dh 9.766e-04 vs 1.000e-03 (-2.3 %).
    """
    v = 1000
    w = torch.zeros(v, 4)
    w[0, 0] = 1.0
    h = torch.zeros(1, 4)
    h[0, 0] = 25.0
    ids = torch.tensor([[0]])
    p_tail = torch.tensor([1e-3])
    lp = torch.log(1 - p_tail)[:, None]
    out = fused_shortlist_topk_kl(h, w, torch.tensor([0]), ids, lp, p_tail, alpha_kl=1.0)
    ref = _ref_topk_tail_kl(h.double() @ w.double().t(), ids, lp, p_tail).mean()
    assert float(out.kl_loss) == pytest.approx(float(ref), rel=1e-2)


# ============================================================================================
# coverage: correct
# Everything below passed on the current code (CPU + GB10 CUDA, torch and Triton backends).
# Measured worst rel-L2 errors vs fp64 reference: fp32 <= 1e-6 (loss, dH, dW, dB), bf16 inputs
# <= 3e-3 for gradients and <= 3e-4 for loss / logp (one bf16 rounding of logits / gradient tile,
# same as HF's bf16 lm_head output).
# ============================================================================================


_CE_SHAPES = [(1, 5003, 64, 16), (37, 5003, 64, 16), (130, 6151, 48, 50)]


@pytest.mark.parametrize("dev", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("softcap", [None, 30.0])
@pytest.mark.parametrize("use_bias", [False, True])
def test_cov_chunked_ce_matches_torch_reference(dev, dtype, softcap, use_bias) -> None:
    tol = 1e-5 if dtype == torch.float32 else 6e-3
    for be in _backends(dev):
        for n, v, d, chunk in _CE_SHAPES:
            g = torch.Generator().manual_seed(n + v)
            h = (torch.randn(n, d, generator=g) * 0.5).to(dev, dtype)
            w = (torch.randn(v, d, generator=g) * 0.2).to(dev, dtype)
            b = (torch.randn(v, generator=g) * 0.3).to(dev, dtype) if use_bias else None
            t = torch.randint(0, v, (n,), generator=g)
            t[torch.rand(n, generator=g) < 0.3] = -100
            if n == 1:
                t[0] = 7
            t = t.to(dev)
            tw = (torch.rand(n, generator=g) + 0.25).to(dev) if use_bias else None
            h1, w1 = h.clone().requires_grad_(True), w.clone().requires_grad_(True)
            b1 = b.clone().requires_grad_(True) if b is not None else None
            loss = chunked_linear_cross_entropy(
                h1, w1, t, bias=b1, chunk_size=chunk, token_weights=tw, logit_softcap=softcap, backend=be
            )
            loss.backward()
            h2, w2 = h.double().requires_grad_(True), w.double().requires_grad_(True)
            b2 = b.double().requires_grad_(True) if b is not None else None
            nll = F.cross_entropy(_ref_logits(h2, w2, b2, softcap), t, ignore_index=-100, reduction="none")
            wv = (t != -100).double() * (tw.double() if tw is not None else 1.0)
            ref = (nll * wv).sum() / wv.sum()
            ref.backward()
            assert _rel_l2(loss, ref) < tol
            assert _rel_l2(h1.grad, h2.grad) < tol
            assert _rel_l2(w1.grad, w2.grad) < tol
            if b is not None:
                assert _rel_l2(b1.grad, b2.grad) < tol


@pytest.mark.parametrize("dev", _DEVICES)
def test_cov_chunked_ce_all_ignored_returns_zero_and_zero_grad(dev) -> None:
    # F.cross_entropy(reduction="mean") gives NaN here; Myron returns 0 and zero grads (by design).
    h = torch.randn(5, 8, device=dev, requires_grad=True)
    w = torch.randn(5000, 8, device=dev, requires_grad=True)
    t = torch.full((5,), -100, device=dev)
    for be in _backends(dev):
        loss = chunked_linear_cross_entropy(h, w, t, backend=be)
        loss.backward()
        assert float(loss) == 0.0 and float(h.grad.abs().sum()) == 0.0 and float(w.grad.abs().sum()) == 0.0
        h.grad = w.grad = None


@pytest.mark.parametrize("dev", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("softcap", [None, 30.0])
@pytest.mark.parametrize("frozen", [False, True])
def test_cov_token_logprobs_match_log_softmax_gather(dev, dtype, softcap, frozen) -> None:
    tol = 1e-5 if dtype == torch.float32 else 6e-3
    for be in _backends(dev):
        for n, v, d, chunk in _CE_SHAPES:
            g = torch.Generator().manual_seed(9 + n + v)
            h = (torch.randn(n, d, generator=g) * 0.5).to(dev, dtype)
            w = (torch.randn(v, d, generator=g) * 0.2).to(dev, dtype)
            t = torch.randint(0, v, (n,), generator=g)
            t[torch.rand(n, generator=g) < 0.25] = -100
            if n == 1:
                t[0] = 3
            t = t.to(dev)
            gout = torch.randn(n, generator=g).to(dev)
            h1 = h.clone().requires_grad_(True)
            if frozen:
                w1 = None
                lp = chunked_frozen_head_logprobs(h1, w, t, chunk_size=chunk, logit_softcap=softcap, backend=be)
            else:
                w1 = w.clone().requires_grad_(True)
                lp = chunked_token_logprobs(h1, w1, t, chunk_size=chunk, logit_softcap=softcap, backend=be)
            (lp * gout).sum().backward()
            h2 = h.double().requires_grad_(True)
            w2 = w.double().requires_grad_(not frozen)
            z = _ref_logits(h2, w2, None, softcap)
            valid = t != -100
            ref = torch.where(valid, z.log_softmax(-1).gather(1, t.clamp(min=0)[:, None])[:, 0], 0 * z[:, 0])
            (ref * gout.double()).sum().backward()
            assert _rel_l2(lp, ref) < tol
            assert _rel_l2(h1.grad, h2.grad) < tol
            if w1 is not None:
                assert _rel_l2(w1.grad, w2.grad) < tol


def _kl_dense_ref(z, ids, lp, pt, t, alpha, temp, w_tok=None, a_tok=None):
    valid = (t != -100).double()
    wv = valid if w_tok is None else valid * w_tok.double()
    ce = F.cross_entropy(z, t, ignore_index=-100, reduction="none")
    lq = (z / temp).log_softmax(-1).gather(1, ids)
    q_tail = (1 - lq.exp().sum(-1)).clamp(min=1e-7)
    kl = (lp.double().exp() * (lp.double() - lq)).sum(-1)
    kl = kl + torch.where(pt > 1e-8, pt.double() * (pt.double().clamp_min(1e-12).log() - q_tail.log()), 0 * kl)
    kl = kl * temp * temp
    a = alpha if a_tok is None else a_tok.double()
    tot = (1 - a) * ce + a * kl
    s = wv.sum()
    return (tot * wv).sum() / s, (ce * wv).sum() / s, (kl * wv).sum() / s


@pytest.mark.parametrize("dev", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("temp", [1.0, 2.0])
@pytest.mark.parametrize("softcap", [None, 30.0])
@pytest.mark.parametrize("per_tok", [False, True])
def test_cov_shortlist_kl_matches_dense_autograd(dev, dtype, temp, softcap, per_tok) -> None:
    """Forward KL(p||q_T) * T^2 over K + tail, CE at T=1, softcap before temperature; the
    hand-written gradient (tail_scale = 1 - p_tail / q_tail, top-K correction) equals autograd."""
    tol = 1e-5 if dtype == torch.float32 else 6e-3
    for n, v, d, k, chunk in [(1, 503, 32, 8, 16), (37, 1003, 32, 16, 16), (64, 5003, 48, 64, 20)]:
        for alpha in (0.5, 1.0):
            g = torch.Generator().manual_seed(7 + n + v + k)
            h = (torch.randn(n, d, generator=g) * 0.5).to(dev, dtype)
            w = (torch.randn(v, d, generator=g) * 0.3).to(dev, dtype)
            t = torch.randint(0, v, (n,), generator=g)
            t[torch.rand(n, generator=g) < 0.2] = -100
            if n == 1:
                t[0] = 1
            t = t.to(dev)
            lp_full = (torch.randn(n, v, generator=g) * 2 / temp).log_softmax(-1)
            tk_lp, tk_ids = lp_full.topk(k, -1)
            pt = (1 - tk_lp.exp().sum(-1)).clamp(0, 1)
            tk_lp, tk_ids, pt = tk_lp.to(dev), tk_ids.to(dev), pt.to(dev)
            w_tok = (torch.rand(n, generator=g) + 0.5).to(dev) if per_tok else None
            a_tok = torch.rand(n, generator=g).to(dev) if per_tok else None
            h1, w1 = h.clone().requires_grad_(True), w.clone().requires_grad_(True)
            out = fused_shortlist_topk_kl(
                h1, w1, t, tk_ids, tk_lp, pt, alpha_kl=alpha, temperature=temp, chunk_size=chunk,
                token_weights=w_tok, token_alpha_kl=a_tok, logit_softcap=softcap,
            )
            out.total_loss.backward()
            h2, w2 = h.double().requires_grad_(True), w.double().requires_grad_(True)
            tot, ce, kl = _kl_dense_ref(_ref_logits(h2, w2, None, softcap), tk_ids, tk_lp, pt, t, alpha, temp, w_tok, a_tok)
            tot.backward()
            assert _rel_l2(out.total_loss, tot) < tol
            assert _rel_l2(out.ce_loss, ce) < tol
            assert _rel_l2(out.kl_loss, kl) < tol
            assert _rel_l2(h1.grad, h2.grad) < tol
            assert _rel_l2(w1.grad, w2.grad) < tol


@pytest.mark.parametrize("dev", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_cov_selected_logprobs_exact(dev, dtype) -> None:
    for be in ["torch"] + (["triton"] if dev == "cuda" and _CUDA_TRITON else []):
        for n, v in [(70, 40000), (65, 131072 + 5)]:
            g = torch.Generator().manual_seed(n + v)
            z = (torch.randn(n, v, generator=g) * 4).to(dev, dtype)
            t = torch.randint(0, v, (n,), generator=g).to(dev)
            lp, best = selected_logprobs(z, t, backend=be)
            ref = z.double().log_softmax(-1).gather(1, t[:, None])[:, 0]
            assert float((lp.double() - ref).abs().max()) < 1e-4
            assert torch.equal(best.cpu(), z.double().argmax(-1).cpu())


def test_cov_offline_distill_zero_grad_at_teacher_t1_and_softcap(tmp_path: Path) -> None:
    """Offline KD at T=1 with a softcapped head: student == teacher gives zero gradient."""
    v, d, L, cap = 64, 16, 9, 3.0
    model = _TinyLM(v, d, softcap=cap, scale=4.0)
    ids = torch.randint(0, v, (1, L), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        z = model.backbone(ids[:, :-1]) @ model.lm_head.weight.t()
        tk_lp, tk_ids = (torch.tanh(z / cap) * cap).log_softmax(-1).topk(v, dim=-1)
    batch = OfflineTopKBatch(ids, ids.clone(), tk_ids, tk_lp, torch.zeros(1, L - 1))
    recipe = OfflineTopKDistillRecipe(model.builder(), [batch], {}, alpha_kl=1.0, temperature=1.0)
    state = recipe.build_state(RunConfig(run_dir=tmp_path))
    loss, _ = recipe.forward_and_loss(state, batch)
    loss.backward()
    assert _trainable_grad_norm(model) < 1e-4


def _uld_reference(h, w, t, spans, t_ids, t_lp, t_tail, vmap, alpha, mw, ow, temp):
    """Independent fp64 rewrite of the documented hybrid ULD objective (Myron's own spec)."""
    z = (h @ w.t()).double()
    ce = F.cross_entropy(z, t, ignore_index=-100)
    # A span is predicted by the rows just before it (distill-1): the student row s_start-1, the teacher row t_start-1.
    sp = [s for s in spans if s.s_start > 0 and s.t_start > 0 and int(t[s.s_start - 1]) != -100]
    s_idx = torch.tensor([s.s_start - 1 for s in sp])
    t_idx = torch.tensor([s.t_start - 1 for s in sp])
    u = z[s_idx] / temp
    logq = u.log_softmax(-1)
    lp = t_lp[t_idx].double()
    p = lp.exp()
    ids = t_ids[t_idx]
    m = vmap[ids]
    matched = m >= 0
    lq_m = logq.gather(1, m.clamp(min=0))
    m_t = (p * matched).sum(-1).clamp(0, 1)
    m_s = (lq_m.exp() * matched).sum(-1).clamp(0, 1 - 1e-7)
    rem_t, rem_s = (1 - m_t), (1 - m_s).clamp(min=1e-7)
    kl = (torch.where(matched, p * (lp - lq_m), 0 * p)).sum(-1)
    kl = kl + torch.where(rem_t > 1e-8, rem_t * (rem_t.clamp_min(1e-12).log() - rem_s.log()), 0 * rem_t)
    matched_mean = kl.clamp(min=0).mean() * temp * temp
    k = ids.shape[1]
    q_sorted = logq.topk(k, -1).values.exp()
    q_tail = (1 - q_sorted.sum(-1)).clamp(0, 1)
    p_sorted = p.sort(-1, descending=True).values
    ot = ((p_sorted - q_sorted).abs().sum(-1) + (t_tail[t_idx].double() - q_tail).abs()).mean()
    return (1 - alpha) * ce + alpha * (mw * matched_mean + ow * ot)


@pytest.mark.parametrize("temp", [1.0, 2.0])
def test_cov_uld_matches_independent_reference(temp) -> None:
    g = torch.Generator().manual_seed(11)
    n, d, vs, vt, k = 12, 16, 97, 131, 8
    h = torch.randn(n, d, generator=g, dtype=torch.float64)
    w = torch.randn(vs, d, generator=g, dtype=torch.float64) * 0.5
    t = torch.randint(0, vs, (n,), generator=g)
    t[2] = -100
    spans = [AlignedSpan(i, i + 1, i, i + 1) for i in range(n)]
    lp_full = (torch.randn(n, vt, generator=g, dtype=torch.float64) * 2).log_softmax(-1)
    t_lp, t_ids = lp_full.topk(k, -1)
    t_tail = 1 - t_lp.exp().sum(-1)
    vmap = torch.full((vt,), -1, dtype=torch.long)
    vmap[: vt // 2] = torch.randperm(vs, generator=g)[: vt // 2]
    h1, w1 = h.clone().requires_grad_(True), w.clone().requires_grad_(True)
    out = hybrid_cross_tokenizer_uld_loss(h1, w1, t, spans, t_ids, t_lp, t_tail, vmap, temperature=temp, chunk_size=5)
    out.total_loss.backward()
    h2, w2 = h.clone().requires_grad_(True), w.clone().requires_grad_(True)
    ref = _uld_reference(h2, w2, t, spans, t_ids, t_lp, t_tail, vmap, 0.6, 1.0, 0.5, temp)
    ref.backward()
    assert _rel_l2(out.total_loss, ref) < 1e-5
    assert _rel_l2(h1.grad, h2.grad) < 1e-4
    assert _rel_l2(w1.grad, w2.grad) < 1e-4


def test_cov_byte_span_alignment() -> None:
    assert align_token_byte_spans([2, 2], [1, 3]) == [AlignedSpan(0, 2, 0, 2)]
    assert align_token_byte_spans([1, 1, 2], [2, 2]) == [AlignedSpan(0, 2, 0, 1), AlignedSpan(2, 3, 1, 2)]
    assert align_token_byte_spans([0, 3], [3]) == [AlignedSpan(0, 2, 0, 1)]
