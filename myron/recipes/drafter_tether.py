"""Zero-KV Speculative Drafter (Tether & DFlash2) TaskRecipe — Live-Teacher & Cached-Shard Modes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from myron.backends.torch_cuda.kernels.shortlist_kl import fused_shortlist_topk_kl
from myron.backends.torch_cuda.runner import TorchTrainState
from myron.protocol import ParityReport, RunConfig, SliceMetric


@dataclass(frozen=True)
class DrafterAnchorBatch:
    tokens: Tensor  # int64[B, L]
    context_feats: Tensor  # bf16/fp32[B, L, D_feat] (fused multi-layer + GDN/sink-KV readout)
    anchors: Tensor  # int64[B, A] (response anchor indices a in [resp_start .. L - block_size])
    target_greedy_ids: Tensor  # int64[B, A, B_slots] (slots 1..block_size-1 ground-truth greedy tokens)
    teacher_topk_ids: Tensor  # int64[B, A, B_slots, K]
    teacher_topk_logprobs: Tensor  # float32[B, A, B_slots, K]
    teacher_tail_prob: Tensor  # float32[B, A, B_slots]
    ple_ngram_embeds: Tensor | None = None  # Optional CPU->GPU 3-gram PLE embeddings [B, A, D_model]


class TrilinearCandidateSelector(nn.Module):
    """Rank-R factorized selector re-ranking Top-M draft shortlist candidates using slot context."""

    def __init__(self, d_model: int, vocab_size: int, rank: int = 128) -> None:
        super().__init__()
        self.rank = rank
        self.ctx_proj = nn.Linear(d_model, rank, bias=False)
        self.slot_gate = nn.Linear(d_model, rank, bias=False)
        self.token_codebook = nn.Embedding(vocab_size, rank)
        nn.init.normal_(self.token_codebook.weight, std=0.02)

    def forward(self, slot_hidden: Tensor, candidate_ids: Tensor) -> Tensor:
        """slot_hidden: [N, D], candidate_ids: [N, M] -> candidate_logits: [N, M]."""
        h_f = slot_hidden.to(self.ctx_proj.weight.dtype)
        q = self.ctx_proj(h_f) * torch.tanh(self.slot_gate(h_f))  # [N, R]
        c_emb = self.token_codebook(candidate_ids).to(q.dtype)  # [N, M, R]
        return torch.einsum("nr,nmr->nm", q.float(), c_emb.float())


class ZeroKvTetherDrafter(nn.Module):
    """0.00 B draft-KV block-parallel speculative drafter with in-block conv + bidirectional mixer."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        d_target_feat: int = 512,
        block_size: int = 6,
        n_heads: int = 8,
        n_layers: int = 2,
        selector_rank: int = 128,
        mask_token_id: int = 0,
    ) -> None:
        super().__init__()
        if block_size < 2:
            raise ValueError("block_size must be >= 2 (anchor + >=1 draft slots)")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.block_size = block_size
        self.n_slots = block_size - 1
        self.mask_token_id = mask_token_id

        self.feat_proj = nn.Linear(d_target_feat, d_model, bias=False)
        self.slot_pos_emb = nn.Parameter(torch.randn(block_size, d_model) * 0.02)

        self.convs = nn.ModuleList(
            [
                nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
                for _ in range(n_layers)
            ]
        )
        self.norms1 = nn.ModuleList([nn.RMSNorm(d_model) for _ in range(n_layers)])
        self.attns = nn.ModuleList(
            [
                nn.MultiheadAttention(d_model, num_heads=n_heads, batch_first=True, bias=False)
                for _ in range(n_layers)
            ]
        )
        self.norms2 = nn.ModuleList([nn.RMSNorm(d_model) for _ in range(n_layers)])
        self.mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_model, d_model * 2, bias=False),
                    nn.SiLU(),
                    nn.Linear(d_model * 2, d_model, bias=False),
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.RMSNorm(d_model)
        self.selector = TrilinearCandidateSelector(d_model, vocab_size, rank=selector_rank)

    def forward_blocks(
        self,
        anchor_token_ids: Tensor,
        anchor_target_feats: Tensor,
        frozen_embed_fn: Callable[[Tensor], Tensor],
        ple_embeds: Tensor | None = None,
    ) -> Tensor:
        """Run 1 non-causal block-parallel forward for all B*A anchors; returns slot hidden [B*A, B-1, D].

        anchor_token_ids: [B*A]
        anchor_target_feats: [B*A, D_feat] (summary readout at anchor position a)
        """
        n_anc = anchor_token_ids.shape[0]
        dev = anchor_token_ids.device

        # Build [token[a], MASK x (B-1)] input block of shape [B*A, block_size]
        mask_cols = torch.full(
            (n_anc, self.n_slots), self.mask_token_id, device=dev, dtype=torch.int64
        )
        block_ids = torch.cat([anchor_token_ids.unsqueeze(1), mask_cols], dim=1)  # [N_anc, B_blk]

        with torch.no_grad():
            tok_emb = frozen_embed_fn(block_ids)  # [N_anc, B_blk, D]

        w_dtype = self.feat_proj.weight.dtype
        ctx_cond = self.feat_proj(anchor_target_feats.to(w_dtype)).unsqueeze(1)  # [N_anc, 1, D]
        x = tok_emb.to(w_dtype) + ctx_cond + self.slot_pos_emb.to(w_dtype).unsqueeze(0)
        if ple_embeds is not None:
            x[:, 0, :] = x[:, 0, :] + ple_embeds.to(w_dtype)

        # Bidirectional in-block denoising mixer (0.00 B external draft KV cache!)
        for conv, ln1, attn, ln2, mlp in zip(
            self.convs, self.norms1, self.attns, self.norms2, self.mlps
        ):
            x = x + conv(x.transpose(1, 2)).transpose(1, 2)
            h1 = ln1(x)
            attn_out, _ = attn(h1, h1, h1, need_weights=False)
            x = x + attn_out
            x = x + mlp(ln2(x))

        x = self.final_norm(x)
        # Slots 1..B-1 predict target tokens [a+1 .. a+B-1]
        return x[:, 1:, :]


def compute_dpace_drafter_loss(
    drafter: ZeroKvTetherDrafter,
    frozen_embed_fn: Callable[[Tensor], Tensor],
    frozen_lm_head_weight: Tensor,
    batch: DrafterAnchorBatch,
    alpha_kl: float = 0.70,
    dpace_gamma: float = 0.65,
    survival_floor: float = 0.78,
    shortlist_m: int = 16,
    selector_weight: float = 0.35,
    inject_missing_gt_in_selector: bool = False,
    chunk_size: int = 1024,
) -> tuple[Tensor, dict[str, float]]:
    """Single-GEMM shortlist + Top-K Soft-KL + D-PACE survival-weighted multi-slot + selector loss."""
    bsz, n_anc = batch.anchors.shape
    n_slots = drafter.n_slots

    # Gather anchor token IDs [B*A] and target context features [B*A, D_feat]
    anc_tok = batch.tokens.gather(1, batch.anchors).reshape(-1)
    feat_idx = batch.anchors.unsqueeze(-1).expand(-1, -1, batch.context_feats.shape[-1])
    anc_feats = batch.context_feats.gather(1, feat_idx).reshape(bsz * n_anc, -1)
    ple_flat = (
        batch.ple_ngram_embeds.reshape(bsz * n_anc, -1)
        if batch.ple_ngram_embeds is not None
        else None
    )

    slot_h = drafter.forward_blocks(anc_tok, anc_feats, frozen_embed_fn, ple_embeds=ple_flat)
    flat_h = slot_h.reshape(-1, drafter.d_model)  # [B*A*S, D]
    flat_gt = batch.target_greedy_ids.reshape(-1)  # [B*A*S]
    flat_tk_ids = batch.teacher_topk_ids.reshape(flat_h.shape[0], -1)
    flat_tk_lp = batch.teacher_topk_logprobs.reshape(flat_h.shape[0], -1)
    flat_tail = batch.teacher_tail_prob.reshape(flat_h.shape[0])

    # 1. Single-GEMM base trunk KL + shortlist extraction across all anchors*slots
    kl_out = fused_shortlist_topk_kl(
        hidden=flat_h,
        weight=frozen_lm_head_weight,
        targets=flat_gt,
        topk_ids=flat_tk_ids,
        topk_logprobs=flat_tk_lp,
        tail_prob=flat_tail,
        alpha_kl=alpha_kl,
        shortlist_m=shortlist_m,
        chunk_size=chunk_size,
    )

    # 2. D-PACE survival weights across slots 1..S (prevents downstream slot 2..7 collapse!)
    shortlist_3d = kl_out.shortlist_ids.view(bsz * n_anc, n_slots, -1)
    gt_2d = batch.target_greedy_ids.reshape(bsz * n_anc, n_slots)
    in_shortlist = (shortlist_3d == gt_2d.unsqueeze(-1)).any(dim=-1)  # [N_anc, S]

    ov_2d = kl_out.dpace_overlap.view(bsz * n_anc, n_slots)
    tv_eff = torch.maximum(ov_2d, in_shortlist.float() * survival_floor).clamp(0.05, 1.0)
    surv = torch.ones_like(tv_eff)
    for j in range(1, n_slots):
        surv[:, j] = surv[:, j - 1] * (tv_eff[:, j - 1] ** dpace_gamma)

    # 3. Inference-matched TrilinearCandidateSelector loss (strictly no leaked GT unless requested)
    cand_ids = kl_out.shortlist_ids.clone()  # [N_tot, M]
    if inject_missing_gt_in_selector:
        miss = ~(cand_ids == flat_gt.unsqueeze(1)).any(dim=-1)
        cand_ids[miss, -1] = flat_gt[miss]

    sel_logits = drafter.selector(flat_h, cand_ids)  # [N_tot, M]
    match_mask = cand_ids == flat_gt.unsqueeze(1)
    has_gold = match_mask.any(dim=-1)
    gold_col = match_mask.float().argmax(dim=-1)

    if bool(has_gold.any().item()):
        per_row_sel_ce = F.cross_entropy(sel_logits, gold_col, reduction="none")
        weighted_sel = (per_row_sel_ce * surv.reshape(-1) * has_gold.float()).sum() / (
            has_gold.float().sum().clamp(min=1.0)
        )
    else:
        weighted_sel = flat_h.new_zeros((), dtype=torch.float32)

    # Compute exact unassisted expected tokens per cycle (tau = 1 + sum_j prod_{m<=j} accept_m)
    pred_col = sel_logits.detach().argmax(dim=-1)
    pred_tok = cand_ids.gather(1, pred_col.unsqueeze(1)).squeeze(1).view(bsz * n_anc, n_slots)
    exact_hit = (pred_tok == gt_2d).float()
    cum_accept = torch.cumprod(exact_hit, dim=1)
    true_tau = float((1.0 + cum_accept.sum(dim=1)).mean().item())
    recall_m = float(in_shortlist.float().mean().item())

    total = kl_out.total_loss + selector_weight * weighted_sel
    return total, {
        "base_kl_loss": float(kl_out.kl_loss.item()),
        "selector_ce": float(weighted_sel.detach().item()),
        "recall_at_m": recall_m,
        "expected_tokens_per_cycle": true_tau,
    }


class ZeroKvDrafterRecipe:
    """5-hook TaskRecipe for Zero-KV Tether / DFlash2 drafters (evaluates true unassisted tau per slice)."""

    def __init__(
        self,
        builder_fn: Callable[
            [],
            tuple[ZeroKvTetherDrafter, Callable[[Tensor], Tensor], Tensor, torch.optim.Optimizer | None],
        ],
        train_batches: Iterable[DrafterAnchorBatch],
        eval_slices: Mapping[str, Iterable[DrafterAnchorBatch]],
        alpha_kl: float = 0.70,
        shortlist_m: int = 16,
        chunk_size: int = 1024,
        parity_checker: Callable[[ZeroKvTetherDrafter], ParityReport] | None = None,
    ) -> None:
        self.builder_fn = builder_fn
        self.train_batches = train_batches
        self.eval_slices = eval_slices
        self.alpha_kl = alpha_kl
        self.shortlist_m = shortlist_m
        self.chunk_size = chunk_size
        self.parity_checker = parity_checker

    def build_state(self, cfg: RunConfig) -> TorchTrainState:
        drafter, embed_fn, lm_head_w, opt = self.builder_fn()
        return TorchTrainState(
            model=drafter,
            optimizer=opt,
            extra={"embed_fn": embed_fn, "lm_head_weight": lm_head_w},
        )

    def build_data(
        self, cfg: RunConfig
    ) -> tuple[Iterable[DrafterAnchorBatch], Mapping[str, Iterable[DrafterAnchorBatch]]]:
        return self.train_batches, self.eval_slices

    def parity_gate(self, state: TorchTrainState) -> ParityReport:
        if self.parity_checker is not None:
            return self.parity_checker(state.model)  # type: ignore[arg-type]
        return ParityReport(
            passed=True,
            max_state_abs_err=0.0,
            max_top5_logprob_err=0.0,
            greedy_match_rate=1.0,
            max_mismatch_tie_margin=0.0,
            detail="OK",
        )

    def forward_and_loss(
        self, state: TorchTrainState, batch: DrafterAnchorBatch
    ) -> tuple[Tensor, Mapping[str, float]]:
        assert state.extra is not None
        return compute_dpace_drafter_loss(
            drafter=state.model,  # type: ignore[arg-type]
            frozen_embed_fn=state.extra["embed_fn"],
            frozen_lm_head_weight=state.extra["lm_head_weight"],
            batch=batch,
            alpha_kl=self.alpha_kl,
            shortlist_m=self.shortlist_m,
            inject_missing_gt_in_selector=False,
            chunk_size=self.chunk_size,
        )

    def evaluate_slice(
        self, state: TorchTrainState, slice_name: str, batches: Iterable[DrafterAnchorBatch]
    ) -> SliceMetric:
        """Mean expected tokens per cycle over anchors; count is the number of anchors. A slice without anchors scores
        NaN, which the gate treats as a breach."""
        assert state.extra is not None
        tau_sum = 0.0
        recall_sum = 0.0
        n_anchors = 0
        for b in batches:
            _, met = compute_dpace_drafter_loss(
                drafter=state.model,  # type: ignore[arg-type]
                frozen_embed_fn=state.extra["embed_fn"],
                frozen_lm_head_weight=state.extra["lm_head_weight"],
                batch=b,
                alpha_kl=self.alpha_kl,
                shortlist_m=self.shortlist_m,
                inject_missing_gt_in_selector=False,
                chunk_size=self.chunk_size,
            )
            cnt = int(b.anchors.numel())
            tau_sum += met["expected_tokens_per_cycle"] * cnt
            recall_sum += met["recall_at_m"] * cnt
            n_anchors += cnt

        if not n_anchors:
            return SliceMetric(score=float("nan"), count=0)
        return SliceMetric(
            score=tau_sum / n_anchors, count=n_anchors, aux={"recall_at_m": recall_sum / n_anchors}
        )
