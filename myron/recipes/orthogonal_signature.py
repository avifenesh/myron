"""Orthogonal Model-Signature ⊥ Prompt Disentangled TaskRecipe for LLM Authorship Attribution."""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from myron.backends.torch_cuda.runner import TorchTrainState
from myron.protocol import ParityReport, RunConfig, SliceMetric
from myron.recipes.signature_batching import SignatureBatching, plan_signature_chunks


@dataclass(frozen=True)
class SignatureBatch:
    input_ids: Tensor  # int64[B, T]
    attention_mask: Tensor  # int64[B, T]
    labels: Tensor  # int64[B] in 0..(n_target_classes + n_sibling_classes - 1)
    family_ids: Tensor  # int64[B] in 0..n_families-1 (for hard-sibling contrastive boost)
    prompt_group_ids: Tensor  # int64[B] (-1 when ungrouped, >=0 when grouped by prompt)


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, lambd: float) -> Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None]:
        return -ctx.lambd * grad_output, None


def grad_reverse(x: Tensor, lambd: float = 0.25) -> Tensor:
    return _GradReverse.apply(x, lambd)


class MultiDepthSpanReadout(nn.Module):
    """Extracts multi-depth + begin/mid/end positional span features in FP32 from any Transformer."""

    def __init__(
        self,
        hidden_size: int,
        depths: Sequence[int],
        drop_first_token: bool = True,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        if not depths:
            raise ValueError("depths must contain at least one layer index")
        self.hidden_size = hidden_size
        self.depths = tuple(int(d) for d in depths)
        self.drop_first_token = drop_first_token

        # Per-depth FP32 LayerNorms + 3 positional spans (begin, mid, end) + learned attention pool on top layer
        self.depth_norms = nn.ModuleList(
            [nn.LayerNorm(hidden_size, dtype=torch.float32) for _ in self.depths]
        )
        self.span_norms = nn.ModuleList(
            [nn.LayerNorm(hidden_size, dtype=torch.float32) for _ in range(4)]
        )
        self.attn_scorer = nn.Linear(hidden_size, 1, bias=False, dtype=torch.float32)
        self.dropout = nn.Dropout(dropout)
        self.out_dim = hidden_size * (len(self.depths) + 4)

    def forward(self, hidden_states: Sequence[Tensor], attention_mask: Tensor) -> Tensor:
        return self.dropout(self.pool(hidden_states, attention_mask))

    def pool(self, hidden_states: Sequence[Tensor], attention_mask: Tensor) -> Tensor:
        """Pool each row independently, before the minibatch dropout mask."""
        mask = attention_mask.to(dtype=torch.float32)
        if self.drop_first_token and mask.shape[1] >= 4:
            lengths = mask.sum(dim=1)
            can_drop = (lengths >= 3.0).unsqueeze(1)
            first_col = torch.zeros_like(mask[:, :1])
            dropped = torch.cat([first_col, mask[:, 1:]], dim=1)
            content_mask = torch.where(can_drop, dropped, mask)
        else:
            content_mask = mask

        denom = content_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        m3 = content_mask.unsqueeze(-1)

        parts: list[Tensor] = []
        max_idx = len(hidden_states) - 1
        for d_idx, norm in zip(self.depths, self.depth_norms):
            idx = min(max(d_idx, 0), max_idx)
            h = hidden_states[idx].float()
            pooled = (h * m3).sum(dim=1) / denom
            parts.append(norm(pooled))

        top_h = hidden_states[-1].float()
        B, T, H = top_h.shape

        # Learned attention pool over valid content tokens
        scores = self.attn_scorer(top_h).squeeze(-1)
        scores = scores.masked_fill(content_mask <= 0.0, -1e4)
        attn_w = torch.softmax(scores, dim=1).unsqueeze(-1)
        parts.append(self.span_norms[0]((top_h * attn_w).sum(dim=1)))

        # Positional thirds (begin / middle / end) per row's actual token length
        pos = torch.cumsum(content_mask, dim=1) - 0.5  # [B, T] in 0.5 .. L-0.5
        rel = pos / denom  # [B, T] in (0, 1)
        bounds = ((0.0, 1.0 / 3.0), (1.0 / 3.0, 2.0 / 3.0), (2.0 / 3.0, 1.01))
        for s_i, (lo, hi) in enumerate(bounds, start=1):
            sm = ((rel >= lo) & (rel < hi) & (content_mask > 0.0)).float()
            # Fallback to full content_mask on ultra-short sequences
            empty = sm.sum(dim=1, keepdim=True) < 1.0
            sm = torch.where(empty, content_mask, sm)
            s_pooled = (top_h * sm.unsqueeze(-1)).sum(dim=1) / sm.sum(dim=1, keepdim=True).clamp_min(1.0)
            parts.append(self.span_norms[s_i](s_pooled))

        return torch.cat(parts, dim=-1)


class OrthogonalSignatureHead(nn.Module):
    """Disentangles Model Signature u_sig ⊥ Prompt Topic u_prompt with Sub-Center ArcFace prototypes."""

    def __init__(
        self,
        in_dim: int,
        n_target_classes: int = 18,
        n_sibling_classes: int = 0,
        sig_dim: int = 384,
        prompt_dim: int = 256,
        sub_centers: int = 3,
        init_scale: float = 22.0,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.n_target_classes = n_target_classes
        self.n_sibling_classes = n_sibling_classes
        self.n_total_classes = n_target_classes + n_sibling_classes
        self.sig_dim = sig_dim
        self.prompt_dim = prompt_dim
        self.sub_centers = sub_centers

        self. trunk = nn.Sequential(
            nn.Linear(in_dim, sig_dim * 2, dtype=torch.float32),
            nn.GELU(),
            nn.LayerNorm(sig_dim * 2, dtype=torch.float32),
        )
        self.sig_proj = nn.Linear(sig_dim * 2, sig_dim, bias=False, dtype=torch.float32)
        self.prompt_proj = nn.Linear(sig_dim * 2, prompt_dim, bias=False, dtype=torch.float32)

        # Orthogonal initialization between signature and prompt rows
        with torch.no_grad():
            joint = torch.empty(sig_dim + prompt_dim, sig_dim * 2, dtype=torch.float32)
            nn.init.orthogonal_(joint)
            self.sig_proj.weight.copy_(joint[:sig_dim])
            self.prompt_proj.weight.copy_(joint[sig_dim:])

        self.prototypes = nn.Parameter(
            torch.randn(self.n_total_classes, sub_centers, sig_dim, dtype=torch.float32) * 0.02
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(init_scale), dtype=torch.float32))

        # Small adversarial prompt-leak probe operating on grad_reverse(u_sig) -> predicts u_prompt
        self.adv_sig_to_prompt = nn.Linear(sig_dim, prompt_dim, bias=False, dtype=torch.float32)

    def scale(self) -> Tensor:
        return self.logit_scale.exp().clamp(4.0, 48.0)

    def orthogonality_penalty(self) -> Tensor:
        ws = F.normalize(self.sig_proj.weight.float(), dim=-1)  # [Ds, H]
        wp = F.normalize(self.prompt_proj.weight.float(), dim=-1)  # [Dp, H]
        gram = ws @ wp.t()  # [Ds, Dp]
        return (gram * gram).mean()

    def forward(self, readout: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Returns (cos_logits [B, C_total], u_sig [B, Ds], u_prompt [B, Dp])."""
        z = self.trunk(readout.float())
        u_sig = F.normalize(self.sig_proj(z), dim=-1)
        u_prompt = F.normalize(self.prompt_proj(z), dim=-1)
        proto_norm = F.normalize(self.prototypes.float(), dim=-1)  # [C, M, Ds]
        sim_sub = torch.einsum("bd,cmd->bcm", u_sig, proto_norm)  # [B, C, M]
        cos_sim = sim_sub.max(dim=-1).values  # [B, C]
        return cos_sim, u_sig, u_prompt


class OrthogonalSignatureClassifier(nn.Module):
    """Wraps any HF backbone (DeBERTa, ModernBERT, Qwen3-Embedding, Qwen3/3.8/4) + MultiDepthSpanReadout + OrthoHead."""

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        depths: Sequence[int],
        n_target_classes: int = 18,
        n_sibling_classes: int = 0,
        sig_dim: int = 384,
        prompt_dim: int = 256,
        sub_centers: int = 3,
        drop_first_token: bool = True,
        dropout: float = 0.10,
        *,
        training_batching: SignatureBatching | None = None,
        selective_hidden_states: bool = False,
    ) -> None:
        super().__init__()
        if training_batching is not None and not isinstance(training_batching, SignatureBatching):
            raise TypeError("training_batching must be a SignatureBatching policy")
        if type(selective_hidden_states) is not bool:
            raise TypeError("selective_hidden_states must be a bool")
        self.training_batching = training_batching
        self.selective_hidden_states = selective_hidden_states
        self.backbone = backbone
        self.readout = MultiDepthSpanReadout(
            hidden_size=hidden_size,
            depths=depths,
            drop_first_token=drop_first_token,
            dropout=dropout,
        )
        self.head = OrthogonalSignatureHead(
            in_dim=self.readout.out_dim,
            n_target_classes=n_target_classes,
            n_sibling_classes=n_sibling_classes,
            sig_dim=sig_dim,
            prompt_dim=prompt_dim,
            sub_centers=sub_centers,
        )

    def _hidden(self, input_ids: Tensor, attention_mask: Tensor) -> Sequence[Tensor]:
        if self.selective_hidden_states:
            from myron.recipes.signature_varlen import selective_trunk_states

            return selective_trunk_states(
                self.backbone, input_ids, attention_mask, tuple(self.readout.depths)
            )
        return self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        ).hidden_states

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        stale = getattr(self.backbone, "_myron_varlen_cleanup", None)
        if callable(stale):
            stale()
        policy = self.training_batching if self.training else None
        if policy is None:
            return self.head(self.readout(self._hidden(input_ids, attention_mask), attention_mask))
        if input_ids.shape != attention_mask.shape or input_ids.ndim != 2:
            raise ValueError("Signature batching expects [B, T] inputs with a matching attention mask")
        chunks = plan_signature_chunks(attention_mask, policy)
        device_type = input_ids.device.type
        amp = policy.backbone_bf16
        if amp and device_type not in ("cuda", "cpu"):
            raise ValueError("Signature BF16 autocast requires CUDA or CPU")
        # Share the autocast weight cache across chunks, keeping the readout and
        # all pairwise objectives outside the backbone's reduced precision scope.
        with torch.autocast(device_type, dtype=torch.bfloat16) if amp else nullcontext():
            if not chunks:
                hidden = None
                if policy.packed_varlen:
                    from myron.recipes.signature_varlen import packed_varlen_states

                    hidden = packed_varlen_states(
                        self.backbone,
                        input_ids,
                        attention_mask,
                        tuple(self.readout.depths),
                        policy.min_saved_fraction,
                    )
                elif policy.packed_qwen3:
                    from myron.recipes.signature_varlen import packed_qwen3_states

                    hidden = packed_qwen3_states(
                        self.backbone, input_ids, attention_mask, tuple(self.readout.depths),
                        policy.min_saved_fraction,
                    )
                if hidden is None:
                    hidden = self._hidden(input_ids, attention_mask)
            else:
                pooled = []
                permutation = []
                for chunk in chunks:
                    rows = torch.tensor(chunk.rows, device=input_ids.device)
                    mask = attention_mask[:, :chunk.width].index_select(0, rows)
                    ids = input_ids[:, :chunk.width].index_select(0, rows)
                    states = self._hidden(ids, mask)
                    with torch.autocast(device_type, enabled=False) if amp else nullcontext():
                        pooled.append(self.readout.pool(states, mask))
                    permutation.extend(chunk.rows)
        if not chunks:
            return self.head(self.readout(hidden, attention_mask))
        inverse = [0] * len(permutation)
        for i, row in enumerate(permutation):
            inverse[row] = i
        restore = torch.tensor(inverse, device=input_ids.device)
        ordered = torch.cat(pooled, dim=0).index_select(0, restore)
        return self.head(self.readout.dropout(ordered))


def compute_orthogonal_signature_loss(
    model: OrthogonalSignatureClassifier,
    batch: SignatureBatch,
    class_weights: Tensor | None = None,
    arc_margin: float = 0.12,
    label_smoothing: float = 0.03,
    supcon_weight: float = 0.25,
    prompt_nce_weight: float = 0.20,
    ortho_weight: float = 0.50,
    sibling_push_boost: float = 1.35,
) -> tuple[Tensor, dict[str, float]]:
    cos_sim, u_sig, u_prompt = model(batch.input_ids, batch.attention_mask)
    B, C = cos_sim.shape
    scale = model.head.scale()

    # 1. Sub-Center ArcFace loss across 18 + K classes
    if arc_margin > 0.0:
        one_hot = F.one_hot(batch.labels, num_classes=C).to(cos_sim.dtype)
        clamped = cos_sim.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        theta = torch.acos(clamped)
        target_cos = torch.cos((theta + arc_margin).clamp_max(math.pi - 1e-4))
        logits = scale * torch.where(one_hot > 0.5, target_cos, cos_sim)
    else:
        logits = scale * cos_sim

    ce_loss = F.cross_entropy(
        logits,
        batch.labels,
        weight=class_weights.to(logits.device) if class_weights is not None else None,
        label_smoothing=label_smoothing,
    )

    # 2. Supervised Contrastive loss in u_sig space (with sibling hard-negative push)
    supcon_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
    if B >= 4 and supcon_weight > 0.0:
        sim_mat = (u_sig @ u_sig.t()) / 0.08  # [B, B]
        eye = torch.eye(B, device=logits.device, dtype=torch.bool)
        same_cls = (batch.labels.unsqueeze(0) == batch.labels.unsqueeze(1)) & ~eye
        same_fam_diff_cls = (
            (batch.family_ids.unsqueeze(0) == batch.family_ids.unsqueeze(1))
            & (batch.labels.unsqueeze(0) != batch.labels.unsqueeze(1))
        )
        # Boost log-sum-exp repulsion on intra-family sibling negatives
        boosted_sim = torch.where(same_fam_diff_cls, sim_mat * sibling_push_boost, sim_mat)
        boosted_sim = boosted_sim.masked_fill(eye, -1e9)
        has_pos = same_cls.any(dim=1)
        if has_pos.any():
            log_prob = sim_mat - torch.logsumexp(boosted_sim, dim=1, keepdim=True)
            pos_cnt = same_cls.float().sum(dim=1).clamp_min(1.0)
            row_loss = -(log_prob.masked_fill(~same_cls, 0.0).sum(dim=1) / pos_cnt)
            supcon_loss = row_loss[has_pos].mean()

    # 3. Cross-author Prompt Contrastive InfoNCE in u_prompt space
    prompt_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
    valid_pg = batch.prompt_group_ids >= 0
    if valid_pg.sum() >= 2 and prompt_nce_weight > 0.0:
        eye = torch.eye(B, device=logits.device, dtype=torch.bool)
        same_pg = (
            (batch.prompt_group_ids.unsqueeze(0) == batch.prompt_group_ids.unsqueeze(1))
            & valid_pg.unsqueeze(0)
            & valid_pg.unsqueeze(1)
            & ~eye
        )
        if same_pg.any():
            p_sim = (u_prompt @ u_prompt.t()) / 0.10
            p_sim_masked = p_sim.masked_fill(eye, -1e9)
            p_log_prob = p_sim - torch.logsumexp(p_sim_masked, dim=1, keepdim=True)
            has_pg_pos = same_pg.any(dim=1)
            p_cnt = same_pg.float().sum(dim=1).clamp_min(1.0)
            p_row = -(p_log_prob.masked_fill(~same_pg, 0.0).sum(dim=1) / p_cnt)
            prompt_loss = p_row[has_pg_pos].mean()

    # 4. Strict Subspace Orthogonality + Sample Cross-Covariance + Adversarial Prompt-Leak Reversal
    w_ortho = model.head.orthogonality_penalty()
    u_sig_c = u_sig - u_sig.mean(dim=0, keepdim=True)
    u_prm_c = u_prompt - u_prompt.mean(dim=0, keepdim=True)
    cross_cov = ((u_sig_c.t() @ u_prm_c) / max(1, B)).pow(2).mean()
    # Gradient reversal: adv probe tries to reconstruct detached u_prompt from u_sig; encoder opposes it
    pred_prm = F.normalize(model.head.adv_sig_to_prompt(grad_reverse(u_sig, 0.25)), dim=-1)
    adv_cos_loss = (1.0 - (pred_prm * u_prompt.detach()).sum(dim=-1)).mean()
    ortho_total = w_ortho + cross_cov + 0.15 * adv_cos_loss

    total = (
        ce_loss
        + supcon_weight * supcon_loss
        + prompt_nce_weight * prompt_loss
        + ortho_weight * ortho_total
    )

    with torch.no_grad():
        target_mask = batch.labels < model.head.n_target_classes
        if target_mask.any():
            pred18 = cos_sim[target_mask, : model.head.n_target_classes].argmax(dim=-1)
            acc18 = float((pred18 == batch.labels[target_mask]).float().mean().item())
        else:
            acc18 = 0.0

    metrics = {
        "loss": float(total.detach().item()),
        "ce_loss": float(ce_loss.detach().item()),
        "supcon_loss": float(supcon_loss.detach().item()),
        "prompt_loss": float(prompt_loss.detach().item()),
        "ortho_pen": float((w_ortho + cross_cov).detach().item()),
        "scale": float(scale.detach().item()),
        "batch_acc18": acc18,
    }
    return total, metrics


def macro_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 18) -> float:
    recalls: list[float] = []
    for c in range(n_classes):
        mask = y_true == c
        cnt = int(mask.sum())
        if cnt > 0:
            recalls.append(float((y_pred[mask] == c).sum()) / float(cnt))
    return float(np.mean(recalls)) if recalls else 0.0


def damped_sinkhorn_logprobs(
    log_probs: np.ndarray,
    alpha: float = 0.30,
    target_mix: float = 0.35,
    iters: int = 15,
) -> np.ndarray:
    """Soft Sinkhorn-Knopp marginal balancing toward blended uniform prior for Balanced Accuracy."""
    lp = np.asarray(log_probs, dtype=np.float64)
    lp = lp - np.max(lp, axis=1, keepdims=True)
    p = np.exp(lp)
    p /= np.sum(p, axis=1, keepdims=True)
    n, k = p.shape
    if n < k or alpha <= 0.0:
        return np.log(np.clip(p, 1e-15, 1.0))

    pred_marg = p.mean(axis=0)
    uniform = np.full(k, 1.0 / k, dtype=np.float64)
    target_col = (1.0 - target_mix) * pred_marg + target_mix * uniform
    target_col /= target_col.sum()

    q = p.copy()
    for _ in range(iters):
        col_sum = np.maximum(q.sum(axis=0, keepdims=True) / n, 1e-12)
        q *= (target_col[None, :] / col_sum)
        q /= np.maximum(q.sum(axis=1, keepdims=True), 1e-12)

    blended = (1.0 - alpha) * p + alpha * q
    blended /= np.maximum(blended.sum(axis=1, keepdims=True), 1e-12)
    return np.log(np.clip(blended, 1e-15, 1.0))


def trained_prompt_repulsion_logprobs(
    log_probs: np.ndarray,
    u_prompt: np.ndarray,
    sim_thr: float = 0.82,
    strength: float = 0.50,
    cap: int = 18,
) -> np.ndarray:
    """Soft distinct-author leave-one-out adjustment over pairs/clusters discovered in u_prompt space."""
    lp = np.asarray(log_probs, dtype=np.float64)
    up = np.asarray(u_prompt, dtype=np.float64)
    n, k = lp.shape
    if n < 2 or strength <= 0.0:
        return lp

    # Normalize u_prompt and run greedy capped average-link clustering
    norms = np.linalg.norm(up, axis=1, keepdims=True)
    up = up / np.maximum(norms, 1e-8)
    sim = (up @ up.T).astype(np.float32)
    np.fill_diagonal(sim, -np.inf)

    groups = np.arange(n, dtype=np.int32)
    sizes = np.ones(n, dtype=np.int32)
    active = np.ones(n, dtype=bool)
    rows = np.arange(n)
    best_nb = sim.argmax(axis=1)
    best_sc = sim[rows, best_nb].copy()

    while True:
        left = int(best_sc.argmax())
        if not np.isfinite(best_sc[left]) or best_sc[left] < sim_thr:
            break
        right = int(best_nb[left])
        msz = sizes[left] + sizes[right]
        sim[left] = (sizes[left] * sim[left] + sizes[right] * sim[right]) / msz
        sim[:, left] = sim[left]
        sim[left, left] = -np.inf
        sim[right, :] = -np.inf
        sim[:, right] = -np.inf
        active[right] = False
        best_sc[right] = -np.inf
        sizes[left] = msz
        groups[groups == right] = left
        need = (best_nb == left) | (best_nb == right) | (rows == left)
        for r in np.flatnonzero(active & need):
            elig = np.where(sizes[r] + sizes <= cap, sim[r], -np.inf)
            best_nb[r] = elig.argmax()
            best_sc[r] = elig[best_nb[r]]
        cand = sim[:, left]
        imp = active & (sizes + msz <= cap) & np.isfinite(cand) & (cand > best_sc)
        best_nb[imp] = left
        best_sc[imp] = cand[imp]

    _, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    if cnt.max() < 2:
        return lp

    z = lp - lp.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    free = np.log1p(-np.minimum(1.0 - 1e-12, p))
    grp_tot = np.zeros((len(cnt), k), dtype=np.float64)
    np.add.at(grp_tot, inv, free)
    other = np.minimum(grp_tot[inv] - free, 0.0)
    vote = np.logaddexp(0.0, other) - math.log(2.0)
    in_multi = (cnt[inv] >= 2)[:, None]
    out = z + np.where(in_multi, strength * vote, 0.0)
    out = out - out.max(axis=1, keepdims=True)
    return out - np.log(np.exp(out).sum(axis=1, keepdims=True))


class OrthogonalSignatureRecipe:
    """Myron 5-hook TaskRecipe driving OrthogonalSignatureClassifier across 1..N GPUs."""

    def __init__(
        self,
        state_builder: Callable[[RunConfig], TorchTrainState],
        data_builder: Callable[[RunConfig], tuple[Iterable[SignatureBatch], Mapping[str, Iterable[SignatureBatch]]]],
        class_weights: Tensor | None = None,
        arc_margin: float = 0.12,
        label_smoothing: float = 0.03,
        supcon_weight: float = 0.25,
        prompt_nce_weight: float = 0.20,
        ortho_weight: float = 0.50,
        sinkhorn_alpha: float = 0.30,
        prompt_repulse_thr: float = 0.82,
        prompt_repulse_strength: float = 0.50,
        stream_id: str = "orthogonal_signature_v1",
    ) -> None:
        self._state_builder = state_builder
        self._data_builder = data_builder
        self.class_weights = class_weights
        self.arc_margin = arc_margin
        self.label_smoothing = label_smoothing
        self.supcon_weight = supcon_weight
        self.prompt_nce_weight = prompt_nce_weight
        self.ortho_weight = ortho_weight
        self.sinkhorn_alpha = sinkhorn_alpha
        self.prompt_repulse_thr = prompt_repulse_thr
        self.prompt_repulse_strength = prompt_repulse_strength
        self._stream_id = stream_id
        self._batching_identity: str | None = None

    def resume_identity(self) -> str:
        if self._batching_identity is None:
            return self._stream_id
        return f"{self._stream_id}/{self._batching_identity}"

    def build_state(self, cfg: RunConfig) -> TorchTrainState:
        state = self._state_builder(cfg)
        policy = getattr(state.model, "training_batching", None)
        self._batching_identity = policy.identity() if isinstance(policy, SignatureBatching) else None
        return state

    def build_data(
        self, cfg: RunConfig
    ) -> tuple[Iterable[SignatureBatch], Mapping[str, Iterable[SignatureBatch]]]:
        return self._data_builder(cfg)

    def parity_gate(self, state: TorchTrainState) -> ParityReport:
        m = state.model
        assert isinstance(m, OrthogonalSignatureClassifier)
        dev = next(m.parameters()).device
        was_train = m.training
        m.eval()
        with torch.no_grad():
            ids = torch.ones((2, 16), dtype=torch.long, device=dev)
            att = torch.ones((2, 16), dtype=torch.long, device=dev)
            c1, s1, p1 = m(ids, att)
            c2, s2, p2 = m(ids, att)
            err = float((c1 - c2).abs().max().item() + (s1 - s2).abs().max().item() + (p1 - p2).abs().max().item())
            finite = bool(torch.isfinite(c1).all() and torch.isfinite(s1).all() and torch.isfinite(p1).all())
        if was_train:
            m.train()
        return ParityReport(
            passed=finite and err <= 1e-5,
            max_state_abs_err=err,
            max_top5_logprob_err=err,
            greedy_match_rate=1.0 if err <= 1e-5 else 0.0,
            max_mismatch_tie_margin=0.0,
            detail=f"finite={finite} max_abs_err={err:.2e}",
        )

    def forward_and_loss(
        self, state: TorchTrainState, batch: SignatureBatch
    ) -> tuple[Tensor, Mapping[str, float]]:
        dev = next(state.model.parameters()).device
        dev_batch = SignatureBatch(
            input_ids=batch.input_ids.to(dev, non_blocking=True),
            attention_mask=batch.attention_mask.to(dev, non_blocking=True),
            labels=batch.labels.to(dev, non_blocking=True),
            family_ids=batch.family_ids.to(dev, non_blocking=True),
            prompt_group_ids=batch.prompt_group_ids.to(dev, non_blocking=True),
        )
        return compute_orthogonal_signature_loss(
            state.model,  # type: ignore[arg-type]
            dev_batch,
            class_weights=self.class_weights,
            arc_margin=self.arc_margin,
            label_smoothing=self.label_smoothing,
            supcon_weight=self.supcon_weight,
            prompt_nce_weight=self.prompt_nce_weight,
            ortho_weight=self.ortho_weight,
        )

    def evaluate_slice(
        self, state: TorchTrainState, slice_name: str, batches: Iterable[SignatureBatch]
    ) -> SliceMetric:
        m = state.model
        assert isinstance(m, OrthogonalSignatureClassifier)
        dev = next(m.parameters()).device
        scale = float(m.head.scale().detach().cpu().item())
        n_tgt = m.head.n_target_classes

        all_logits18: list[np.ndarray] = []
        all_uprompt: list[np.ndarray] = []
        all_y: list[np.ndarray] = []

        was_train = m.training
        m.eval()
        try:
            with torch.no_grad():
                for b in batches:
                    cos_sim, _, u_prompt = m(
                        b.input_ids.to(dev, non_blocking=True),
                        b.attention_mask.to(dev, non_blocking=True),
                    )
                    logits18 = (cos_sim[:, :n_tgt].float() * scale).detach().cpu().numpy()
                    all_logits18.append(logits18)
                    all_uprompt.append(u_prompt.float().detach().cpu().numpy())
                    all_y.append(b.labels.detach().cpu().numpy())
        finally:
            if was_train:
                m.train()

        if not all_logits18:
            return SliceMetric(score=0.0, count=0)

        Z = np.concatenate(all_logits18, axis=0)
        Up = np.concatenate(all_uprompt, axis=0)
        Y = np.concatenate(all_y, axis=0)

        valid = (Y >= 0) & (Y < n_tgt)
        Z, Up, Y = Z[valid], Up[valid], Y[valid]
        if len(Y) == 0:
            return SliceMetric(score=0.0, count=0)

        z_shift = Z - Z.max(axis=1, keepdims=True)
        lp_raw = z_shift - np.log(np.exp(z_shift).sum(axis=1, keepdims=True))
        ba_raw = macro_balanced_accuracy(Y, lp_raw.argmax(axis=1), n_classes=n_tgt)

        # Only apply 18-class Sinkhorn when slice spans >=12 classes (skip on 2-class Gemini pair slices)
        n_present = len(np.unique(Y))
        if n_present >= 12:
            lp_sk = damped_sinkhorn_logprobs(lp_raw, alpha=self.sinkhorn_alpha)
        else:
            lp_sk = lp_raw
        ba_sk = macro_balanced_accuracy(Y, lp_sk.argmax(axis=1), n_classes=n_tgt)

        lp_dp = trained_prompt_repulsion_logprobs(
            lp_sk,
            Up,
            sim_thr=self.prompt_repulse_thr,
            strength=self.prompt_repulse_strength,
        )
        ba_dp = macro_balanced_accuracy(Y, lp_dp.argmax(axis=1), n_classes=n_tgt)

        # Primary score uses raw 18-class Balanced Accuracy on pair slices, Sinkhorn+OrthoDP on full 18-way slices
        primary = ba_dp if n_present >= 12 else ba_raw
        return SliceMetric(
            score=primary,
            count=int(len(Y)),
            aux={
                "ba_raw": round(ba_raw, 5),
                "ba_sinkhorn": round(ba_sk, 5),
                "ba_ortho_dp": round(ba_dp, 5),
            },
        )
