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
    route_ids: Tensor | None = None  # optional int64[B] (-1 unknown, >=0 provider/route bucket)
    discourse_mask: Tensor | None = None  # optional float/bool[B, T] marking sentence/clause transitions
    meta_features: Tensor | None = None  # optional float32[B, F_meta] explicit stylometric/curvature vector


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
    """Extracts multi-depth + positional span + optional cadence/burstiness & discourse features in FP32."""

    def __init__(
        self,
        hidden_size: int,
        depths: Sequence[int],
        drop_first_token: bool = True,
        dropout: float = 0.10,
        *,
        include_cadence_std: bool = False,
        include_discourse_pool: bool = False,
    ) -> None:
        super().__init__()
        if not depths:
            raise ValueError("depths must contain at least one layer index")
        self.hidden_size = int(hidden_size)
        self.depths = tuple(int(d) for d in depths)
        self.drop_first_token = bool(drop_first_token)
        # Which token drop_first_token leaves out. Until 31 December 2026 it was the one in column 0, so that a row padded
        # on the left lost none. A state dict from then does not have this buffer, and a head keeps the older rule with it.
        self.register_buffer("first_token_of_row", torch.tensor(True))
        self.include_cadence_std = bool(include_cadence_std)
        self.include_discourse_pool = bool(include_discourse_pool)

        # Per-depth FP32 LayerNorms + 3 positional spans (begin, mid, end) + learned attention pool on top layer
        self.depth_norms = nn.ModuleList(
            [nn.LayerNorm(hidden_size, dtype=torch.float32) for _ in self.depths]
        )
        self.span_norms = nn.ModuleList(
            [nn.LayerNorm(hidden_size, dtype=torch.float32) for _ in range(4)]
        )
        self.attn_scorer = nn.Linear(hidden_size, 1, bias=False, dtype=torch.float32)

        extra_blocks = 0
        if self.include_cadence_std:
            # (1) within-passage token dispersion std, (2) token-to-token step transition cadence
            self.cadence_norms = nn.ModuleList(
                [nn.LayerNorm(hidden_size, dtype=torch.float32) for _ in range(2)]
            )
            extra_blocks += 2
        else:
            self.cadence_norms = nn.ModuleList()

        if self.include_discourse_pool:
            self.discourse_norm: nn.LayerNorm | None = nn.LayerNorm(hidden_size, dtype=torch.float32)
            extra_blocks += 1
        else:
            self.discourse_norm = None

        self.dropout = nn.Dropout(dropout)
        self.out_dim = hidden_size * (len(self.depths) + 4 + extra_blocks)

    def _load_from_state_dict(self, state_dict: dict[str, Any], prefix: str, *args: Any, **kwargs: Any) -> None:
        if f"{prefix}attn_scorer.weight" in state_dict:
            state_dict.setdefault(f"{prefix}first_token_of_row", torch.tensor(False))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(
        self,
        hidden_states: Sequence[Tensor],
        attention_mask: Tensor,
        discourse_mask: Tensor | None = None,
    ) -> Tensor:
        return self.dropout(self.pool(hidden_states, attention_mask, discourse_mask=discourse_mask))

    def pool(
        self,
        hidden_states: Sequence[Tensor],
        attention_mask: Tensor,
        discourse_mask: Tensor | None = None,
    ) -> Tensor:
        """Pool each row independently, before the minibatch dropout mask."""
        mask = attention_mask.to(dtype=torch.float32)
        if self.drop_first_token and mask.shape[1] >= 4:
            lengths = mask.sum(dim=1)
            can_drop = (lengths >= 3.0).unsqueeze(1)
            first = torch.where(
                self.first_token_of_row,
                (mask > 0.0) & (mask.cumsum(dim=1) == 1.0),
                torch.arange(mask.shape[1], device=mask.device) == 0,
            )
            content_mask = mask.masked_fill(first & can_drop, 0.0)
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
            empty = sm.sum(dim=1, keepdim=True) < 1.0
            sm = torch.where(empty, content_mask, sm)
            s_pooled = (top_h * sm.unsqueeze(-1)).sum(dim=1) / sm.sum(dim=1, keepdim=True).clamp_min(1.0)
            parts.append(self.span_norms[s_i](s_pooled))

        if self.include_cadence_std:
            top_mean = (top_h * m3).sum(dim=1, keepdim=True) / denom.unsqueeze(-1)
            var_h = (((top_h - top_mean).pow(2)) * m3).sum(dim=1) / denom
            std_h = torch.sqrt(var_h + 1e-5)
            parts.append(self.cadence_norms[0](std_h))

            if top_h.shape[1] >= 2:
                pair_m = (content_mask[:, 1:] * content_mask[:, :-1]).unsqueeze(-1)
                pair_den = pair_m.sum(dim=1).clamp_min(1.0)
                step_delta = ((top_h[:, 1:] - top_h[:, :-1]).abs() * pair_m).sum(dim=1) / pair_den
            else:
                step_delta = torch.zeros_like(std_h)
            parts.append(self.cadence_norms[1](step_delta))

        if self.include_discourse_pool and self.discourse_norm is not None:
            if discourse_mask is not None:
                dm = (discourse_mask.to(dtype=torch.float32) * content_mask)
                empty_d = dm.sum(dim=1, keepdim=True) < 1.0
                dm = torch.where(empty_d, content_mask, dm)
            else:
                dm = content_mask
            d_pooled = (top_h * dm.unsqueeze(-1)).sum(dim=1) / dm.sum(dim=1, keepdim=True).clamp_min(1.0)
            parts.append(self.discourse_norm(d_pooled))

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
        *,
        subcenter_temp: float = 0.0,
        n_routes: int = 0,
        meta_dim: int = 0,
        prompt_purity_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.n_target_classes = int(n_target_classes)
        self.n_sibling_classes = int(n_sibling_classes)
        self.n_total_classes = self.n_target_classes + self.n_sibling_classes
        self.sig_dim = int(sig_dim)
        self.prompt_dim = int(prompt_dim)
        self.sub_centers = int(sub_centers)
        self.subcenter_temp = float(subcenter_temp)
        self.loaded_temp = 0.0  # what `load_signature_pretrained` has set subcenter_temp to
        self.n_routes = int(n_routes)
        self.meta_dim = int(meta_dim)
        self.prompt_purity_weight = float(prompt_purity_weight)

        self.meta_proj: nn.Sequential | None
        if self.meta_dim > 0:
            self.meta_proj = nn.Sequential(
                nn.LayerNorm(self.meta_dim, dtype=torch.float32),
                nn.Linear(self.meta_dim, sig_dim, dtype=torch.float32),
                nn.GELU(),
            )
            trunk_in = self.in_dim + sig_dim
        else:
            self.meta_proj = None
            trunk_in = self.in_dim

        self.trunk = nn.Sequential(
            nn.Linear(trunk_in, sig_dim * 2, dtype=torch.float32),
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

        # GRL probes:
        # 1) u_sig must NOT predict u_prompt (scrubs topic out of writer signature)
        self.adv_sig_to_prompt = nn.Linear(sig_dim, prompt_dim, bias=False, dtype=torch.float32)
        # 2) Opt-in: u_prompt must NOT predict writer identity (created only when prompt_purity_weight > 0)
        self.adv_prompt_to_writer: nn.Linear | None
        if self.prompt_purity_weight > 0.0:
            self.adv_prompt_to_writer = nn.Linear(
                prompt_dim, self.n_total_classes, dtype=torch.float32
            )
        else:
            self.adv_prompt_to_writer = None
        # 3) Opt-in: route-invariance GRL probe on u_sig
        self.route_probe: nn.Sequential | None
        if self.n_routes > 1:
            self.route_probe = nn.Sequential(
                nn.Linear(sig_dim, 128, dtype=torch.float32),
                nn.GELU(),
                nn.Linear(128, self.n_routes, dtype=torch.float32),
            )
        else:
            self.route_probe = None

    def scale(self) -> Tensor:
        return self.logit_scale.exp().clamp(4.0, 48.0)

    def orthogonality_penalty(self) -> Tensor:
        ws = F.normalize(self.sig_proj.weight.float(), dim=-1)  # [Ds, H]
        wp = F.normalize(self.prompt_proj.weight.float(), dim=-1)  # [Dp, H]
        gram = ws @ wp.t()  # [Ds, Dp]
        return (gram * gram).mean()

    def forward_subcenters(
        self, readout: Tensor, meta_features: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Returns (cos_sim [B, C], sim_sub [B, C, M], u_sig [B, Ds], u_prompt [B, Dp])."""
        x = readout.float()
        if self.meta_proj is not None:
            if meta_features is None:
                mf = torch.zeros((x.shape[0], self.meta_dim), device=x.device, dtype=torch.float32)
            else:
                mf = meta_features.to(device=x.device, dtype=torch.float32)
            x = torch.cat([x, self.meta_proj(mf)], dim=-1)
        z = self.trunk(x)
        u_sig = F.normalize(self.sig_proj(z), dim=-1)
        u_prompt = F.normalize(self.prompt_proj(z), dim=-1)
        proto_norm = F.normalize(self.prototypes.float(), dim=-1)  # [C, M, Ds]
        sim_sub = torch.einsum("bd,cmd->bcm", u_sig, proto_norm)  # [B, C, M]
        if self.subcenter_temp > 0.0 and self.sub_centers > 1:
            tau = self.subcenter_temp
            cos_sim = tau * (torch.logsumexp(sim_sub / tau, dim=-1) - math.log(self.sub_centers))
        else:
            cos_sim = sim_sub.max(dim=-1).values
        return cos_sim, sim_sub, u_sig, u_prompt

    def forward(
        self, readout: Tensor, meta_features: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Returns (cos_logits [B, C_total], u_sig [B, Ds], u_prompt [B, Dp])."""
        cos_sim, _, u_sig, u_prompt = self.forward_subcenters(readout, meta_features=meta_features)
        return cos_sim, u_sig, u_prompt


class OrthogonalSignatureClassifier(nn.Module):
    """Wraps any HF backbone (DeBERTa, ModernBERT, ByT5, StyleDistance, Qwen3-Embedding, Qwen3/3.8/4) + MultiDepthSpanReadout + OrthoHead."""  # noqa: E501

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
        include_cadence_std: bool = False,
        include_discourse_pool: bool = False,
        subcenter_temp: float = 0.0,
        n_routes: int = 0,
        meta_dim: int = 0,
        prompt_purity_weight: float = 0.0,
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
            include_cadence_std=include_cadence_std,
            include_discourse_pool=include_discourse_pool,
        )
        self.head = OrthogonalSignatureHead(
            in_dim=self.readout.out_dim,
            n_target_classes=n_target_classes,
            n_sibling_classes=n_sibling_classes,
            sig_dim=sig_dim,
            prompt_dim=prompt_dim,
            sub_centers=sub_centers,
            subcenter_temp=subcenter_temp,
            n_routes=n_routes,
            meta_dim=meta_dim,
            prompt_purity_weight=prompt_purity_weight,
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

    def _pool_features(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        discourse_mask: Tensor | None = None,
    ) -> Tensor:
        stale = getattr(self.backbone, "_myron_varlen_cleanup", None)
        if callable(stale):
            stale()
        policy = self.training_batching if self.training else None
        if policy is None:
            return self.readout(
                self._hidden(input_ids, attention_mask),
                attention_mask,
                discourse_mask=discourse_mask,
            )
        if input_ids.shape != attention_mask.shape or input_ids.ndim != 2:
            raise ValueError("Signature batching expects [B, T] inputs with a matching attention mask")
        chunks = plan_signature_chunks(attention_mask, policy)
        device_type = input_ids.device.type
        amp = policy.backbone_bf16
        if amp and device_type not in ("cuda", "cpu"):
            raise ValueError("Signature BF16 autocast requires CUDA or CPU")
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
                        self.backbone,
                        input_ids,
                        attention_mask,
                        tuple(self.readout.depths),
                        policy.min_saved_fraction,
                    )
                if hidden is None:
                    hidden = self._hidden(input_ids, attention_mask)
            else:
                pooled = []
                permutation = []
                for chunk in chunks:
                    rows = torch.tensor(chunk.rows, device=input_ids.device)
                    mask = attention_mask[:, : chunk.width].index_select(0, rows)
                    ids = input_ids[:, : chunk.width].index_select(0, rows)
                    d_m = (
                        discourse_mask[:, : chunk.width].index_select(0, rows)
                        if discourse_mask is not None
                        else None
                    )
                    states = self._hidden(ids, mask)
                    with torch.autocast(device_type, enabled=False) if amp else nullcontext():
                        pooled.append(self.readout.pool(states, mask, discourse_mask=d_m))
                    permutation.extend(chunk.rows)
        if not chunks:
            return self.readout(hidden, attention_mask, discourse_mask=discourse_mask)
        inverse = [0] * len(permutation)
        for i, row in enumerate(permutation):
            inverse[row] = i
        restore = torch.tensor(inverse, device=input_ids.device)
        ordered = torch.cat(pooled, dim=0).index_select(0, restore)
        return self.readout.dropout(ordered)

    def forward_subcenters(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        discourse_mask: Tensor | None = None,
        meta_features: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        feat = self._pool_features(input_ids, attention_mask, discourse_mask=discourse_mask)
        return self.head.forward_subcenters(feat, meta_features=meta_features)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        discourse_mask: Tensor | None = None,
        meta_features: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        feat = self._pool_features(input_ids, attention_mask, discourse_mask=discourse_mask)
        return self.head(feat, meta_features=meta_features)


def _check_head_parts(
    head: OrthogonalSignatureHead,
    subcenter_diversity_weight: float,
    route_adv_weight: float,
    prompt_purity_weight: float,
) -> None:
    """Refuse a loss weight whose term would silently be left out on this head."""
    if prompt_purity_weight > 0.0 and head.adv_prompt_to_writer is None:
        raise ValueError(
            "prompt_purity_weight > 0 requires OrthogonalSignatureHead constructed with prompt_purity_weight > 0"
        )
    if subcenter_diversity_weight > 0.0 and head.sub_centers > 1 and head.subcenter_temp <= 0.0:
        raise ValueError(
            "subcenter_diversity_weight > 0 requires OrthogonalSignatureHead constructed with subcenter_temp > 0"
        )
    # A head built for one route has nothing to be invariant to, so only a head without routes is a mistake.
    if route_adv_weight > 0.0 and head.n_routes < 1:
        raise ValueError("route_adv_weight > 0 requires OrthogonalSignatureHead constructed with n_routes > 1")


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
    *,
    signed_sibling_boost: bool = False,
    subcenter_diversity_weight: float = 0.0,
    route_adv_weight: float = 0.0,
    prompt_purity_weight: float = 0.0,
    hard_pair_boost: Tensor | None = None,
    route_pos_boost: float = 1.0,
    ortho_proj_weight: float = 0.0,
) -> tuple[Tensor, dict[str, float]]:
    """The default loss, plus opt-in terms that are off until their weight is set.

    `route_pos_boost` weights same-class pairs from two known routes in the contrastive term.
    `ortho_proj_weight` acts on the share of each prompt direction that lies along the signature
    directions (logged as `ortho_overlap`, 0 to about 1). `ortho_weight` holds the mean over all
    pairs of directions, which is that share divided by `sig_dim`, next to the adversary term, so it
    barely constrains the two projections.
    """
    _check_head_parts(model.head, subcenter_diversity_weight, route_adv_weight, prompt_purity_weight)
    cos_sim, sim_sub, u_sig, u_prompt = model.forward_subcenters(
        batch.input_ids,
        batch.attention_mask,
        discourse_mask=batch.discourse_mask,
        meta_features=batch.meta_features,
    )
    B, C, M = sim_sub.shape
    scale = model.head.scale()

    # 1. Sub-Center ArcFace loss across 18 + K classes (+ optional hard-confusion pair margin)
    if arc_margin > 0.0:
        one_hot = F.one_hot(batch.labels, num_classes=C).to(cos_sim.dtype)
        clamped = cos_sim.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        theta = torch.acos(clamped)
        target_cos = torch.cos((theta + arc_margin).clamp_max(math.pi - 1e-4))
        adj_cos = torch.where(one_hot > 0.5, target_cos, cos_sim)
    else:
        adj_cos = cos_sim

    if hard_pair_boost is not None:
        hp = hard_pair_boost.to(device=adj_cos.device, dtype=adj_cos.dtype)
        row_boost = hp.index_select(0, batch.labels)  # [B, C], 0 on diagonal, >0 on rival classes
        adj_cos = adj_cos + row_boost

    logits = scale * adj_cos

    ce_loss = F.cross_entropy(
        logits,
        batch.labels,
        weight=class_weights.to(logits.device) if class_weights is not None else None,
        label_smoothing=label_smoothing,
    )

    # 1b. How each class uses its own sub-centres. Sub-centre m of one class has nothing to do with
    # sub-centre m of another, so rows are averaged within their class and never across classes.
    true_sub = sim_sub[torch.arange(B, device=logits.device), batch.labels]  # [B, M]
    if model.head.subcenter_temp > 0.0:
        assign_p = F.softmax(true_sub / max(model.head.subcenter_temp, 0.08), dim=-1)
    else:
        assign_p = F.one_hot(true_sub.argmax(dim=-1), num_classes=M).float()
    in_class = F.one_hot(batch.labels, num_classes=C).float()  # [B, C]
    rows = in_class.sum(dim=0)  # [C]
    sub_use = (in_class.t() @ assign_p) / rows.clamp_min(1.0).unsqueeze(1)  # [C, M]
    several = rows >= 2.0

    # Opt-in anti-collapse subcenter mutual diversity + per-class load-balance
    sub_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
    if M > 1 and subcenter_diversity_weight > 0.0:
        proto_norm = F.normalize(model.head.prototypes.float(), dim=-1)  # [C, M, Ds]
        proto_gram = torch.einsum("cmd,cnd->cmn", proto_norm, proto_norm)
        off_mask = ~torch.eye(M, dtype=torch.bool, device=logits.device)
        sub_repel = F.relu(proto_gram[:, off_mask] - 0.35).pow(2).mean()

        use = sub_use.clamp_min(1e-6)
        uneven = (use * (use * float(M)).log()).sum(dim=1)  # 0 when even, log M on one sub-centre
        # n rows reach at most n sub-centres, so that much unevenness is not a collapse.
        unavoidable = (float(M) / rows.clamp(1.0, float(M))).log()
        load_balance = (F.relu(uneven - unavoidable) * several).sum() / several.sum().clamp_min(1)
        sub_loss = sub_repel + 0.6 * load_balance

    # 2. Supervised Contrastive loss in u_sig space (default matches 8b865ce formula; signed mode is opt-in)
    supcon_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
    if B >= 4 and supcon_weight > 0.0:
        sim_mat = (u_sig @ u_sig.t()) / 0.08  # [B, B]
        eye = torch.eye(B, device=logits.device, dtype=torch.bool)
        same_cls = (batch.labels.unsqueeze(0) == batch.labels.unsqueeze(1)) & ~eye
        same_fam_diff_cls = (
            (batch.family_ids.unsqueeze(0) == batch.family_ids.unsqueeze(1))
            & (batch.labels.unsqueeze(0) != batch.labels.unsqueeze(1))
        )
        if signed_sibling_boost:
            boosted_sim = torch.where(
                same_fam_diff_cls & (sim_mat > 0.0),
                sim_mat * sibling_push_boost,
                torch.where(same_fam_diff_cls, sim_mat + (sibling_push_boost - 1.0), sim_mat),
            )
        else:
            boosted_sim = torch.where(same_fam_diff_cls, sim_mat * sibling_push_boost, sim_mat)
        if hard_pair_boost is not None:
            hp_b = hard_pair_boost.to(device=logits.device, dtype=torch.float32)
            pair_b = hp_b[batch.labels.unsqueeze(1), batch.labels.unsqueeze(0)]
            boosted_sim = boosted_sim + pair_b * 3.0
        boosted_sim = boosted_sim.masked_fill(eye, -1e9)
        has_pos = same_cls.any(dim=1)
        if has_pos.any():
            log_prob = sim_mat - torch.logsumexp(boosted_sim, dim=1, keepdim=True)
            if batch.route_ids is not None and route_pos_boost != 1.0:
                valid_r = (batch.route_ids >= 0).unsqueeze(0) & (batch.route_ids >= 0).unsqueeze(1)
                diff_r = (batch.route_ids.unsqueeze(0) != batch.route_ids.unsqueeze(1)) & valid_r
                pos_w = same_cls.float() * torch.where(diff_r, route_pos_boost, 1.0)
                pos_sum = pos_w.sum(dim=1).clamp_min(1.0)
                row_loss = -(log_prob.masked_fill(~same_cls, 0.0).mul(pos_w).sum(dim=1) / pos_sum)
            else:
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

    # 4. Projection overlap + Cross-Covariance + GRL Disentanglement
    w_ortho = model.head.orthogonality_penalty()
    u_sig_c = u_sig - u_sig.mean(dim=0, keepdim=True)
    u_prm_c = u_prompt - u_prompt.mean(dim=0, keepdim=True)
    cross_cov = ((u_sig_c.t() @ u_prm_c) / max(1, B)).pow(2).mean()
    # (a) u_sig must not predict detached u_prompt
    pred_prm = F.normalize(model.head.adv_sig_to_prompt(grad_reverse(u_sig, 0.25)), dim=-1)
    adv_cos_loss = (1.0 - (pred_prm * u_prompt.detach()).sum(dim=-1)).mean()
    ortho_total = w_ortho + cross_cov + 0.15 * adv_cos_loss

    total = (
        ce_loss
        + supcon_weight * supcon_loss
        + prompt_nce_weight * prompt_loss
        + ortho_weight * ortho_total
    )

    # (b) Opt-in projection overlap, subcenter diversity, prompt-purity GRL, and route-invariance GRL
    overlap = w_ortho * model.head.sig_dim
    if ortho_proj_weight > 0.0:
        total = total + ortho_proj_weight * overlap
    if subcenter_diversity_weight > 0.0:
        total = total + subcenter_diversity_weight * sub_loss
    if prompt_purity_weight > 0.0 and model.head.adv_prompt_to_writer is not None:
        adv_w_logits = model.head.adv_prompt_to_writer(grad_reverse(u_prompt, 0.30))
        prompt_purity_loss = F.cross_entropy(adv_w_logits, batch.labels)
        total = total + prompt_purity_weight * prompt_purity_loss
    if (
        model.head.route_probe is not None
        and batch.route_ids is not None
        and route_adv_weight > 0.0
    ):
        valid_rt = (batch.route_ids >= 0) & (batch.route_ids < model.head.n_routes)
        if valid_rt.any():
            rt_logits = model.head.route_probe(grad_reverse(u_sig[valid_rt], 0.20))
            route_adv_loss = F.cross_entropy(rt_logits, batch.route_ids[valid_rt])
            total = total + route_adv_weight * route_adv_loss

    with torch.no_grad():
        target_mask = batch.labels < model.head.n_target_classes
        if target_mask.any():
            pred18 = cos_sim[target_mask, : model.head.n_target_classes].argmax(dim=-1)
            acc18 = float((pred18 == batch.labels[target_mask]).float().mean().item())
        else:
            acc18 = 0.0
        # The largest share one sub-centre has of its class, over the classes with several rows in the batch.
        counted = torch.where(several.any(), several, rows > 0.0).float()
        sub_max_share = float(((sub_use.max(dim=1).values * counted).sum() / counted.sum()).item())

    metrics = {
        "loss": float(total.detach().item()),
        "ce_loss": float(ce_loss.detach().item()),
        "supcon_loss": float(supcon_loss.detach().item()),
        "prompt_loss": float(prompt_loss.detach().item()),
        "ortho_pen": float((w_ortho + cross_cov).detach().item()),
        "ortho_overlap": float(overlap.detach().item()),
        "sub_max_share": sub_max_share,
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


def cavity_prompt_logprobs(
    logits_or_logprobs: np.ndarray,
    u_prompt: np.ndarray,
    sim_thr: float = 0.68,
    alpha: float = 0.34,
    max_neighbors: int = 18,
    concentration_cap: float = 0.42,
) -> np.ndarray:
    """Guarded leave-one-out Cavity prompt-neighborhood baseline subtraction in u_prompt cosine space.

    Subtracts shared prompt-induced class bias across same-prompt neighbors while guarding against
    single-author batch collapse via `concentration_cap` on neighbor marginal Herfindahl concentration.
    """
    z = np.asarray(logits_or_logprobs, dtype=np.float64)
    up = np.asarray(u_prompt, dtype=np.float64)
    n, _ = z.shape
    if n < 6 or alpha <= 0.0:
        z_s = z - np.max(z, axis=1, keepdims=True)
        return z_s - np.log(np.exp(z_s).sum(axis=1, keepdims=True))

    centered = z - z.mean(axis=1, keepdims=True)
    p = np.exp(centered - centered.max(axis=1, keepdims=True))
    p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-12)

    up_norm = up / np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-8)
    out = centered.copy()
    bs = 1024
    for start in range(0, n, bs):
        stop = min(start + bs, n)
        sim = (up_norm[start:stop] @ up_norm.T).astype(np.float64)
        for i_loc in range(stop - start):
            i_glb = start + i_loc
            sim[i_loc, i_glb] = -2.0
            nbrs = np.flatnonzero(sim[i_loc] >= sim_thr)
            if len(nbrs) < 2:
                continue
            if len(nbrs) > max_neighbors:
                top_k = np.argpartition(-sim[i_loc, nbrs], max_neighbors)[:max_neighbors]
                nbrs = nbrs[top_k]
            w = np.maximum(sim[i_loc, nbrs] - sim_thr + 0.05, 0.0)
            w_sum = float(w.sum())
            if w_sum <= 1e-12:
                continue
            w /= w_sum
            mean_p = w @ p[nbrs]
            if float(np.sum(mean_p * mean_p)) > concentration_cap:
                continue
            peer_offset = w @ centered[nbrs]
            shrink = float(len(nbrs)) / (float(len(nbrs)) + 2.5)
            out[i_glb] = centered[i_glb] - alpha * shrink * peer_offset

    out_s = out - np.max(out, axis=1, keepdims=True)
    return out_s - np.log(np.exp(out_s).sum(axis=1, keepdims=True))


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
        *,
        sibling_push_boost: float = 1.35,
        signed_sibling_boost: bool = False,
        subcenter_diversity_weight: float = 0.0,
        route_adv_weight: float = 0.0,
        prompt_purity_weight: float = 0.0,
        hard_pair_boost: Tensor | None = None,
        cavity_alpha: float = 0.0,
        cavity_sim_thr: float = 0.68,
        primary_eval_mode: str = "auto",
        route_pos_boost: float = 1.0,
        ortho_proj_weight: float = 0.0,
    ) -> None:
        if primary_eval_mode not in ("auto", "raw", "suite_auto", "cavity"):
            raise ValueError(f"primary_eval_mode must be auto, raw, suite_auto or cavity, not {primary_eval_mode!r}")
        if primary_eval_mode == "cavity" and cavity_alpha <= 0.0:
            raise ValueError("primary_eval_mode='cavity' needs cavity_alpha > 0; without it the score is 'raw'")
        self._state_builder = state_builder
        self._data_builder = data_builder
        self.class_weights = class_weights
        self.arc_margin = arc_margin
        self.label_smoothing = label_smoothing
        self.supcon_weight = supcon_weight
        self.prompt_nce_weight = prompt_nce_weight
        self.ortho_weight = ortho_weight
        self.sibling_push_boost = sibling_push_boost
        self.signed_sibling_boost = signed_sibling_boost
        self.subcenter_diversity_weight = subcenter_diversity_weight
        self.route_adv_weight = route_adv_weight
        self.prompt_purity_weight = prompt_purity_weight
        self.hard_pair_boost = hard_pair_boost
        self.route_pos_boost = route_pos_boost
        self.ortho_proj_weight = ortho_proj_weight
        self.cavity_alpha = cavity_alpha
        self.cavity_sim_thr = cavity_sim_thr
        self.sinkhorn_alpha = sinkhorn_alpha
        self.prompt_repulse_thr = prompt_repulse_thr
        self.prompt_repulse_strength = prompt_repulse_strength
        self.primary_eval_mode = primary_eval_mode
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
        if isinstance(state.model, OrthogonalSignatureClassifier):
            _check_head_parts(
                state.model.head, self.subcenter_diversity_weight, self.route_adv_weight, self.prompt_purity_weight
            )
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
            err = float(
                (c1 - c2).abs().max().item()
                + (s1 - s2).abs().max().item()
                + (p1 - p2).abs().max().item()
            )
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
            route_ids=(
                batch.route_ids.to(dev, non_blocking=True) if batch.route_ids is not None else None
            ),
            discourse_mask=(
                batch.discourse_mask.to(dev, non_blocking=True)
                if batch.discourse_mask is not None
                else None
            ),
            meta_features=(
                batch.meta_features.to(dev, non_blocking=True)
                if batch.meta_features is not None
                else None
            ),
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
            sibling_push_boost=self.sibling_push_boost,
            signed_sibling_boost=self.signed_sibling_boost,
            subcenter_diversity_weight=self.subcenter_diversity_weight,
            route_adv_weight=self.route_adv_weight,
            prompt_purity_weight=self.prompt_purity_weight,
            hard_pair_boost=self.hard_pair_boost,
            route_pos_boost=self.route_pos_boost,
            ortho_proj_weight=self.ortho_proj_weight,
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
                        discourse_mask=(
                            b.discourse_mask.to(dev, non_blocking=True)
                            if b.discourse_mask is not None
                            else None
                        ),
                        meta_features=(
                            b.meta_features.to(dev, non_blocking=True)
                            if b.meta_features is not None
                            else None
                        ),
                    )
                    logits18 = (cos_sim[:, :n_tgt].float() * scale).detach().cpu().numpy()
                    all_logits18.append(logits18)
                    all_uprompt.append(u_prompt.float().detach().cpu().numpy())
                    all_y.append(b.labels.detach().cpu().numpy())
        finally:
            if was_train:
                m.train()

        if not all_logits18:
            return SliceMetric(score=float("nan"), count=0)  # nothing was measured, and NaN breaches the gate

        Z = np.concatenate(all_logits18, axis=0)
        Up = np.concatenate(all_uprompt, axis=0)
        Y = np.concatenate(all_y, axis=0)

        valid = (Y >= 0) & (Y < n_tgt)
        Z, Up, Y = Z[valid], Up[valid], Y[valid]
        if len(Y) == 0:
            return SliceMetric(score=float("nan"), count=0)
        if not (np.isfinite(Z).all() and np.isfinite(Up).all()):
            return SliceMetric(score=float("nan"), count=int(len(Y)))  # argmax over NaN would score class 0

        z_shift = Z - Z.max(axis=1, keepdims=True)
        lp_raw = z_shift - np.log(np.exp(z_shift).sum(axis=1, keepdims=True))
        ba_raw = macro_balanced_accuracy(Y, lp_raw.argmax(axis=1), n_classes=n_tgt)

        n_present = len(np.unique(Y))
        if n_present >= 12 and self.cavity_alpha > 0.0:
            lp_cav = cavity_prompt_logprobs(
                Z, Up, sim_thr=self.cavity_sim_thr, alpha=self.cavity_alpha
            )
        else:
            lp_cav = lp_raw
        ba_cav = macro_balanced_accuracy(Y, lp_cav.argmax(axis=1), n_classes=n_tgt)

        if n_present >= 12:
            lp_sk = damped_sinkhorn_logprobs(lp_cav, alpha=self.sinkhorn_alpha)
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

        if self.primary_eval_mode == "raw" or n_present < 12:
            primary = ba_raw
        elif self.primary_eval_mode == "suite_auto" and ("route" in slice_name or "rewrite" in slice_name):
            primary = ba_raw
        elif self.primary_eval_mode == "cavity":
            primary = ba_cav
        else:
            primary = ba_dp
        return SliceMetric(
            score=primary,
            count=int(len(Y)),
            aux={
                "ba_raw": round(ba_raw, 5),
                "ba_cavity": round(ba_cav, 5),
                "ba_sinkhorn": round(ba_sk, 5),
                "ba_ortho_dp": round(ba_dp, 5),
            },
        )
