"""Multi-Author Sequential Multi-Token Prediction (MTP) Speculative Verifier Recipe.

Trains K lightweight author-routed Multi-Token Prediction (MTP) drafter heads on top of a
single frozen CausalLM trunk (1 trunk pass per text, K routed multi-horizon MTP heads).
Each author's MTP head predicts horizons k = 1..H (t+1, t+2, ..., t+H) sequentially using
causal self-attention + DeepSeek/Qwen-style [RMSNorm(z_{t,k-1}); RMSNorm(embed(x_{t+k-1}))]
fusion without advancing the heavy trunk.

Because an MTP head relies on multi-token phrase/cadence planning rather than deep trunk
re-analysis, each head achieves high multi-step speculative acceptance on the author it was
trained on and sharp horizon decay on other authors—providing a fast generative + prompt-cluster
confidence layer for both open- and closed-weight generators.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from myron.backends.torch_cuda.kernels.chunked_head import (
    chunked_frozen_head_logprobs,
    chunked_token_logprobs,
)
from myron.backends.torch_cuda.runner import TorchTrainState
from myron.protocol import ParityReport, RunConfig, SliceMetric
from myron.recipes.routed_likelihood import RoutedLoRALinear


@dataclass(frozen=True)
class RoutedMTPBatch:
    """Tokenized batch with 1 positive author + (M-1) negative/sibling candidate authors per row."""

    input_ids: torch.Tensor  # int64[B, T]
    attention_mask: torch.Tensor  # int64/bool[B, T]
    candidate_authors: torch.Tensor  # int64[B, M], col 0 is the true author!
    word_start_mask: torch.Tensor | None = (
        None  # float32[B, T], optional weight mask for word boundaries
    )


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class _Fp32Linear(nn.Linear):
    """Bias-free projection that trains an FP32 weight and multiplies in the input's dtype."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight.to(x.dtype))


def _apply_rotary(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    # x: [B, n_heads, T, head_dim], cos/sin: [1, 1, T, head_dim//2]
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    rx1 = x1 * cos - x2 * sin
    rx2 = x2 * cos + x1 * sin
    return torch.cat([rx1, rx2], dim=-1)


class CausalRoutedMTPBlock(nn.Module):
    """1-layer Causal Transformer MTP Drafter Block with K-author RoutedLoRALinear projections.

    Every weight is FP32. The block computes in the dtype of its hidden-state input.
    """

    def __init__(
        self,
        hidden_size: int,
        n_authors: int,
        n_heads: int = 16,
        intermediate_size: int | None = None,
        rank: int = 24,
        alpha: float = 48.0,
        max_horizons: int = 4,
        *,
        training_bf16: bool = False,
    ) -> None:
        super().__init__()
        if type(training_bf16) is not bool:
            raise TypeError("training_bf16 must be a bool")
        if hidden_size % n_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by n_heads ({n_heads})"
            )
        self.hidden_size = int(hidden_size)
        self.n_authors = int(n_authors)
        self.n_heads = int(n_heads)
        self.head_dim = hidden_size // n_heads
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        inter = int(intermediate_size or (hidden_size * 2))

        self.norm_h = _RMSNorm(hidden_size)
        self.norm_e = _RMSNorm(hidden_size)

        # DeepSeek/Qwen MTP [norm(z); norm(e)] -> H fusion, initialized to [I | 0] so step-0 preserves trunk space
        eh_base = _Fp32Linear(2 * hidden_size, hidden_size)
        with torch.no_grad():
            eh_base.weight.zero_()
            eh_base.weight[:, :hidden_size].copy_(torch.eye(hidden_size))
        for p in eh_base.parameters():
            p.requires_grad_(True)
        self.eh_proj = RoutedLoRALinear(
            eh_base,
            n_authors=n_authors,
            rank=rank,
            alpha=alpha,
            training_bf16=training_bf16,
        )

        # Horizon + Author step embedding [max_horizons, n_authors, H]
        self.horizon_author_bias = nn.Parameter(
            torch.zeros(max_horizons, n_authors, hidden_size, dtype=torch.float32)
        )

        # Causal self-attention with shared base + K-author routed LoRA
        self.attn_norm = _RMSNorm(hidden_size)
        q_b = _Fp32Linear(hidden_size, hidden_size)
        k_b = _Fp32Linear(hidden_size, hidden_size)
        v_b = _Fp32Linear(hidden_size, hidden_size)
        o_b = _Fp32Linear(hidden_size, hidden_size)
        nn.init.zeros_(
            o_b.weight
        )  # Zero-init residual output at step 0 for smooth warm start!
        for lin in (q_b, k_b, v_b, o_b):
            for p in lin.parameters():
                p.requires_grad_(True)
        self.q_proj = RoutedLoRALinear(
            q_b,
            n_authors=n_authors,
            rank=rank,
            alpha=alpha,
            training_bf16=training_bf16,
        )
        self.k_proj = RoutedLoRALinear(
            k_b,
            n_authors=n_authors,
            rank=rank,
            alpha=alpha,
            training_bf16=training_bf16,
        )
        self.v_proj = RoutedLoRALinear(
            v_b,
            n_authors=n_authors,
            rank=rank,
            alpha=alpha,
            training_bf16=training_bf16,
        )
        self.o_proj = RoutedLoRALinear(
            o_b,
            n_authors=n_authors,
            rank=rank,
            alpha=alpha,
            training_bf16=training_bf16,
        )

        # SwiGLU MLP with shared base + K-author routed LoRA
        self.mlp_norm = _RMSNorm(hidden_size)
        gate_b = _Fp32Linear(hidden_size, inter)
        up_b = _Fp32Linear(hidden_size, inter)
        down_b = _Fp32Linear(inter, hidden_size)
        nn.init.zeros_(down_b.weight)  # Zero-init residual output at step 0!
        for lin in (gate_b, up_b, down_b):
            for p in lin.parameters():
                p.requires_grad_(True)
        self.gate_proj = RoutedLoRALinear(
            gate_b,
            n_authors=n_authors,
            rank=rank,
            alpha=alpha,
            training_bf16=training_bf16,
        )
        self.up_proj = RoutedLoRALinear(
            up_b,
            n_authors=n_authors,
            rank=rank,
            alpha=alpha,
            training_bf16=training_bf16,
        )
        self.down_proj = RoutedLoRALinear(
            down_b,
            n_authors=n_authors,
            rank=rank,
            alpha=alpha,
            training_bf16=training_bf16,
        )

        # Per-author output RMSNorm scale adjustment
        self.author_out_scale = nn.Parameter(
            torch.ones(n_authors, hidden_size, dtype=torch.float32)
        )

        inv_freq = 1.0 / (
            10000.0
            ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self._routed_modules: list[RoutedLoRALinear] = [
            self.eh_proj,
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.o_proj,
            self.gate_proj,
            self.up_proj,
            self.down_proj,
        ]
        # Unlike a pretrained trunk, the MTP drafter block's shared base weights are newly created
        # and train jointly with the K author-routed LoRA deltas!
        for mod in self._routed_modules:
            for p in mod.base.parameters():
                p.requires_grad_(True)

    def set_routes(self, routes: torch.Tensor | None) -> None:
        for mod in self._routed_modules:
            mod._active_routes = routes

    def _rope(
        self, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)  # [T, head_dim//2]
        cos = freqs.cos().to(dtype)[None, None, :, :]
        sin = freqs.sin().to(dtype)[None, None, :, :]
        return cos, sin

    def forward(
        self,
        z_prev: torch.Tensor,  # [N, L, H]
        next_tok_emb: torch.Tensor | None,  # [N, L, H] (None for horizon k=1)
        valid_mask: torch.Tensor,  # [N, L] bool/float
        author_routes: torch.Tensor,  # int64[N]
        horizon_idx: int,
    ) -> torch.Tensor:
        N, L, H = z_prev.shape
        self.set_routes(author_routes)
        try:
            if next_tok_emb is None:
                # Horizon k=1: adapt trunk state directly (no future token input!)
                u = z_prev
            else:
                cat = torch.cat(
                    [self.norm_h(z_prev), self.norm_e(next_tok_emb)], dim=-1
                )
                u = self.eh_proj(cat)

            hab = (
                self.horizon_author_bias[horizon_idx]
                .index_select(0, author_routes)
                .to(u.dtype)
            )
            u = u + hab.unsqueeze(1)

            # Strictly causal self-attention (position t only attends to s <= t, preventing any future leakage!)
            h_norm = self.attn_norm(u)
            q = (
                self.q_proj(h_norm)
                .view(N, L, self.n_heads, self.head_dim)
                .transpose(1, 2)
            )
            k = (
                self.k_proj(h_norm)
                .view(N, L, self.n_heads, self.head_dim)
                .transpose(1, 2)
            )
            v = (
                self.v_proj(h_norm)
                .view(N, L, self.n_heads, self.head_dim)
                .transpose(1, 2)
            )
            cos, sin = self._rope(L, u.device, q.dtype)
            q = _apply_rotary(q, cos, sin)
            k = _apply_rotary(k, cos, sin)

            # Build explicit causal + key-padding boolean mask [N, 1, L, L]
            causal = torch.tril(torch.ones((L, L), dtype=torch.bool, device=u.device))[
                None, None, :, :
            ]
            k_valid = valid_mask.bool()[:, None, None, :]
            attn_mask = (
                causal & k_valid
            )  # row 0 always has col 0 valid as long as sequence starts non-padded
            # Guard empty padded rows so softmax never NaNs
            attn_mask = (
                attn_mask
                | torch.eye(L, dtype=torch.bool, device=u.device)[None, None, :, :]
            )

            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, is_causal=False
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(N, L, H)
            u = u + self.o_proj(attn_out)

            m_norm = self.mlp_norm(u)
            mlp_out = self.down_proj(
                F.silu(self.gate_proj(m_norm)) * self.up_proj(m_norm)
            )
            z_next = u + mlp_out

            scale = (
                self.author_out_scale.index_select(0, author_routes)
                .to(z_next.dtype)
                .unsqueeze(1)
            )
            return z_next * scale
        finally:
            if not torch.is_grad_enabled():
                self.set_routes(None)


class RoutedAuthorMTP(nn.Module):
    """Frozen Multi-Depth CausalLM Trunk + K-Author Sequential Multi-Token Prediction (MTP) Verifier.

    Every trainable weight is FP32, whatever the trunk's dtype: in BF16 or FP16 a small optimizer step would
    round away. Activations and matrix products stay in the trunk's dtype. Move the model with `.to(device)`
    only; a dtype cast would reach the trainable weights too.
    """

    def __init__(
        self,
        causal_lm: nn.Module,
        n_authors: int = 18,
        horizons: int = 4,
        n_heads: int = 16,
        intermediate_size: int | None = None,
        rank: int = 24,
        alpha: float = 48.0,
        vocab_tile_tokens: int = 512,
        *,
        fused_accept_stats: bool = False,
        training_head: str = "recompute",
        adapter_bf16: bool = False,
    ) -> None:
        super().__init__()
        if horizons < 2:
            raise ValueError("horizons must be >= 2 for Multi-Token Prediction")
        self.n_authors = int(n_authors)
        self.horizons = int(horizons)
        if type(fused_accept_stats) is not bool:
            raise TypeError("fused_accept_stats must be a bool")
        if training_head not in ("recompute", "precompute"):
            raise ValueError("training_head must be 'recompute' or 'precompute'")
        if type(adapter_bf16) is not bool:
            raise TypeError("adapter_bf16 must be a bool")
        self.fused_accept_stats = fused_accept_stats
        self.training_head = training_head
        self.adapter_bf16 = adapter_bf16
        self.vocab_tile_tokens = int(vocab_tile_tokens)
        if self.vocab_tile_tokens <= 0:
            raise ValueError("vocab_tile_tokens must be positive")

        # Freeze 100% of base CausalLM trunk & LM head!
        for p in causal_lm.parameters():
            p.requires_grad_(False)

        self.trunk = getattr(causal_lm, "model", causal_lm)
        self.lm_head: nn.Linear = causal_lm.lm_head
        self.embed_tokens: nn.Embedding = (
            self.trunk.get_input_embeddings()
            if hasattr(self.trunk, "get_input_embeddings")
            else causal_lm.get_input_embeddings()
        )
        hidden_size = int(self.embed_tokens.embedding_dim)
        self.hidden_size = hidden_size

        # EAGLE-3 / DFlash style 3-depth trunk fusion [norm(h_mid), norm(h_deep), h_final] -> H
        # Initialized so [0, 0, I] passes exact final trunk state h_final at step 0!
        self.mid_norm1 = _RMSNorm(hidden_size)
        self.mid_norm2 = _RMSNorm(hidden_size)
        self.depth_fusion = _Fp32Linear(3 * hidden_size, hidden_size)
        with torch.no_grad():
            self.depth_fusion.weight.zero_()
            self.depth_fusion.weight[:, 2 * hidden_size :].copy_(torch.eye(hidden_size))

        self.mtp_block = CausalRoutedMTPBlock(
            hidden_size=hidden_size,
            n_authors=n_authors,
            n_heads=n_heads,
            intermediate_size=intermediate_size,
            rank=rank,
            alpha=alpha,
            max_horizons=horizons,
            training_bf16=adapter_bf16,
        )

    @torch.no_grad()
    def encode_trunk(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single frozen trunk forward pass returning (h_mid1, h_mid2, h_final) + token embeddings."""
        self.trunk.eval()
        tok_emb = self.embed_tokens(input_ids)
        out = self.trunk(
            inputs_embeds=tok_emb,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        hs = getattr(out, "hidden_states", None)
        h_final = out.last_hidden_state
        if hs is not None and len(hs) >= 4:
            n_l = len(hs) - 1
            h1 = hs[max(1, n_l // 2)]
            h2 = hs[max(2, (3 * n_l) // 4)]
        else:
            h1 = h_final
            h2 = h_final
        return torch.stack([h1, h2, h_final], dim=2), tok_emb  # [B, T, 3, H], [B, T, H]

    def fuse_trunk(self, stacked_hs: torch.Tensor) -> torch.Tensor:
        # stacked_hs: [B, T, 3, H]
        h1 = self.mid_norm1(stacked_hs[:, :, 0, :])
        h2 = self.mid_norm2(stacked_hs[:, :, 1, :])
        h3 = stacked_hs[:, :, 2, :]
        return self.depth_fusion(torch.cat([h1, h2, h3], dim=-1))

    def _tiled_token_stats(
        self,
        hidden: torch.Tensor,  # [N, L, H]
        targets: torch.Tensor,  # [N, L]
        need_accept_stats: bool = False,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        N, L, H = hidden.shape
        flat_h = hidden.reshape(N * L, H)
        flat_t = targets.reshape(N * L)
        w = self.lm_head.weight
        b = self.lm_head.bias

        if not need_accept_stats and (
            self.training
            and torch.is_grad_enabled()
            and self.training_head == "precompute"
            and not w.requires_grad
            and (b is None or not b.requires_grad)
        ):
            if valid_mask is None:
                lp = chunked_frozen_head_logprobs(
                    hidden, w, targets, bias=b, chunk_size=self.vocab_tile_tokens
                )
            else:
                keep = valid_mask.reshape(-1).nonzero(as_tuple=True)[0]
                selected = chunked_frozen_head_logprobs(
                    flat_h.index_select(0, keep),
                    w,
                    flat_t.index_select(0, keep),
                    bias=b,
                    chunk_size=self.vocab_tile_tokens,
                )
                lp = selected.new_zeros(N * L).index_copy_(0, keep, selected).view(N, L)
            return lp, None, None

        if b is None and not need_accept_stats:
            # A Python loop over logits still saves every [tile, V] for backward.
            # Recompute those tiles in backward and avoid projecting padding.
            if valid_mask is None:
                lp = chunked_token_logprobs(
                    hidden, w, targets, chunk_size=self.vocab_tile_tokens
                )
            else:
                keep = valid_mask.reshape(-1).nonzero(as_tuple=True)[0]
                selected = chunked_token_logprobs(
                    flat_h.index_select(0, keep),
                    w,
                    flat_t.index_select(0, keep),
                    chunk_size=self.vocab_tile_tokens,
                )
                lp = selected.new_zeros(N * L).index_copy_(0, keep, selected).view(N, L)
            return lp, None, None

        lps: list[torch.Tensor] = []
        top1s: list[torch.Tensor] = []
        probs: list[torch.Tensor] = []
        step = self.vocab_tile_tokens
        for s in range(0, N * L, step):
            e = min(s + step, N * L)
            if (
                need_accept_stats
                and self.fused_accept_stats
                and not torch.is_grad_enabled()
            ):
                from myron.backends.torch_cuda.kernels.selected_logprobs import (
                    selected_logprobs,
                )

                lp, first = selected_logprobs(F.linear(flat_h[s:e], w, b), flat_t[s:e])
                lps.append(lp)
                top1s.append((first == flat_t[s:e]).float())
                probs.append(torch.exp(lp))
                continue
            lg = F.linear(flat_h[s:e], w, b).float()
            lse = torch.logsumexp(lg, dim=-1)
            t_lg = lg.gather(-1, flat_t[s:e].unsqueeze(1)).squeeze(1)
            lp = t_lg - lse
            lps.append(lp)
            if need_accept_stats:
                top1s.append((lg.argmax(dim=-1) == flat_t[s:e]).float())
                probs.append(torch.exp(lp))
        lp_out = torch.cat(lps, dim=0).view(N, L)
        if not need_accept_stats:
            return lp_out, None, None
        return (
            lp_out,
            torch.cat(top1s, dim=0).view(N, L),
            torch.cat(probs, dim=0).view(N, L),
        )

    def score_candidates_from_trunk(
        self,
        h_fused: torch.Tensor,  # [B, T, H]
        tok_emb: torch.Tensor,  # [B, T, H]
        input_ids: torch.Tensor,  # [B, T]
        attention_mask: torch.Tensor,  # [B, T]
        candidate_authors: torch.Tensor,  # [B, M]
        need_accept_stats: bool = False,
    ) -> dict[str, list[torch.Tensor]]:
        """Run M candidate author MTP heads per row across horizons k = 1..H.

        Causal Alignment Guarantee:
          At horizon k (1-indexed, predicting token x_{t+k} from slot t in 0..T-1-k):
            - k=1: slot t sees h_fused[<=t] -> predicts input_ids[t+1]
            - k=2: slot t sees z_{<=t,1} and tok_emb[1..t+1] -> predicts input_ids[t+2]
            - k=3: slot t sees z_{<=t,2} and tok_emb[2..t+2] -> predicts input_ids[t+3]
            - k=4: slot t sees z_{<=t,3} and tok_emb[3..t+3] -> predicts input_ids[t+4]
          Zero target token x_{t+k} ever enters slots <= t!
        """
        B, T, H = h_fused.shape
        M = candidate_authors.shape[1]
        N = B * M

        # Expand trunk states across M candidate authors per passage: [B*M, T, H]
        z_cur = h_fused.unsqueeze(1).expand(B, M, T, H).reshape(N, T, H)
        emb_exp = tok_emb.unsqueeze(1).expand(B, M, T, H).reshape(N, T, H)
        ids_exp = input_ids.unsqueeze(1).expand(B, M, T).reshape(N, T)
        att_exp = attention_mask.unsqueeze(1).expand(B, M, T).reshape(N, T).float()
        routes = candidate_authors.reshape(N)

        horizon_lps: list[torch.Tensor] = []
        horizon_masks: list[torch.Tensor] = []
        horizon_top1: list[torch.Tensor] = []
        horizon_prob: list[torch.Tensor] = []

        max_k = min(self.horizons, T - 1)
        for k in range(1, max_k + 1):
            L_k = T - k  # valid slots 0 .. T - k - 1 predicting targets k .. T - 1
            z_in = z_cur[:, :L_k, :]
            e_in = None if k == 1 else emb_exp[:, k - 1 : k - 1 + L_k, :]
            v_mask = att_exp[:, k : k + L_k] * att_exp[:, :L_k]
            targets = ids_exp[:, k : k + L_k]

            z_cur = self.mtp_block(
                z_prev=z_in,
                next_tok_emb=e_in,
                valid_mask=v_mask,
                author_routes=routes,
                horizon_idx=k - 1,
            )
            lp, t1, pr = self._tiled_token_stats(
                z_cur, targets, need_accept_stats=need_accept_stats, valid_mask=v_mask
            )
            horizon_lps.append((lp * v_mask).view(B, M, L_k))
            horizon_masks.append(v_mask.view(B, M, L_k))
            if need_accept_stats and t1 is not None and pr is not None:
                horizon_top1.append((t1 * v_mask).view(B, M, L_k))
                horizon_prob.append((pr * v_mask).view(B, M, L_k))

        return {
            "logprobs": horizon_lps,
            "masks": horizon_masks,
            "top1": horizon_top1,
            "probs": horizon_prob,
        }


def compute_routed_mtp_loss(
    model: nn.Module,
    batch: RoutedMTPBatch,
    nll_horizon_weights: Sequence[float] = (0.50, 1.00, 1.00, 0.85),
    verify_horizon_weights: Sequence[float] = (0.35, 1.00, 1.15, 1.00),
    verify_scale: float = 2.0,
    verify_loss_weight: float = 0.85,
) -> tuple[torch.Tensor, dict[str, float]]:
    raw = model.module if hasattr(model, "module") else model
    assert isinstance(raw, RoutedAuthorMTP)

    stacked_hs, tok_emb = raw.encode_trunk(batch.input_ids, batch.attention_mask)
    h_fused = raw.fuse_trunk(stacked_hs)
    out = raw.score_candidates_from_trunk(
        h_fused=h_fused,
        tok_emb=tok_emb,
        input_ids=batch.input_ids,
        attention_mask=batch.attention_mask,
        candidate_authors=batch.candidate_authors,
        need_accept_stats=False,
    )

    lps_list = out["logprobs"]
    masks_list = out["masks"]
    B, _M = batch.candidate_authors.shape

    total_nll = torch.zeros((), device=batch.input_ids.device, dtype=torch.float32)
    total_ver = torch.zeros((), device=batch.input_ids.device, dtype=torch.float32)
    w_nll_sum = 0.0
    w_ver_sum = 0.0
    horizon_acc: dict[str, float] = {}

    for idx, (lp_bm, m_bm) in enumerate(zip(lps_list, masks_list)):
        k = idx + 1
        wn = float(nll_horizon_weights[min(idx, len(nll_horizon_weights) - 1)])
        wv = float(verify_horizon_weights[min(idx, len(verify_horizon_weights) - 1)])

        # Optional word-start token weighting (emphasizes cross-word phrasing over intra-word BPE suffixes)
        if batch.word_start_mask is not None:
            ws = batch.word_start_mask[:, k : k + lp_bm.shape[2]].unsqueeze(1)
            tok_w = m_bm * ws
        else:
            tok_w = m_bm

        denom = tok_w.sum(dim=-1).clamp_min(1.0)  # [B, M]
        seq_len_valid = m_bm[:, 0, :].sum(dim=-1).clamp_min(1.0)  # [B]

        # 1. Generative NLL on true author (candidate column 0)
        true_nll = -(lp_bm[:, 0, :] * tok_w[:, 0, :]).sum(dim=-1) / denom[:, 0]
        total_nll = total_nll + wn * true_nll.mean()
        w_nll_sum += wn

        # 2. Multi-author MTP verifier cross-entropy across M candidates (length-normalized sqrt(L) * mean_lp)
        mean_lp_bm = (lp_bm * tok_w).sum(dim=-1) / denom  # [B, M]
        scores_bm = mean_lp_bm * torch.sqrt(seq_len_valid).unsqueeze(1) * verify_scale
        targets_zero = torch.zeros(B, dtype=torch.long, device=scores_bm.device)
        ver_ce = F.cross_entropy(scores_bm, targets_zero)
        total_ver = total_ver + wv * ver_ce
        w_ver_sum += wv

        with torch.no_grad():
            win_k = float((scores_bm.argmax(dim=-1) == 0).float().mean().item())
            horizon_acc[f"mtp_k{k}_win"] = win_k

    nll_loss = total_nll / max(w_nll_sum, 1e-8)
    ver_loss = total_ver / max(w_ver_sum, 1e-8)
    loss = nll_loss + verify_loss_weight * ver_loss

    metrics = {
        "loss": float(loss.detach().item()),
        "mtp_nll": float(nll_loss.detach().item()),
        "mtp_verify_ce": float(ver_loss.detach().item()),
        **horizon_acc,
    }
    return loss, metrics


def cluster_mtp_confidence_logprobs(
    base_logprobs: np.ndarray,
    mtp_logprobs: np.ndarray,
    prompt_groups: Sequence[Any] | np.ndarray,
    mtp_weight_singleton: float = 0.18,
    mtp_weight_cluster: float = 0.30,
) -> np.ndarray:
    """Combine base classifier log-probs with prompt-cluster-demeaned MTP speculative confidence.

    Inside any prompt cluster of size >= 2, topic perplexity cancels out across rows sharing the
    same prompt: demeaning MTP scores across the cluster isolates pure author-specific multi-token
    draft acceptance and boosts confidence when clustering groups co-prompted passages.
    """
    base = np.asarray(base_logprobs, dtype=np.float64)
    mtp = np.asarray(mtp_logprobs, dtype=np.float64)
    base = (
        base
        - np.log(
            np.exp(base - base.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)
        )
        - base.max(axis=1, keepdims=True)
    )
    mtp = (
        mtp
        - np.log(
            np.exp(mtp - mtp.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True)
        )
        - mtp.max(axis=1, keepdims=True)
    )

    _, inv, counts = np.unique(
        np.asarray(prompt_groups), return_inverse=True, return_counts=True
    )
    out = base.copy()

    s1 = counts[inv] == 1
    if s1.any():
        out[s1] = (1.0 - mtp_weight_singleton) * base[s1] + mtp_weight_singleton * mtp[
            s1
        ]

    for g in np.flatnonzero(counts >= 2):
        idx = np.flatnonzero(inv == g)
        # Subtract cluster-mean MTP log-prob per author to strip prompt-level lexical difficulty!
        mtp_g = mtp[idx]
        mtp_rel = mtp_g - mtp_g.mean(axis=0, keepdims=True)
        mtp_rel = (
            mtp_rel
            - np.log(
                np.exp(mtp_rel - mtp_rel.max(axis=1, keepdims=True)).sum(
                    axis=1, keepdims=True
                )
            )
            - mtp_rel.max(axis=1, keepdims=True)
        )
        out[idx] = (1.0 - mtp_weight_cluster) * base[idx] + mtp_weight_cluster * (
            0.5 * mtp_g + 0.5 * mtp_rel
        )

    out = out - out.max(axis=1, keepdims=True)
    return out - np.log(np.exp(out).sum(axis=1, keepdims=True))


class RoutedMTPRecipe:
    """Myron TaskRecipe for K-Author Multi-Token Prediction (MTP) Speculative Verifier."""

    def __init__(
        self,
        state_builder: Callable[[RunConfig], TorchTrainState],
        data_builder: Callable[
            [RunConfig],
            tuple[Iterable[RoutedMTPBatch], Mapping[str, Iterable[RoutedMTPBatch]]],
        ],
        verify_scale: float = 2.0,
        verify_loss_weight: float = 0.85,
        stream_id: str = "routed_author_mtp_v1",
    ) -> None:
        self._state_builder = state_builder
        self._data_builder = data_builder
        self.verify_scale = float(verify_scale)
        self.verify_loss_weight = float(verify_loss_weight)
        self._stream_id = stream_id

    def resume_identity(self) -> str:
        return self._stream_id

    def build_state(self, cfg: RunConfig) -> TorchTrainState:
        return self._state_builder(cfg)

    def build_model_and_optimizer(self, cfg: RunConfig) -> TorchTrainState:
        return self._state_builder(cfg)

    def build_data(
        self, cfg: RunConfig
    ) -> tuple[Iterable[RoutedMTPBatch], Mapping[str, Iterable[RoutedMTPBatch]]]:
        return self._data_builder(cfg)

    def parity_gate(self, state: TorchTrainState) -> ParityReport:
        raw = state.model.module if hasattr(state.model, "module") else state.model
        assert isinstance(raw, RoutedAuthorMTP)
        dev = next(raw.parameters()).device
        was_train = raw.training
        raw.eval()
        with torch.no_grad():
            ids = torch.ones(
                (2, max(12, raw.horizons + 4)), dtype=torch.long, device=dev
            )
            att = torch.ones_like(ids)
            cands = torch.zeros(
                (2, min(2, raw.n_authors)), dtype=torch.long, device=dev
            )
            hs1, emb1 = raw.encode_trunk(ids, att)
            out1 = raw.score_candidates_from_trunk(
                raw.fuse_trunk(hs1), emb1, ids, att, cands
            )["logprobs"][-1]
            out2 = raw.score_candidates_from_trunk(
                raw.fuse_trunk(hs1), emb1, ids, att, cands
            )["logprobs"][-1]
            err = float((out1 - out2).abs().max().item())
            finite = bool(torch.isfinite(out1).all())
        if was_train:
            raw.train()
        detail = f"finite={finite} max_mtp_lp_err={err:.2e}"
        low = [
            name
            for name, p in raw.named_parameters()
            if p.requires_grad and torch.finfo(p.dtype).bits < 32
        ]
        if low:
            detail += (
                f"; {len(low)} trainable tensors are below FP32 (first: {low[0]}), so small optimizer "
                "steps would round away. Move RoutedAuthorMTP with .to(device), without a dtype"
            )
        return ParityReport(
            passed=finite and err <= 1e-5 and not low,
            max_state_abs_err=err,
            max_top5_logprob_err=err,
            greedy_match_rate=1.0 if err <= 1e-5 else 0.0,
            max_mismatch_tie_margin=0.0,
            detail=detail,
        )

    def move_batch_to_device(
        self, batch: RoutedMTPBatch, device: torch.device
    ) -> RoutedMTPBatch:
        return RoutedMTPBatch(
            input_ids=batch.input_ids.to(device, non_blocking=True),
            attention_mask=batch.attention_mask.to(device, non_blocking=True),
            candidate_authors=batch.candidate_authors.to(device, non_blocking=True),
            word_start_mask=(
                batch.word_start_mask.to(device, non_blocking=True)
                if batch.word_start_mask is not None
                else None
            ),
        )

    def forward_and_loss(
        self, state: TorchTrainState, batch: RoutedMTPBatch
    ) -> tuple[torch.Tensor, dict[str, float]]:
        dev = next(state.model.parameters()).device
        b_dev = self.move_batch_to_device(batch, dev)
        return compute_routed_mtp_loss(
            state.model,
            b_dev,
            verify_scale=self.verify_scale,
            verify_loss_weight=self.verify_loss_weight,
        )

    def train_step(
        self, state: TorchTrainState, batch: RoutedMTPBatch
    ) -> tuple[torch.Tensor, dict[str, float]]:
        return self.forward_and_loss(state, batch)

    @torch.no_grad()
    def evaluate_slice(
        self,
        state: TorchTrainState,
        slice_name: str,
        batches: Iterable[RoutedMTPBatch],
    ) -> SliceMetric:
        raw = state.model.module if hasattr(state.model, "module") else state.model
        assert isinstance(raw, RoutedAuthorMTP)
        dev = next(raw.parameters()).device
        K = raw.n_authors

        all_true: list[np.ndarray] = []
        all_scores_k1: list[np.ndarray] = []
        all_scores_mtp: list[np.ndarray] = []
        all_tau: list[np.ndarray] = []

        for b in batches:
            bd = self.move_batch_to_device(b, dev)
            B = bd.input_ids.shape[0]
            stacked_hs, tok_emb = raw.encode_trunk(bd.input_ids, bd.attention_mask)
            h_fused = raw.fuse_trunk(stacked_hs)

            # Evaluate all K author MTP heads on each validation passage!
            all_cands = (
                torch.arange(K, device=dev, dtype=torch.long).unsqueeze(0).expand(B, K)
            )
            out = raw.score_candidates_from_trunk(
                h_fused=h_fused,
                tok_emb=tok_emb,
                input_ids=bd.input_ids,
                attention_mask=bd.attention_mask,
                candidate_authors=all_cands,
                need_accept_stats=True,
            )
            lps = out["logprobs"]
            msks = out["masks"]
            probs = out["probs"]

            # Horizon 1 vs Multi-Token Lookahead (k >= 2)
            s_k1 = (
                ((lps[0] * msks[0]).sum(-1) / msks[0].sum(-1).clamp_min(1.0))
                .cpu()
                .numpy()
            )
            mtp_acc = np.zeros((B, K), dtype=np.float64)
            w_tot = 0.0
            for h_i in range(1, len(lps)):
                wh = 1.0 if h_i in (1, 2) else 0.8
                sh = (
                    ((lps[h_i] * msks[h_i]).sum(-1) / msks[h_i].sum(-1).clamp_min(1.0))
                    .cpu()
                    .numpy()
                )
                mtp_acc += wh * sh
                w_tot += wh
            if w_tot > 0:
                mtp_acc /= w_tot

            # Speculative expected accepted draft tokens E[tau_c] = sum_{m=1..H} prod_{k=1..m} p_k
            L_min = lps[-1].shape[2]
            cum_p = torch.ones((B, K, L_min), device=dev, dtype=torch.float32)
            tau_sum = torch.zeros((B, K, L_min), device=dev, dtype=torch.float32)
            for h_i in range(len(probs)):
                cum_p = cum_p * probs[h_i][:, :, :L_min]
                tau_sum = tau_sum + cum_p
            m_min = msks[-1][:, :, :L_min]
            mean_tau = (
                ((tau_sum * m_min).sum(-1) / m_min.sum(-1).clamp_min(1.0)).cpu().numpy()
            )

            has_targets = (msks[0][:, 0].sum(-1) > 0).cpu().numpy()  # every author scores 0 without any
            all_true.append(bd.candidate_authors[:, 0].cpu().numpy()[has_targets])
            all_scores_k1.append(s_k1[has_targets])
            all_scores_mtp.append((0.25 * s_k1 + 0.75 * mtp_acc)[has_targets])
            all_tau.append(mean_tau[has_targets])

        if not sum(map(len, all_true)):
            return SliceMetric(score=float("nan"), count=0)  # nothing was measured, and NaN breaches the gate
        y = np.concatenate(all_true, axis=0)
        S1 = np.concatenate(all_scores_k1, axis=0)
        SM = np.concatenate(all_scores_mtp, axis=0)
        TAU = np.concatenate(all_tau, axis=0)

        # Column-center across passages to remove global author verbosity bias
        S1_c = S1 - S1.mean(axis=0, keepdims=True)
        SM_c = SM - SM.mean(axis=0, keepdims=True)
        TAU_c = TAU - TAU.mean(axis=0, keepdims=True)

        from myron.recipes.orthogonal_signature import macro_balanced_accuracy

        ba_k1 = macro_balanced_accuracy(y, S1_c.argmax(axis=1), K)
        ba_mtp = macro_balanced_accuracy(y, SM_c.argmax(axis=1), K)
        ba_tau = macro_balanced_accuracy(y, TAU_c.argmax(axis=1), K)

        return SliceMetric(
            score=ba_mtp,
            count=len(y),
            aux={
                "ba_mtp_multihorizon": round(ba_mtp, 5),
                "ba_k1_only": round(ba_k1, 5),
                "ba_speculative_tau": round(ba_tau, 5),
            },
        )

    def data_stream_id(self, cfg: RunConfig) -> str:
        return self._stream_id
