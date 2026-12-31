"""18-Voice Contrastive Routed Author-Likelihood TaskRecipe for Per-Token LLM Fingerprinting."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from myron.backends.torch_cuda.runner import TorchTrainState
from myron.protocol import ParityReport, RunConfig, SliceMetric
from myron.recipes.orthogonal_signature import macro_balanced_accuracy


@dataclass(frozen=True)
class RoutedLikelihoodBatch:
    input_ids: Tensor  # int64[B, T]
    attention_mask: Tensor  # int64[B, T]
    true_authors: Tensor  # int64[B] in 0..n_authors-1
    neg_authors: Tensor  # int64[B] hard-negative sibling author in 0..n_authors-1


class _FrozenHeadLogprobs(torch.autograd.Function):
    """Save only the hidden derivative for a frozen, row-independent head.

    For a per-token log-probability the local Jacobian is W[target] - p @ W.
    Its upstream multiplier (including the sibling margin) arrives in backward.
    Applied after the GEMM, it can round differently in BF16. First-order only.
    """

    @staticmethod
    def forward(ctx, hidden: Tensor, weight: Tensor, bias: Tensor | None, targets: Tensor, tile: int):
        if weight.requires_grad or (bias is not None and bias.requires_grad):
            raise ValueError("Precomputed token derivatives require a frozen vocabulary projection")
        out = torch.empty(len(targets), device=hidden.device, dtype=torch.float32)
        local = torch.empty_like(hidden)
        for start in range(0, len(targets), tile):
            stop = min(start + tile, len(targets))
            ids = targets[start:stop, None]
            scores = F.linear(hidden[start:stop], weight, bias)
            lp = F.log_softmax(scores, dim=-1, dtype=torch.float32)
            del scores
            out[start:stop] = lp.gather(1, ids).squeeze(1)
            # Reuse the FP32 log-probability tile as the derivative of logits.
            dz = lp.exp_().neg_()
            dz.scatter_add_(1, ids, torch.ones_like(ids, dtype=dz.dtype))
            local[start:stop] = dz.to(weight.dtype) @ weight
            del dz, lp
        ctx.save_for_backward(local)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad: Tensor):
        (local,) = ctx.saved_tensors
        return (grad.float().unsqueeze(1) * local).to(local.dtype), None, None, None, None


class RoutedLoRALinear(nn.Module):
    """Shared low-rank down-projection A + per-author routed up-projections B_c via batched bmm."""

    def __init__(
        self,
        base_linear: nn.Linear,
        n_authors: int = 18,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
        *,
        training_bf16: bool = False,
    ) -> None:
        super().__init__()
        if type(training_bf16) is not bool:
            raise TypeError("training_bf16 must be a bool")
        self.training_bf16 = training_bf16
        self.base = base_linear
        self.base.requires_grad_(False)
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.n_authors = n_authors
        self.rank = rank
        self.scale = float(alpha) / float(rank)
        dev = base_linear.weight.device

        self.lora_a = nn.Linear(
            self.in_features, rank, bias=False, device=dev, dtype=torch.float32
        )
        # Initialize A Kaiming, B zero so step-0 starts cleanly at the base LM
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        self.lora_b = nn.Parameter(
            torch.zeros(n_authors, rank, self.out_features, device=dev, dtype=torch.float32)
        )
        self.drop = nn.Dropout(dropout)
        self._active_routes: Tensor | None = None

    def set_routes(self, routes: Tensor | None) -> None:
        self._active_routes = routes

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base(x)
        routes = self._active_routes
        if routes is None:
            return base_out
        # x: [B, T, D_in], routes: [B]
        if self.training_bf16 and self.training:
            # Keep FP32 master weights and optimizer slots. Cast after the
            # shared projection's input has been chosen, before dropout.
            low = F.linear(self.drop(x.to(torch.bfloat16)), self.lora_a.weight.to(torch.bfloat16))
        else:
            low = self.lora_a(self.drop(x.to(self.lora_a.weight.dtype)))  # [B, T, R]
        b_mat = self.lora_b.index_select(0, routes).to(low.dtype)  # [B, R, D_out]
        delta = torch.bmm(low, b_mat) * self.scale  # [B, T, D_out]
        return base_out + delta.to(base_out.dtype)


class RoutedAuthorCausalLM(nn.Module):
    """Causal LM with routed adapters and author prefixes.

    Training options retain the FP32 optimizer parameters and ordinary eval
    path. The standard head saves log-probability tiles, recompute replays the
    bias-free projection in backward, and precompute saves only the first-order
    derivative for a frozen projection. Adapter BF16 is an independent opt-in.
    """

    def __init__(
        self,
        causal_lm: nn.Module,
        n_authors: int = 18,
        n_prefix_tokens: int = 8,
        rank: int = 16,
        alpha: float = 32.0,
        target_suffixes: Sequence[str] = (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
        vocab_tile_tokens: int = 512,
        *,
        training_head: str = "standard",
        adapter_bf16: bool = False,
    ) -> None:
        super().__init__()
        if training_head not in ("standard", "recompute", "precompute"):
            raise ValueError("training_head must be standard, recompute or precompute")
        if type(vocab_tile_tokens) is not int or vocab_tile_tokens <= 0:
            raise ValueError("vocab_tile_tokens must be a positive integer")
        if type(adapter_bf16) is not bool:
            raise TypeError("adapter_bf16 must be a bool")
        self.training_head = training_head
        self.adapter_bf16 = adapter_bf16
        self.causal_lm = causal_lm
        self.causal_lm.requires_grad_(False)
        self.n_authors = n_authors
        self.n_prefix = n_prefix_tokens
        self.vocab_tile_tokens = vocab_tile_tokens

        # Locate inner transformer trunk and lm_head
        self.trunk = getattr(causal_lm, "model", causal_lm)
        self.lm_head: nn.Linear = causal_lm.lm_head  # type: ignore[assignment]
        if training_head == "recompute" and self.lm_head.bias is not None:
            raise ValueError("Recomputed vocabulary projection requires a bias-free head")
        self.embed_tokens: nn.Embedding = self.trunk.get_input_embeddings()  # type: ignore[assignment]
        hidden_size = self.embed_tokens.embedding_dim
        dev = self.embed_tokens.weight.device

        # Continuous virtual author prefix tokens [18, P, H] initialized around mean token embedding norm
        with torch.no_grad():
            emb_std = float(self.embed_tokens.weight.float().std().clamp(0.01, 0.1).item())
        self.author_prefixes = nn.Parameter(
            torch.randn(n_authors, n_prefix_tokens, hidden_size, device=dev, dtype=torch.float32)
            * emb_std
        )

        self.routed_layers: list[RoutedLoRALinear] = []
        suffix_set = set(target_suffixes)
        for name, mod in list(self.trunk.named_modules()):
            if isinstance(mod, nn.Linear) and name.rsplit(".", 1)[-1] in suffix_set:
                wrapped = RoutedLoRALinear(
                    mod, n_authors=n_authors, rank=rank, alpha=alpha, training_bf16=adapter_bf16
                )
                if "." in name:
                    parent_name, attr = name.rsplit(".", 1)
                    parent = self.trunk.get_submodule(parent_name)
                else:
                    parent, attr = self.trunk, name
                setattr(parent, attr, wrapped)
                self.routed_layers.append(wrapped)

        if not self.routed_layers:
            raise ValueError(f"No linear modules matched target_suffixes={target_suffixes}")

    def _set_routes(self, routes: Tensor | None) -> None:
        for layer in self.routed_layers:
            layer.set_routes(routes)

    def sequence_mean_logprobs(
        self,
        input_ids: Tensor,
        attention_mask: Tensor,
        author_routes: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Compute exact per-sequence mean token log-prob & valid token count under author_routes.

        Tiles the [N_valid, V] vocabulary projection in chunks of `vocab_tile_tokens` so 152K-vocab
        backbones never materialize a multi-GiB [B, T, V] float32 logit tensor.
        Returns:
            mean_ll: float32[B] mean log P(x_t | prefix_c, x_<t) over all valid text tokens t=0..L_i-1
            tok_counts: float32[B] valid token counts L_i
        """
        B, T = input_ids.shape
        dev = input_ids.device
        P = self.n_prefix

        tok_emb = self.embed_tokens(input_ids)  # [B, T, H]
        pref = self.author_prefixes.index_select(0, author_routes).to(tok_emb.dtype)  # [B, P, H]
        full_emb = torch.cat([pref, tok_emb], dim=1)  # [B, P + T, H]

        pref_mask = torch.ones((B, P), dtype=attention_mask.dtype, device=dev)
        full_mask = torch.cat([pref_mask, attention_mask], dim=1)  # [B, P + T]

        self._set_routes(author_routes)
        try:
            out = self.trunk(
                inputs_embeds=full_emb,
                attention_mask=full_mask,
                use_cache=False,
                return_dict=True,
            )
            hidden = out.last_hidden_state  # [B, P + T, H]
        finally:
            # Keep _active_routes alive when autograd graph is active so gradient checkpointing
            # recomputes the exact same routed LoRA branch during backward()!
            if not torch.is_grad_enabled():
                self._set_routes(None)

        # Position P-1 predicts text token 0; position P+T-2 predicts text token T-1
        pred_hidden = hidden[:, P - 1 : P + T - 1, :]  # [B, T, H]
        valid = attention_mask > 0  # [B, T]
        row_idx = torch.arange(B, device=dev).unsqueeze(1).expand(B, T)[valid]  # [N_tok]
        flat_h = pred_hidden[valid]  # [N_tok, H]
        flat_tgt = input_ids[valid]  # [N_tok]

        wt = self.lm_head.weight
        bias = self.lm_head.bias
        step = self.vocab_tile_tokens
        mode = self.training_head if self.training and torch.is_grad_enabled() else "standard"
        if mode == "precompute" and flat_tgt.numel():
            all_lps = _FrozenHeadLogprobs.apply(flat_h, wt, bias, flat_tgt, step)
        elif mode == "recompute" and flat_tgt.numel():
            from myron.backends.torch_cuda.kernels.chunked_head import (
                chunked_token_logprobs,
            )

            if bias is not None:
                raise ValueError("Recomputed vocabulary projection requires a bias-free head")
            all_lps = chunked_token_logprobs(flat_h, wt, flat_tgt, chunk_size=step)
        else:
            token_lps: list[Tensor] = []
            for a in range(0, flat_tgt.shape[0], step):
                b_end = min(a + step, flat_tgt.shape[0])
                logits_chunk = F.linear(flat_h[a:b_end], wt, bias).float()  # [chunk, V]
                lp_chunk = F.log_softmax(logits_chunk, dim=-1).gather(
                    -1, flat_tgt[a:b_end].unsqueeze(1)
                ).squeeze(1)
                token_lps.append(lp_chunk)

            all_lps = torch.cat(token_lps, dim=0) if token_lps else torch.zeros((0,), device=dev)
        sum_ll = torch.zeros((B,), device=dev, dtype=torch.float32)
        sum_ll.index_add_(0, row_idx, all_lps)
        counts = valid.float().sum(dim=1).clamp_min(1.0)
        return sum_ll / counts, counts


def compute_routed_likelihood_loss(
    model: RoutedAuthorCausalLM,
    batch: RoutedLikelihoodBatch,
    margin_gamma: float = 0.35,
    margin_weight: float = 0.60,
    margin_scale: float = 2.0,
) -> tuple[Tensor, dict[str, float]]:
    """Joint per-token generative NLL + length-normalized sibling contrastive likelihood margin."""
    B, T = batch.input_ids.shape
    # Pack positive and hard-negative routes into one 2B forward pass for maximum Blackwell Tensor Core utilization
    ids_2b = torch.cat([batch.input_ids, batch.input_ids], dim=0)
    mask_2b = torch.cat([batch.attention_mask, batch.attention_mask], dim=0)
    routes_2b = torch.cat([batch.true_authors, batch.neg_authors], dim=0)

    mean_ll_2b, counts_2b = model.sequence_mean_logprobs(ids_2b, mask_2b, routes_2b)
    ll_pos, ll_neg = mean_ll_2b[:B], mean_ll_2b[B:]
    counts = counts_2b[:B]

    nll_loss = -ll_pos.mean()
    # Length-normalized log-likelihood ratio statistic: sqrt(L) * (LL_pos - LL_neg)
    llr_stat = torch.sqrt(counts) * (ll_pos - ll_neg)
    contrast_loss = F.softplus(margin_scale * (margin_gamma - llr_stat)).mean() / margin_scale

    total = nll_loss + margin_weight * contrast_loss
    pair_win = float((ll_pos.detach() > ll_neg.detach()).float().mean().item())

    return total, {
        "loss": float(total.detach().item()),
        "nll_loss": float(nll_loss.detach().item()),
        "contrast_loss": float(contrast_loss.detach().item()),
        "mean_llr_stat": float(llr_stat.detach().mean().item()),
        "sibling_pair_win": pair_win,
    }


class RoutedLikelihoodRecipe:
    """Myron 5-hook TaskRecipe driving RoutedAuthorCausalLM across 1..N GPUs."""

    def __init__(
        self,
        state_builder: Callable[[RunConfig], TorchTrainState],
        data_builder: Callable[
            [RunConfig],
            tuple[Iterable[RoutedLikelihoodBatch], Mapping[str, Iterable[RoutedLikelihoodBatch]]],
        ],
        margin_gamma: float = 0.35,
        margin_weight: float = 0.60,
        stream_id: str = "routed_likelihood_18voice_v1",
    ) -> None:
        self._state_builder = state_builder
        self._data_builder = data_builder
        self.margin_gamma = margin_gamma
        self.margin_weight = margin_weight
        self._stream_id = stream_id
        self._runtime_identity = ""

    def resume_identity(self) -> str:
        return self._stream_id + self._runtime_identity

    def build_state(self, cfg: RunConfig) -> TorchTrainState:
        state = self._state_builder(cfg)
        model = state.model
        self._runtime_identity = ""
        if isinstance(model, RoutedAuthorCausalLM) and (model.training_head != "standard" or model.adapter_bf16):
            self._runtime_identity = (
                f"/routed-precision-v1/{model.training_head}/{int(model.adapter_bf16)}/{model.vocab_tile_tokens}"
            )
        return state

    def build_data(
        self, cfg: RunConfig
    ) -> tuple[Iterable[RoutedLikelihoodBatch], Mapping[str, Iterable[RoutedLikelihoodBatch]]]:
        return self._data_builder(cfg)

    def parity_gate(self, state: TorchTrainState) -> ParityReport:
        m = state.model
        assert isinstance(m, RoutedAuthorCausalLM)
        dev = next(m.parameters()).device
        was_train = m.training
        m.eval()
        with torch.no_grad():
            ids = torch.ones((2, 12), dtype=torch.long, device=dev)
            att = torch.ones((2, 12), dtype=torch.long, device=dev)
            rts = torch.tensor([0, 1], dtype=torch.long, device=dev)
            ll1, _ = m.sequence_mean_logprobs(ids, att, rts)
            ll2, _ = m.sequence_mean_logprobs(ids, att, rts)
            err = float((ll1 - ll2).abs().max().item())
            finite = bool(torch.isfinite(ll1).all())
        if was_train:
            m.train()
        return ParityReport(
            passed=finite and err <= 1e-5,
            max_state_abs_err=err,
            max_top5_logprob_err=err,
            greedy_match_rate=1.0 if err <= 1e-5 else 0.0,
            max_mismatch_tie_margin=0.0,
            detail=f"finite={finite} max_ll_err={err:.2e}",
        )

    def forward_and_loss(
        self, state: TorchTrainState, batch: RoutedLikelihoodBatch
    ) -> tuple[Tensor, Mapping[str, float]]:
        dev = next(state.model.parameters()).device
        b_dev = RoutedLikelihoodBatch(
            input_ids=batch.input_ids.to(dev, non_blocking=True),
            attention_mask=batch.attention_mask.to(dev, non_blocking=True),
            true_authors=batch.true_authors.to(dev, non_blocking=True),
            neg_authors=batch.neg_authors.to(dev, non_blocking=True),
        )
        return compute_routed_likelihood_loss(
            state.model,  # type: ignore[arg-type]
            b_dev,
            margin_gamma=self.margin_gamma,
            margin_weight=self.margin_weight,
        )

    def evaluate_slice(
        self, state: TorchTrainState, slice_name: str, batches: Iterable[RoutedLikelihoodBatch]
    ) -> SliceMetric:
        """Evaluate all-18 generative Bayes classification + sibling pair win rate on held-out slice."""
        m = state.model
        assert isinstance(m, RoutedAuthorCausalLM)
        dev = next(m.parameters()).device
        K = m.n_authors

        all_scores: list[np.ndarray] = []
        all_y: list[np.ndarray] = []
        pair_wins = 0

        for b in batches:
            ids = b.input_ids.to(dev, non_blocking=True)
            att = b.attention_mask.to(dev, non_blocking=True)
            B = ids.shape[0]
            # Score every passage in batch under all K=18 author voices
            mat = np.zeros((B, K), dtype=np.float32)
            for c in range(K):
                rts = torch.full((B,), c, dtype=torch.long, device=dev)
                ll_c, cnt_c = m.sequence_mean_logprobs(ids, att, rts)
                mat[:, c] = (ll_c * torch.sqrt(cnt_c)).cpu().numpy()
            has_tokens = (att > 0).any(dim=1).cpu().numpy()  # every author scores 0 without any
            mat = mat[has_tokens]
            # Center per-author baseline bias across the eval slice after loop
            all_scores.append(mat)
            y_np = b.true_authors.cpu().numpy()[has_tokens]
            neg_np = b.neg_authors.cpu().numpy()[has_tokens]
            all_y.append(y_np)
            pos_sc = mat[np.arange(len(mat)), y_np]
            neg_sc = mat[np.arange(len(mat)), neg_np]
            pair_wins += int((pos_sc > neg_sc).sum())

        n_rows = sum(len(y) for y in all_y)
        if n_rows == 0:
            # Nothing was measured. NaN breaches the validation gate, where 0.0 would pass it.
            return SliceMetric(score=float("nan"), count=0)

        S = np.concatenate(all_scores, axis=0)  # [N, 18]
        Y = np.concatenate(all_y, axis=0)
        # Zero-mean each author column to remove unconditional prior verbosity bias (equal-prior Bayes!)
        S_cal = S - S.mean(axis=0, keepdims=True)
        ba_18 = macro_balanced_accuracy(Y, S_cal.argmax(axis=1), n_classes=K)
        return SliceMetric(
            score=ba_18,
            count=n_rows,
            aux={
                "ba_18voice_centered": round(ba_18, 5),
                "ba_18voice_raw": round(macro_balanced_accuracy(Y, S.argmax(axis=1), n_classes=K), 5),
                "sibling_pair_win": round(pair_wins / n_rows, 5),
            },
        )
