"""Model-agnostic target tap discovery and compact draft vocabulary mapping for Tether and DFlash2.

Adapts speculative block drafters to arbitrary dense, Sparse-MoE, hybrid (recurrent + attention),
MLA, and VLM checkpoints without hardcoded layer indices or vocabulary constants.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from myron.quant.stream_eval import SpecialTokenMap, extract_special_token_map
from myron.quant.topology import ModelTopology, inspect_model_topology


def select_strided_kv_taps(
    layer_types: Sequence[str],
    num_taps: int = 5,
    *,
    upper_half: bool = True,
    allow_empty: bool = False,
) -> tuple[int, ...]:
    """Select strictly increasing KV-bearing attention layer indices, skipping linear recurrent blocks."""
    if not layer_types:
        raise ValueError("layer_types must be non-empty")
    if num_taps < 1:
        raise ValueError("num_taps must be >= 1")

    full_kv = [i for i, lt in enumerate(layer_types) if lt in ("full_attn", "mla_attn")]
    candidates = full_kv or [i for i, lt in enumerate(layer_types) if lt == "sliding_attn"]
    if not candidates:
        if allow_empty:
            return ()
        raise ValueError("Target model has zero attention KV layers (all layers are linear_recurrent)")
    if num_taps == 1:
        return (candidates[-1],)
    if len(candidates) <= num_taps:
        return tuple(candidates)

    pool = candidates[len(candidates) // 3 :] if (upper_half and len(candidates) >= 2 * num_taps) else candidates
    if len(pool) <= num_taps:
        return tuple(pool)

    picks = [pool[round(j * (len(pool) - 1) / (num_taps - 1))] for j in range(num_taps)]
    return tuple(sorted(set(picks)))


def _paired_recurrent_taps(layer_types: Sequence[str], kv_taps: Sequence[int]) -> tuple[int, ...]:
    recurrent_set = {i for i, lt in enumerate(layer_types) if lt == "linear_recurrent"}
    if not recurrent_set:
        return ()
    paired: list[int] = []
    for kv_idx in kv_taps:
        prev = max((r for r in recurrent_set if r < kv_idx), default=None)
        if prev is not None and prev not in paired:
            paired.append(prev)
    return tuple(paired)


@dataclass(frozen=True)
class TargetTapAdapter:
    """Resolved target dimensions, KV/recurrent tap layers, and special tokens for block drafting."""

    model_id: str
    model_type: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    vocab_size: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    rope_theta: float
    rms_norm_eps: float
    layer_types: tuple[str, ...]
    full_kv_layer_ids: tuple[int, ...]
    recurrent_layer_ids: tuple[int, ...]
    selected_kv_taps: tuple[int, ...]
    selected_recurrent_taps: tuple[int, ...]
    eos_token_id: int
    mask_token_id: int
    special_token_ids: tuple[int, ...]
    has_ple_or_engram: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_topology(
        cls,
        topology: ModelTopology,
        *,
        num_taps: int = 5,
        upper_half: bool = True,
        tokenizer_or_dir: Any = None,
    ) -> TargetTapAdapter:
        tok_src = tokenizer_or_dir
        if tok_src is None and topology.source and Path(topology.source).exists():
            tok_src = Path(topology.source)
        tok_map: SpecialTokenMap | None = extract_special_token_map(tok_src) if tok_src is not None else None

        vocab = topology.vocab_size
        special_ids = tuple(t for t in (tok_map.all_special_ids if tok_map else ()) if 0 <= t < vocab)
        if tok_map and tok_map.eos_ids and 0 <= tok_map.eos_ids[0] < vocab:
            eos_id = tok_map.eos_ids[0]
        elif topology.eos_token_id is not None and 0 <= topology.eos_token_id < vocab:
            eos_id = topology.eos_token_id
        else:
            eos_id = vocab - 1

        mask_id: int | None = None
        if tok_map:
            for tok_str, tid in tok_map.named_tokens.items():
                if "mask" in tok_str.lower() and 0 <= tid < vocab:
                    mask_id = tid
                    break
        if mask_id is None:
            non_eos = [t for t in special_ids if t != eos_id]
            if non_eos:
                mask_id = non_eos[-1]
            elif vocab >= 2 and eos_id == vocab - 1:
                mask_id = vocab - 2
            else:
                mask_id = max(0, vocab - 1)

        full_kv = tuple(i for i, lt in enumerate(topology.layer_types) if lt in ("full_attn", "mla_attn"))
        recurrent = tuple(i for i, lt in enumerate(topology.layer_types) if lt == "linear_recurrent")
        kv_taps = select_strided_kv_taps(
            topology.layer_types, num_taps=num_taps, upper_half=upper_half, allow_empty=True
        )
        rec_taps = _paired_recurrent_taps(topology.layer_types, kv_taps)

        return cls(
            model_id=topology.model_id,
            model_type=topology.model_type,
            num_layers=topology.num_layers,
            hidden_size=topology.hidden_size,
            intermediate_size=topology.intermediate_size,
            vocab_size=vocab,
            num_attention_heads=topology.num_attention_heads,
            num_kv_heads=topology.num_kv_heads,
            head_dim=topology.head_dim,
            rope_theta=topology.rope_theta,
            rms_norm_eps=topology.rms_norm_eps,
            layer_types=topology.layer_types,
            full_kv_layer_ids=full_kv,
            recurrent_layer_ids=recurrent,
            selected_kv_taps=kv_taps,
            selected_recurrent_taps=rec_taps,
            eos_token_id=eos_id,
            mask_token_id=mask_id,
            special_token_ids=special_ids,
            has_ple_or_engram=topology.role_params.get("engram_or_ple", 0) > 0,
        )

    @classmethod
    def from_target(
        cls,
        model_or_path: Any,
        *,
        num_taps: int = 5,
        upper_half: bool = True,
        tokenizer_or_dir: Any = None,
    ) -> TargetTapAdapter:
        topo = model_or_path if isinstance(model_or_path, ModelTopology) else inspect_model_topology(model_or_path)
        return cls.from_topology(topo, num_taps=num_taps, upper_half=upper_half, tokenizer_or_dir=tokenizer_or_dir)


@dataclass(frozen=True)
class CompactDraftVocab:
    """Arbitrary-vocabulary draft shortlist mapping preserving top-frequency and special tokens."""

    target_vocab_size: int
    draft_to_target: Tensor  # [V_draft] sorted int64 global token IDs
    target_to_draft: Tensor  # [V_target] int64 compact index or -1

    @property
    def draft_vocab_size(self) -> int:
        return int(self.draft_to_target.numel())

    @classmethod
    def from_ranks_or_prefix(
        cls,
        vocab_size: int,
        *,
        limit: int = 98304,
        special_token_ids: Sequence[int] = (),
        token_counts_or_ranks: Sequence[int] | Tensor | None = None,
        tail_special_window: int = 320,
    ) -> CompactDraftVocab:
        if vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")
        specials = {int(t) for t in special_token_ids if 0 <= int(t) < vocab_size}

        if token_counts_or_ranks is not None:
            raw_t = torch.as_tensor(token_counts_or_ranks).flatten()
            eff_lim = vocab_size if limit <= 0 else min(limit, vocab_size)
            if raw_t.is_floating_point():
                if int(raw_t.numel()) != vocab_size:
                    raise ValueError(
                        f"Float token frequency vector length {raw_t.numel()} != vocab_size {vocab_size}"
                    )
                order = torch.argsort(-raw_t.to(torch.float64), stable=True)
                top_ids = order[:eff_lim].tolist()
            else:
                arr = raw_t.to(torch.long)
                if int(arr.numel()) == vocab_size:
                    vals = arr.tolist()
                    if set(vals) == set(range(vocab_size)):
                        top_ids = vals[:eff_lim]
                    else:
                        order = torch.argsort(-arr, stable=True)
                        top_ids = order[:eff_lim].tolist()
                else:
                    top_ids = [int(x) for x in arr.tolist() if 0 <= int(x) < vocab_size][:eff_lim]
            selected = sorted(set(top_ids) | specials)
        elif vocab_size == 248320 and limit == 98304 and not specials:
            selected = [*range(98304), *range(248000, 248320)]
        elif limit <= 0 or limit >= vocab_size:
            selected = list(range(vocab_size))
        else:
            tail = set(range(max(limit, vocab_size - tail_special_window), vocab_size)) if not specials else set()
            selected = sorted(set(range(limit)) | specials | tail)

        d2t = torch.tensor(selected, dtype=torch.long)
        t2d = torch.full((vocab_size,), -1, dtype=torch.long)
        t2d[d2t] = torch.arange(len(selected), dtype=torch.long)
        return cls(target_vocab_size=vocab_size, draft_to_target=d2t, target_to_draft=t2d)

    @classmethod
    def from_tokenizer(
        cls,
        tokenizer_or_dir: Any,
        vocab_size: int,
        *,
        limit: int = 98304,
        token_counts_or_ranks: Sequence[int] | Tensor | None = None,
    ) -> CompactDraftVocab:
        tok_map = extract_special_token_map(tokenizer_or_dir)
        return cls.from_ranks_or_prefix(
            vocab_size,
            limit=limit,
            special_token_ids=tok_map.all_special_ids,
            token_counts_or_ranks=token_counts_or_ranks,
        )

    def slice_head(self, weight: Tensor) -> Tensor:
        if weight.shape[0] < self.target_vocab_size:
            raise ValueError(
                f"Head tensor rows {weight.shape[0]} < target_vocab_size {self.target_vocab_size}"
            )
        return weight.index_select(0, self.draft_to_target.to(weight.device))

    def global_topk(
        self,
        logits: Tensor,
        k: int,
        topk: Any = torch.topk,
    ) -> tuple[Tensor, Tensor]:
        vals, local_ids = topk(logits, min(k, int(logits.shape[-1])))
        mapping = self.draft_to_target.to(local_ids.device)
        return vals, mapping[local_ids]

    def coverage_fraction(self, token_ids: Tensor) -> float:
        flat = token_ids.reshape(-1).long()
        valid = (flat >= 0) & (flat < self.target_vocab_size)
        if not valid.any():
            return 0.0
        mapped = self.target_to_draft.to(flat.device)[flat[valid]]
        return float((mapped >= 0).float().mean().item())


@torch.no_grad()
def capture_target_context_taps(
    model: nn.Module,
    input_ids: Tensor,
    tap_layers: Sequence[int],
    *,
    capture_input: bool = False,
) -> Tensor:
    """Capture concatenated `[B, T, len(tap_layers) * hidden_size]` target states for DFlash2 context fusion."""
    from myron.hf import discover_hf_trunk_and_head

    trunk, _ = discover_hf_trunk_and_head(model)
    if not hasattr(trunk, "layers") and hasattr(trunk, "language_model") and hasattr(trunk.language_model, "layers"):
        trunk = trunk.language_model
    layers = getattr(trunk, "layers", None)
    if not isinstance(layers, nn.ModuleList):
        raise TypeError(f"{type(trunk).__name__} does not expose an nn.ModuleList .layers")

    captured: dict[int, Tensor] = {}
    handles = []
    for idx in tap_layers:
        if capture_input:
            def _pre(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], i: int = idx) -> None:
                h = args[0] if args else kwargs["hidden_states"]
                captured[i] = h.detach()

            handles.append(layers[idx].register_forward_pre_hook(_pre, with_kwargs=True))
        else:
            def _post(mod: nn.Module, args: tuple[Any, ...], out: Any, i: int = idx) -> None:
                h = out[0] if isinstance(out, tuple) else out
                captured[i] = h.detach()

            handles.append(layers[idx].register_forward_hook(_post))
    try:
        trunk(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return torch.cat([captured[i] for i in tap_layers], dim=-1)
