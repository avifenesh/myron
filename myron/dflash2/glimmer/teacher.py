"""Replay Q24 IDs with frozen weights. No re-templating, generation or reasoning loss."""

from __future__ import annotations

import bisect
import hashlib
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass

import torch

from .weights import Affine


@dataclass
class Features:
    taps: torch.Tensor
    final: torch.Tensor


class Teacher:
    def __init__(self, source: Affine, *, taps, device, dtype, chunk, attention):
        from transformers.models.muse_glimmer.modeling_muse_glimmer import (
            MuseGlimmerTextConfig,
            MuseGlimmerTextModel,
            MuseGlimmerTextRotaryEmbedding,
        )

        if source.config.get("model_type") != "muse_glimmer" or source.group != 64:
            raise ValueError("expected a Glimmer Q24 MLX language model")
        c = MuseGlimmerTextConfig.from_dict(source.config["text_config"])
        if (
            not taps
            or list(taps) != sorted(set(taps))
            or min(taps) < 0
            or max(taps) >= c.num_hidden_layers
        ):
            raise ValueError("invalid target layer indices")
        if chunk < 1:
            raise ValueError("prefill chunk must be positive")
        c._attn_implementation = attention
        # Initialize without a second ~55 GB copy. Rebuild nonpersistent
        # rotary buffers on the real device, keeping inverse frequencies FP32.
        with torch.device("meta"):
            model = MuseGlimmerTextModel(c)
        state = source.load(
            model.state_dict(), device, dtype, prefix="language_model.model."
        )
        model.load_state_dict(state, assign=True)
        model.rotary_emb = MuseGlimmerTextRotaryEmbedding(c).to(device)
        if any(b.is_meta for b in model.buffers()):
            raise RuntimeError("uninitialized target buffers")
        self.model = model.requires_grad_(False).eval()
        self.embed = model.embed_tokens.weight
        self.head = source.load(
            {"weight": self.embed}, device, dtype, prefix="language_model.lm_head."
        )["weight"]
        self.chunk = chunk
        self.taps = tuple(taps)

    def logits(self, final):
        c = self.model.config
        raw = (final @ self.head.T) * c.output_multiplier
        return (
            torch.tanh(raw / c.final_logit_softcapping) * c.final_logit_softcapping
        ).float()

    @torch.no_grad()
    def greedy(self, prompt, count, *, stop_ids, window=0, capture=None):
        """A held-out rollout from the original prompt, never an optimizer input."""
        from transformers import DynamicCache

        if prompt.ndim != 1 or not len(prompt) or count < 1:
            raise ValueError("expected a prompt and a positive rollout length")
        if len(prompt) + count > self.model.config.max_position_embeddings:
            raise ValueError("greedy check exceeds the target context")
        cache = DynamicCache(config=self.model.config)
        # A greedy check already computes the states required by every
        # proposal. Save only the draft window at the end of the prompt,
        # followed by the generated states, never a second full prefill.
        first = max(0, len(prompt) - window + 1)
        buffered, residual, final = [], [], []

        def tap(module, args, output):
            if left < output.size(1):
                buffered.append(output[0, left:])

        def forward(part, start):
            nonlocal left
            left = max(0, first - start)
            h = self.model(
                input_ids=part[None], use_cache=True, cache=cache
            ).last_hidden_state[0]
            if buffered:
                residual.append(torch.cat(buffered, dim=-1).cpu())
                buffered.clear()
            if capture is not None and start >= len(prompt):
                final.append(h.cpu())
            return h[-1:]

        left = 0
        generated = []
        with ExitStack() as hooks:
            if capture is not None:
                for i in self.taps:
                    hooks.callback(
                        self.model.layers[i].register_forward_hook(tap).remove
                    )
            for i, part in enumerate(prompt.to(self.embed.device).split(self.chunk)):
                state = forward(part, i * self.chunk)
            for i in range(count):
                token = self.logits(state).argmax(-1)
                generated.append(token.item())
                if generated[-1] in stop_ids or i + 1 == count:
                    break
                state = forward(token, len(prompt) + i)
        result = torch.tensor(generated)
        if capture is not None and final:
            capture(result, first, Features(torch.cat(residual), torch.cat(final)))
        return result

    @torch.no_grad()
    def replay(self, ids, *, start, end, positions):
        """Keep residuals from [start,end) and the final norm at requested positions.

        The text model's own KV cache carries the entire history. Only the
        draft context can be cropped. A fresh cache belongs to a single row.
        """
        from transformers import DynamicCache

        if ids.ndim != 1 or not 0 <= start < end <= len(ids):
            raise ValueError("invalid teacher context")
        indices = positions.tolist()
        if (
            positions.ndim != 1
            or not indices
            or indices != sorted(set(indices))
            or indices[0] < 0
            or indices[-1] >= len(ids)
        ):
            raise ValueError("expected sorted, unique teacher positions within the row")
        stop = max(end, indices[-1] + 1)
        if stop > self.model.config.max_position_embeddings:
            raise ValueError("input exceeds the target model's maximum context")
        cache = DynamicCache(config=self.model.config)
        saved = []
        hidden = []
        final = []
        ids = ids.to(self.embed.device)
        positions = positions.to(ids.device)

        def capture(module, args, output):
            # MLX appends the residual after decoder layer i. Qwen's hook
            # at attention input i+1 would already include normalization.
            saved.append(output[0, left:right])

        hooks = []
        try:
            for i in self.taps:
                hooks.append(self.model.layers[i].register_forward_hook(capture))
            for offset in range(0, stop, self.chunk):
                tail = min(offset + self.chunk, stop)
                left = max(0, start - offset)
                right = max(0, min(tail, end) - offset)
                out = self.model(
                    input_ids=ids[None, offset:tail], use_cache=True, cache=cache
                )
                if left < right:
                    if len(saved) != len(self.taps):
                        raise RuntimeError("target tap capture mismatch")
                    hidden.append(torch.cat(saved, dim=-1))
                saved.clear()
                lo = bisect.bisect_left(indices, offset)
                hi = bisect.bisect_left(indices, tail)
                if hi > lo:
                    final.append(out.last_hidden_state[0, positions[lo:hi] - offset])
        finally:
            for handle in hooks:
                handle.remove()
        return Features(torch.cat(hidden), torch.cat(final))


class Reuse:
    """Bounded, host-only cache for matched runs on one frozen teacher.

    Entries never leave the process. Keep validation rows first. On a
    capacity miss the regular teacher still sees the entire sequence.
    """

    def __init__(self, teacher, budget, *, window):
        self.source = teacher
        self.model, self.embed, self.head = teacher.model, teacher.embed, teacher.head
        self.logits = teacher.logits
        self.budget, self.window = budget, window
        self.rollouts, self.samples, self.features = {}, {}, {}
        self.stats = Counter(
            bytes=0, greedy_misses=0, greedy_hits=0, replay_misses=0, replay_hits=0
        )

    def _fits(self, *tensors):
        size = sum(x.nbytes for x in tensors)
        if size + self.stats["bytes"] > self.budget:
            return False
        self.stats["bytes"] += size
        return True

    @staticmethod
    def _key(ids):
        return hashlib.sha256(ids.long().cpu().contiguous().numpy()).digest()

    def greedy(self, prompt, count, *, stop_ids):
        cpu = prompt.cpu()
        key = (self._key(cpu), count, tuple(stop_ids))
        if key in self.samples:
            self.stats["greedy_hits"] += 1
            return self.samples[key]
        self.stats["greedy_misses"] += 1

        def capture(tokens, start, value):
            if self._fits(value.taps, value.final):
                digest = self._key(torch.cat([cpu, tokens]))
                self.rollouts[digest] = (start, len(cpu), value)

        width = self.head.shape[-1]
        largest = (
            ((self.window - 1 + count) * len(self.source.taps) + count)
            * width
            * self.embed.element_size()
        )
        keep = largest + self.stats["bytes"] <= self.budget
        result = self.source.greedy(
            prompt,
            count,
            stop_ids=stop_ids,
            window=self.window,
            capture=capture if keep else None,
        )
        if self._fits(result):
            self.samples[key] = result
        return result

    def replay(self, ids, *, start, end, positions):
        digest = self._key(ids)
        key = (digest, start, end, tuple(positions.tolist()))
        live = self.rollouts.get(digest)
        value = self.features.get(key)
        if live:
            first, p0, saved = live
            if (
                key[-1]
                and first <= start < end <= first + len(saved.taps)
                and min(key[-1]) >= p0
                and max(key[-1]) < p0 + len(saved.final)
            ):
                value = Features(
                    saved.taps[start - first : end - first],
                    saved.final[positions.cpu() - p0],
                )
        if value is not None:
            self.stats["replay_hits"] += 1
            return Features(
                value.taps.to(self.embed.device), value.final.to(self.embed.device)
            )
        self.stats["replay_misses"] += 1
        actual = self.source.replay(ids, start=start, end=end, positions=positions)
        if self._fits(actual.taps, actual.final):
            self.features[key] = Features(actual.taps.cpu(), actual.final.cpu())
        return actual
