"""Opt-in MLX primitives for scoring known continuations with decode arithmetic.

These are evaluation tools, not a generator. Check each device and kernel
against a serial reference before relying on batched evaluation.
"""

from __future__ import annotations

from copy import copy

import mlx.core as mx
import mlx.nn as nn


def decode_linear(x, weight):
    """Batch independent one-row projections without flattening the row dimension.

    Metal ordinarily folds a contiguous batch with broadcast weights into
    one GEMM. Give each input row four padding elements so its batch stride
    differs from the stride of a contiguous matrix. The matrix itself is
    still 1 × K and the weights are a single broadcast view.
    """
    if (x.ndim < 2 or weight.ndim != 2 or x.shape[-1] != weight.shape[1]
            or not x.size or not weight.size or x.dtype not in (mx.float32, mx.bfloat16, mx.float16)
            or weight.dtype not in (mx.float32, mx.bfloat16, mx.float16)):
        raise ValueError("expected nonempty floating [..., rows, K] and [N, K]")
    k = x.shape[-1]
    rows = x.size // k
    if rows == 1:
        return x @ weight.T
    data = mx.pad(x.reshape(rows, k), [(0, 0), (0, 4)])
    views = mx.as_strided(data, shape=(rows, 1, k), strides=(k + 4, k, 1))
    y = views @ weight.T[None]
    return y.reshape(*x.shape[:-1], weight.shape[0])


def decode_attention(q, k, v, *, scale):
    """Score a causal tail against its prefix using vector attention.

    Rows are [one unpadded sequence, heads, time, dimension]. Each call
    sees exactly its own prefix plus the new chunk; masking is bottom-right.
    Stay at or below 32 query rows per KV head to avoid split attention.
    """
    if (q.ndim != 4 or k.ndim != 4 or not q.size or not k.size or k.shape != v.shape
            or q.shape[0] != 1 or k.shape[0] != 1 or q.shape[-1] != k.shape[-1]
            or q.shape[1] % k.shape[1] or q.shape[2] > k.shape[2] or q.dtype != k.dtype
            or k.dtype != v.dtype):
        raise ValueError("expected a single aligned causal query and a matching KV prefix")
    width = min(8, 32 // (q.shape[1] // k.shape[1]))
    if not width:
        raise ValueError("too many queries per KV head for vector attention")
    offset = k.shape[2] - q.shape[2]
    parts = []
    for i in range(0, q.shape[2], width):
        j = min(i + width, q.shape[2])
        parts.append(mx.fast.scaled_dot_product_attention(
            q[:, :, i:j], k[:, :, :offset + j], v[:, :, :offset + j],
            scale=scale, mask="causal" if j - i > 1 else None))
    return mx.concatenate(parts, axis=2) if len(parts) > 1 else parts[0]


class _Projection:
    def __init__(self, linear):
        if type(linear) is not nn.Linear or "bias" in linear:
            raise ValueError("expected an unquantized bias-free linear projection")
        self.weight = linear.weight

    def __call__(self, x):
        return decode_linear(x, self.weight)


def _projected(module, *names):
    local = copy(module)
    for name in names:
        setattr(local, name, _Projection(getattr(module, name)))
    return local


def _mixer(module):
    return _projected(module, "input_mix_weight_down", "input_mix_weight_up")


def decode_head(mixer, head, h):
    """The Qwen4 terminal four-stream mixer followed by the vocabulary head."""
    return _Projection(head)(_mixer(mixer)(h))


class DecodeLayer:
    """Qwen4 text layer view for a short, known suffix after a normal prefill.

    Use an independently primed, unpadded cache for one sequence. This
    view shares the weights without changing the original layer. It returns
    both residuals and ordered expert IDs. The caller can substitute a
    packed expert bank implementing the same gather protocol as SwitchGLU.
    """

    def __init__(self, layer, *, bank=None):
        if layer.training or layer.layer_type not in ("linear_attention", "full_attention"):
            raise ValueError("expected an evaluation-mode Qwen4 text layer")
        self.first = _mixer(layer.attn_hyper_connection)
        self.second = _mixer(layer.mlp_hyper_connection)
        self.ple = None
        if layer.ple is not None:
            self.ple = _projected(layer.ple, "key_proj", "value_proj")
        self.full = layer.layer_type == "full_attention"
        if self.full:
            self.attn = _projected(layer.self_attn, "q_proj", "k_proj", "v_proj", "o_proj")
            self.attn.indexer = _projected(layer.self_attn.indexer, "index_qk_proj")
        else:
            self.attn = _projected(layer.linear_attn, "in_proj_qkv", "in_proj_z", "in_proj_a",
                                   "in_proj_b", "out_proj")
        m = layer.mlp
        self.top_k = m.top_k
        self.router = _Projection(m.gate)
        self.shared_gate = _Projection(m.shared_expert_gate)
        self.shared = _projected(m.shared_expert, "gate_proj", "up_proj", "down_proj")
        self.bank = m.switch_mlp if bank is None else bank
        if not 1 <= self.top_k < 64:
            raise ValueError("single-step expert bank must use unsorted dispatch")

    def _attention(self, x, cache):
        m = self.attn
        # Below the sparse indexer's token budget the causal mask alone
        # is exact. Still maintain its own keys for subsequent decode.
        kv, idx = cache[0], cache[1]
        n, offset = x.shape[1], kv.offset
        if offset != idx.offset or n + offset > m.indexer.token_budget:
            raise ValueError("inconsistent cache offsets or sparse attention required")
        q, gate = mx.split(m.q_proj(x).reshape(1, n, m.n_heads, -1), 2, axis=-1)
        q = m.q_norm(q).transpose(0, 2, 1, 3)
        k = m.k_norm(m.k_proj(x).reshape(1, n, m.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        v = m.v_proj(x).reshape(1, n, m.n_kv_heads, -1).transpose(0, 2, 1, 3)
        q, k = m.rope(q, offset=offset), m.rope(k, offset=offset)
        k, v = kv.update_and_fetch(k, v)
        if m.indexer(x, idx) is not None:
            raise ValueError("unexpected sparse mask")
        y = decode_attention(q, k, v, scale=m.scale)
        return m.o_proj(y.transpose(0, 2, 1, 3).reshape(1, n, -1) * mx.sigmoid(gate.reshape(1, n, -1)))

    def __call__(self, h, ids, cache):
        from mlx_lm.models import qwen4_exp as q4

        if (h.ndim != 3 or h.shape[0] != 1 or not h.size or h.shape[:2] != ids.shape
                or not mx.issubdtype(ids.dtype, mx.integer)):
            raise ValueError("expected one nonempty sequence with aligned token IDs")
        if self.full:
            if (not isinstance(cache, q4.CacheList) or len(cache.caches) != 2
                    or any(type(c) is not q4.KVCache for c in cache.caches)):
                raise ValueError("expected two ordinary KV caches")
        elif (type(cache) is not q4.ArraysCache or cache.left_padding is not None or cache.lengths is not None
              or len(cache.cache) != (4 if self.ple is not None else 2)):
            raise ValueError("expected unpadded recurrent state")
        if self.ple is not None:
            h = h + self.ple(h, ids, cache)
        x, inject = self.first(h)
        y = self._attention(x, cache) if self.full else self.attn(x, None, cache)
        h = q4._inject(h, y, inject)
        x, inject = self.second(h)
        logits = self.router(x.astype(mx.float32))
        idx = mx.stop_gradient(mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., :self.top_k])
        weights = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
        # Each individual token has fewer than 64 IDs. Preserve its dispatch
        # even when scoring more than one row in this call.
        bank = self.bank
        u = mx.expand_dims(x, (-2, -3))
        values = bank.down_proj(bank.activation(bank.up_proj(u, idx), bank.gate_proj(u, idx)), idx)
        out = (values.squeeze(-2) * weights[..., None]).sum(axis=-2).astype(x.dtype)
        out = out + mx.sigmoid(self.shared_gate(x)) * self.shared(x)
        return q4._inject(h, out, inject), idx
