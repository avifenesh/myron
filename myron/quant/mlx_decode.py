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


def _query_groups(offset, length, gqa):
    """Keep the key count seen by every query in its serial reduction regime."""
    width = min(8, 32 // gqa)
    if not width:
        raise ValueError("too many queries per KV head for vector attention")
    # MLX 0.32.5 Metal changes the kernel or the number of partial
    # softmax blocks at these architecture-dependent key counts. Keep
    # the first query of each regime separate from its predecessor.
    starts = (1024, 1025, 4096, 8192, 8193, 16384, 32769, 65536, 65537)
    i = 0
    for start in (*starts, offset + length + 1):
        stop = min(length, start - offset - 1)
        while i < stop:
            j = min(stop, i + width)
            yield i, j
            i = j
        if i == length:
            break


def decode_attention(q, k, v, *, scale, mask=None):
    """Score a causal tail against its prefix using vector attention.

    Rows are [one unpadded sequence, heads, time, dimension]. Each call
    sees exactly its own prefix plus the new chunk; masking is bottom-right.
    Stay at or below 32 query rows per KV head to avoid split attention.
    A boolean visibility mask can further restrict the causal prefix.
    Use individual queries when their kernel depends on the query count.
    """
    if (q.ndim != 4 or k.ndim != 4 or not q.size or not k.size or k.shape != v.shape
            or q.shape[0] != 1 or k.shape[0] != 1 or q.shape[-1] != k.shape[-1]
            or q.shape[1] % k.shape[1] or q.shape[2] > k.shape[2] or q.dtype != k.dtype
            or k.dtype != v.dtype):
        raise ValueError("expected a single aligned causal query and a matching KV prefix")
    if mask is not None and (mask.shape != (1, 1, q.shape[2], k.shape[2]) or mask.dtype != mx.bool_):
        raise ValueError("expected a boolean [1, 1, queries, keys] attention mask")
    offset = k.shape[2] - q.shape[2]
    gqa = q.shape[1] // k.shape[1]
    # In MLX 0.32.5 small groups can change the number of partial
    # reductions with the query count even at a fixed key length. The
    # unmasked 8K kernel also specializes certain single-query shapes.
    special = (gqa == 8 and q.shape[-1] == 64) or (gqa in (8, 12, 16) and q.shape[-1] == 128)
    if (gqa < 6 and k.shape[2] >= 1024) or (special and mask is None and k.shape[2] >= 8192):
        groups = ((i, i + 1) for i in range(q.shape[2]))
    else:
        groups = _query_groups(offset, q.shape[2], gqa)
    parts = []
    for i, j in groups:
        active = "causal" if j - i > 1 else None
        if mask is not None:
            active = mask[:, :, i:j, :offset + j]
            if j - i > 1:
                active = active & (mx.arange(offset + j) <= mx.arange(offset + i, offset + j)[:, None])
        parts.append(mx.fast.scaled_dot_product_attention(
            q[:, :, i:j], k[:, :, :offset + j], v[:, :, :offset + j],
            scale=scale, mask=active))
    return mx.concatenate(parts, axis=2) if len(parts) > 1 else parts[0]


class _Projection:
    def __init__(self, linear):
        if type(linear) not in (nn.Linear, nn.QuantizedLinear) or "bias" in linear:
            raise ValueError("expected a bias-free linear projection")
        self.weight = linear.weight
        self.packed = type(linear) is nn.QuantizedLinear
        if self.packed:
            if (linear.mode != "affine" or linear.bits not in (4, 6, 8) or linear.group_size not in (64, 128)
                    or self.weight.ndim != 2 or linear.get("biases") is None):
                raise ValueError("expected an affine W4, W6 or W8 projection with group size 64 or 128")
            self.scales, self.biases = linear.scales, linear.biases
            self.bits, self.group_size = linear.bits, linear.group_size

    def __call__(self, x):
        if not self.packed:
            return decode_linear(x, self.weight)
        # Unlike dense matmul, MLX QMM checks the rank of the packed
        # weight itself before combining rows. A singleton batch suffices.
        y = mx.quantized_matmul(
            x.reshape(-1, 1, x.shape[-1]), self.weight[None], self.scales[None], self.biases[None],
            transpose=True, group_size=self.group_size, bits=self.bits, mode="affine")
        return y.reshape(*x.shape[:-1], self.weight.shape[0])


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

    def __init__(self, layer, *, bank=None, sparse=False):
        if layer.training or layer.layer_type not in ("linear_attention", "full_attention"):
            raise ValueError("expected an evaluation-mode Qwen4 text layer")
        self.first = _mixer(layer.attn_hyper_connection)
        self.second = _mixer(layer.mlp_hyper_connection)
        self.ple = None
        if layer.ple is not None:
            self.ple = _projected(layer.ple, "key_proj", "value_proj")
        self.full = layer.layer_type == "full_attention"
        self.sparse = sparse
        if self.full:
            self.attn = _projected(layer.self_attn, "q_proj", "k_proj", "v_proj", "o_proj")
            self.attn.indexer = _projected(layer.self_attn.indexer, "index_qk_proj")
            if (self.attn.n_kv_heads <= 0 or self.attn.n_heads % self.attn.n_kv_heads
                    or not 1 <= self.attn.n_heads // self.attn.n_kv_heads <= 32):
                raise ValueError("unsupported query to KV head ratio")
            self.cache_geometry = ((self.attn.n_kv_heads, self.attn.head_dim), (1, self.attn.indexer.head_dim))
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
        kv, idx = cache[0], cache[1]
        n, offset = x.shape[1], kv.offset
        if offset != idx.offset or (n + offset > m.indexer.token_budget and not self.sparse):
            raise ValueError("inconsistent cache offsets or sparse attention required")
        q, gate = mx.split(m.q_proj(x).reshape(1, n, m.n_heads, -1), 2, axis=-1)
        q = m.q_norm(q).transpose(0, 2, 1, 3)
        k = m.k_norm(m.k_proj(x).reshape(1, n, m.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        v = m.v_proj(x).reshape(1, n, m.n_kv_heads, -1).transpose(0, 2, 1, 3)
        q, k = m.rope(q, offset=offset), m.rope(k, offset=offset)
        k, v = kv.update_and_fetch(k, v)
        # Keep the target's own complete-block selection and partial tail.
        mask = m.indexer(x, idx)
        y = decode_attention(q, k, v, scale=m.scale, mask=mask)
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


class DecodeScorer:
    """Teacher-force one unpadded Qwen4 suffix with the target's own live routes.

    Prime `cache = model.make_cache()` by running the prefix with the
    original model first. Calling this view then advances the same cache.
    Set sparse=True to permit the indexer's own block selection above
    its token budget. The default rejects that case before advancing.
    Recreate the view after changing model weights or dispatch settings.
    """

    def __init__(self, model, *, sparse=False):
        from mlx_lm.models import qwen4_exp as q4

        if not isinstance(model, q4.Model) or model.training or model.args.text.tie_word_embeddings:
            raise ValueError("expected an evaluation-mode Qwen4 text model with a separate head")
        self.embedding = model.model.embed_tokens
        self.hc = model.model.hc
        self.layers = [DecodeLayer(layer, sparse=sparse) for layer in model.layers]
        self.mixer = _mixer(model.model.hyper_connection_mixer)
        self.head = _Projection(model.lm_head)

    def __call__(self, ids, cache):
        from mlx_lm.models import qwen4_exp as q4

        if (ids.ndim != 2 or ids.shape[0] != 1 or not ids.size or not mx.issubdtype(ids.dtype, mx.integer)
                or not isinstance(cache, (tuple, list)) or len(cache) != len(self.layers)):
            raise ValueError("expected a single nonempty token sequence and one cache per layer")
        # Check all offsets and sparse boundaries before the first recurrent
        # layer can mutate its state. Require a common nonempty prefix.
        offset = None
        seen = set()
        for layer, c in zip(self.layers, cache, strict=True):
            if layer.full:
                if not isinstance(c, q4.CacheList) or len(c.caches) != 2:
                    raise ValueError("expected two primed, unpadded KV caches")
                for v, (heads, dim) in zip(c.caches, layer.cache_geometry, strict=True):
                    if (type(v) is not q4.KVCache or id(v) in seen or v.offset <= 0 or v.keys is None
                            or v.values is None or v.keys.shape != v.values.shape or v.keys.dtype != v.values.dtype
                            or v.keys.ndim != 4 or v.keys.shape[:2] != (1, heads) or v.keys.shape[3] != dim
                            or v.offset > v.keys.shape[2]):
                        raise ValueError("expected two independent primed KV caches with matching geometry")
                    seen.add(id(v))
                if offset is None:
                    offset = c[0].offset
                if (c[0].offset != offset or c[1].offset != offset or
                        (not layer.sparse and offset + ids.shape[1] > layer.attn.indexer.token_budget)):
                    raise ValueError("inconsistent cache offsets or sparse attention required")
            elif (type(c) is not q4.ArraysCache or id(c) in seen or c.left_padding is not None or c.lengths is not None
                  or len(c.cache) != (4 if layer.ple is not None else 2)
                  or any(v is None or v.shape[0] != 1 for v in c.cache)):
                raise ValueError("expected primed, unpadded recurrent state")
            else:
                seen.add(id(c))
        if offset is None:
            raise ValueError("expected at least one full-attention layer")
        h = mx.tile(self.embedding(ids), (1, 1, self.hc))
        for layer, c in zip(self.layers, cache, strict=True):
            h, _ = layer(h, ids, c)
        return self.head(self.mixer(h))
