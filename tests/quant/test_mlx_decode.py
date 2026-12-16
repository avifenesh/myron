"""Compare independent MLX decode batches with serial causal continuations."""

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
from drinkme.mlx_decode import DecodeLayer, DecodeScorer, decode_attention, decode_linear


def equal(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()


@pytest.mark.parametrize("k,n,dtype", [(8192, 260, "bfloat16"), (2048, 256, "float32"),
                                        (2048, 32, "bfloat16"), (2048, 1, "bfloat16"), (512, 2048, "bfloat16")])
def test_projection_row_stride_matches_serial(k, n, dtype):
    mx.random.seed(1231)
    data = mx.random.normal((2, 13, k * 2)).astype(getattr(mx, dtype))
    x = data[:, :, ::2]
    w = mx.random.normal((n, k)).astype(mx.bfloat16)
    serial = mx.stack([row[None] @ w.T for row in x.reshape(-1, k)]).reshape(2, 13, n)
    assert equal(decode_linear(x, w), serial)
    assert equal(decode_linear(x[:, 3:4], w), serial[:, 3:4])


@pytest.mark.parametrize("n", [1, 3, 4, 5, 17, 64])
def test_attention_does_not_read_future_keys(n):
    mx.random.seed(116)
    q, k, v = [mx.random.normal(shape).astype(mx.bfloat16) for shape in
               ((1, 16, n, 256), (1, 2, 192 + n, 256), (1, 2, 192 + n, 256))]
    serial = mx.concatenate([mx.fast.scaled_dot_product_attention(q[:, :, i:i+1],
                            k[:, :, :193+i], v[:, :, :193+i], scale=1/16) for i in range(n)], axis=2)
    assert equal(decode_attention(q, k, v, scale=1/16), serial)
    if n > 1:
        v[:, :, -1] = 80
        changed = decode_attention(q, k, v, scale=1/16)
        assert equal(changed[:, :, :-1], serial[:, :, :-1])
        assert not equal(changed[:, :, -1:], serial[:, :, -1:])


def test_unaligned_shapes_fail_closed():
    x = mx.ones((1, 16, 4, 128))
    for a, b in ((x, x), (x, x[0, 0, :, :64]), (x[:, :, :0], x[0, 0]), (x.astype(mx.int32), x[0, 0])):
        with pytest.raises(ValueError):
            decode_linear(a, b)
    for k, v in ((x, x[..., :64]), (x[:, :3], x[:, :3]), (x[:, :, :3], x[:, :, :3])):
        with pytest.raises(ValueError):
            decode_attention(x, k, v, scale=.125)
    for mask in (mx.ones((1, 1, 4, 4)), mx.ones((1, 4, 4), dtype=mx.bool_)):
        with pytest.raises(ValueError, match="mask"):
            decode_attention(x, x, x, mask=mask, scale=.125)


@pytest.mark.parametrize("prefix", [1017, 1020, 1023, 4089, 8190])
@pytest.mark.parametrize("masked", [True, False])
def test_attention_crosses_reduction_thresholds_like_one_query(prefix, masked):
    mx.random.seed(9)
    n = 11
    q, k, v = [mx.random.normal(shape).astype(mx.bfloat16) for shape in
               ((1, 16, n, 256), (1, 2, prefix + n, 256), (1, 2, prefix + n, 256))]
    # Leave some future positions visible in the supplied mask: causality
    # must be enforced independently of any additional visibility filter.
    mask = mx.random.uniform(shape=(1, 1, n, prefix + n)) < .82 if masked else None
    serial = []
    for j in range(n):
        end = prefix + j + 1
        m = mask[:, :, j:j + 1, :end] if masked else None
        serial.append(mx.fast.scaled_dot_product_attention(
            q[:, :, j:j + 1], k[:, :, :end], v[:, :, :end], scale=1/16, mask=m))
    assert equal(mx.concatenate(serial, axis=2), decode_attention(q, k, v, mask=mask, scale=1/16))


@pytest.mark.parametrize("ratio,dim,prefix", [
    (1, 256, 1024), (2, 256, 1017), (4, 256, 1024), (8, 64, 8190),
    (8, 128, 8192), (12, 128, 8190), (16, 128, 8193),
])
def test_query_count_dependent_geometry(ratio, dim, prefix):
    mx.random.seed(2026)
    n = 11
    q, k, v = [mx.random.normal(shape).astype(mx.bfloat16) for shape in
               ((1, 2 * ratio, n, dim), (1, 2, prefix + n, dim), (1, 2, prefix + n, dim))]
    ref = mx.concatenate([mx.fast.scaled_dot_product_attention(
        q[:, :, i:i+1], k[:, :, :prefix+i+1], v[:, :, :prefix+i+1], scale=dim**-.5) for i in range(n)], axis=2)
    assert equal(ref, decode_attention(q, k, v, scale=dim**-.5))


def small_args(q4, kind, ple=False):
    return q4.TextArgs(
        hidden_size=256, num_hidden_layers=1, num_attention_heads=8, num_key_value_heads=1,
        head_dim=256, vocab_size=32, rms_norm_eps=1e-6,
        rope_parameters={"rope_theta": 10000000, "partial_rotary_factor": .25},
        eos_token_id=3, num_experts=16, num_experts_per_tok=8, moe_intermediate_size=128,
        shared_expert_intermediate_size=128, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
        hc_count=4, hc_lowrank=32, indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128,
        indexer_budget=128, indexer_compress_ratio=4, ngram_size=3, heads_per_ngram=8,
        ngram_vocab_size_base=17, ple_embed_dim=128, ple_layer_ids=[1] if ple else [], layer_types=[kind])


def small_layer(q4, kind, ple=False):
    layer = q4.DecoderLayer(small_args(q4, kind, ple), layer_idx=0)
    layer.set_dtype(mx.bfloat16)
    layer.eval()
    mx.eval(layer.parameters())
    return layer


@pytest.mark.parametrize("kind,ple", [("linear_attention", False), ("linear_attention", True),
                                      ("full_attention", False)])
@pytest.mark.parametrize("packed", [False, True])
def test_exact_state_across_two_suffix_chunks(kind, ple, packed):
    q4 = pytest.importorskip("mlx_lm.models.qwen4_exp")
    mx.random.seed(613)
    layer = small_layer(q4, kind, ple)
    if packed:
        for key in ("up_proj", "gate_proj", "down_proj"):
            bank = layer.mlp.switch_mlp
            bank[key] = bank[key].to_quantized(group_size=64, bits=8)
    original = dict(layer.named_modules())
    view = DecodeLayer(layer)
    assert all(original[k] is v for k, v in layer.named_modules())
    full = kind == "full_attention"
    h = mx.random.normal((1, 36, 1024)).astype(mx.bfloat16)
    ids = mx.array([[t % 11 for t in range(36)]])

    def execute(stops):
        cache = q4.CacheList(q4.KVCache(), q4.KVCache()) if full else q4.ArraysCache(4 if ple else 2)
        x = layer(h[:, :16], ids=ids[:, :16], cache=cache, mask="causal", conv_mask=None)
        mx.eval(x)
        pieces = []
        for a, b in zip(stops[:-1], stops[1:], strict=True):
            if b - a == 1:
                y = layer(h[:, a:b], ids=ids[:, a:b], cache=cache, mask=None, conv_mask=None)
            else:
                y, selected = view(h[:, a:b], ids[:, a:b], cache)
                assert selected.shape == (1, b - a, 8)
            mx.eval(y)
            pieces.append(y)
        state = [v for c in cache.caches for v in c.keys_and_values()] if full else cache.cache
        return mx.concatenate(pieces, axis=1), state

    expected, before = execute(range(16, 37))
    got, after = execute([16, 29, 35, 36])
    assert equal(expected, got)
    assert all(equal(a, b) for a, b in zip(before, after, strict=True))


def test_sparse_boundary_rejects_before_cache_mutation():
    q4 = pytest.importorskip("mlx_lm.models.qwen4_exp")
    view = DecodeLayer(small_layer(q4, "full_attention"))
    cache = q4.CacheList(q4.KVCache(), q4.KVCache())
    with pytest.raises(ValueError, match="sparse attention"):
        view(mx.ones((1, 129, 1024), mx.bfloat16), mx.zeros((1, 129), mx.int32), cache)
    assert cache[0].offset == cache[1].offset == 0


def small_model(quantized):
    from dataclasses import asdict
    q4 = pytest.importorskip("mlx_lm.models.qwen4_exp")
    mx.random.seed(116)
    cfg = asdict(small_args(q4, "linear_attention", ple=True))
    cfg.update(num_hidden_layers=2, layer_types=["linear_attention", "full_attention"], hc_lowrank=64)
    model = q4.Model(q4.ModelArgs("qwen4_moe", cfg))
    model.set_dtype(mx.bfloat16)
    if quantized:
        def choose(name, layer):
            if not hasattr(layer, "to_quantized") or name.endswith("mlp.gate") or "ngram_embedding" in name:
                return False
            bits = 4 if "switch_mlp" in name else 6 if name == "lm_head" else 8
            return dict(group_size=64, bits=bits, mode="affine")

        nn.quantize(model, class_predicate=choose)
    model.eval()
    mx.eval(model.parameters())
    return model


@pytest.mark.parametrize("packed", [False, True])
def test_scorer_matches_full_vocabulary_and_continuation(packed):
    model = small_model(packed)
    scorer = DecodeScorer(model)
    ids = mx.array([[t % 29 for t in range(42)]])
    serial, batched = model.make_cache(), model.make_cache()
    mx.eval(model(ids[:, :17], cache=serial), model(ids[:, :17], cache=batched))
    ref = mx.concatenate([model(ids[:, i:i+1], cache=serial) for i in range(17, 41)], axis=1)
    result = scorer(ids[:, 17:41], batched)
    assert equal(ref, result)
    assert equal(model(ids[:, 41:], cache=serial), model(ids[:, 41:], cache=batched))


def test_reject_sparse_or_unprimed_cache_before_advancing_recurrence():
    model = small_model(True)
    scorer = DecodeScorer(model)
    cache = model.make_cache()
    with pytest.raises(ValueError, match="primed"):
        scorer(mx.ones((1, 7), mx.int32), cache)
    mx.eval(model(mx.ones((1, 16), mx.int32), cache=cache))
    snapshot = tuple(cache[0].cache)
    for ids in (mx.ones((1, 113), mx.int32), mx.ones((1, 2)), mx.ones((2, 8), mx.int32)):
        with pytest.raises(ValueError):
            scorer(ids, cache)
    cache[1][1].offset -= 1
    with pytest.raises(ValueError, match="offsets"):
        scorer(mx.ones((1, 7), mx.int32), cache)
    assert all(x is y for x, y in zip(snapshot, cache[0].cache, strict=True))


@pytest.mark.parametrize("fault", ["reused", "capacity", "index", "values"])
def test_sparse_cache_preflight_before_recurrent_update(fault):
    model = small_model(True)
    scorer = DecodeScorer(model, sparse=True)
    cache = model.make_cache()
    mx.eval(model.model(mx.ones((1, 132), mx.int32), cache=cache))
    kv, index = cache[1].caches
    snapshot = tuple(cache[0].cache)
    if fault == "reused":
        cache[1].caches = (kv, kv)
    elif fault == "capacity":
        index.offset = kv.offset = kv.keys.shape[2] + 1
    elif fault == "index":
        index.keys, index.values = kv.keys, kv.values
    else:
        kv.values = kv.values[:, :, :-1]
    with pytest.raises(ValueError, match="KV caches"):
        scorer(mx.ones((1, 3), mx.int32), cache)
    assert all(x is y for x, y in zip(snapshot, cache[0].cache, strict=True))


@pytest.mark.parametrize("prefix", [115, 128, 249, 384])
def test_live_sparse_indexer_across_partial_blocks_and_page_growth(prefix):
    model = small_model(True)
    scorer = DecodeScorer(model, sparse=True)
    ids = mx.random.randint(0, 31, shape=(1, prefix + 26))
    serial, batched = model.make_cache(), model.make_cache()
    mx.eval(model.model(ids[:, :prefix], cache=serial), model.model(ids[:, :prefix], cache=batched))
    ref = mx.concatenate([model(ids[:, j:j+1], cache=serial) for j in range(prefix, prefix + 25)], axis=1)
    assert equal(ref, scorer(ids[:, prefix:-1], batched))
    for a, b in zip(serial[1].caches, batched[1].caches, strict=True):
        assert a.offset == b.offset == prefix + 25
        assert all(equal(x, y) for x, y in zip(a.keys_and_values(), b.keys_and_values(), strict=True))
    assert all(equal(x, y) for x, y in zip(serial[0].cache, batched[0].cache, strict=True))
    assert equal(model(ids[:, -1:], cache=serial), model(ids[:, -1:], cache=batched))
