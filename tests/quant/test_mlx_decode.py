"""Compare independent MLX decode batches with serial causal continuations."""

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
from drinkme.mlx_decode import DecodeLayer, decode_attention, decode_linear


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


def small_layer(q4, kind, ple=False):
    args = q4.TextArgs(
        hidden_size=256, num_hidden_layers=1, num_attention_heads=8, num_key_value_heads=1,
        head_dim=256, vocab_size=32, rms_norm_eps=1e-6,
        rope_parameters={"rope_theta": 10000000, "partial_rotary_factor": .25},
        eos_token_id=3, num_experts=16, num_experts_per_tok=8, moe_intermediate_size=128,
        shared_expert_intermediate_size=128, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
        hc_count=4, hc_lowrank=32, indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128,
        indexer_budget=128, indexer_compress_ratio=4, ngram_size=3, heads_per_ngram=8,
        ngram_vocab_size_base=17, ple_embed_dim=128, ple_layer_ids=[1] if ple else [], layer_types=[kind])
    layer = q4.DecoderLayer(args, layer_idx=0)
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
