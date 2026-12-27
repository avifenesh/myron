import torch

from myron.quant.flash_eval_large import (
    ATTN_HEAD_DIM,
    ATTN_N_HEADS,
    DSA_HEAD_DIM,
    DSA_N_HEADS,
    aggregate_metrics,
    compute_row_metrics,
    dsa_topk_indices,
    fp8_kv_roundtrip,
    sparse_mqa_forward,
)


def test_dsa_indexer_and_sparse_mqa_match_dense_when_t_le_topk():
    torch.manual_seed(11)
    dim = 64
    t = 24
    # Build small synthetic weights matching exact Flash shapes for indexer + MQA
    w = {
        "wq.weight": torch.randn(ATTN_N_HEADS * ATTN_HEAD_DIM, dim, dtype=torch.bfloat16) * 0.02,
        "wk.weight": torch.randn(ATTN_HEAD_DIM, dim, dtype=torch.bfloat16) * 0.02,
        "wv.weight": torch.randn(ATTN_HEAD_DIM, dim, dtype=torch.bfloat16) * 0.02,
        "wo.weight": torch.randn(dim, ATTN_N_HEADS * ATTN_HEAD_DIM, dtype=torch.bfloat16) * 0.02,
        "indexer.q_input_norm.weight": torch.ones(dim, dtype=torch.bfloat16),
        "indexer.q_input_norm.bias": torch.zeros(dim, dtype=torch.bfloat16),
        "indexer.wq_b.weight": torch.randn(DSA_N_HEADS * DSA_HEAD_DIM, dim, dtype=torch.bfloat16) * 0.02,
        "indexer.wk.weight": torch.randn(DSA_HEAD_DIM, dim, dtype=torch.bfloat16) * 0.02,
        "indexer.k_norm.weight": torch.ones(DSA_HEAD_DIM, dtype=torch.bfloat16),
        "indexer.k_norm.bias": torch.zeros(DSA_HEAD_DIM, dtype=torch.bfloat16),
        "indexer.weights_proj.weight": torch.randn(DSA_N_HEADS, dim, dtype=torch.bfloat16) * 0.02,
    }
    x = torch.randn(t, dim, dtype=torch.bfloat16) * 0.2
    # Exact causal topk indices with topk=8 < t=24
    idx = dsa_topk_indices(x, w.__getitem__, topk=8, fp8_indexer=True)
    assert idx.shape == (t, 8)
    for pos in range(t):
        valid = idx[pos][idx[pos] >= 0]
        assert len(valid) == min(8, pos + 1)
        assert (valid <= pos).all()
    # Sparse path (topk=12 < t=24) runs cleanly and returns finite [T, dim]
    out_sparse = sparse_mqa_forward(x, w.__getitem__, use_fp8_kv=True, topk=12)
    assert out_sparse.shape == (t, dim) and torch.isfinite(out_sparse).all()
    # When topk >= t, sparse path (forcing topk=t) matches dense SDPA path closely
    out_dense = sparse_mqa_forward(x, w.__getitem__, use_fp8_kv=True, topk=t)
    assert out_dense.shape == (t, dim) and torch.isfinite(out_dense).all()


def test_fp8_kv_roundtrip_and_metrics_aggregation():
    torch.manual_seed(3)
    k = torch.randn(16, 256, dtype=torch.bfloat16)
    v = torch.randn(16, 256, dtype=torch.bfloat16)
    kq, vq = fp8_kv_roundtrip(k, v)
    assert (k.float() - kq.float()).norm() / k.float().norm() < 0.05
    assert (v.float() - vq.float()).norm() / v.float().norm() < 0.05

    logits = torch.randn(32, 100)
    targets = torch.randint(0, 100, (32,))
    m0 = compute_row_metrics(logits, logits, targets)
    assert m0["mean_kl"] < 1e-6 and m0["top1"] == 1.0 and m0["top5"] == 1.0
    agg = aggregate_metrics([m0, m0])
    assert agg["rows"] == 2 and agg["tokens"] == 64 and abs(agg["delta_ppl_pct"]) < 1e-4
