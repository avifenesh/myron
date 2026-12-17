"""Parity, edge-case, and zero-sync tests for chunked_head (torch & triton) and RoutedAuthorMTP training_head."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from myron.backends.torch_cuda.kernels.chunked_head import (
    chunked_frozen_head_logprobs,
    chunked_linear_cross_entropy,
    chunked_token_logprobs,
)
from myron.recipes.routed_mtp import (
    RoutedAuthorMTP,
    RoutedMTPBatch,
    compute_routed_mtp_loss,
)

_HAS_CUDA_TRITON = (
    torch.cuda.is_available()
    and torch.version.cuda is not None
    and torch.cuda.get_device_capability()[0] >= 8
)


class _TinyTrunk(nn.Module):
    def __init__(self, vocab: int, hidden: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.l1 = nn.Linear(hidden, hidden, bias=False)
        self.l2 = nn.Linear(hidden, hidden, bias=False)
        self.l3 = nn.Linear(hidden, hidden, bias=False)
        self.l4 = nn.Linear(hidden, hidden, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        use_cache: bool = False,
        return_dict: bool = True,
    ):
        h0 = inputs_embeds
        h1 = torch.tanh(self.l1(h0))
        h2 = torch.tanh(self.l2(h1))
        h3 = torch.tanh(self.l3(h2))
        h4 = torch.tanh(self.l4(h3))

        class _Out:
            last_hidden_state = h4
            hidden_states = (h0, h1, h2, h3, h4) if output_hidden_states else None

        return _Out()


class _TinyCausalLM(nn.Module):
    def __init__(
        self, vocab: int = 128, hidden: int = 32, dtype: torch.dtype = torch.float32
    ) -> None:
        super().__init__()
        self.model = _TinyTrunk(vocab, hidden).to(dtype)
        self.lm_head = nn.Linear(hidden, vocab, bias=False, dtype=dtype)


def test_chunked_head_all_ignored_zero_sync_and_frozen_parity_cpu() -> None:
    torch.manual_seed(42)
    h = torch.randn(4, 11, 24, requires_grad=True)
    w = torch.randn(96, 24, requires_grad=True)
    b = torch.randn(96, requires_grad=True)
    all_ignored = torch.full((4, 11), -100, dtype=torch.long)

    ce_zero = chunked_linear_cross_entropy(
        h, w, all_ignored, bias=b, chunk_size=5, backend="torch"
    )
    ce_zero.backward()
    assert float(ce_zero.item()) == 0.0
    assert h.grad is not None and float(h.grad.abs().max().item()) == 0.0
    assert w.grad is not None and float(w.grad.abs().max().item()) == 0.0
    assert b.grad is not None and float(b.grad.abs().max().item()) == 0.0

    # Frozen head precompute vs recompute exact FP32 parity (including all-ignored tile + softcap)
    targets = torch.randint(0, 96, (5, 9))
    targets[1, :] = -100  # entire middle tile ignored
    targets[3, 4:] = -100
    up = torch.randn(5, 9)

    w_frozen = w.detach().clone().requires_grad_(False)
    b_frozen = b.detach().clone().requires_grad_(False)
    h_rec = torch.randn(5, 9, 24, requires_grad=True)
    h_pre = h_rec.detach().clone().requires_grad_(True)

    lp_rec = chunked_token_logprobs(
        h_rec,
        w_frozen,
        targets,
        ignore_index=-100,
        chunk_size=7,
        logit_softcap=25.0,
        backend="torch",
    )
    (lp_rec * up).sum().backward()

    lp_pre = chunked_frozen_head_logprobs(
        h_pre,
        w_frozen,
        targets,
        bias=None,
        ignore_index=-100,
        chunk_size=7,
        logit_softcap=25.0,
        backend="torch",
    )
    (lp_pre * up).sum().backward()

    assert torch.allclose(lp_rec, lp_pre, atol=1e-6)
    assert h_rec.grad is not None and h_pre.grad is not None
    assert torch.allclose(h_rec.grad, h_pre.grad, atol=1e-5)

    # Also test bias != None on chunked_frozen_head_logprobs against full-matrix reference
    h_b1 = torch.randn(3, 7, 24, requires_grad=True)
    h_b2 = h_b1.detach().clone().requires_grad_(True)
    t_b = torch.randint(0, 96, (3, 7))
    t_b[0, :3] = -100
    up_b = torch.randn(3, 7)

    lp_fb = chunked_frozen_head_logprobs(
        h_b1,
        w_frozen,
        t_b,
        bias=b_frozen,
        ignore_index=-100,
        chunk_size=4,
        logit_softcap=20.0,
    )
    (lp_fb * up_b).sum().backward()

    z_ref = 20.0 * torch.tanh(F.linear(h_b2, w_frozen, b_frozen) / 20.0)
    lp_all = F.log_softmax(z_ref, dim=-1)
    lp_ref = torch.where(
        t_b != -100,
        lp_all.gather(-1, t_b.clamp(min=0).unsqueeze(-1)).squeeze(-1),
        torch.zeros_like(up_b),
    )
    (lp_ref * up_b).sum().backward()
    assert torch.allclose(lp_fb, lp_ref, atol=1e-5)
    assert h_b1.grad is not None and h_b2.grad is not None
    assert torch.allclose(h_b1.grad, h_b2.grad, atol=1e-5)

    with pytest.raises(ValueError, match="frozen"):
        chunked_frozen_head_logprobs(
            h_b1.detach(), w.detach().requires_grad_(True), t_b
        )


def test_routed_author_mtp_default_and_precompute_head_parity() -> None:
    torch.manual_seed(314)
    base_a = _TinyCausalLM(vocab=112, hidden=32)
    base_b = _TinyCausalLM(vocab=112, hidden=32)
    base_b.load_state_dict(base_a.state_dict())

    torch.manual_seed(999)
    mtp_default = RoutedAuthorMTP(
        base_a,
        n_authors=6,
        horizons=4,
        n_heads=4,
        rank=4,
        alpha=8.0,
        vocab_tile_tokens=17,
    )
    torch.manual_seed(999)
    mtp_pre = RoutedAuthorMTP(
        base_b,
        n_authors=6,
        horizons=4,
        n_heads=4,
        rank=4,
        alpha=8.0,
        vocab_tile_tokens=17,
        training_head="precompute",
    )

    assert list(mtp_default.state_dict().keys()) == list(mtp_pre.state_dict().keys())

    ids = torch.randint(0, 112, (4, 18))
    att = torch.ones((4, 18), dtype=torch.long)
    att[2, 13:] = 0
    cands = torch.tensor([[0, 1, 2], [3, 4, 5], [1, 0, 4], [5, 2, 3]], dtype=torch.long)
    w_mask = torch.ones((4, 18), dtype=torch.float32)
    batch = RoutedMTPBatch(
        input_ids=ids,
        attention_mask=att,
        candidate_authors=cands,
        word_start_mask=w_mask,
    )

    torch.manual_seed(777)
    loss_def, _ = compute_routed_mtp_loss(mtp_default, batch)
    loss_def.backward()
    torch.manual_seed(777)
    loss_pre, _ = compute_routed_mtp_loss(mtp_pre, batch)
    loss_pre.backward()

    assert torch.allclose(loss_def, loss_pre, atol=1e-6)
    for (n1, p1), (n2, p2) in zip(
        mtp_default.named_parameters(), mtp_pre.named_parameters()
    ):
        assert n1 == n2
        if p1.requires_grad:
            assert p1.grad is not None and p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"Grad mismatch on {n1}"


@pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="Requires SM80+ CUDA + Triton")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("softcap", [None, 30.0])
def test_triton_vs_torch_chunked_head_cuda_parity(
    dtype: torch.dtype, softcap: float | None
) -> None:
    torch.manual_seed(2026)
    dev = torch.device("cuda")
    n_tok, dim, vocab = 197, 64, 5120
    h0 = (torch.randn(n_tok, dim, device=dev, dtype=dtype) * 0.4).detach()
    w0 = (torch.randn(vocab, dim, device=dev, dtype=dtype) * 0.25).detach()
    b0 = (torch.randn(vocab, device=dev, dtype=dtype) * 0.1).detach()
    targets = torch.randint(0, vocab, (n_tok,), device=dev)
    targets[10:74] = -100  # entire 64-row tile ignored
    targets[150] = -100
    tok_w = torch.rand(n_tok, device=dev, dtype=torch.float32) + 0.2
    up_g = torch.randn(n_tok, device=dev, dtype=torch.float32)

    atol_lp = 1e-5 if dtype == torch.float32 else 2e-3
    atol_g = 1e-5 if dtype == torch.float32 else 2e-2

    # 1. chunked_token_logprobs: triton vs torch
    ht, wt = h0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    hr, wr = h0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
    lp_tri = chunked_token_logprobs(
        ht, wt, targets, chunk_size=64, logit_softcap=softcap, backend="triton"
    )
    (lp_tri * up_g).sum().backward()
    lp_tor = chunked_token_logprobs(
        hr, wr, targets, chunk_size=64, logit_softcap=softcap, backend="torch"
    )
    (lp_tor * up_g).sum().backward()

    assert torch.allclose(lp_tri, lp_tor, atol=atol_lp)
    assert (
        F.cosine_similarity(ht.grad.float().flatten(), hr.grad.float().flatten(), dim=0)
        > 0.99999
    )
    assert (
        F.cosine_similarity(wt.grad.float().flatten(), wr.grad.float().flatten(), dim=0)
        > 0.99999
    )
    assert float((ht.grad.float() - hr.grad.float()).abs().max().item()) <= atol_g

    # 2. chunked_frozen_head_logprobs: triton vs torch
    hf1 = h0.clone().requires_grad_(True)
    hf2 = h0.clone().requires_grad_(True)
    wf = w0.clone().requires_grad_(False)
    bf = b0.clone().requires_grad_(False)
    lpf_tri = chunked_frozen_head_logprobs(
        hf1,
        wf,
        targets,
        bias=bf,
        chunk_size=64,
        logit_softcap=softcap,
        backend="triton",
    )
    (lpf_tri * up_g).sum().backward()
    lpf_tor = chunked_frozen_head_logprobs(
        hf2, wf, targets, bias=bf, chunk_size=64, logit_softcap=softcap, backend="torch"
    )
    (lpf_tor * up_g).sum().backward()

    assert torch.allclose(lpf_tri, lpf_tor, atol=atol_lp)
    assert (
        F.cosine_similarity(
            hf1.grad.float().flatten(), hf2.grad.float().flatten(), dim=0
        )
        > 0.99999
    )

    # 3. chunked_linear_cross_entropy: triton vs torch
    hc1, wc1, bc1 = (
        h0.clone().requires_grad_(True),
        w0.clone().requires_grad_(True),
        b0.clone().requires_grad_(True),
    )
    hc2, wc2, bc2 = (
        h0.clone().requires_grad_(True),
        w0.clone().requires_grad_(True),
        b0.clone().requires_grad_(True),
    )
    ce_tri = chunked_linear_cross_entropy(
        hc1,
        wc1,
        targets,
        bias=bc1,
        chunk_size=64,
        token_weights=tok_w,
        logit_softcap=softcap,
        backend="triton",
    )
    ce_tri.backward()
    ce_tor = chunked_linear_cross_entropy(
        hc2,
        wc2,
        targets,
        bias=bc2,
        chunk_size=64,
        token_weights=tok_w,
        logit_softcap=softcap,
        backend="torch",
    )
    ce_tor.backward()

    assert torch.allclose(ce_tri, ce_tor, atol=atol_lp)
    assert (
        F.cosine_similarity(
            hc1.grad.float().flatten(), hc2.grad.float().flatten(), dim=0
        )
        > 0.99999
    )
    assert (
        F.cosine_similarity(
            wc1.grad.float().flatten(), wc2.grad.float().flatten(), dim=0
        )
        > 0.99999
    )
