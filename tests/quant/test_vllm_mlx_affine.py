"""The mlx_affine vLLM method dequantizes exactly as MLX does (CUDA only)."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (Triton)")


def _case(n=96, k=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = torch.randint(0, 16, (n, k), generator=g, dtype=torch.int64)
    packed = torch.zeros(n, k // 8, dtype=torch.int64)
    for j in range(8):
        packed |= q.view(n, k // 8, 8)[:, :, j] << (4 * j)
    packed = torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32)
    s = (torch.rand(n, k // 64, generator=g) * 0.02 + 1e-4).to(torch.bfloat16)
    b = (-torch.rand(n, k // 64, generator=g) * 0.2).to(torch.bfloat16)
    return q, packed, s, b


def test_dequant_rounds_like_mlx():
    from myron.quant.vllm_mlx_affine import dequantize

    q, packed, s, b = _case()
    S, B = s.float().repeat_interleave(64, 1), b.float().repeat_interleave(64, 1)
    # MLX (CPU): bf16(s*q), then bf16(that + b). Plain fp32 fma differs in ~45% of real weights.
    want = ((S * q.float()).to(torch.bfloat16).float() + B).to(torch.bfloat16)
    got = dequantize(packed.cuda(), s.cuda(), b.cuda()).cpu()
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


def test_dequant_matches_mx_dequantize():
    mx = pytest.importorskip("mlx.core")
    import numpy as np

    from myron.quant.vllm_mlx_affine import dequantize

    _, packed, s, b = _case(seed=1)
    ref = mx.dequantize(mx.array(packed.numpy().view(np.uint32)), mx.array(s.view(torch.int16).numpy()).view(mx.bfloat16),
                        mx.array(b.view(torch.int16).numpy()).view(mx.bfloat16), group_size=64, bits=4)
    ref = torch.from_numpy(np.array(ref.view(mx.int16)))
    got = dequantize(packed.cuda(), s.cuda(), b.cuda()).cpu().view(torch.int16)
    assert torch.equal(got, ref)
