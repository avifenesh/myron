"""Regression at the first batch row whose GDP key offset exceeds INT32_MAX."""

import pytest
import torch

from myron.quant.flash_eval_large import _get_triton_gdp_kernel


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Triton test")
def test_gdp_last_row_matches_standalone_at_20k():
    pytest.importorskip("triton")
    batch, length, heads, dk, dv = 8, 20_000, 40, 128, 64
    stride = length * heads * 3 * dk
    assert (batch - 2) * stride < 2**31 <= (batch - 1) * stride
    # Keep even the broken kernel in bounds. An int32 multiply on the last
    # row would address this zero prefix instead of the random keys.
    prefix = 2**32 - (batch - 1) * stride
    elements = prefix + batch * length * heads * (4 * dk + 4 * dv + 4)
    if torch.cuda.mem_get_info()[0] < 4 * elements + 2**30:
        pytest.skip("insufficient free VRAM for the guarded long-bucket test")

    gen = torch.Generator(device="cuda").manual_seed(1229)

    def rand(*shape):
        return torch.rand(*shape, device="cuda", dtype=torch.float32, generator=gen)

    shape = (batch, length, heads)
    q = rand(*shape, dk).sub_(0.5).div_(dk)
    storage = torch.empty(prefix + batch * stride, device="cuda", dtype=torch.float32)
    storage[:stride].zero_()
    k = storage[prefix:].view(*shape, 3, dk).uniform_(-0.1, 0.1, generator=gen)
    v = rand(*shape, 3, dv).sub_(0.5)
    beta, decay = rand(*shape, 3), rand(*shape)
    kernel = _get_triton_gdp_kernel()

    def run(rows):
        x, key, value, gain, fade = (t[rows] for t in (q, k, v, beta, decay))
        out = x.new_empty((*x.shape[:-1], dv))
        kernel[(len(x) * heads,)](
            x, key, value, gain, fade, out, length, heads,
            *x.stride()[:3], *key.stride()[:4], *value.stride()[:4],
            *gain.stride(), *fade.stride(), *out.stride()[:3],
            DK=dk, DV=dv, num_warps=4,
        )
        return out

    solo = run(slice(-1, None))
    assert torch.isfinite(solo).all() and solo.count_nonzero()
    bucket = run(slice(None))
    assert torch.equal(bucket[-1:], solo)
