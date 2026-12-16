"""Check the constrained FLA backward tile against the FP32 recurrent definition."""

import os

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0):
    pytest.skip("SM80 test", allow_module_level=True)


def test_sm80_gated_delta_input_gradients(monkeypatch):
    from myron.recipes.qwen_style.model import configure_attention
    for key in ("FLA_CACHE_MODE", "FLA_CONFIG_DIR"):
        monkeypatch.delenv(key, raising=False)
    configure_attention("q4")
    assert os.environ["FLA_CACHE_MODE"] == "default"
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule
    from fla.ops.utils.cache import load_cached_config

    tile = load_cached_config("chunk_gated_delta_rule_bwd_kernel_wy_dqkg")
    assert tile is not None, "Run this test in a fresh process before FLA imports"
    torch.manual_seed(35)

    def rand(heads):
        return torch.randn(1, 80, heads, 128, device="cuda", dtype=torch.bfloat16).requires_grad_()

    q, k, v = rand(16), rand(16), rand(32)
    g = (-torch.rand(1, 80, 32, device="cuda") * .15).requires_grad_()
    beta = torch.rand(1, 80, 32, device="cuda", dtype=torch.bfloat16).requires_grad_()
    dy = torch.randn_like(v)
    y, _ = chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
    actual = torch.autograd.grad(y, (q, k, v, g, beta), dy)
    query, key = [torch.nn.functional.normalize(x.float(), dim=-1).repeat_interleave(2, 2) for x in (q, k)]
    ref, _ = naive_recurrent_gated_delta_rule(query, key, v, beta=beta, g=g)
    expected = torch.autograd.grad(ref, (q, k, v, g, beta), dy.float())
    errors = {kind: ((a.float() - b.float()).norm() / b.float().norm()).item()
              for kind, a, b in zip(("out", "dq", "dk", "dv", "dg", "dbeta"),
                                    (y, *actual), (ref, *expected), strict=True)}
    print("Relative L2 errors:", errors)
    assert all(value < .03 for value in errors.values())
