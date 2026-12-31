"""Author writer: packing, the packed and fused pass against plain rows, training with a pause, and reading."""

import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from myron.backends.torch_cuda.runner import CudaEngineRunner  # noqa: E402
from myron.hf import wrap_hf_causal_lm  # noqa: E402
from myron.protocol import RunConfig  # noqa: E402
from myron.recipes import signature_varlen  # noqa: E402
from myron.recipes.author_writer import (  # noqa: E402
    AuthorFormat,
    AuthorRows,
    AuthorWriterRecipe,
    WriterConfig,
    encode_author_rows,
    plan_packs,
    score_authors,
)


def reference_attention(q, k, v, offsets, maximum, scale, key_offsets=None, key_maximum=0):
    """Row by row. Causal attention is aligned at the last query and the last key."""
    key_offsets = offsets if key_offsets is None else key_offsets
    parts = []
    for i in range(len(offsets) - 1):
        a, b, c, d = int(offsets[i]), int(offsets[i + 1]), int(key_offsets[i]), int(key_offsets[i + 1])
        mask = torch.ones(b - a, d - c, dtype=torch.bool).tril((d - c) - (b - a))
        x, y, z = (t.transpose(0, 1) for t in (q[a:b], k[c:d], v[c:d]))
        y, z = (t.repeat_interleave(len(x) // len(t), 0) for t in (y, z))
        parts.append(torch.nn.functional.scaled_dot_product_attention(x, y, z, mask, scale=scale).transpose(0, 1))
    return torch.cat(parts)


class Words:
    """One id per character."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 89 for c in text]


def tiny(family="qwen3"):
    import transformers

    torch.manual_seed(5)
    kw = dict(
        vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, tie_word_embeddings=False, max_position_embeddings=512,
    )
    config, model = {
        "qwen3": (transformers.Qwen3Config, transformers.Qwen3ForCausalLM),
        "qwen2": (transformers.Qwen2Config, transformers.Qwen2ForCausalLM),
        "olmo2": (transformers.Olmo2Config, transformers.Olmo2ForCausalLM),
    }[family]
    if family == "qwen3":
        kw["head_dim"] = 8
    net = model(config(**kw, attn_implementation="sdpa"))
    return wrap_hf_causal_lm(net, lora_r=4, lora_alpha=8.0, dtype=torch.float32, device="cpu", load_tokenizer=False)


def make_rows(n=40, seed=0):
    rng = np.random.default_rng(seed)
    text = lambda k: "".join(chr(65 + c) for c in rng.integers(0, 26, k))  # noqa: E731
    records = [
        {
            "author": "abc"[min(2, i % 5)],
            "answer": text(rng.integers(3, 30)),
            "prompt": text(9) if i % 2 else None,
            "companions": [text(12), text(40)] if i % 3 == 0 else [],
        }
        for i in range(n)
    ]
    fmt = AuthorFormat(authors=("a", "b", "c"), tag="By {author}: ", max_answer=24, max_companion=20)
    return encode_author_rows(records, Words(), fmt)


@pytest.fixture(autouse=True)
def cpu_attention(monkeypatch):
    monkeypatch.setattr(signature_varlen, "_kernel", reference_attention)


def test_plan_is_even_complete_and_seeded():
    lengths = np.random.default_rng(1).integers(20, 700, 3000)
    plan = plan_packs(lengths, 8192, group=4, seed=3)
    assert sorted(np.concatenate(plan.packs)) == list(range(3000))
    assert len(plan.packs) == math.ceil(lengths.sum() / 8192 / 4) * 4
    assert plan.tokens.max() <= 8192 and plan.straggler_share < 0.002
    assert [p.tolist() for p in plan.packs] == [p.tolist() for p in plan_packs(lengths, 8192, 4, 3).packs]
    assert [p.tolist() for p in plan.packs] != [p.tolist() for p in plan_packs(lengths, 8192, 4, 4).packs]
    # Units that only first-fit can pack: 6+4 twice, not 6+... in an even spread over three packs.
    tight = plan_packs([7, 5, 5, 3], 10, group=1)
    assert len(tight.packs) == 2 and tight.unused_capacity == 0
    assert len(plan_packs([5, 5, 5], 100, group=3).packs) == 3


def test_authors_weigh_the_same_and_companions_stop_at_the_budget():
    rows = make_rows()
    np.testing.assert_allclose(np.bincount(rows.authors, rows.mass), 1 / 3)
    fmt = AuthorFormat(authors=("a",), companions_open="", companion="", max_companion=10, max_companion_block=21)
    one = encode_author_rows([{"author": "a", "answer": "xy", "companions": ["p" * 30] * 3}], Words(), fmt)
    assert one.shared[0] == 11


@pytest.mark.parametrize("family", ["qwen3", "qwen2", "olmo2"])
def test_train_pause_resume_and_read(tmp_path, family):
    rows = make_rows()
    settings = WriterConfig(max_tokens=256, lr_mult=(("lora_b", 2.0),), seed=7)

    def run(name, stops, contrast=0.0):
        config = WriterConfig(**{**vars(settings), "contrast_weight": contrast})
        for stop in stops:
            wrapped = tiny(family)
            recipe = AuthorWriterRecipe(wrapped, rows, config)
            assert recipe.fused_layers == (0 if family == "olmo2" else 3)
            steps = recipe.plans[0].steps
            cfg = RunConfig(
                run_dir=tmp_path / name, total_steps=steps, stop_at_step=stop, lr=5e-3, warmup_steps=2, ckpt_every=100,
                eval_every=0, save_trainable_only=True, torch_cosine_at_step_end=True, torch_save_steps=(2,),
            )
            CudaEngineRunner(cfg).run(recipe)
            assert recipe.parity.passed and recipe.parity.max_nats < 1e-5 and recipe.parity.grad_error < 1e-4
        log = [json.loads(line) for line in (tmp_path / name / "log.jsonl").read_text().splitlines()]
        assert [r["step"] for r in log] == list(range(1, steps + 1))
        assert (tmp_path / name / "saves" / "step_2" / "weights.pt").exists()
        return wrapped, log

    whole, log = run("whole", [None])
    parts, log2 = run("parts", [3, None])
    assert [r["loss"] for r in log] == [r["loss"] for r in log2]
    for p, q in zip(whole.model.parameters(), parts.model.parameters(), strict=True):
        assert torch.equal(p, q)
    # A step's loss carries the mass of its packs.
    assert log[-1]["loss"] / log[-1]["mass"] < log[0]["loss"] / log[0]["mass"]
    np.testing.assert_allclose(math.fsum(r["mass"] for r in log) / len(log), 1.0)

    shared = np.stack(score_authors(whole, rows, max_tokens=256))
    alone = np.stack(score_authors(whole, rows, max_tokens=256, share=False))
    np.testing.assert_allclose(shared, alone, atol=1e-5)
    for i in (0, 1, 7):
        ids = torch.from_numpy(rows.row(i).astype(np.int64))[None]
        lp = whole.model(ids).logits[0].log_softmax(-1)
        start = int(rows.starts[i])
        want = lp[start - 1 : -1].gather(1, ids[0, start:, None]).mean()
        np.testing.assert_allclose(shared[i][rows.authors[i]], want.item(), atol=1e-5)

    told_apart, _ = run("contrast", [None], contrast=1.0)
    gap = np.stack(score_authors(told_apart, rows))
    own = gap[np.arange(len(rows)), rows.authors]
    base = shared[np.arange(len(rows)), rows.authors] - shared.mean(1)
    assert (own - gap.mean(1)).mean() > base.mean()


def test_rows_round_trip(tmp_path):
    rows = make_rows(6)
    rows.save(tmp_path / "rows.npz")
    assert AuthorRows.load(tmp_path / "rows.npz").sha256() == rows.sha256()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_triton_kernels_match_torch(monkeypatch):
    """The elementwise kernels against their own torch fallbacks, in bf16, with strided rows and odd sizes."""
    from myron.backends.torch_cuda.kernels import fused_decoder as fd

    if fd.triton is None:
        pytest.skip("needs triton")
    gen = torch.Generator("cuda").manual_seed(0)

    def rand(*shape):
        return torch.randn(shape, device="cuda", generator=gen).bfloat16()

    n, d, h = 37, 2500, 3001
    x, w, g, residual = rand(n, d), rand(d), rand(n, d + 17), rand(n, d)
    gu, gp = rand(n, 2 * h), rand(n, h + 9)
    raw, angle, qn, gq = rand(n, 8 * 64 + 40), torch.rand(n, 32, device="cuda"), rand(64), rand(n, 8, 64)
    cos, sin = (torch.cat((f(angle), f(angle)), 1).bfloat16() for f in (torch.cos, torch.sin))

    def run():
        y = torch.zeros(n, d + 5, device="cuda", dtype=torch.bfloat16)
        fd.rmsnorm_into(x, w, 1e-6, y[:, :d])
        back = fd.rmsnorm_backward(x, w, 1e-6, g[:, :d], residual)
        p = torch.zeros(n, h + 9, device="cuda", dtype=torch.bfloat16)
        fd.swiglu_into(gu, p[:, :h])
        gu2, gp2 = gu.clone(), gp.clone()
        fd.swiglu_backward_(gu2, gp2[:, :h])
        out = [y, back, p, gu2, gp2]
        x8, scale = fd.quantize_rows(g[:, :d])
        out += [x8.float() * scale, scale]
        out.append(fd.rmsnorm_backward(x, w, 1e-6, g[:, :d], residual, scale))
        gu3, gp3 = gu.clone(), gp.clone()
        g8, s8 = fd.swiglu_backward_(gu3, gp3[:, :h], scale)
        out += [gu3, gp3, g8.float() * s8]
        for norm in (qn, None):
            out.append(fd.rotate(raw[:, :512], 8, cos, sin, norm, 1e-6))
            d_raw = torch.zeros_like(raw)
            fd.rotate_backward(raw[:, :512], gq, cos, sin, norm, 1e-6, d_raw[:, :512])
            out.append(d_raw)
        return out

    fast = run()
    monkeypatch.setattr(fd, "_on_triton", lambda t: False)
    for a, b in zip(fast, run(), strict=True):
        assert (a.float() - b.float()).abs().max() <= 2e-2 * b.float().abs().max().clamp(min=1)
        assert (a.float() - b.float()).norm() <= 4e-3 * b.float().norm()
