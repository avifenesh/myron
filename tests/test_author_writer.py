"""Author writer: packing, the packed and fused pass against plain rows, training with a pause, and reading."""

import collections
import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from myron.backends.torch_cuda.runner import CudaEngineRunner  # noqa: E402
from myron.hf import wrap_hf_causal_lm  # noqa: E402
from myron.protocol import RunConfig  # noqa: E402
from myron.recipes import author_writer, signature_varlen  # noqa: E402
from myron.recipes.author_writer import (  # noqa: E402
    AuthorFormat,
    AuthorRows,
    AuthorWriterRecipe,
    WriterConfig,
    encode_author_rows,
    plan_packs,
    score_authors,
)
from myron.recipes.author_writer_cli import main as cli  # noqa: E402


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


def tiny(family="qwen3", dtype=torch.float32):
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
    net = model(config(**kw, attn_implementation="sdpa")).to(dtype)
    return wrap_hf_causal_lm(net, lora_r=4, lora_alpha=8.0, dtype=dtype, device="cpu", load_tokenizer=False)


def make_records(n=40, seed=0):
    rng = np.random.default_rng(seed)
    text = lambda k: "".join(chr(65 + c) for c in rng.integers(0, 26, k))  # noqa: E731
    for i in range(n):
        author = "abcd"[min(3, i % 5)]
        yield {
            "author": author,
            "answer": text(rng.integers(1 if i == 4 else 3, 30)),
            "prompt": text(9) if i % 2 else None,
            "companions": [text(12), text(40)] if i % 3 == 0 else [],
            "rivals": rng.permutation([a for a in "abcd" if a != author])[:2].tolist(),
        }


FORMAT = AuthorFormat(authors=("a", "b", "c", "d"), tag="By {author}: ", max_answer=24, max_companion=20)


def make_rows():
    """Rows whose correct candidate is in any slot, and tags of different lengths."""
    rows = encode_author_rows(make_records(), Words(), FORMAT)
    slot = np.arange(len(rows)) % 3
    candidates = np.stack([np.roll(c, s) for c, s in zip(rows.candidate_id, slot, strict=True)])
    tags = [[5, 6], [5, 7, 8], [9], [5, 6, 11, 12]]
    return AuthorRows(
        **{k: getattr(rows, k) for k in ("ctx_ids", "ctx_offsets", "target_ids", "target_offsets", "row_weight")},
        candidate_id=candidates, correct_slot=slot, tag_ids=np.concatenate(tags),
        tag_offsets=np.cumsum([0, *map(len, tags)]),
    )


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
    # What shares a pack is drawn anew for every seed, and for every epoch of one.
    pack = np.empty(3000, int)

    def together(plan, other):
        for k, p in enumerate(other.packs):
            pack[p] = k
        return sum((np.bincount(pack[p]) * (np.bincount(pack[p]) - 1)).sum() for p in plan.packs) / sum(
            len(p) * (len(p) - 1) for p in plan.packs)

    for n, high in ((600, 700), (300, 2000)):
        few = np.random.default_rng(1).integers(20, high, n)
        a, b, c = (plan_packs(few, 8192, seed=s) for s in ((0, 0), (0, 1), (1, 0)))
        assert max(together(a, b), together(a, c), together(b, c)) < 2.5 / len(a.packs)
        assert len(a.packs) <= math.ceil(few.sum() / 8192) + 1
    tight = plan_packs([7, 5, 5, 3], 10, group=1)
    assert len(tight.packs) == 2 and tight.unused_capacity == 0
    assert len(plan_packs([5, 5, 5], 100, group=3).packs) == 3
    assert all(len(p) for p in plan_packs([10] * 9, 10, group=3).packs)
    with pytest.raises(ValueError, match="16 packs"):  # Nine full packs, and two groups of eight hold sixteen.
        plan_packs([10] * 9, 10, group=8)


def test_a_plan_that_has_to_split_packs_keeps_every_row(monkeypatch):
    real, spread = author_writer._even_fit, []
    monkeypatch.setattr(author_writer, "_even_fit", lambda *a: spread.append(real(*a)) or spread[-1])
    split = collections.Counter()

    def check(lengths, capacity, group, seed=0):
        spread.clear()
        first_fit = len(author_writer._first_fit(np.sort(lengths)[::-1], np.arange(len(lengths)), capacity))
        try:
            plan = plan_packs(lengths, capacity, group, seed)
        except ValueError as refused:  # Only when some pack would be empty.
            assert "cannot fill" in str(refused) and math.ceil(first_fit / group) * group > len(lengths)
            split["refused"] += 1
            return
        split[group] += not any(spread)  # No even spread, so first fit decided and packs were split up to the group.
        ranks = [plan.packs[r::group] for r in range(group)]
        assert {len(packs) for packs in ranks} == {plan.steps}
        assert sorted(np.concatenate([p for packs in ranks for p in packs])) == list(range(len(lengths)))
        assert all(len(p) for p in plan.packs)
        assert plan.tokens.tolist() == [sum(lengths[i] for i in p) for p in plan.packs]
        assert plan.tokens.max() <= capacity

    tight = [60, 60, 60, 51, 51, 50, 49, 49, 40, 40, 33, 26, 26, 24, 24, 24, 24]  # Seven full packs by first fit.
    for group in (1, 2, 4, 8):
        check(tight, 100, group, seed=7)
    assert split[2] == split[4] == split[8] == 1
    rng = np.random.default_rng(0)
    for large in range(10):  # Units of which no two share a pack.
        for group in (1, 2, 4):
            for small in range(group, 40, 3):
                lengths = [*rng.integers(51, 101, large), *rng.choice([24, 26, 33, 34, 40, 49, 50], small)]
                check([int(n) for n in lengths], 100, group)
    assert min(split[2], split[4]) > 5 and split["refused"] < 10


def test_authors_weigh_the_same_and_companions_stop_at_the_budget():
    rows = encode_author_rows(make_records(), Words(), FORMAT)
    np.testing.assert_allclose(np.bincount(rows.authors, rows.row_weight), 1 / 4, rtol=1e-6)
    fmt = AuthorFormat(authors=("a",), companions_open="", companion="", max_companion=10, max_companion_block=21)
    one = encode_author_rows([{"author": "a", "answer": "xy", "companions": ["p" * 30] * 3}], Words(), fmt)
    assert one.ctx_tokens[0] == 11


COPIED, SHARED = {"beta": 0.05, "alpha": 0.3}, {"beta": 0.05, "alpha": 0.3, "share_prefix": True}


@pytest.mark.parametrize(
    "family,loss",
    [("qwen3", {}), ("qwen2", {}), ("olmo2", {}), ("qwen3", {"weighting": "pass"}), ("qwen3", SHARED),
     ("olmo2", SHARED), ("qwen3", COPIED), ("qwen3", {**SHARED, "learn_beta": True})],
)
def test_train_pause_resume_and_read(tmp_path, family, loss):
    rows = make_rows()
    settings = WriterConfig(max_tokens=350, lr_mult=(("lora_b", 2.0), ("beta", 50.0)), seed=7, **loss)

    def run(name, stops):
        for stop in stops:
            wrapped = tiny(family)
            recipe = AuthorWriterRecipe(wrapped, rows, settings, eval_rows={"held": rows.take([3, 8, 9])})
            assert recipe.fused_layers == (0 if family == "olmo2" else 3)
            steps = recipe.plans[0].steps
            cfg = RunConfig(
                run_dir=tmp_path / name, total_steps=steps, stop_at_step=stop, lr=5e-3, warmup_steps=2, ckpt_every=100,
                eval_every=steps, save_trainable_only=True, torch_cosine_at_step_end=True, torch_save_steps=(2,),
            )
            CudaEngineRunner(cfg).run(recipe)
            assert recipe.parity.passed and recipe.parity.max_nats < 1e-5 and recipe.parity.grad_error < 1e-4
        log = [json.loads(line) for line in (tmp_path / name / "log.jsonl").read_text().splitlines()]
        log = [r for r in log if "loss" in r]
        assert [r["step"] for r in log] == list(range(1, steps + 1))
        assert (tmp_path / name / "saves" / "step_2" / "weights.pt").exists()
        return recipe, log

    whole, log = run("whole", [None])
    parts, log2 = run("parts", [3, None])
    assert [r["loss"] for r in log] == [r["loss"] for r in log2]
    for p, q in zip(whole.wrapped.model.parameters(), parts.wrapped.model.parameters(), strict=True):
        assert torch.equal(p, q)
    if settings.learn_beta:
        assert whole.beta > 0 and whole.beta != pytest.approx(settings.beta, rel=1e-3)

    model = whole.wrapped
    shared = score_authors(model, rows, max_tokens=256)
    np.testing.assert_allclose(shared, score_authors(model, rows, max_tokens=120, share=False), atol=2e-4)
    total, weight = 0.0, 0.0
    for i in range(len(rows)):
        s = []
        for k, author in enumerate(rows.candidate_id[i]):
            ids = torch.from_numpy(rows.branch(i, author).astype(np.int64))[None]
            lp = model.model(ids).logits[0].log_softmax(-1)
            count = len(rows.target(i))
            s.append(lp[-count - 1 : -1].gather(1, ids[0, -count:, None]).sum().item())
            np.testing.assert_allclose(shared[i, k], s[k], atol=2e-4)
        own = rows.correct_slot[i]
        value = -settings.alpha * s[own] / count
        if settings.beta:
            value -= (whole.beta * torch.tensor(s)).log_softmax(0)[own].item()
        total, weight = total + rows.row_weight[i] * value, weight + rows.row_weight[i]
    got = whole.evaluate_slice(None, "all", [rows])
    assert -got.score == pytest.approx(total / weight, abs=1e-4)
    fresh = AuthorWriterRecipe(tiny(family), rows, settings)
    assert -got.score < -fresh.evaluate_slice(None, "all", [rows]).score


def test_cli_trains_from_an_adapter_and_reads(tmp_path, monkeypatch, capsys):
    import transformers

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_a, **_k: Words())
    tiny().model.config.save_pretrained(tmp_path / "base")
    torch.manual_seed(5)
    config = transformers.AutoConfig.from_pretrained(tmp_path / "base")
    transformers.AutoModelForCausalLM.from_config(config).save_pretrained(tmp_path / "base")
    (tmp_path / "in.jsonl").write_text("\n".join(json.dumps(r) for r in make_records()))
    (tmp_path / "format.json").write_text(json.dumps({"authors": ["a", "b", "c", "d"], "max_answer": 24}))

    def run(*argv):
        assert cli([str(a) for a in argv]) == 0
        return json.loads(capsys.readouterr().out)

    base, rows = tmp_path / "base", tmp_path / "rows.npz"
    run("encode", "--tokenizer", base, "--records", tmp_path / "in.jsonl", "--format", tmp_path / "format.json",
        "--out", rows)
    common = ("--model", base, "--rows", rows, "--max-tokens", 512, "--lr", 5e-3)
    first = run("train", *common, "--run-dir", tmp_path / "one", "--rank", 4, "--rank-pattern", "down_proj=2",
                "--save-steps", "1,2")
    assert [a.rsplit("/", 1)[1] for a in first["adapters"]] == ["adapter", "step_1", "step_2"]
    plan = run("train", *common, "--run-dir", tmp_path / "no", "--beta", 0.05, "--dry-run")
    lengths = author_writer.branch_tokens(AuthorRows.load(rows), AuthorRows.load(rows).candidate_id, False)
    steps = [plan_packs(lengths, 512, 1, (0, e)).steps for e in range(2)]
    assert steps[0] == plan["steps_per_pass"] != steps[1]
    second = run("train", *common, "--run-dir", tmp_path / "two", "--beta", 0.05, "--alpha", 0.3,
                 "--init-adapter", first["adapters"][0], "--epochs", 2)
    assert second["completed_steps"] == sum(steps) and second["parity"]["passed"]
    before = run("read", "--model", base, "--adapter", first["adapters"][0], "--rows", rows, "--out", tmp_path / "s1.npz")
    after = run("read", "--model", base, "--adapter", second["adapters"][0], "--rows", rows, "--out", tmp_path / "s2.npz")
    assert before["candidates"] == 3 and after["named"] >= before["named"]
    s1, s2 = (np.load(tmp_path / f"s{k}.npz")["S"] for k in (1, 2))
    margin = lambda s: (s[:, 0] - s[:, 1:].max(1)).mean()  # noqa: E731
    assert margin(s2) > margin(s1)
    everyone = run("read", "--model", base, "--adapter", second["adapters"][0], "--rows", rows,
                   "--out", tmp_path / "s3.npz", "--all-authors")
    assert everyone["candidates"] == 4


def test_the_gate_moves_only_fresh_adapters():
    wrapped = tiny()
    b = [p for n, p in wrapped.model.named_parameters() if n.endswith("lora_b")]
    with author_writer._RandomAdapters(wrapped.model):
        assert all(p.any() for p in b)
    assert not any(p.any() for p in b)
    with torch.no_grad():
        b[0][0, 0] = 0.05
    before = [p.clone() for p in b]
    with author_writer._RandomAdapters(wrapped.model):
        assert all(torch.equal(p, q) for p, q in zip(b, before, strict=True))


@pytest.mark.parametrize("share_prefix", (False, True))
def test_fp32_sums_bring_bf16_closer_to_fp32(monkeypatch, share_prefix):
    def rounded(q, k, v, *args, **kw):
        return reference_attention(q.float(), k.float(), v.float(), *args, **kw).to(q.dtype)

    monkeypatch.setattr(signature_varlen, "_kernel", rounded)
    rows, config = make_rows(), WriterConfig(max_tokens=700, beta=0.5, alpha=0.1, share_prefix=share_prefix)
    errors = {}
    for sums in (False, True):
        wrapped = tiny(dtype=torch.bfloat16)
        torch.manual_seed(0)
        with torch.no_grad():
            for name, p in wrapped.model.named_parameters():
                if name.endswith("lora_b"):
                    p.normal_(0, 0.05)
        recipe = AuthorWriterRecipe(wrapped, rows, config, fuse=False)
        items = [(i, recipe.branches(i)) for i in range(len(rows))]
        reference = author_writer.reference_pass(recipe, items)
        author_writer.fuse_decoder_layers(wrapped.trunk, fp32_sums=sums)
        errors[sums] = got = author_writer.check_parity(recipe, items, reference)
        assert got.leak_across == got.leak_from_future == 0.0
    assert errors[True].mean_nats < 0.7 * errors[False].mean_nats
    assert errors[True].grad_error < errors[False].grad_error


def test_named_does_not_favour_the_first_slot_and_broken_scores_raise(tmp_path, monkeypatch):
    rows = encode_author_rows(make_records(), Words(), FORMAT)  # The true author is in slot 0 of every row.
    recipe = AuthorWriterRecipe(tiny(), rows, WriterConfig(max_tokens=700, beta=0.5))
    items = [(i, recipe.branches(i)) for i in range(4)]
    even = torch.zeros(4, 3)
    assert recipe.row_losses(even, items)[1]["named"].tolist() == pytest.approx([1 / 3] * 4)
    even[:, 1] = 1.0
    assert recipe.row_losses(even, items)[1]["named"].tolist() == [0.0] * 4

    with torch.no_grad():
        next(p for n, p in recipe.wrapped.model.named_parameters() if n.endswith("lora_b")).fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="not finite"):
        recipe.evaluate_slice(None, "held", [rows])
    recipe.watch = (author_writer.Watch("held", "", frozenset({0}), rows, (((0, 1),),)),)
    recipe.run_dir, recipe.peak = tmp_path, 0.0
    monkeypatch.setattr(author_writer, "_adapters", lambda _model: [])  # Only the scores can tell.
    with pytest.raises(FloatingPointError, match="not finite"):
        recipe.on_step(type("State", (), {"optimizer": torch.optim.AdamW([torch.zeros(1)])}), 0)
    assert not (tmp_path / "watch").exists()


@pytest.fixture
def small_run(tmp_path, monkeypatch, capsys):
    """A base model and rows on disk, and the command on them."""
    import transformers

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    tiny()
    for name in ("base", "other"):
        transformers.AutoModelForCausalLM.from_config(tiny().model.config).save_pretrained(tmp_path / name)
    encode_author_rows(make_records(), Words(), FORMAT).save(tmp_path / "rows.npz")

    def run(command, *argv, model="base"):
        common = ("--model", tmp_path / model, "--rows", tmp_path / "rows.npz")
        if command == "train":
            common += ("--max-tokens", 512, "--lr", 5e-3, "--rank", 4)
        capsys.readouterr()
        assert cli([command, *(str(a) for a in (*common, *argv))]) == 0
        return json.loads(capsys.readouterr().out)

    return run


def test_read_refuses_a_broken_adapter(tmp_path, small_run):
    from safetensors.torch import load_file, save_file

    adapter = small_run("train", "--run-dir", tmp_path / "run")["adapters"][0]
    small_run("read", "--adapter", adapter, "--out", tmp_path / "good.npz")
    weights = Path(adapter) / "adapter_model.safetensors"
    tensors = load_file(weights)
    next(t for n, t in tensors.items() if "lora_B" in n).fill_(float("nan"))
    save_file(tensors, weights)
    with pytest.raises(FloatingPointError, match="not finite"):
        small_run("read", "--adapter", adapter, "--out", tmp_path / "bad.npz")
    assert not (tmp_path / "bad.npz").exists()


def test_ranks_score_disjoint_shares_that_add_up():
    rows, wrapped = make_rows(), tiny()
    shares = [score_authors(wrapped, rows, max_tokens=120, rank=r, world_size=2) for r in range(2)]
    assert not ((shares[0] != 0) & (shares[1] != 0)).any()
    np.testing.assert_allclose(shares[0] + shares[1], score_authors(wrapped, rows, max_tokens=120), atol=1e-5)
    with torch.no_grad():
        next(p for n, p in wrapped.model.named_parameters() if n.endswith("lora_b")).fill_(float("nan"))
    broken = [score_authors(wrapped, rows, max_tokens=120, rank=r, world_size=2) for r in range(2)]
    assert np.isnan(broken[0] + broken[1]).all()


@pytest.mark.parametrize("change", ("alpha", "base", "adapter", "nothing"))
def test_resume_refuses_another_model(tmp_path, small_run, change):
    starts = [small_run("train", "--run-dir", tmp_path / f"start{s}", "--seed", s)["adapters"][0] for s in (0, 1)]
    own = ("--run-dir", tmp_path / "run", "--ckpt-every", 1)
    small_run("train", *own, "--lora-alpha", 8, "--stop-at-step", 1)
    if change == "nothing":
        assert small_run("train", *own, "--lora-alpha", 8)["completed_steps"] > 1
        return
    if change == "adapter":
        own = ("--run-dir", tmp_path / "warm", "--ckpt-every", 1)
        small_run("train", *own, "--init-adapter", starts[0], "--stop-at-step", 1)
    other = {"alpha": ("--lora-alpha", 16), "base": ("--lora-alpha", 8), "adapter": ("--init-adapter", starts[1])}[change]
    with pytest.raises(ValueError, match="Cannot resume"):
        small_run("train", *own, *other, model="other" if change == "base" else "base")


def test_a_resumed_run_gates_the_adapter_it_resumes(tmp_path, small_run, monkeypatch):
    own = ("--run-dir", tmp_path / "run", "--lora-alpha", 8)
    small_run("train", *own, "--stop-at-step", 1)
    saved = torch.load(tmp_path / "run" / "ckpt" / "latest" / "trainer_state.pt", weights_only=False)["model"]
    seen, real = [], (author_writer.reference_pass, author_writer.check_parity)

    def look(recipe):
        now = dict(recipe.wrapped.model.named_parameters())
        seen.append(all(torch.equal(now[k], v) for k, v in saved.items() if "lora" in k))

    monkeypatch.setattr(author_writer, "reference_pass", lambda r, *a: (look(r), real[0](r, *a))[1])
    monkeypatch.setattr(author_writer, "check_parity", lambda r, *a: (look(r), real[1](r, *a))[1])
    small_run("train", *own)
    assert seen and all(seen)


@pytest.mark.parametrize("weighting", ("step", "pass"))
def test_the_gate_checks_the_loss_that_trains(tmp_path, monkeypatch, weighting):
    real = AuthorWriterRecipe.loss
    for loss in (dict(), dict(beta=0.5, alpha=0.1)):
        recipe = AuthorWriterRecipe(tiny(), make_rows(), WriterConfig(max_tokens=700, weighting=weighting, **loss))
        assert recipe.parity_gate(None).passed
        for wrong in (lambda x: 7 * x, lambda x: 1.01 * x, lambda x: x * float("nan")):
            monkeypatch.setattr(AuthorWriterRecipe, "loss", lambda s, i, f=wrong: (f(real(s, i)[0]), real(s, i)[1]))
            assert not recipe.parity_gate(None).passed
        monkeypatch.setattr(AuthorWriterRecipe, "loss", real)


def test_eval_scores_the_end_of_a_run_by_default(tmp_path, small_run):
    make_rows().take(range(6)).save(tmp_path / "held.npz")
    steps = small_run("train", "--run-dir", tmp_path / "run", "--eval", f"held={tmp_path / 'held.npz'}")["completed_steps"]
    log = [json.loads(line) for line in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log if r["event"] == "eval"] == [0, steps]


def test_fp8_is_not_reported_without_a_fused_layer(monkeypatch):
    monkeypatch.setattr(author_writer, "fp8_backward_supported", lambda _trunk: True)
    monkeypatch.setattr(author_writer, "fuse_decoder_layers", lambda *_a: 0)
    assert AuthorWriterRecipe(tiny("olmo2"), make_rows(), WriterConfig(max_tokens=700)).fp8_backward is False


def test_the_gradient_check_takes_32_rows_by_default(tmp_path, small_run):
    rows = make_rows()
    rows = rows.take(np.resize(np.arange(len(rows)), 40))
    recipe = AuthorWriterRecipe(tiny(), rows, WriterConfig(max_tokens=700))
    assert recipe.parity_gate(None).passed and recipe.parity.grad_rows == 32
    recipe = AuthorWriterRecipe(tiny(), rows, WriterConfig(max_tokens=700), gradient_rows=0)
    assert recipe.parity_gate(None).passed and recipe.parity.grad_rows == len(recipe.probe)
    assert recipe.parity.four_rows_grad_error is None
    small_run("train", "--run-dir", tmp_path / "run")
    assert json.loads((tmp_path / "run" / "receipt.json").read_text())["arguments"]["gradient_rows"] == 32


def test_the_gradient_check_can_take_other_rows():
    rows = make_rows()
    recipe = AuthorWriterRecipe(tiny(), rows, WriterConfig(max_tokens=700), gradient_rows=16)
    again = AuthorWriterRecipe(tiny(), rows, WriterConfig(max_tokens=700), gradient_rows=16)
    picked = [i for i, _ in recipe.gradient_probe]
    assert len(set(picked)) == 16 and picked == [i for i, _ in again.gradient_probe]
    assert recipe.parity_gate(None).passed and recipe.parity.grad_rows == 16
    assert recipe.parity.four_rows_grad_error < 1e-4
    # An error in the 16 rows' gradient alone fails it. One in the four rows' gradient is on record and does not.
    scores, grad = recipe.gradient_reference
    recipe.gradient_reference = scores, 2 * grad
    assert not recipe.parity_gate(None).passed
    # And so does a score of any of them.
    for row in range(16):
        off = scores.clone()
        off[row] += 0.04 * len(rows.target(picked[row]))
        recipe.gradient_reference = off, grad
        assert not recipe.parity_gate(None).passed and recipe.parity.max_nats == pytest.approx(0.04, abs=1e-3)
    recipe.gradient_reference = scores, grad
    recipe.reference = recipe.reference[0], 2 * recipe.reference[1]
    assert recipe.parity_gate(None).passed and recipe.parity.four_rows_grad_error == pytest.approx(0.5, abs=1e-3)


def test_rows_that_rounding_alone_turns_do_not_judge_the_contrast(monkeypatch):
    """A steep contrast between candidates that score nearly the same has a gradient that rounding turns on any path."""
    def rounded(q, k, v, *args, **kw):
        return reference_attention(q.float(), k.float(), v.float(), *args, **kw).to(q.dtype)

    monkeypatch.setattr(signature_varlen, "_kernel", rounded)

    rows = make_rows()

    def build(beta=400.0, **kw):
        wrapped = tiny(dtype=torch.bfloat16)
        torch.manual_seed(3)
        with torch.no_grad():
            for name, p in wrapped.model.named_parameters():
                if name.endswith("lora_b"):
                    p.normal_(0, 0.05)
        config = WriterConfig(max_tokens=700, beta=beta, alpha=0.1, share_prefix=True)
        return AuthorWriterRecipe(wrapped, rows, config, **{"fp32_sums": True, **kw})

    # Give every row to the author who scores best, so that the near ties hold most of the gradient.
    plain = build(fuse=False, fp32_sums=False, gradient_rows=0)
    scores = author_writer.reference_pass(plain, [(i, plain.branches(i)) for i in range(len(rows))])[0]
    rows = replace(rows, correct_slot=scores.view(len(rows), -1).argmax(1).numpy().astype(rows.correct_slot.dtype))

    recipe = build()
    layers = recipe.fused_layers
    assert recipe.parity_gate(None).passed
    out = [i for i, _ in recipe.unsteady]
    assert 0 < len(out) == recipe.parity.unsteady_rows and recipe.parity.grad_rows == 32 - len(out)
    # What all rows give is on record. The layers are fused as before.
    assert recipe.parity.all_rows_grad_error > 0.15 >= recipe.parity.grad_error
    assert layers == sum("_myron_fused" in layer.__dict__ for layer in recipe.wrapped.trunk.layers) > 0
    # A gradient that passes on all rows needs no second look.
    calm = build(beta=0.5)
    monkeypatch.setattr(calm, "_steady_reference", lambda: pytest.fail("the rows passed"))
    assert calm.parity_gate(None).passed and not calm.unsteady and calm.parity.all_rows_grad_error is None

    # The packed pass has no say in which rows count: with wrong positions the same ones do, and the gate refuses.
    real = author_writer.collate

    def shifted(*args):
        batch = real(*args)
        batch.positions.add_((batch.positions > 5).long() * 40)
        return batch

    monkeypatch.setattr(author_writer, "collate", shifted)
    wrong = build()
    assert not wrong.parity_gate(None).passed and wrong.parity.grad_error > 0.15
    assert [i for i, _ in wrong.unsteady] == out

    # Nor does a defect hide in one of the rows that are left out, which the four picked ones do not show.
    def planted(victim, defect):
        def collate(rows, items, *args):
            batch, at = real(rows, items, *args), 0
            for i, _ in items:
                end = at + int(recipe.unit_lengths()[i])
                if i == victim:
                    defect(batch, slice(at, end))
                at = end
            return batch
        return collate

    def ids(batch, span):
        batch.input_ids[0, span] = (batch.input_ids[0, span] + 7) % 97

    def positions(batch, span):
        batch.positions[0, span] += (batch.positions[0, span] > 5).long() * 40

    hidden = [i for i in out if i not in [i for i, _ in recipe.probe]]
    assert len(hidden) > 2
    for victim in hidden:
        for defect in (ids, positions):
            monkeypatch.setattr(author_writer, "collate", planted(victim, defect))
            assert not recipe.parity_gate(None).passed, (victim, defect.__name__)
            assert [i for i, _ in recipe.unsteady] == out and recipe.parity.grad_error <= 0.15
    monkeypatch.setattr(author_writer, "collate", real)
    assert recipe.parity_gate(None).passed and recipe.parity.unsteady_grad_error < 0.05

    # With most rows out nothing is left to judge by.
    assert not build(limits=author_writer.GateLimits(grad_error=1e-9)).parity_gate(None).passed


RANK_PROGRAM = """
import sys, torch, transformers
sys.path.insert(0, sys.argv.pop(1))
import test_author_writer as t
torch.set_num_threads(1)
torch.cuda.is_available = lambda: False
transformers.AutoTokenizer.from_pretrained = lambda *_a, **_k: t.Words()
t.signature_varlen._kernel = t.reference_attention
raise SystemExit(t.cli(sys.argv[1:]))
"""


def test_two_ranks_train_what_one_does(tmp_path):
    """Two processes with a pack each and a learned beta against one process that accumulates the same two packs."""
    import transformers
    from safetensors.torch import load_file

    transformers.AutoModelForCausalLM.from_config(tiny().model.config).save_pretrained(tmp_path / "base")
    rows = make_rows()
    rows.save(tmp_path / "rows.npz")
    # A plan from elsewhere: the rows backwards, one to three to a pack.
    cuts = np.r_[0, np.cumsum(np.resize([1, 2, 2, 3], 20))]
    np.savez(tmp_path / "plan.npz", order=np.arange(len(rows))[::-1].astype(np.int32), packet_offsets=cuts)
    watch = {"ranks": [[{"indices": [3]}, {"indices": [0, 1]}], [{"indices": [7, 5]}]], "indices": [3, 0, 1, 7, 5]}
    (tmp_path / "some.json").write_text(json.dumps(watch))
    rows.take(range(9)).save(tmp_path / "held.npz")
    (tmp_path / "rank.py").write_text(RANK_PROGRAM)
    here = Path(__file__).parent
    env = {**os.environ, "PYTHONPATH": str(here.parent), "CUDA_VISIBLE_DEVICES": ""}
    adapters, scores = [], []
    for ranks in (1, 2):
        run_dir = tmp_path / str(ranks)
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", ranks,
               tmp_path / "rank.py", here, "train", "--model", tmp_path / "base", "--rows", tmp_path / "rows.npz",
               "--run-dir", run_dir, "--max-tokens", 1024, "--lr", 5e-3, "--rank", 4, "--beta", 0.5, "--learn-beta",
               "--beta-lr", 0.05, "--alpha", 0.1, "--grad-accum", 3 - ranks, "--plan", tmp_path / "plan.npz",
               "--probe", tmp_path / "some.json", "--probe-steps", "0,2",
               "--held", tmp_path / "held.npz", "--held-steps", "2"]
        done = subprocess.run([str(c) for c in cmd], env=env, capture_output=True, text=True, timeout=180)
        assert done.returncode == 0, done.stderr[-3000:]
        names = ("probe_step_0", "probe_step_0_again", "probe_step_2", "held_step_2")
        assert sorted(f.stem for f in (run_dir / "watch").iterdir()) == sorted(names)
        *seen, held = (json.loads((run_dir / "watch" / f"{k}.json").read_text()) for k in names)
        assert held["indices"] == list(range(9)) and held["peak"] == 5e-3
        np.testing.assert_allclose(held["scores"][3], seen[2]["scores"][0], atol=1e-3)
        groups = json.loads((run_dir / "receipt.json").read_text())["adamw"]
        found = {(round(g["lr_mult"], 6), g["weight_decay"], g["tensors"] > 1) for g in groups}
        assert found == {(1.0, 0.02, True), (10.0, 0.0, False)}
        assert [s["step"] for s in seen] == [0, 0, 2] and seen[0]["log_beta"] == pytest.approx(math.log(0.5))
        assert seen[0]["scores"] == seen[1]["scores"] and seen[0]["indices"] == [3, 0, 1, 7, 5]
        scores.append(np.array([s["scores"] for s in (seen[0], seen[2])]))
        adapters.append((load_file(run_dir / "adapter" / "adapter_model.safetensors"),
                         json.loads((run_dir / "adapter" / "author_writer.json").read_text())["beta"]))
    (one, beta_one), (two, beta_two) = adapters
    assert scores[0].shape == (2, 5, 3) and np.abs(scores[0] - scores[1]).max() < 1e-3
    assert np.abs(scores[0][1] - scores[0][0]).max() > 0.01
    assert beta_one != 0.5 and beta_two == pytest.approx(beta_one, abs=1e-5)
    for name, value in one.items():
        torch.testing.assert_close(two[name], value, atol=2e-5, rtol=0)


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
        out += [gu3, gp3]
        # The two sides may scale a row by a last bit more or less, so FP8 is held to its own rounding error.
        assert (g8.float() * s8 - gu3.float()).norm() < 0.04 * gu3.float().norm()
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
