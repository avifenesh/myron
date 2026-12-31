"""Pair specialists: the losses and their gradients against plain fp32, the search, and the command from end to end."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from test_author_writer import Words, cpu_attention, tiny  # noqa: E402, F401

from myron.hf import wrap_hf_causal_lm  # noqa: E402
from myron.recipes import pair_specialist as ps  # noqa: E402
from myron.recipes.pair_specialist_cli import main as cli  # noqa: E402


class Tokenizer(Words):
    bos_token_id, eos_token_id = None, 96


def make_pairs(n=36, seed=0):
    """A writes with the first half of the alphabet more often than B, at the same lengths."""
    rng = np.random.default_rng(seed)
    letters = np.array([chr(65 + i) for i in range(20)])
    p = np.r_[np.full(10, 0.085), np.full(10, 0.015)]
    for i in range(n):
        a, b = ("".join(rng.choice(letters, rng.integers(12, 40), p=q)) for q in (p, p[::-1]))
        yield {"pair": f"p{i}", "component": f"c{i // 2}", "fold": i // 2 % 3, "a": a, "b": b, "known": True,
               "primary": i % 4 != 0, "n_tokens": [len(a), len(b)]}


def make(train="lora", tie=False, **kw):
    config = ps.PairConfig(train=train, rank=4, max_tokens=300, max_text_tokens=30, **kw)
    if train == "lora":
        wrapped = tiny()
    else:
        import transformers

        base = tiny().model.config
        base.tie_word_embeddings = tie
        torch.manual_seed(5)
        wrapped = wrap_hf_causal_lm(transformers.Qwen3ForCausalLM(base), lora_r=0, dtype=torch.float32, device="cpu",
                                    load_tokenizer=False)
    model = ps.PairModel(wrapped, config)
    texts = ps.encode_pairs(make_pairs(), Tokenizer(), 96, config.max_text_tokens)
    return model, texts


def trl_dpo(pi, ref, beta):
    """The sigmoid loss as trl.DPOTrainer writes it, on summed log-probabilities [pairs, (chosen, rejected)]."""
    logratios = (pi[:, 0] - pi[:, 1]) - (ref[:, 0] - ref[:, 1])
    return -torch.nn.functional.logsigmoid(beta * logratios)


def test_the_loss_is_dpo_with_a_boundary_for_single_texts():
    rng = np.random.default_rng(0)
    pi, ref = torch.from_numpy(rng.normal(-80, 9, (6, 2))), rng.normal(-80, 9, 12)
    tokens, units = np.arange(20, 32), np.arange(12).reshape(6, 2)
    table = torch.from_numpy(ref.reshape(6, 2))
    got = ps.dpo_loss(tokens, ref, 0, 0.1, 0.0, "sum")(pi, units)
    assert torch.allclose(got, trl_dpo(pi, table, 0.1))
    flipped = ps.dpo_loss(tokens, ref, 1, 0.1, 0.0, "sum")(pi, units)
    assert torch.allclose(flipped, trl_dpo(pi.flip(1), table.flip(1), 0.1))
    m = (pi - table) / torch.from_numpy(tokens[units])
    got = ps.dpo_loss(tokens, ref, 0, 20.0, 0.7, "mean")(pi, units)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(20 * m, torch.tensor([[1.0, 0.0]] * 6).double(),
                                                               reduction="none")
    assert torch.allclose(got, -torch.nn.functional.logsigmoid(20 * (m[:, 0] - m[:, 1])) + 0.7 * bce.mean(1))


@pytest.mark.parametrize("train, tie", (("lora", False), ("full", False), ("full", True)))
def test_packed_gradients_match_plain_fp32(monkeypatch, train, tie):
    model, texts = make(train, tie)
    run = ps.PairRun(model, texts, 0)
    pairs = np.arange(16)
    units = ps.both_texts(pairs)
    ref = np.full(len(texts.tokens), np.nan)
    model.reset(0)
    ref[units.reshape(-1)] = model.read(texts.rows, units.reshape(-1)) - np.random.default_rng(1).normal(0, 2, 32)
    # The packed pass of a preference loss against the trl formula, by autograd on the model's own forward.
    loss = ps.dpo_loss(texts.tokens, ref, 1, 0.1, 0.0, "sum")
    with ps._RandomAdapters(model.wrapped.model):
        model.use(model.modes()[0])
        scores, grad = model.packed(texts.rows, units, loss)
        model.use("plain")
        rows = []
        for i in units.reshape(-1):
            ids = torch.tensor([[96, *texts.rows.target(i)]])
            lp = model.wrapped.model(ids).logits[0, :-1].log_softmax(-1)
            rows.append(lp.gather(1, ids[0, 1:, None]).sum())
        plain = torch.stack(rows).view(-1, 2)
        want = trl_dpo(plain.flip(1), torch.from_numpy(ref[units]).float().flip(1), 0.1).mean()
        want = torch.cat([g.reshape(-1) for g in torch.autograd.grad(want, model.weights)])
    assert torch.allclose(scores, plain.detach().view(-1), atol=2e-3)
    assert (grad - want).norm() < 1e-3 * want.norm()
    # The gate agrees for every arm, and refuses a pass with wrong positions.
    for arm, u, value in (("ce", units[:, :1], ps.ce_loss(texts.tokens)), ("dpo", units, loss),
                          ("classifier", units.reshape(-1, 1), ps.classifier_loss)):
        run._gate(arm, u, value)
        tried = run.gates[arm]["tried"][model.modes()[0]]
        assert run.gates[arm]["mode"] == model.modes()[0] and tried["grad_error"] < 1e-3 and tried["leak"] == 0.0
    real = ps.collate

    def shifted(*args):
        batch = real(*args)
        batch.positions.add_((batch.positions > 3).long() * 40)
        return batch

    monkeypatch.setattr(ps, "collate", shifted)
    with pytest.raises(RuntimeError, match="gradient check"):
        model.gate(texts.rows, units[:, :1], ps.ce_loss(texts.tokens))


def test_the_reference_is_read_once(monkeypatch):
    model, texts = make(epochs=2)
    run, pairs = ps.PairRun(model, texts, 0), np.arange(12)
    states = run.ce(pairs, 1e-3, 1)[0]
    refs = run.references(states, pairs, 20.0)
    reads = []
    real = model.read
    monkeypatch.setattr(model, "read", lambda *a: (reads.append(1), real(*a))[1])
    after, _ = run.dpo(states, refs, pairs, 1e-3, 20.0, 2)
    assert not reads
    assert any(not torch.equal(a, b) for a, b in zip(after[0], states[0], strict=True))
    # At the start the policy is its reference, so the loss is that of a margin of 0.
    model.load(states[1])
    units = ps.both_texts(pairs[:4])
    loss = run._dpo_loss(refs, 1, 20.0)(model.scores(texts.rows, units.reshape(-1)).view(4, 2), units)
    assert torch.allclose(loss, torch.full((4,), 2 * np.log(2.0)).float(), atol=1e-3)


def test_the_search_goes_on_past_an_end_that_wins():
    search, seen = ps.Search(), []

    def attempt(lr):
        seen.append(lr)
        top = -abs(np.log10(lr) + 1)
        return [(0.9, top - 1), (0.9, top), (0.8, top + 9)]  # The AUC decides, and the separation between equal ones.

    best = search.run("lr", (1e-4, 1e-3, 1e-2), attempt, arm="ce")
    assert seen == pytest.approx([1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    assert best["lr"] == pytest.approx(0.1) and best["epochs"] == 2 and len(search.table) == 5
    for train in ("lora", "full"):
        lrs = ps.PairConfig(train=train).lrs
        assert len(lrs) >= 5 and max(lrs) / min(lrs) >= 30


def test_figures_and_splits():
    rng = np.random.default_rng(0)
    s, y = rng.integers(0, 6, 40).astype(float), rng.random(40) < 0.4
    want = np.mean([(a > b) + 0.5 * (a == b) for a in s[y] for b in s[~y]])
    assert ps.auc(s, y) == pytest.approx(want)
    n = np.r_[rng.integers(50, 100, 80), rng.integers(80, 160, 80)]
    is_a = np.arange(160) < 80
    assert ps.auc(ps.length_baseline(n, is_a, n), is_a) > 0.85
    texts = ps.encode_pairs(make_pairs(), Tokenizer(), 96, 30)
    assert texts.tokens.max() == 30 < texts.full_tokens.max()
    train, held = ps.split_components(texts, np.arange(20), 0.25, 0)
    names = [{texts.records[p]["component"] for p in part} for part in (train, held)]
    assert len(train) + len(held) == 20 and len(held) and not names[0] & names[1]
    broken = list(make_pairs())
    broken[1]["fold"] = 9
    with pytest.raises(ValueError, match="component"):
        ps.encode_pairs(broken, Tokenizer(), 96, 30)


@pytest.mark.parametrize("train", ("lora", "full"))
def test_run_combine_and_score(tmp_path, monkeypatch, capsys, train):
    import transformers

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_a, **_k: Tokenizer())
    transformers.AutoModelForCausalLM.from_config(tiny().model.config).save_pretrained(tmp_path / "base")
    records = list(make_pairs())
    (tmp_path / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    out = tmp_path / "out"
    command = ["run", "--model", str(tmp_path / "base"), "--pairs", str(tmp_path / "pairs.jsonl"), "--out", str(out),
               "--train", train, "--rank", "4", "--max-tokens", "200", "--max-text-tokens", "30", "--epochs", "2",
               "--lrs", "0.003,0.01", "--betas", "20"]
    for seed in ("0", "1"):
        assert cli([*command, "--seeds", seed]) == 0
    lines = [json.loads(x) for x in (out / "fold_1_seed_0.scores.jsonl").read_text().splitlines()]
    assert {x["pair"] for x in lines} == {r["pair"] for r in records if r["fold"] == 1} and len(lines) == 24
    x = lines[0]
    assert {"known", "primary", "n_tokens", "component", "ce_a", "ce_b", "classifier", "length"} <= x.keys()
    assert "a" not in x and x["tokens_read"] <= 30
    assert x["dpo"] == pytest.approx(x["ce"] + x["residual_a"] - x["residual_b"])
    report = json.loads((out / "fold_1_seed_0.json").read_text())
    assert set(report["search"]["picks"]) == set(report["gates"]) == set(report["timing"]) == set(ps.ARMS)
    capsys.readouterr()
    assert cli(command) == 0 and json.loads(capsys.readouterr().out)["done"] == []  # Finished folds stay.
    with pytest.raises(ValueError, match="other settings"):
        cli([*command, "--anchor", "2"])
    assert cli(["combine", "--out", str(out), "--draws", "20"]) == 0
    got = json.loads((out / "summary.json").read_text())
    assert got["ensemble"]["texts"] == 72 and got["ensemble_primary"]["texts"] == 54
    assert set(got["by_seed"]) == {"0", "1"}
    assert min(got["ensemble"][k]["auc"] for k in ps.ARMS) > 0.75 > got["ensemble"]["length"]["auc"]
    # Kept weights give a single text the score that the run gave it.
    assert cli([*command, "--folds", "1", "--save", "--out", str(tmp_path / "kept")]) == 0
    (tmp_path / "texts.jsonl").write_text(json.dumps({"id": 7, "text": records[2]["a"]}) + "\n")
    assert cli(["score", "--run", str(tmp_path / "kept" / "fold_1_seed_0"), "--texts", str(tmp_path / "texts.jsonl"),
                "--out", str(tmp_path / "scores.jsonl")]) == 0
    one = json.loads((tmp_path / "scores.jsonl").read_text())
    same = next(x for x in lines if x["pair"] == records[2]["pair"] and x["side"] == "a")
    assert one["id"] == 7
    for k in ("ce", "dpo", "dpo_logit", "classifier"):
        assert one[k] == pytest.approx(same[k], abs=1e-3)
