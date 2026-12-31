"""Pair specialists: the losses and their gradients against plain fp32, the search, and the command from end to end."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from test_author_writer import Words, cpu_attention, tiny  # noqa: E402, F401

from myron.hf import wrap_hf_causal_lm  # noqa: E402
from myron.recipes import pair_specialist as ps  # noqa: E402
from myron.recipes import pair_specialist_cli  # noqa: E402
from myron.recipes.pair_specialist_cli import main as cli  # noqa: E402


class Tokenizer(Words):
    bos_token_id, eos_token_id = None, 96


START = ps.start_tokens(Tokenizer())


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
    config = ps.PairConfig(train=train, rank=4, max_text_tokens=30, **{"max_tokens": 300, **kw})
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
    texts = ps.encode_pairs(make_pairs(), Tokenizer(), START, config.max_text_tokens)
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
            ids = torch.tensor([[96, 10, *texts.rows.target(i)]])
            lp = model.wrapped.model(ids).logits[0, 1:-1].log_softmax(-1)
            rows.append(lp.gather(1, ids[0, 2:, None]).sum())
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
    with pytest.raises(ps.GateRefused):
        model.gate(texts.rows, units[:, :1], ps.ce_loss(texts.tokens))


def test_the_reference_is_read_once(monkeypatch):
    model, texts = make(epochs=2)
    run, pairs = ps.PairRun(model, texts, 0), np.arange(12)
    states = run.ce(pairs, 1e-3, 1)
    refs = run.references(states, pairs, 20.0)
    reads = []
    real = model.read
    monkeypatch.setattr(model, "read", lambda *a: (reads.append(1), real(*a))[1])
    after = run.dpo(states, refs, pairs, 1e-3, 20.0, 2)
    assert not reads
    assert any(not torch.equal(a, b) for a, b in zip(after[0], states[0], strict=True))
    # At the start the policy is its reference, so the loss is that of a margin of 0.
    model.load(states[1])
    units = ps.both_texts(pairs[:4])
    loss = run._dpo_loss(refs, 1, 20.0)(model.scores(texts.rows, units.reshape(-1)).view(4, 2), units)
    assert torch.allclose(loss, torch.full((4,), 2 * np.log(2.0)).float(), atol=1e-3)


@pytest.mark.parametrize("arm", ps.ARMS)
def test_a_paused_run_ends_where_an_unbroken_one_does(arm):
    model, texts = make(epochs=3)
    run, pairs = ps.PairRun(model, texts, 0), np.arange(16)
    read = ps.both_texts(np.arange(16, 24)).reshape(-1)
    states = run.ce(pairs, 1e-3, 1)
    sides = {"ce": lambda: run._ce_sides(pairs), "classifier": lambda: run._classifier_sides(pairs),
             "dpo": lambda: run._dpo_sides(states, run.references(states, np.arange(24), 20.0), pairs, 20.0)}[arm]()
    want = [run._train(arm, sides[:1], 3e-3, stop)[0] for stop in (1, 2, 3)]
    trials = [run._trial(arm, sides[:1], lr, read, lambda x: x) for lr in (3e-3, 1e-3)]
    first = [next(t)[0] for t in trials]  # The other run trains between the two parts.
    curve = next(trials[0])
    assert not np.array_equal(*first) and len(curve) == 3
    assert all(torch.equal(a, b) for a, b in zip(model.state(), want[2], strict=True))
    if arm == "ce":  # And the curve holds what stopping after each epoch gives.
        for state, scores in zip(want, curve, strict=True):
            model.load(state)
            assert np.array_equal(sides[0].read(read), scores)


def test_the_search_halves_and_goes_on_past_an_end_that_wins():
    is_a, log = np.arange(8) % 2 == 0, []

    def trials(top, early=lambda lr: 0.0):
        """The best rate is `top`, and the first part of the steps sees it moved by `early`."""
        def start(lr):
            def scores(gain):
                return np.where(is_a, gain, 0.0) + np.arange(8) * 1e-3
            log.append(("first", round(np.log10(lr), 6)))
            yield [scores(9 - abs(np.log10(lr) - top) + early(lr))]
            log.append(("rest", round(np.log10(lr), 6)))
            yield [scores(4 - abs(np.log10(lr) - top)), scores(9 - abs(np.log10(lr) - top)), scores(1)]
        return start

    grid = (1e-6, 1e-5, 1e-4, 1e-3)
    best = ps.Search(is_a).run("lr", grid, trials(-5), arm="ce")
    assert best["lr"] == 1e-5 and best["epochs"] == 2 and not best["at_an_end"]
    assert [x for x in log if x[0] == "rest"] == [("rest", -5), ("rest", -6)] and len(log) == 6
    # An end that wins the first part is passed at once, up to twice.
    log.clear()
    search = ps.Search(is_a)
    best = search.run("lr", grid, trials(-1), arm="ce")
    assert best["lr"] == pytest.approx(0.1) and best["at_an_end"]
    assert [x for x in log if x[0] == "rest"] == [("rest", -1), ("rest", -2)] and len(search.table) == 6
    assert search.kept["ce"][0] == (best["auc"], best["separation"])
    # One that wins only at the end is passed as well.
    log.clear()
    best = ps.Search(is_a).run("lr", grid, trials(-2, lambda lr: -3.0 * (lr > 5e-4)), arm="ce", keep=4, further=2)
    assert best["lr"] == pytest.approx(1e-2) and not best["at_an_end"] and log[-1] == ("rest", -1)
    # Nothing runs on that is not above what is given.
    assert ps.Search(is_a).run("lr", grid, trials(-5), further=0, above=(1.0, 1e9), arm="ce") is None
    for train in ("lora", "full"):
        lrs = ps.PairConfig(train=train).lrs
        assert len(lrs) >= 5 and max(lrs) / min(lrs) >= 30


def test_a_rate_that_diverges_loses_only_itself(monkeypatch):
    is_a, table = np.arange(8) % 2 == 0, {}

    def trials(first, rest):
        def start(lr):
            for bad, gain in ((first, 5 + np.log10(lr)), (rest, 9 - np.log10(lr))):
                if lr in bad:
                    raise FloatingPointError("not finite")
                yield [np.where(is_a, gain, 0.0) + np.arange(8) * 1e-3]
        return start

    def run(first, rest, **kw):
        search = ps.Search(is_a)
        best = search.run("lr", (1e-6, 1e-5, 1e-4, 1e-3), trials(first, rest), arm="ce", **kw)
        table["diverged"] = {r["lr"] for r in search.table if r.get("diverged")}
        return best and best["lr"]

    assert run((1e-3,), ()) == 1e-5 and table["diverged"] == {1e-3}  # And nothing beyond it is tried.
    assert run((), (1e-3, 1e-2, 1e-1), further=0) == 1e-4
    assert run((), (1e-3, 1e-4), further=0) == 1e-5 and table["diverged"] == {1e-3, 1e-4}  # Both that were kept.
    assert run((1e-6, 1e-5, 1e-4, 1e-3), ()) is None

    model, texts = make(epochs=1, arms=("ce", "classifier"), lrs=(1e-3, 1e-2))
    real = ps.PairModel.fit

    def fit(self, *a, lr, pooled=False, **kw):
        if lr > 5e-3 or not pooled:
            raise FloatingPointError(f"the loss is not finite at a rate of {lr}")
        return real(self, *a, lr=lr, pooled=pooled, **kw)

    monkeypatch.setattr(ps.PairModel, "fit", fit)
    got = ps.PairRun(model, texts, 0).choose(np.arange(24))
    assert got["picks"].keys() == {"classifier"} and got["picks"]["classifier"]["lr"] == 1e-3
    assert "finite" in got["refused"]["ce"]


def test_a_first_part_that_is_all_of_the_steps():
    model, texts = make(epochs=1, max_tokens=8192, arms=("ce",), lrs=(1e-3, 3e-3))
    got = ps.PairRun(model, texts, 0).choose(np.arange(24))
    assert got["picks"]["ce"]["epochs"] == 1 and sum("auc" in r for r in got["table"]) == 2


def test_epochs_and_seeds_put_other_texts_together(monkeypatch):
    model, texts = make(epochs=2)
    units, plans, real = ps.both_texts(np.arange(36)), [], ps.plan_packs
    monkeypatch.setattr(ps, "plan_packs", lambda *a: plans.append(real(*a)) or plans[-1])
    for seed in (0, 1, 2):
        model.reset(seed)
        model.fit(texts.rows, units, ps.dpo_loss(texts.tokens, np.zeros(72), 0, 1.0, 1.0, "mean"), lr=1e-4, epochs=2,
                  seed=seed, stop=1)
    names = [{tuple(sorted(p.tolist())) for p in plan.packs} for plan in plans]
    assert len(plans) == 6 and all(a != b for i, a in enumerate(names) for b in names[:i])


def test_units_that_rounding_turns_are_left_out_only_after_all_were_tried():
    model, texts = make()
    model.reset(0)
    units, loss = ps.both_texts(np.arange(8))[:, :1], ps.ce_loss(texts.tokens)
    assert model.gate(texts.rows, units, loss)["unsteady_units"] == 0
    # A limit below what fp32 itself can keep: every mode fails on all, and noise of bf16 size is far above it.
    model.limits = ps.GateLimits(grad_error=1e-9)
    with pytest.raises(ps.GateRefused) as refusal:
        model.gate(texts.rows, units, loss)
    got = refusal.value.args[0]
    assert got["mode"] is None and got["units"] == 0 and got["unsteady_units"] == 8 and got["tried"]
    # Between the units' own noise levels some stay, with a reference of their own.
    with ps._RandomAdapters(model.wrapped.model):
        moves = []
        for u in range(8):
            base = model.reference(texts.rows, units[u : u + 1], loss)[1]
            with ps._rounding_noise(model.wrapped.trunk, torch.bfloat16, 0):
                moves.append(ps._agreement(model.reference(texts.rows, units[u : u + 1], loss)[1], base)[1])
        model.limits = ps.GateLimits(grad_error=float(np.median(moves)))
        steady, grad = model._steady(texts.rows, units, loss, False, seeds=1)
        assert 0 < steady.sum() < 8 and steady.tolist() == [m <= np.median(moves) for m in moves]
        want = model.reference(texts.rows, units[steady], loss)[1]
    assert (grad - want).norm() < 1e-4 * want.norm()


def test_a_text_left_out_of_the_gradient_still_has_to_score_right(monkeypatch):
    model, texts = make()
    model.reset(0)
    units, loss = ps.both_texts(np.arange(8))[:, :1], ps.ce_loss(texts.tokens)
    out = [2]

    def steady(rows, units, loss, pooled):
        keep = ~np.isin(np.arange(len(units)), out)
        return keep, model.reference(rows, units[keep], loss, pooled)[1]

    monkeypatch.setattr(model, "_steady", steady)
    real, victim = ps.collate, int(units[2, 0])

    def planted(defect):
        def collate(rows, items, *a):
            batch, at = real(rows, items, *a), 0
            for i, _ in items:
                n = int(ps.packed_tokens(rows, np.array([i]))[0])
                if i == victim:
                    defect(batch, slice(at + 2, at + n))
                at += n
            return batch
        monkeypatch.setattr(ps, "collate", collate)

    def ids(batch, span):
        batch.input_ids[0, span] = (batch.input_ids[0, span] + 7) % 97

    def gradient_only(batch, span):
        batch.positions[0, span] += 1

    planted(ids)
    with pytest.raises(ps.GateRefused) as refusal:
        model.gate(texts.rows, units, loss)
    assert refusal.value.args[0]["tried_with_steady_gradient"]["fused"]["max_error"] > 0.03
    # What the scores do not show is out with it, so few may be out.
    planted(gradient_only)
    model.limits = ps.GateLimits(mean_nats=1.0, max_nats=1.0, grad_error=1e-3)
    got = model.gate(texts.rows, units, loss)
    assert got["units"] == 7 and got["unsteady_units"] == 1
    assert got["tried"]["fused"]["grad_error"] > 1e-3 > got["tried_with_steady_gradient"]["fused"]["grad_error"]
    out[:] = [2, 3, 4]
    with pytest.raises(ps.GateRefused):
        model.gate(texts.rows, units, loss)


def test_calibration_recovers_a_logit():
    rng = np.random.default_rng(0)
    s = rng.normal(0, 0.02, 20000)
    slope, shift = ps.calibrate(s, rng.random(20000) < 1 / (1 + np.exp(-(90 * s + 0.4))))
    assert slope == pytest.approx(90, rel=0.05) and shift == pytest.approx(0.4, abs=0.05)


def test_a_refused_arm_does_not_stop_the_others(monkeypatch):
    model, texts = make(epochs=1, lrs=(1e-2,), betas=(20.0,))
    real = model.gate

    def gate(rows, units, loss, pooled=False):
        if units.shape[1] == 2:
            raise ps.GateRefused({"mode": None})
        return real(rows, units, loss, pooled)

    monkeypatch.setattr(model, "gate", gate)
    run, pairs = ps.PairRun(model, texts, 0), np.arange(24)
    got = run.choose(pairs)
    assert set(got["picks"]) == set(got["calibration"]) == {"ce", "classifier"}
    assert got["refused"] == {"dpo": {"mode": None}}
    states = ps.PairRun(model, texts, 1, run.gates).train(pairs, got["picks"])
    modes = {arm: gate["mode"] for arm, gate in run.gates.items()}
    got = ps.score_texts(model, texts.rows, np.arange(4), states, modes)
    assert set(got) == {"ce_a", "ce_b", "ce", "classifier"}


def test_every_arm_is_scored_in_the_mode_its_gate_took():
    model, texts = make(epochs=1, lrs=(1e-3,), betas=(20.0,))
    pairs, read = np.arange(24), np.arange(48, 72)
    gates = {"ce": {"mode": "plain"}, "dpo": {"mode": "fp32_sums"}, "classifier": {"mode": "fused"}}
    run = ps.PairRun(model, texts, 0, gates)
    picks = {arm: {"lr": 1e-3, "epochs": 1, "beta": 20.0} for arm in ps.ARMS}
    states = run.train(pairs, picks)
    seen, real = [], model.read
    model.read = lambda rows, t, pooled=False: (seen.append((model.mode, pooled)), real(rows, t, pooled))[1]
    got = ps.score_texts(model, texts.rows, read, states, {arm: g["mode"] for arm, g in gates.items()}, 20.0)
    # The dpo arm's reference is the ce models as dpo trained against them.
    assert seen == [("plain", False)] * 2 + [("fp32_sums", False)] * 4 + [("fused", True)]
    for name, mode in (("ce_a", "plain"), ("ce_b", "plain")):
        model.use(mode)
        model.load(states[name])
        assert np.array_equal(got[name], real(texts.rows, read) / texts.tokens[read])
    assert np.allclose(got["dpo"], got["ce"] + got["residual_a"] - got["residual_b"], atol=1e-5)


def test_a_smaller_share_is_part_of_a_larger_one():
    texts = ps.encode_pairs(make_pairs(), Tokenizer(), START, 30)
    pairs = np.arange(24)
    parts = [set(ps.take_share(texts, pairs, s).tolist()) for s in (0.25, 0.5, 1.0)]
    assert parts[0] < parts[1] < parts[2] == set(range(24)) and [len(p) for p in parts] == [6, 12, 24]


GRID_WORKER = """
import json, os, sys
from pathlib import Path
from myron.recipes import pair_specialist_cli as c
c._base_identity = lambda model: json.loads(os.environ["IDENTITY"])
a = c._parser().parse_args(sys.argv[1:])
fold, seed, search = a.folds[0], a.seeds[0], a.out / f"fold_{a.folds[0]}_search.json"
open(a.out / "cards", "a").write(os.environ["CUDA_VISIBLE_DEVICES"])
s = {"settings": c._settings(a, a.model, a.pairs, a.arms, a.share)}
assert search.exists() or not (a.out / f"{fold}_searching").exists()
(a.out / f"{fold}_searching").touch()
if fold == os.environ.get("FAILS") and not (a.out / "again").exists():
    (a.out / "again").touch(); (a.out / f"{fold}_searching").unlink(); sys.exit(3)
gates = {"ce": {"mode": "fused", "units": 30, "unsteady_units": 2 if fold == "2" else 0}}
if not search.exists():
    c._write(search, json.dumps({**s, "refused": {"dpo": 1} if fold == "2" else {}, "gates": gates}))
rows = [{"pair": f"{fold}-{i}", "component": i, "fold": fold, "side": side, "seed": int(seed),
         "ce": float(side == "a") + len(a.arms), "length": 0.0} for i in range(4) for side in "ab"]
c._write(a.out / f"fold_{fold}_seed_{seed}.scores.jsonl", "".join(json.dumps(r) + "\\n" for r in rows))
c._write(a.out / f"fold_{fold}_seed_{seed}.json", json.dumps(s))
"""


@pytest.fixture
def grid(tmp_path, monkeypatch, capsys):
    """'grid' on two cards, with a stand-in for 'run' that writes scores. `begun` lists the jobs it started."""
    (tmp_path / "worker.py").write_text(GRID_WORKER)
    real, begun = pair_specialist_cli.subprocess.Popen, []
    identity = {"start": [96, 10], "weights_sha256": "1"}

    def popen(command, **kw):
        begun.append([command[command.index(k) + 1] for k in ("--pairs", "--model", "--arms", "--folds", "--seeds")])
        kw["env"]["IDENTITY"] = json.dumps(identity)
        return real([command[0], str(tmp_path / "worker.py"), *command[4:]], **kw)

    monkeypatch.setattr(pair_specialist_cli.subprocess, "Popen", popen)
    monkeypatch.setattr(pair_specialist_cli, "_base_identity", lambda model: dict(identity), raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    files = [tmp_path / f"{name}.jsonl" for name in ("one", "two")]
    for f in files:
        f.write_text("".join(json.dumps(r) + "\n" for r in make_pairs()))
    out = tmp_path / "grid"

    def run(*blocks, seeds="17", **options):
        command = ["grid", "--seeds", seeds, "--out", str(out), "--max-text-tokens", "288"]
        for pairs, *rest in blocks:
            command += ["--block", ",".join(str(files[i]) for i in pairs), *rest]
        for k, v in options.items():
            command += [f"--{k.replace('_', '-')}", *([] if v is True else [v])]
        begun.clear()
        capsys.readouterr()
        assert cli(command) == 0
        printed = capsys.readouterr()
        run.said = printed.err
        return json.loads(printed.out[printed.out.index("{\n"):])

    run.begun, run.out, run.identity, run.said = begun, out, identity, ""
    run.report = lambda: json.loads((out / "grid.json").read_text())
    return run


def test_the_grid_runs_blocks_in_order_on_free_cards_and_only_what_is_left(grid, monkeypatch):
    monkeypatch.setenv("FAILS", "1")
    seen, real = [], pair_specialist_cli.subprocess.Popen
    monkeypatch.setattr(pair_specialist_cli.subprocess, "Popen", lambda *a, **kw: (
        seen.append(set(grid.report()["cells"]) if (grid.out / "grid.json").exists() else set()), real(*a, **kw))[1])
    blocks = [(0,), "x/small", "ce,dpo", "1"], [(0, 1), "x/large", "ce", "1,0.5"]
    jobs = grid(*blocks, seeds="17,29", dry_run=True)
    cells = [c[c.index("--out") + 1] for c in jobs["commands"]]
    assert len(set(cells)) == 5 and cells == [c for c in dict.fromkeys(cells) for _ in range(6)]  # Cell by cell.
    assert jobs["jobs"] == 5 * 6 and all("288" in c for c in jobs["commands"])
    with pytest.raises(RuntimeError, match="10 of 30"):
        grid(*blocks, seeds="17,29")
    begun = grid.begun
    assert begun[0][1:] == ["x/small", "ce,dpo", "0", "17"] and {b[1] for b in begun[-6:]} == {"x/large"}
    grid(*blocks, seeds="17,29")
    assert len(begun) == 10 and {b[3] for b in begun} == {"1"}
    assert any("one/small/share_1/ce+dpo" in s and len(s) < 5 for s in seen)  # There before the others ended.
    assert {c for f in grid.out.glob("*/*/*/*/cards") for c in f.read_text()} == {"2", "3"}
    report = grid.report()
    assert set(report["cells"]) == {"one/small/share_1/ce+dpo", *(
        f"{d}/large/share_{s}/ce" for d in ("one", "two") for s in ("1", "0.5"))}
    assert len(report["refused"]) == 5 and report["cells"]["two/large/share_1/ce"]["ce"]["auc"] == 1.0
    # What a gate left out of its gradient is in the summary of the grid too.
    assert len(report["unsteady_units"]) == 5
    assert all(got == {"ce": "2 of 32"} for got in report["unsteady_units"].values())
    rows = [json.loads(x) for x in (grid.out / "one" / "out_of_fold.jsonl").read_text().splitlines()]
    assert len(rows) == 24 and rows[0]["small/1/ce+dpo/ce"] == 3.0 and "large/0.5/ce/length" in rows[0]
    with pytest.raises(ValueError, match="other settings"):
        grid(*blocks, seeds="17,29", anchor="2")


def test_blocks_that_differ_in_their_arms_keep_their_own_columns(grid):
    grid([(0,), "x/m", "ce", "1"], [(0,), "x/m", "ce,classifier", "1"])
    row = json.loads((grid.out / "one" / "out_of_fold.jsonl").read_text().splitlines()[0])
    assert row["m/1/ce/ce"] == 2.0 and row["m/1/ce+classifier/ce"] == 3.0


@pytest.mark.parametrize("change", ({"start": [96]}, {"weights_sha256": "2"}))
def test_a_cell_from_another_base_model_does_not_count_as_finished(grid, change):
    block = [(0,), "x/m", "ce", "1"]
    grid(block)
    assert grid(block)["jobs"] == 0
    grid.identity.update(change)
    with pytest.raises(ValueError, match="other settings"):
        grid(block)


def test_a_cell_that_cannot_be_combined_does_not_stop_the_others(grid):
    grid([(0,), "x/m", "ce", "1"])
    with pytest.raises(RuntimeError, match="1 cells? .*one/m/share_1/ce.*same seeds"):
        grid([(0,), "x/m", "ce", "1"], [(1,), "x/other", "ce", "1"], seeds="17,29", folds="0")
    assert len(list((grid.out / "two").glob("other/share_1/ce/fold_0_seed_*.scores.jsonl"))) == 2
    assert "two/other/share_1/ce" in grid.report()["cells"]
    # And so with a cell whose jobs were all done before.
    with pytest.raises(RuntimeError, match="same seeds"):
        grid([(0,), "x/m", "ce", "1"], [(1,), "x/third", "ce", "1"], seeds="17,29", folds="0")
    assert "two/third/share_1/ce" in grid.report()["cells"]


def test_figures_and_splits():
    rng = np.random.default_rng(0)
    s, y = rng.integers(0, 6, 40).astype(float), rng.random(40) < 0.4
    want = np.mean([(a > b) + 0.5 * (a == b) for a in s[y] for b in s[~y]])
    assert ps.auc(s, y) == pytest.approx(want)
    n = np.r_[rng.integers(50, 100, 80), rng.integers(80, 160, 80)]
    is_a = np.arange(160) < 80
    assert ps.auc(ps.length_baseline(n, is_a, n), is_a) > 0.85
    texts = ps.encode_pairs(make_pairs(), Tokenizer(), START, 30)
    assert texts.tokens.max() == 30 < texts.full_tokens.max()
    train, held = ps.split_components(texts, np.arange(20), 0.25, 0)
    names = [{texts.records[p]["component"] for p in part} for part in (train, held)]
    assert len(train) + len(held) == 20 and len(held) and not names[0] & names[1]
    broken = list(make_pairs())
    broken[1]["fold"] = 9
    with pytest.raises(ValueError, match="component"):
        ps.encode_pairs(broken, Tokenizer(), START, 30)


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
               "--lrs", "0.003,0.01", "--betas", "20,40"]
    assert cli([*command, "--seeds", "0,1"]) == 0
    lines = [json.loads(x) for x in (out / "fold_1_seed_0.scores.jsonl").read_text().splitlines()]
    assert {x["pair"] for x in lines} == {r["pair"] for r in records if r["fold"] == 1} and len(lines) == 24
    x = lines[0]
    assert {"known", "primary", "n_tokens", "component", "ce_a", "ce_b", "classifier", "length"} <= x.keys()
    assert "a" not in x and x["tokens_read"] <= 30
    assert all(0 <= x[f"p_{arm}"] <= 1 for arm in ps.ARMS)
    assert x["dpo"] == pytest.approx(x["ce"] + x["residual_a"] - x["residual_b"])
    report = json.loads((out / "fold_1_seed_0.json").read_text())
    search = json.loads((out / "fold_1_search.json").read_text())
    assert search["picks"] == report["picks"] == json.loads((out / "fold_1_seed_1.json").read_text())["picks"]
    for arm in ps.ARMS:
        rates = [r for r in search["table"] if r["arm"] == arm and r.get("beta") != 20]
        assert len(rates) >= 2 and any("curve" in r for r in rates)
    assert set(search["picks"]) == set(report["gates"]) == set(report["timing"]) == set(ps.ARMS)
    capsys.readouterr()
    assert cli(command) == 0 and json.loads(capsys.readouterr().out) == {"done": []}  # Finished folds stay.
    # Weights that were not kept then are not there now, and the command says so.
    assert cli([*command, "--save"]) == 0
    assert json.loads(capsys.readouterr().out) == {"done": [], "finished_without_weights": [
        f"fold_{f}_seed_0" for f in range(3)]}
    with pytest.raises(ValueError, match="other settings"):
        cli([*command, "--anchor", "2"])
    assert cli(["combine", "--out", str(out), "--draws", "20"]) == 0
    got = json.loads((out / "summary.json").read_text())
    assert got["ensemble"]["texts"] == 72 and got["ensemble_primary"]["texts"] == 54
    assert set(got["by_seed"]) == {"0", "1"}
    assert min(got["ensemble"][k]["auc"] for k in ps.ARMS) > 0.75 > got["ensemble"]["length"]["auc"]
    with pytest.raises(ValueError, match="other settings"):
        cli([*command, "--share", "0.5"])
    assert all(got["ensemble"][k]["log_loss"] < 0.65 and got["ensemble"][k]["accuracy"] > 0.65 for k in ps.ARMS)
    # Kept weights give a single text the score that the run gave it, in the mode the gate took. A forward pass with an
    # FP8 backward is the one without, so a machine that lacks FP8 scores as the run did.
    assert cli([*command, "--folds", "1", "--save", "--out", str(tmp_path / "kept")]) == 0
    capsys.readouterr()
    assert cli([*command, "--folds", "1", "--save", "--out", str(tmp_path / "kept")]) == 0
    assert "finished_without_weights" not in json.loads(capsys.readouterr().out)
    settings = tmp_path / "kept" / "fold_1_seed_0" / "pair_specialist.json"
    kept = json.loads(settings.read_text())
    assert kept["modes"] == {arm: gate["mode"] for arm, gate in report["gates"].items()}
    if train == "lora":
        settings.write_text(json.dumps(kept | {"modes": {"ce": "plain", "dpo": "fp8_sums", "classifier": "fp8"}}))
    read, modes = ps.PairModel.read, []
    monkeypatch.setattr(ps.PairModel, "read", lambda self, *a, **k: (modes.append(self.mode), read(self, *a, **k))[1])
    (tmp_path / "texts.jsonl").write_text(json.dumps({"id": 7, "text": records[2]["a"]}) + "\n")
    assert cli(["score", "--run", str(tmp_path / "kept" / "fold_1_seed_0"), "--texts", str(tmp_path / "texts.jsonl"),
                "--out", str(tmp_path / "scores.jsonl")]) == 0
    one = json.loads((tmp_path / "scores.jsonl").read_text())
    same = next(x for x in lines if x["pair"] == records[2]["pair"] and x["side"] == "a")
    assert one["id"] == 7
    assert modes == (["plain"] * 2 + ["fp32_sums"] * 4 + ["fused"] if train == "lora" else ["plain"] * 5)
    for k in ("ce", "dpo", "dpo_logit", "classifier"):
        assert one[k] == pytest.approx(same[k], abs=1e-3)
    # Other weights at the same place are another model.
    config = tiny().model.config
    torch.manual_seed(11)
    transformers.AutoModelForCausalLM.from_config(config).save_pretrained(tmp_path / "base")
    pair_specialist_cli._base_identity.cache_clear()  # Every command has its own.
    with pytest.raises(ValueError, match="other settings"):
        cli(command)
