import gzip
import json
import os
import socket
import threading
import types

import pytest
import torch
import torch.multiprocessing as mp
from torch import nn

from myron.adapters.lora import LoRALinear
from myron.adapters.subspace import (
    attach_subspace_guard,
    collect_input_covariances,
    general_text_chunks,
    lora_modules,
    principal_projectors,
    project_lora_a_,
    random_projectors,
    read_general_text,
)


class _Block(nn.Module):
    def __init__(self, d: int = 32, h: int = 48) -> None:
        super().__init__()
        self.emb = nn.Embedding(100, d)
        self.q = LoRALinear(nn.Linear(d, d, bias=False), rank=4, alpha=8.0)
        self.k = LoRALinear(nn.Linear(d, d, bias=False), rank=4, alpha=8.0)
        self.up = LoRALinear(nn.Linear(d, h, bias=False), rank=4, alpha=8.0)
        self.down = LoRALinear(nn.Linear(h, d, bias=False), rank=4, alpha=8.0)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(input_ids)
        x = x + self.q(x) * self.k(x)
        return x + self.down(torch.relu(self.up(x)))


def _setup():
    torch.manual_seed(0)
    model = _Block()
    with torch.no_grad():
        model.emb.weight.mul_(torch.logspace(0, -2, 32))  # anisotropic inputs, like real hidden states
    mods = lora_modules(model)
    batches = [torch.randint(0, 100, (4, 16)) for _ in range(3)]
    return model, mods, batches


def test_modules_reading_one_input_share_a_covariance():
    model, mods, batches = _setup()
    group_of, covs = collect_input_covariances(model, batches, mods)
    assert group_of["q"] == group_of["k"] == "q"
    assert group_of["up"] == "up" and group_of["down"] == "down"
    assert set(covs) == {"q", "up", "down"}
    x = torch.cat([model.emb(b).reshape(-1, 32) for b in batches]).detach()
    torch.testing.assert_close(covs["q"], x.t() @ x / x.shape[0], rtol=1e-5, atol=1e-6)


def test_principal_basis_covers_the_energy_and_projection_holds_through_training():
    model, mods, batches = _setup()
    group_of, covs = collect_input_covariances(model, batches, mods)
    proj = principal_projectors(group_of, covs, energy=0.9)
    for g, p in proj.bases.items():
        torch.testing.assert_close(p.t() @ p, torch.eye(p.shape[1]), rtol=0, atol=1e-5)
        captured = torch.trace(p.t() @ covs[g] @ p) / torch.trace(covs[g])
        assert captured >= 0.9
        assert p.shape[1] < covs[g].shape[0]
    project_lora_a_(mods, proj)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    for b in batches:
        model(b).square().mean().backward()
        opt.step()
        opt.zero_grad()
        project_lora_a_(mods, proj)
    for name, m in mods.items():
        p = proj.bases[group_of[name]]
        assert (m.lora_a @ p).abs().max() < 1e-5
        dw = (m.lora_b @ m.lora_a) * m.scaling
        assert dw.abs().max() > 0  # the update is not trivially zero
        assert (dw @ p).abs().max() < 1e-5


def test_random_basis_matches_size_and_is_orthonormal():
    model, mods, batches = _setup()
    proj = principal_projectors(*collect_input_covariances(model, batches, mods), energy=0.9)
    rnd = random_projectors(proj, seed=3)
    assert rnd.ranks() == proj.ranks()
    for p in rnd.bases.values():
        torch.testing.assert_close(p.t() @ p, torch.eye(p.shape[1]), rtol=0, atol=1e-5)


def test_guard_refuses_what_it_does_not_cover(tmp_path):
    model, mods, _ = _setup()
    chunks = torch.randint(0, 100, (4, 16))
    with torch.no_grad():
        mods["q"].lora_b[0, 0] = 1.0
    with pytest.raises(ValueError, match="fresh adapters"):
        attach_subspace_guard(model, chunks)

    class _Dora(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q = LoRALinear(nn.Linear(8, 8, bias=False), rank=2, alpha=2.0, use_dora=True)

    with pytest.raises(ValueError, match="DoRA"):
        attach_subspace_guard(_Dora(), chunks)

    model, mods, _ = _setup()
    model.unused = LoRALinear(nn.Linear(8, 8, bias=False), rank=2, alpha=2.0)
    with pytest.raises(ValueError, match="never reached 1 LoRA modules, first: unused"):
        attach_subspace_guard(model, chunks)

    short = tmp_path / "short.txt"
    short.write_text("too short", encoding="utf-8")
    from test_slice9_usability_hf_cli import _DeterministicWordTokenizer

    with pytest.raises(ValueError, match="holds 9 tokens"):
        general_text_chunks(_DeterministicWordTokenizer(), short)


@pytest.mark.parametrize("resumed", [False, True])
def test_train_causal_lm_keeps_the_guard_through_the_runner(tmp_path, monkeypatch, resumed):
    """The exported adapter leaves every protected input direction unchanged, also after a resume."""
    from test_slice9_usability_hf_cli import (
        _DeterministicWordTokenizer,
        _QwenStyleCausalLM,
    )

    import myron.adapters.subspace as subspace
    from myron.cli import train_causal_lm

    guards = []
    real = subspace.attach_subspace_guard
    monkeypatch.setattr(subspace, "attach_subspace_guard", lambda *a, **k: guards.append(real(*a, **k)) or guards[-1])
    text = tmp_path / "general.txt"
    text.write_text("the quick brown fox jumps over the lazy dog. " * 600, encoding="utf-8")
    train = tmp_path / "train.jsonl"
    train.write_text("\n".join(json.dumps({"prompt": f"q {i}", "response": f"answer {i * 7}"}) for i in range(8)) + "\n")

    def run(steps, **guard_args):
        torch.manual_seed(0)
        return train_causal_lm(
            _QwenStyleCausalLM(vocab=128, d=24), out_dir=tmp_path / "run", mode="sft", train_jsonl=train,
            tokenizer=_DeterministicWordTokenizer(), lora_r=4, lora_alpha=8.0, total_steps=steps, ckpt_every=2, lr=1e-2, batch_size=2,
            grad_accum=1, dtype=torch.float32, gradient_checkpointing=False,
            **({"subspace_text": text, "subspace_energy": 0.9} | guard_args),
        )

    if resumed:
        run(2)
        for other in ({"subspace_text": None, "subspace_energy": None}, {"subspace_energy": 0.8}):
            with pytest.raises(ValueError, match="subspace guard"):
                run(4, **other)
    rec, _ = run(4)
    assert rec.completed_steps == 4
    guard = guards[-1]
    for name, m in guard.modules.items():
        p = guard.projectors.bases[guard.projectors.group_of[name]]
        dw = m.delta_weight()
        assert dw.abs().max() > 1e-4
        assert (dw @ p).abs().max() < 1e-5
    out = json.loads((tmp_path / "run" / "stage_receipt.json").read_text())["lora_subspace_guard"]
    assert out["energy"] == 0.9 and out["calibration_tokens"] == 4096 and 0 < out["mean_protected_share"] < 1


def _leak(guard) -> float:
    """Largest |dW P| / |dW| over the guarded modules."""
    worst = 0.0
    for name, m in guard.modules.items():
        p = guard.projectors.bases[guard.projectors.group_of[name]]
        dw = m.delta_weight().detach()
        assert dw.norm() > 0
        worst = max(worst, float((dw @ p).norm() / dw.norm()))
    return worst


class _TwoReaders(nn.Module):
    """Two adapted layers that start from one tensor and then read different content."""

    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode
        self.emb = nn.Embedding(100, 16)
        self.register_buffer("mix", torch.randn(16, 16))
        self.a = LoRALinear(nn.Linear(16, 16, bias=False), rank=2, alpha=4.0)
        self.b = LoRALinear(nn.Linear(16, 16, bias=False), rank=2, alpha=4.0)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(input_ids).clone()
        y = self.a(x)
        if self.mode == "changed in place":
            x.copy_(x @ self.mix * 5)
            return y + self.b(x)
        return y + self.b(x) + self.b(x @ self.mix * 5)


@pytest.mark.parametrize("mode", ["changed in place", "used twice"])
def test_a_covariance_is_shared_only_when_every_input_is_the_same(mode):
    torch.manual_seed(0)
    model = _TwoReaders(mode)
    ids = torch.randint(0, 100, (4, 64))
    group_of, covs = collect_input_covariances(model, [ids], lora_modules(model))
    x = model.emb(ids).reshape(-1, 16).detach()
    moved = x @ model.mix * 5
    read_by_b = moved if mode == "changed in place" else torch.cat([x, moved])
    for name, read in (("a", x), ("b", read_by_b)):
        torch.testing.assert_close(covs[group_of[name]], read.t() @ read / read.shape[0], rtol=1e-4, atol=1e-4)


def test_an_expert_that_got_no_token_is_named():
    class _Experts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(100, 16)
            self.experts = nn.ModuleList(LoRALinear(nn.Linear(16, 16, bias=False), rank=2, alpha=4.0) for _ in range(3))

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            x, route = self.emb(input_ids).reshape(-1, 16), input_ids.reshape(-1) % 2
            return torch.cat([e(x[route == i]) for i, e in enumerate(self.experts)])

    with pytest.raises(ValueError, match="never reached 1 LoRA modules, first: experts.2"):
        attach_subspace_guard(_Experts(), torch.randint(0, 100, (4, 64)))


def test_other_trainable_weights_are_refused():
    model, _, _ = _setup()  # its embedding trains
    with pytest.raises(ValueError, match="1 other parameters train, first: emb.weight"):
        attach_subspace_guard(model, torch.randint(0, 100, (4, 16)))


def _guarded():
    model, _, _ = _setup()
    model.emb.weight.requires_grad_(False)
    return model, attach_subspace_guard(model, torch.randint(0, 100, (4, 16)))


class _Wrapper(nn.Module):
    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.inner(ids)


def _run_recipe(run_dir, model, optimizer=None, ckpt_every=0):
    from myron.backends.torch_cuda.runner import CudaEngineRunner, TorchTrainState
    from myron.protocol import RunConfig

    recipe = types.SimpleNamespace(
        build_state=lambda cfg: TorchTrainState(model=model, optimizer=optimizer),
        parity_gate=lambda state: types.SimpleNamespace(passed=True, detail=""),
        build_data=lambda cfg: ([torch.randint(0, 100, (4, 16)) for _ in range(3)], {}),
        forward_and_loss=lambda state, ids: (state.model(ids).square().mean(), {}),
    )
    cfg = RunConfig(run_dir=run_dir, total_steps=3, lr=1e-2, warmup_steps=1, ema_decay=0.0, eval_every=0, ckpt_every=ckpt_every)
    return CudaEngineRunner(cfg).run(recipe)


def test_the_runner_finds_a_guard_inside_a_wrapped_model(tmp_path):
    model, guard = _guarded()
    _run_recipe(tmp_path, _Wrapper(model))
    assert _leak(guard) < 1e-5


def test_the_runner_refuses_an_optimizer_that_steps_other_tensors(tmp_path):
    model, _ = _guarded()
    masters = [p.detach().clone().requires_grad_() for p in model.parameters() if p.requires_grad]
    with pytest.raises(ValueError, match="does not hold 4 guarded LoRA A weights, first: q"):
        _run_recipe(tmp_path, model, torch.optim.AdamW(masters, lr=1e-2))


def test_a_checkpoint_of_a_wrapped_guarded_model_keeps_its_guard(tmp_path):
    model, _ = _guarded()
    _run_recipe(tmp_path, _Wrapper(model), ckpt_every=3)
    same, _ = _guarded()
    assert _run_recipe(tmp_path, _Wrapper(same), ckpt_every=3).completed_steps == 3
    plain, _, _ = _setup()
    plain.emb.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="subspace guard"):
        _run_recipe(tmp_path, _Wrapper(plain), ckpt_every=3)


@pytest.mark.parametrize("kind", ["utf-16", "utf-16-le", "gzip", "latin-1", "jsonl"])
def test_general_text_must_be_plain_utf8(tmp_path, kind):
    from test_slice9_usability_hf_cli import _DeterministicWordTokenizer

    text = f"caf{chr(233)} and the quick brown fox. " * 900
    path = tmp_path / ("general.jsonl" if kind == "jsonl" else "general.txt")
    if kind == "gzip":
        path.write_bytes(gzip.compress(os.urandom(100_000)))
    elif kind == "jsonl":
        path.write_text(json.dumps({"text": text}) + "\n", encoding="utf-8")
    else:
        path.write_bytes((text if kind != "utf-16-le" else text.replace(chr(233), "e")).encode(kind))
    with pytest.raises(ValueError, match="UTF-8|JSON|NUL"):
        general_text_chunks(_DeterministicWordTokenizer(), path)


def test_only_the_text_behind_the_tokens_matters(tmp_path):
    from test_slice9_usability_hf_cli import _DeterministicWordTokenizer

    tok = _DeterministicWordTokenizer()  # one token a character
    text = f"caf{chr(233)} and the quick brown fox. " * 900
    cut, stray = tmp_path / "cut.txt", tmp_path / "stray.txt"
    cut.write_bytes(text.encode() + chr(233).encode()[:1])
    stray.write_bytes(text.encode() + bytes([0x92]) + text.encode())
    for path in (cut, stray):
        ids, used = read_general_text(tok, path)
        assert used == text[:4096] and ids.flatten().tolist() == tok.encode(text[:4096])
    os.mkfifo(tmp_path / "pipe")
    writer = threading.Thread(target=(tmp_path / "pipe").write_text, args=(text[:5000],), kwargs={"encoding": "utf-8"})
    writer.start()
    assert read_general_text(tok, tmp_path / "pipe")[1] == text[:4096]
    writer.join()


def test_subspace_arguments_fail_before_the_model_loads(tmp_path):
    from myron.cli import train_causal_lm

    general = tmp_path / "general.txt"
    general.write_text("some words", encoding="utf-8")
    with pytest.raises(ValueError, match="does nothing without subspace_text"):
        train_causal_lm("no-such-model", out_dir=tmp_path / "run", subspace_energy=0.8)
    (tmp_path / "NEVER-TRAIN.txt").write_text("held out\n")
    with pytest.raises(PermissionError, match="held-out"):
        train_causal_lm("no-such-model", out_dir=tmp_path / "run", subspace_text=general)


@pytest.mark.parametrize("where", ["a passage", "a short question", "a wrapped quote", "after the tokens"])
def test_general_text_must_not_hold_the_eval_rows(tmp_path, where):
    from test_slice9_usability_hf_cli import (
        _DeterministicWordTokenizer,
        _QwenStyleCausalLM,
    )

    from myron.cli import train_causal_lm

    passage = "the ferry left the old harbour before dawn and nobody on the pier saw which way it turned after the light"
    short = "Tom has 3 apples. Which way did the ferry turn"
    scored = short if where in ("a short question", "a wrapped quote") else passage
    copy = f'"{scored}?" she asked.'.replace("did the", "did\nthe") if where == "a wrapped quote" else f"Nobody knew. {scored}? They asked again."
    filler = "some other words here.\n* * *\nYes.\n" * 300
    text = filler + passage if where == "after the tokens" else f"{filler[:1000]}\n{copy}\n{filler}"
    (tmp_path / "general.txt").write_text(text, encoding="utf-8")
    (tmp_path / "eval.jsonl").write_text("".join(json.dumps({"prompt": p, "response": "north", "slice": "s"}) + "\n" for p in (scored, "yes")))
    (tmp_path / "train.jsonl").write_text(json.dumps({"prompt": "q", "response": "answer"}) + "\n")

    def run():
        return train_causal_lm(
            _QwenStyleCausalLM(vocab=128, d=24), out_dir=tmp_path / "run", mode="sft", train_jsonl=tmp_path / "train.jsonl",
            eval_jsonl=tmp_path / "eval.jsonl", tokenizer=_DeterministicWordTokenizer(), lora_r=4, total_steps=1, batch_size=1,
            grad_accum=1, dtype=torch.float32, gradient_checkpointing=False, subspace_text=tmp_path / "general.txt",
        )

    if where == "after the tokens":
        assert run()[0].completed_steps == 1
    else:
        with pytest.raises(RuntimeError, match="subspace_text shares text with eval_jsonl"):
            run()


def _two_rank_worker(rank: int, port: int, out: str) -> None:
    from test_slice9_usability_hf_cli import (
        _DeterministicWordTokenizer,
        _QwenStyleCausalLM,
    )

    import myron.adapters.subspace as subspace
    from myron.cli import train_causal_lm

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), WORLD_SIZE="2", RANK=str(rank),
                      LOCAL_RANK=str(rank), MYRON_DIST_BACKEND="gloo")
    real_attach, real_bases, guards, own_ranks = subspace.attach_subspace_guard, subspace.principal_projectors, [], []

    def bases(group_of, covs, energy):
        if rank == 1:  # another GPU: a different spectrum, so other vectors and another count
            covs = {g: c + 0.05 * c.diagonal().mean() * torch.eye(c.shape[0]) for g, c in covs.items()}
        own = real_bases(group_of, covs, energy)
        own_ranks.append(own.ranks())
        return own

    subspace.principal_projectors = bases
    subspace.attach_subspace_guard = lambda *a, **k: guards.append(real_attach(*a, **k)) or guards[-1]
    torch.manual_seed(0)
    train_causal_lm(
        _QwenStyleCausalLM(vocab=128, d=24), out_dir=f"{out}/run", mode="sft", train_jsonl=f"{out}/train.jsonl",
        tokenizer=_DeterministicWordTokenizer(), lora_r=4, lora_alpha=8.0, total_steps=3, lr=1e-2, batch_size=2,
        grad_accum=1, dtype=torch.float32, gradient_checkpointing=False, subspace_text=f"{out}/general.txt",
    )
    guard = guards[0]
    torch.save({"own_ranks": own_ranks[0], "bases": guard.projectors.bases, "leak": _leak(guard),
                "a": {n: m.lora_a.detach() for n, m in guard.modules.items()}}, f"{out}/rank{rank}.pt")


@pytest.mark.skipif(torch.cuda.is_available(), reason="the gloo ranks run on CPU")
def test_two_ranks_share_rank_zero_bases(tmp_path):
    (tmp_path / "general.txt").write_text("the quick brown fox jumps over the lazy dog. " * 600, encoding="utf-8")
    rows = [json.dumps({"prompt": f"q {i}", "response": f"answer {i * 7}"}) for i in range(8)]
    (tmp_path / "train.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(_two_rank_worker, args=(port, str(tmp_path)), nprocs=2, join=True)
    r0, r1 = (torch.load(tmp_path / f"rank{r}.pt", weights_only=True) for r in (0, 1))
    assert r0["own_ranks"] != r1["own_ranks"]
    for g, p in r0["bases"].items():
        torch.testing.assert_close(r1["bases"][g], p, rtol=0, atol=0)
    for n, a in r0["a"].items():
        torch.testing.assert_close(r1["a"][n], a, rtol=0, atol=0)
    assert r0["leak"] < 1e-5 and r1["leak"] < 1e-5
