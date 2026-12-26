import json

import pytest
import torch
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
    import myron.adapters.subspace as subspace
    from myron.cli import train_causal_lm
    from test_slice9_usability_hf_cli import _DeterministicWordTokenizer, _QwenStyleCausalLM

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
        for other in ({"subspace_text": None}, {"subspace_energy": 0.8}):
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
