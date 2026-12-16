"""Unit and numerical-stability tests for OrthogonalSignatureRecipe (Signature ⊥ Prompt)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from myron.backends.torch_cuda.runner import CudaEngineRunner, TorchTrainState
from myron.protocol import RunConfig
from myron.recipes.orthogonal_signature import (
    OrthogonalSignatureClassifier,
    OrthogonalSignatureRecipe,
    SignatureBatch,
    compute_orthogonal_signature_loss,
    damped_sinkhorn_logprobs,
    trained_prompt_repulsion_logprobs,
)


@dataclass
class _DummyOut:
    hidden_states: tuple[torch.Tensor, ...]


class _TinyBackbone(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 32, n_layers: int = 4) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(n_layers)])

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs) -> _DummyOut:
        x = self.emb(input_ids) * attention_mask.unsqueeze(-1).float()
        hs = [x]
        for layer in self.layers:
            x = x + torch.tanh(layer(x))
            hs.append(x)
        return _DummyOut(hidden_states=tuple(hs))


def test_orthogonal_head_initial_orthogonality_and_gradients() -> None:
    torch.manual_seed(7)
    backbone = _TinyBackbone(vocab=100, hidden=32, n_layers=4)
    clf = OrthogonalSignatureClassifier(
        backbone=backbone,
        hidden_size=32,
        depths=(1, 2, 4),
        n_target_classes=18,
        n_sibling_classes=4,
        sig_dim=24,
        prompt_dim=16,
        sub_centers=2,
        dropout=0.0,
    )
    # Initial orthogonal init should give ~0 cross-Gram penalty
    assert float(clf.head.orthogonality_penalty().item()) < 1e-6

    batch = SignatureBatch(
        input_ids=torch.randint(1, 99, (8, 20)),
        attention_mask=torch.ones((8, 20), dtype=torch.long),
        labels=torch.tensor([0, 1, 0, 1, 18, 19, 2, 2], dtype=torch.long),
        family_ids=torch.tensor([0, 0, 0, 0, 0, 0, 1, 1], dtype=torch.long),
        prompt_group_ids=torch.tensor([10, 10, 11, 11, -1, -1, 12, 13], dtype=torch.long),
    )
    loss, metrics = compute_orthogonal_signature_loss(clf, batch)
    assert torch.isfinite(loss)
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in clf.parameters() if p.grad is not None]
    assert len(grad_norms) > 5 and all(np.isfinite(g) for g in grad_norms)
    assert metrics["loss"] > 0.0


def test_sinkhorn_and_prompt_repulsion_break_duplicate_author_tie() -> None:
    # Row 0 is 95% class 0; Row 1 is 51% class 0 vs 47% class 1 on the SAME prompt vector.
    # Prompt repulsion should flip Row 1 to class 1 while keeping Row 0 at class 0!
    p0 = np.array([0.95, 0.03] + [0.02 / 16.0] * 16)
    p1 = np.array([0.51, 0.47] + [0.02 / 16.0] * 16)
    lp = np.log(np.vstack([p0, p1]))
    u_prompt = np.array([[1.0, 0.0, 0.0, 0.0], [0.99, 0.05, 0.0, 0.0]])

    out = trained_prompt_repulsion_logprobs(lp, u_prompt, sim_thr=0.80, strength=1.0)
    preds = out.argmax(axis=1)
    assert int(preds[0]) == 0
    assert int(preds[1]) == 1

    # Damped Sinkhorn preserves valid log-probabilities on >=18 rows
    rng = np.random.default_rng(0)
    big_lp = rng.normal(size=(36, 18))
    sk_lp = damped_sinkhorn_logprobs(big_lp, alpha=0.30, target_mix=0.35)
    probs = np.exp(sk_lp)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)


def test_cuda_engine_runner_drives_orthogonal_signature_recipe(tmp_path: Path) -> None:
    torch.manual_seed(11)

    def build_state(_cfg: RunConfig) -> TorchTrainState:
        m = OrthogonalSignatureClassifier(
            backbone=_TinyBackbone(vocab=64, hidden=16, n_layers=3),
            hidden_size=16,
            depths=(1, 3),
            n_target_classes=18,
            n_sibling_classes=2,
            sig_dim=16,
            prompt_dim=8,
            sub_centers=2,
            dropout=0.0,
        )
        return TorchTrainState(model=m)

    fixed_batch = SignatureBatch(
        input_ids=torch.randint(1, 60, (18, 12)),
        attention_mask=torch.ones((18, 12), dtype=torch.long),
        labels=torch.arange(18, dtype=torch.long),
        family_ids=torch.arange(18, dtype=torch.long) % 6,
        prompt_group_ids=torch.arange(18, dtype=torch.long) // 2,
    )

    def build_data(_cfg: RunConfig):
        def stream():
            while True:
                yield fixed_batch

        return stream(), {"val_official": [fixed_batch]}

    recipe = OrthogonalSignatureRecipe(state_builder=build_state, data_builder=build_data)
    cfg = RunConfig(
        run_dir=tmp_path / "run_ortho",
        total_steps=6,
        warmup_steps=1,
        lr=5e-3,
        eval_every=3,
        ckpt_every=6,
        primary_metric="val_official",
        higher_is_better=True,
    )
    receipt = CudaEngineRunner(cfg).run(recipe)
    assert receipt.completed_steps == 6
    assert receipt.best_primary is not None and receipt.best_primary > 0.05
