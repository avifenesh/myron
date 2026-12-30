"""Unit and numerical-stability tests for OrthogonalSignatureRecipe (Signature ⊥ Prompt)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from myron.adapters import load_signature_pretrained, save_signature_pretrained
from myron.backends.torch_cuda.runner import CudaEngineRunner, TorchTrainState
from myron.protocol import RunConfig
from myron.recipes.orthogonal_signature import (
    OrthogonalSignatureClassifier,
    OrthogonalSignatureRecipe,
    SignatureBatch,
    cavity_prompt_logprobs,
    compute_orthogonal_signature_loss,
    damped_sinkhorn_logprobs,
    grad_reverse,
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


def test_default_head_state_dict_and_loss_match_8b865ce(tmp_path: Path) -> None:
    torch.manual_seed(2)
    clf = OrthogonalSignatureClassifier(
        backbone=_TinyBackbone(vocab=96, hidden=24, n_layers=3),
        hidden_size=24,
        depths=(1, 3),
        n_target_classes=18,
        n_sibling_classes=2,
        sig_dim=16,
        prompt_dim=12,
        sub_centers=3,
        dropout=0.0,
    )
    expected_head_keys = [
        "prototypes",
        "logit_scale",
        "trunk.0.weight",
        "trunk.0.bias",
        "trunk.2.weight",
        "trunk.2.bias",
        "sig_proj.weight",
        "prompt_proj.weight",
        "adv_sig_to_prompt.weight",
    ]
    assert list(clf.head.state_dict().keys()) == expected_head_keys
    assert clf.head.adv_prompt_to_writer is None
    assert clf.head.route_probe is None
    assert clf.head.meta_proj is None

    # Strict checkpoint round-trip with 8b865ce key set via save/load_signature_pretrained
    ckpt_dir = save_signature_pretrained(clf, tmp_path / "sig_8b865ce_compat")
    reloaded = OrthogonalSignatureClassifier(
        backbone=_TinyBackbone(vocab=96, hidden=24, n_layers=3),
        hidden_size=24,
        depths=(1, 3),
        n_target_classes=18,
        n_sibling_classes=2,
        sig_dim=16,
        prompt_dim=12,
        sub_centers=3,
        dropout=0.0,
    )
    n_loaded = load_signature_pretrained(reloaded, ckpt_dir)
    assert n_loaded == len(clf.readout.state_dict()) + len(expected_head_keys)

    gen = torch.Generator().manual_seed(1002)
    att = torch.ones((10, 16), dtype=torch.long)
    for r in range(10):
        att[r, 6 + (r % 10) :] = 0
    batch = SignatureBatch(
        input_ids=torch.randint(1, 90, (10, 16), generator=gen),
        attention_mask=att,
        labels=torch.tensor([0, 1, 0, 1, 2, 3, 2, 18, 19, 18], dtype=torch.long),
        family_ids=torch.tensor([0, 0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=torch.long),
        prompt_group_ids=torch.tensor([0, 0, 1, 1, 0, 1, -1, 2, 2, -1], dtype=torch.long),
    )

    # Exact 8b865ce reference computation on the same model and fixed batch
    cos_sim, u_sig, u_prompt = clf(batch.input_ids, batch.attention_mask)
    bsz, n_cls = cos_sim.shape
    scale = clf.head.scale()
    one_hot = F.one_hot(batch.labels, num_classes=n_cls).to(cos_sim.dtype)
    theta = torch.acos(cos_sim.clamp(-1.0 + 1e-6, 1.0 - 1e-6))
    target_cos = torch.cos((theta + 0.12).clamp_max(math.pi - 1e-4))
    ref_ce = F.cross_entropy(
        scale * torch.where(one_hot > 0.5, target_cos, cos_sim),
        batch.labels,
        label_smoothing=0.03,
    )
    sim_mat = (u_sig @ u_sig.t()) / 0.08
    eye = torch.eye(bsz, dtype=torch.bool)
    same_cls = (batch.labels.unsqueeze(0) == batch.labels.unsqueeze(1)) & ~eye
    same_fam_diff_cls = (
        (batch.family_ids.unsqueeze(0) == batch.family_ids.unsqueeze(1))
        & (batch.labels.unsqueeze(0) != batch.labels.unsqueeze(1))
    )
    assert bool((sim_mat[same_fam_diff_cls] < 0.0).any()), "Batch must cover negative sibling sims"
    boosted_old = torch.where(same_fam_diff_cls, sim_mat * 1.35, sim_mat).masked_fill(eye, -1e9)
    log_prob = sim_mat - torch.logsumexp(boosted_old, dim=1, keepdim=True)
    has_pos = same_cls.any(dim=1)
    pos_cnt = same_cls.float().sum(dim=1).clamp_min(1.0)
    ref_supcon = (-(log_prob.masked_fill(~same_cls, 0.0).sum(dim=1) / pos_cnt))[has_pos].mean()

    valid_pg = batch.prompt_group_ids >= 0
    same_pg = (
        (batch.prompt_group_ids.unsqueeze(0) == batch.prompt_group_ids.unsqueeze(1))
        & valid_pg.unsqueeze(0)
        & valid_pg.unsqueeze(1)
        & ~eye
    )
    p_sim = (u_prompt @ u_prompt.t()) / 0.10
    p_lp = p_sim - torch.logsumexp(p_sim.masked_fill(eye, -1e9), dim=1, keepdim=True)
    has_pg = same_pg.any(dim=1)
    p_cnt = same_pg.float().sum(dim=1).clamp_min(1.0)
    ref_prompt = (-(p_lp.masked_fill(~same_pg, 0.0).sum(dim=1) / p_cnt))[has_pg].mean()

    w_ortho = clf.head.orthogonality_penalty()
    u_sig_c = u_sig - u_sig.mean(dim=0, keepdim=True)
    u_prm_c = u_prompt - u_prompt.mean(dim=0, keepdim=True)
    cross_cov = ((u_sig_c.t() @ u_prm_c) / bsz).pow(2).mean()
    pred_prm = F.normalize(clf.head.adv_sig_to_prompt(grad_reverse(u_sig, 0.25)), dim=-1)
    adv_cos = (1.0 - (pred_prm * u_prompt.detach()).sum(dim=-1)).mean()
    ref_total = ref_ce + 0.25 * ref_supcon + 0.20 * ref_prompt + 0.50 * (w_ortho + cross_cov + 0.15 * adv_cos)

    loss_default, _ = compute_orthogonal_signature_loss(clf, batch)
    assert torch.allclose(loss_default, ref_total, rtol=0.0, atol=1e-7)
    assert abs(float(loss_default.item()) - 9.639679908752441) <= 1e-5  # x86 and ARM differ by 2e-6

    loss_signed, _ = compute_orthogonal_signature_loss(clf, batch, signed_sibling_boost=True)
    assert abs(float(loss_signed.item()) - float(loss_default.item())) > 1e-4

    with pytest.raises(ValueError, match="prompt_purity_weight"):
        compute_orthogonal_signature_loss(clf, batch, prompt_purity_weight=0.12)


def test_meta_cadence_discourse_route_invariance_and_cavity() -> None:
    torch.manual_seed(19)
    backbone = _TinyBackbone(vocab=100, hidden=24, n_layers=3)
    clf = OrthogonalSignatureClassifier(
        backbone=backbone,
        hidden_size=24,
        depths=(1, 3),
        n_target_classes=18,
        sig_dim=24,
        prompt_dim=16,
        sub_centers=4,
        dropout=0.0,
        include_cadence_std=True,
        include_discourse_pool=True,
        subcenter_temp=0.12,
        n_routes=5,
        meta_dim=6,
        prompt_purity_weight=0.15,
    )
    assert clf.readout.out_dim == 24 * (2 + 4 + 2 + 1)

    disc = torch.zeros((8, 16), dtype=torch.float32)
    disc[:, [4, 5, 11, 12]] = 1.0
    hard_boost = torch.zeros((18, 18), dtype=torch.float32)
    hard_boost[9, 0] = 0.08  # rival sibling pair margin

    batch = SignatureBatch(
        input_ids=torch.randint(1, 90, (8, 16)),
        attention_mask=torch.ones((8, 16), dtype=torch.long),
        labels=torch.tensor([9, 9, 0, 0, 7, 8, 9, 0], dtype=torch.long),
        family_ids=torch.tensor([2, 2, 0, 0, 1, 1, 2, 0], dtype=torch.long),
        prompt_group_ids=torch.tensor([0, 1, 0, 1, 2, 2, -1, -1], dtype=torch.long),
        route_ids=torch.tensor([0, 2, 1, 3, 0, 0, 4, 2], dtype=torch.long),
        discourse_mask=disc,
        meta_features=torch.randn((8, 6), dtype=torch.float32),
    )
    loss, metrics = compute_orthogonal_signature_loss(
        clf,
        batch,
        signed_sibling_boost=True,
        hard_pair_boost=hard_boost,
        subcenter_diversity_weight=0.20,
        route_adv_weight=0.10,
        prompt_purity_weight=0.15,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert clf.head.route_probe is not None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in clf.head.route_probe.parameters())
    assert clf.head.adv_prompt_to_writer is not None
    assert clf.head.adv_prompt_to_writer.weight.grad is not None
    assert 0.20 <= metrics["sub_max_share"] <= 1.0

    # Cavity prompt subtraction removes shared prompt bias while guarding concentrated single-writer batches
    rng = np.random.default_rng(3)
    up = np.vstack([np.tile([1.0, 0.0, 0.0, 0.0], (6, 1)), np.tile([0.0, 1.0, 0.0, 0.0], (6, 1))])
    up += rng.normal(scale=0.01, size=up.shape)
    shared_bias = np.zeros((1, 18))
    shared_bias[0, 0] = 2.5  # Prompt 0 falsely inflates class 0 across all 6 writers!
    true_y = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
    logits = np.eye(18)[true_y] * 2.1
    logits[:6] += shared_bias
    raw_acc = float((logits.argmax(1) == true_y).mean())
    cav_lp = cavity_prompt_logprobs(logits, up, sim_thr=0.70, alpha=0.80)
    cav_acc = float((cav_lp.argmax(1) == true_y).mean())
    assert cav_acc > raw_acc


def test_sinkhorn_and_prompt_repulsion_break_duplicate_author_tie() -> None:
    p0 = np.array([0.95, 0.03] + [0.02 / 16.0] * 16)
    p1 = np.array([0.51, 0.47] + [0.02 / 16.0] * 16)
    lp = np.log(np.vstack([p0, p1]))
    u_prompt = np.array([[1.0, 0.0, 0.0, 0.0], [0.99, 0.05, 0.0, 0.0]])

    out = trained_prompt_repulsion_logprobs(lp, u_prompt, sim_thr=0.80, strength=1.0)
    preds = out.argmax(axis=1)
    assert int(preds[0]) == 0
    assert int(preds[1]) == 1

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
            sub_centers=4,
            subcenter_temp=0.12,
            include_cadence_std=True,
            n_routes=3,
            dropout=0.0,
        )
        return TorchTrainState(model=m)

    fixed_batch = SignatureBatch(
        input_ids=torch.randint(1, 60, (18, 12)),
        attention_mask=torch.ones((18, 12), dtype=torch.long),
        labels=torch.arange(18, dtype=torch.long),
        family_ids=torch.arange(18, dtype=torch.long) % 6,
        prompt_group_ids=torch.arange(18, dtype=torch.long) // 2,
        route_ids=torch.arange(18, dtype=torch.long) % 3,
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
