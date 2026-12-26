"""Deterministic unit, gradient-parity, delta-sync, and RL convergence tests for Slice 4."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from myron.adapters import DeltaSidecar, inject_lora
from myron.backends.torch_cuda import CudaEngineRunner
from myron.backends.torch_cuda.kernels import chunked_token_logprobs
from myron.backends.torch_cuda.rollout_sync import (
    AdapterDeltaSyncManager,
    InProcessRolloutTransport,
)
from myron.protocol import RunConfig
from myron.recipes import (
    GrpoGroupPromptBatch,
    OnlineGrpoRecipe,
    SftBatch,
    compute_group_advantages,
    compute_rl_policy_loss,
)


def test_chunked_token_logprobs_exact_gradient_parity() -> None:
    torch.manual_seed(91)
    bsz, seq_len, d_model, vocab = 3, 29, 32, 256
    h_ref = torch.randn(bsz, seq_len, d_model, dtype=torch.float32, requires_grad=True)
    w_ref = torch.randn(vocab, d_model, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, vocab, (bsz, seq_len))
    targets[:, :5] = -100
    upstream_weights = torch.randn(bsz, seq_len, dtype=torch.float32)

    z_full = F.linear(h_ref, w_ref)
    lp_full = F.log_softmax(z_full, dim=-1)
    safe_t = targets.clamp(min=0)
    picked_ref = torch.where(
        targets != -100,
        lp_full.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1),
        torch.zeros_like(upstream_weights),
    )
    loss_ref = (picked_ref * upstream_weights).sum()
    loss_ref.backward()

    h_m = h_ref.detach().clone().requires_grad_(True)
    w_m = w_ref.detach().clone().requires_grad_(True)
    picked_m = chunked_token_logprobs(h_m, w_m, targets, ignore_index=-100, chunk_size=13)
    loss_m = (picked_m * upstream_weights).sum()
    loss_m.backward()

    assert torch.allclose(picked_m, picked_ref, atol=1e-6)
    assert torch.allclose(h_m.grad, h_ref.grad, atol=1e-5)
    assert torch.allclose(w_m.grad, w_ref.grad, atol=1e-5)


def test_zero_variance_group_filtering_and_policy_modes() -> None:
    # Group 0 has variance ([1.0, 0.0, 1.0, 0.0]); Group 1 is flat ([1.0, 1.0, 1.0, 1.0])
    rewards = torch.tensor([[1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]], dtype=torch.float32)
    adv, active = compute_group_advantages(rewards, normalize_by_std=True)
    assert active.tolist() == [True, False]
    assert torch.allclose(adv[1], torch.zeros(4))
    # TRL: Bessel-corrected group std and eps 1e-4 -> 0.5 / (std([1, 0, 1, 0], unbiased) + 1e-4)
    expected = 0.5 / (rewards[0].std(unbiased=True).item() + 1e-4)
    assert adv[0, 0].item() == pytest.approx(expected, rel=1e-5)
    assert adv[0, 1].item() == pytest.approx(-expected, rel=1e-5)

    new_lp = torch.randn(8, 12, requires_grad=True)
    old_lp = new_lp.detach() - 0.05
    ref_lp = new_lp.detach() - 0.10
    valid = torch.ones((8, 12), dtype=torch.bool)
    valid[:, :3] = False

    for mode in ("grpo", "dapo", "dr_grpo", "gspo"):
        loss, met = compute_rl_policy_loss(
            new_lp, old_lp, ref_lp, valid, adv, mode=mode, eps_low=0.20, eps_high=0.28, kl_beta=0.02
        )
        assert torch.isfinite(loss)
        assert met["kl_div"] >= 0.0


def test_adapter_delta_sync_and_online_rl_verifiable_reward_climb(tmp_path: Path) -> None:
    torch.manual_seed(123)
    vocab, d_model = 16, 32

    class ActorLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, d_model)
            self.q_proj = nn.Linear(d_model, d_model)
            self.sidecar = DeltaSidecar(d_model, bottleneck=8)
            self.head = nn.Linear(d_model, vocab, bias=False)

        def backbone(self, ids: torch.Tensor) -> torch.Tensor:
            e = self.emb(ids)
            steps = torch.arange(1, ids.shape[1] + 1, device=ids.device, dtype=e.dtype).view(1, -1, 1)
            causal_ctx = e.cumsum(dim=1) / steps
            return self.sidecar(self.q_proj(e + causal_ctx))[0]

    def build_actor():
        torch.manual_seed(777)
        m = ActorLM()
        inject_lora(m, target_suffixes=("q_proj",), rank=4, alpha=8.0)
        for p in m.sidecar.parameters():
            p.requires_grad_(True)
        return m, m.backbone, m.head.weight

    replica, rep_bb, rep_head = build_actor()
    sync_mgr = AdapterDeltaSyncManager(
        transports=[InProcessRolloutTransport([replica])],
        staging_root=tmp_path / "peft_staging",
    )

    # Verifiable target: reward fraction of generated tokens matching target token `meta`
    prompts = [
        GrpoGroupPromptBatch(
            prompt_ids=torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64),
            prompt_meta=(7, 9),
        )
    ]
    val_slice = [
        SftBatch(
            input_ids=torch.tensor([[1, 2, 3, 7, 7, 7, 7]], dtype=torch.int64),
            labels=torch.tensor([[-100, -100, -100, 7, 7, 7, 7]], dtype=torch.int64),
        )
    ]

    def verifier(comp_1d: torch.Tensor, target_tok: object) -> float:
        return float((comp_1d == int(target_tok)).float().mean().item())  # type: ignore[arg-type]

    recipe = OnlineGrpoRecipe(
        model_builder=build_actor,
        prompt_batches=prompts,
        eval_slices={"verifiable": val_slice},
        reward_verifier=verifier,
        sync_manager=sync_mgr,
        group_size=8,
        gen_len=6,
        mode="gspo",
        kl_beta=0.01,
        chunk_size=32,
        replay_batches=val_slice,
        replay_weight=0.05,
    )

    cfg = RunConfig(
        run_dir=tmp_path / "rl_run",
        total_steps=24,
        lr=2e-2,
        warmup_steps=2,
        eval_every=12,
        ckpt_every=24,
        seed=42,
    )
    runner = CudaEngineRunner(cfg)
    runner.run(recipe)

    # Final sync to replica & verify parity + reward climb over uniform random (1/16 = 0.0625)
    trained_actor, tr_bb, tr_head = build_actor()
    trained_actor.load_state_dict(torch.load(tmp_path / "rl_run" / "ckpt" / "latest" / "trainer_state.pt", weights_only=False)["model"])
    rec = sync_mgr.sync(trained_actor)
    assert rec.payload_bytes < 20_000
    assert (tmp_path / "peft_staging" / f"myron_rl_actor_v{rec.version}" / "adapter_model.safetensors").exists()

    # Exact post-sync forward parity between trainer and rollout replica!
    probe_ids = torch.tensor([[1, 2, 3, 7, 7]], dtype=torch.int64)
    with torch.no_grad():
        lp_tr = chunked_token_logprobs(tr_bb(probe_ids[:, :-1]), tr_head, probe_ids[:, 1:])
        lp_rep = chunked_token_logprobs(rep_bb(probe_ids[:, :-1]), rep_head, probe_ids[:, 1:])
    assert torch.allclose(lp_tr, lp_rep, atol=1e-6)

    # Verify trained policy generates target tokens significantly above random 1/16 = 6.25% baseline
    with torch.no_grad():
        seq = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64).repeat_interleave(16, dim=0)
        gen = []
        for _ in range(6):
            logits = F.linear(rep_bb(seq)[:, -1, :], rep_head)
            nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1)
            gen.append(nxt)
            seq = torch.cat([seq, nxt], dim=1)
        gen_cat = torch.cat(gen, dim=1)
        r_p0 = (gen_cat[:16] == 7).float().mean().item()
        r_p1 = (gen_cat[16:] == 9).float().mean().item()
    assert (0.5 * (r_p0 + r_p1)) > 0.35, f"Expected >0.35 post-GSPO verifiable reward, got {(0.5*(r_p0+r_p1)):.3f}"


def test_make_hf_kv_rollout_generator_enters_eval_and_preserves_native_cache() -> None:
    from myron.recipes.rl_grpo import make_hf_kv_rollout_generator

    seen: dict[str, object] = {}

    class DummyHybridGenModel(nn.Module):
        def generate(self, **kwargs: object) -> torch.Tensor:
            seen["training_during_generate"] = self.training
            seen["cache_implementation"] = kwargs.get("cache_implementation")
            seen["use_cache"] = kwargs.get("use_cache")
            ids = kwargs["input_ids"]
            assert isinstance(ids, torch.Tensor)
            return torch.cat([ids, torch.ones((ids.shape[0], 3), dtype=ids.dtype)], dim=1)

    m = DummyHybridGenModel()
    m.train()
    gen_fn = make_hf_kv_rollout_generator(m, pad_token_id=0, eos_token_ids=[2])
    prompts = torch.tensor([[0, 4, 5], [1, 4, 5]], dtype=torch.long)
    out = gen_fn(lambda x: x, torch.empty(1), prompts, 3)
    assert out.shape == (2, 3)
    assert seen["training_during_generate"] is False
    assert seen["cache_implementation"] is None
    assert seen["use_cache"] is True
    assert m.training is True
