"""Deterministic unit, mathematical parity, and integration tests for Slices 5, 6, and 7."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from myron.adapters import inject_lora
from myron.backends.mlx_metal import (
    MlxEngineRunner,
    compute_unassisted_block_acceptance_numpy,
    export_omlx_drafter_bundle,
    guard_float_activation_dtype,
    mlx_available,
)
from myron.backends.torch_cuda import CudaEngineRunner
from myron.backends.torch_cuda.kernels import (
    chunked_linear_cross_entropy,
    closed_form_nonspeech_blank_loss,
    int32_safe_rnnt_loss,
)
from myron.backends.torch_cuda.kernels.rnnt_loss import _pure_torch_rnnt_loss_single
from myron.backends.torch_cuda.runner import TorchTrainState
from myron.contracts.leak_guard import LeakageGuard
from myron.contracts.library_bridge import verify_sha256_manifest
from myron.fleet import AutonomousStageChainer, PipelineStageSpec
from myron.protocol import ParityReport, RunConfig, SliceMetric, SliceScores
from myron.recipes import (
    AudioRnntBatch,
    DrafterAnchorBatch,
    OfflineTopKBatch,
    OfflineTopKDistillRecipe,
    SftBatch,
    SftPreferenceRecipe,
    StreamingFastConformerRNNT,
    StreamingRnntRecipe,
    ZeroKvDrafterRecipe,
    ZeroKvTetherDrafter,
    build_multichunk_streaming_mask,
    compute_verifiable_asr_reward,
)


def test_slice5_omlx_bridge_dtype_guard_acceptance_and_export(tmp_path: Path) -> None:
    # 1. Quantized uint32/int32 cast guard
    with pytest.raises(TypeError, match="packed quantized dtype"):
        guard_float_activation_dtype("uint32")
    with pytest.raises(TypeError, match="packed quantized dtype"):
        guard_float_activation_dtype("int8")
    guard_float_activation_dtype("bfloat16")
    guard_float_activation_dtype("float16")
    guard_float_activation_dtype("float32")

    # 2. Exact unassisted block acceptance tau = 1 + sum_j prod_{m<=j} 1[pred_m == gold_m]
    # Anchor 0: all 4 slots match -> 1 + 4 = 5
    # Anchor 1: slot 1,2 match, slot 3 misses, slot 4 matches (rejected after slot 3!) -> 1 + 2 = 3
    # Anchor 2: slot 1 misses, slots 2..4 match (all rejected!) -> 1 + 0 = 1
    # Mean tau = (5 + 3 + 1) / 3 = 3.0
    pred = np.array([[10, 11, 12, 13], [20, 21, 99, 23], [99, 31, 32, 33]], dtype=np.int64)
    gold = np.array([[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]], dtype=np.int64)
    acc = compute_unassisted_block_acceptance_numpy(pred, gold)
    assert acc["expected_tokens_per_cycle"] == pytest.approx(3.0, abs=1e-5)
    assert acc["slot1_accept_rate"] == pytest.approx(2.0 / 3.0, abs=1e-5)
    assert acc["full_block_accept_rate"] == pytest.approx(1.0 / 3.0, abs=1e-5)

    # 3. Export bundle verification
    bundle_dir = export_omlx_drafter_bundle(
        tmp_path / "tether_omlx",
        numpy_weights={"feat_proj.weight": np.zeros((16, 16), dtype=np.float32)},
        arch_config={"block_size": 6, "vocab_size": 248320},
    )
    assert (bundle_dir / "model.safetensors").exists()
    cfg = json.loads((bundle_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["draft_kv_cache_bytes"] == 0
    assert cfg["mtp_drafter_arch"] == "zero_kv_tether"
    assert cfg["block_size"] == 6


def test_slice5_zero_kv_drafter_dpace_tau_climb(tmp_path: Path) -> None:
    torch.manual_seed(505)
    vocab, d_model, block_size = 32, 32, 5
    n_slots = block_size - 1
    k_top = 8

    # Frozen target embeddings + LM head
    frozen_emb = nn.Embedding(vocab, d_model)
    nn.init.orthogonal_(frozen_emb.weight)
    frozen_emb.weight.requires_grad_(False)
    frozen_head_w = frozen_emb.weight.detach().clone()

    # Build a learnable synthetic target distribution: anchor token a in {4, 12} deterministically
    # maps to next 4 greedy tokens [a+1, a+2, a+3, a+4] with sharp teacher Top-K logprobs
    bsz, seq_len, n_anc = 4, 16, 2
    tokens = torch.randint(1, vocab, (bsz, seq_len))
    anchors = torch.tensor([[3, 9]] * bsz, dtype=torch.int64)
    for b in range(bsz):
        tokens[b, 3] = 4 if b % 2 == 0 else 12
        tokens[b, 9] = 12 if b % 2 == 0 else 4

    context_feats = frozen_emb(tokens).detach()
    gt_ids = torch.zeros((bsz, n_anc, n_slots), dtype=torch.int64)
    tk_ids = torch.zeros((bsz, n_anc, n_slots, k_top), dtype=torch.int64)
    tk_lp = torch.full((bsz, n_anc, n_slots, k_top), -6.0, dtype=torch.float32)

    for b in range(bsz):
        for a_i in range(n_anc):
            base_tok = int(tokens[b, int(anchors[b, a_i].item())].item())
            for s in range(n_slots):
                gold_t = (base_tok + s + 1) % vocab
                gt_ids[b, a_i, s] = gold_t
                for k in range(k_top):
                    tk_ids[b, a_i, s, k] = (gold_t + k) % vocab
                tk_lp[b, a_i, s, 0] = -0.05  # ~95.1% mass on greedy token

    probs_sum = tk_lp.exp().sum(dim=-1)
    tail_prob = (1.0 - probs_sum).clamp(min=1e-5)

    batch = DrafterAnchorBatch(
        tokens=tokens,
        context_feats=context_feats,
        anchors=anchors,
        target_greedy_ids=gt_ids,
        teacher_topk_ids=tk_ids,
        teacher_topk_logprobs=tk_lp,
        teacher_tail_prob=tail_prob,
    )

    def build_drafter():
        d = ZeroKvTetherDrafter(
            vocab_size=vocab,
            d_model=d_model,
            d_target_feat=d_model,
            block_size=block_size,
            n_heads=4,
            n_layers=2,
            selector_rank=16,
        )
        return d, frozen_emb, frozen_head_w, None

    recipe = ZeroKvDrafterRecipe(
        builder_fn=build_drafter,
        train_batches=[batch],
        eval_slices={"code": [batch], "chat": [batch]},
        shortlist_m=8,
        chunk_size=64,
    )
    cfg = RunConfig(
        run_dir=tmp_path / "drafter_run",
        total_steps=32,
        lr=4e-3,
        warmup_steps=2,
        eval_every=8,
        ckpt_every=16,
        higher_is_better=True,
    )
    runner = CudaEngineRunner(cfg)
    rec = runner.run(recipe)

    assert runner.gate.step0 is not None
    assert rec.best_primary is not None
    # Unassisted tokens/cycle must climb substantially toward full block acceptance (5.0)
    assert rec.best_primary > runner.gate.step0.primary + 1.0
    assert rec.best_primary >= 3.5


def test_slice6_multichunk_mask_rnnt_parity_and_asr_hallucination_gate(tmp_path: Path) -> None:
    # 1. Verify lookahead boundaries across {0, 3, 6, 13} never leak future frames
    num_frames, chunk, left = 24, 4, 8
    for la in (0, 3, 6, 13):
        mask = build_multichunk_streaming_mask(
            num_frames=num_frames,
            chunk_frames=chunk,
            lookahead_frames=la,
            left_context_frames=left,
        )
        assert mask.shape == (num_frames, num_frames)
        for t in range(num_frames):
            assert not bool(mask[t, t].item()), "Self-frame attention must always be allowed"
            max_allowed = ((t // chunk) + 1) * chunk - 1 + la
            min_allowed = t - left
            for k in range(num_frames):
                is_masked = bool(mask[t, k].item())
                expected_allowed = min_allowed <= k <= max_allowed
                assert is_masked == (not expected_allowed)

    # 2. Verify closed_form_nonspeech_blank_loss matches pure RNN-T DP on empty targets (U=0)
    torch.manual_seed(606)
    z_ns = torch.randn(3, 7, 1, 12, requires_grad=True)
    t_lens_ns = torch.tensor([7, 5, 4], dtype=torch.int32)
    u_lens_ns = torch.zeros(3, dtype=torch.int32)
    empty_tgt = torch.zeros((3, 0), dtype=torch.int32)

    loss_cf = closed_form_nonspeech_blank_loss(z_ns[:, :, 0, :], t_lens_ns, blank_id=0)
    loss_cf.backward()
    grad_cf = z_ns.grad.detach().clone()

    z_dp = z_ns.detach().clone().requires_grad_(True)
    dp_terms = [
        _pure_torch_rnnt_loss_single(z_dp[i], empty_tgt[i], int(t_lens_ns[i].item()), 0, blank_id=0)
        for i in range(3)
    ]
    loss_dp = torch.stack(dp_terms).mean()
    loss_dp.backward()

    assert torch.allclose(loss_cf, loss_dp, atol=1e-5)
    assert torch.allclose(grad_cf, z_dp.grad, atol=1e-5)

    # Mixed speech + non-speech batch through int32_safe_rnnt_loss (vectorized anti-diagonal vs scalar DP)
    z_mix = torch.randn(4, 6, 4, 10, requires_grad=True)
    y_mix = torch.tensor([[1, 2, 3], [0, 0, 0], [4, 5, 0], [0, 0, 0]], dtype=torch.int32)
    tl_mix = torch.tensor([6, 5, 4, 4], dtype=torch.int32)
    ul_mix = torch.tensor([3, 0, 2, 0], dtype=torch.int32)
    loss_mix = int32_safe_rnnt_loss(
        z_mix, y_mix, tl_mix, ul_mix, blank_id=0, prefer_torchaudio_cuda=False
    )
    loss_mix.backward()
    assert torch.isfinite(loss_mix)
    assert z_mix.grad is not None and torch.isfinite(z_mix.grad).all()

    z_ref_dp = z_mix.detach().clone().requires_grad_(True)
    ref_terms = [
        _pure_torch_rnnt_loss_single(
            z_ref_dp[i], y_mix[i], int(tl_mix[i].item()), int(ul_mix[i].item()), blank_id=0
        )
        for i in range(4)
    ]
    loss_ref_dp = torch.stack(ref_terms).mean()
    loss_ref_dp.backward()
    assert torch.allclose(loss_mix, loss_ref_dp, atol=1e-5)
    assert torch.allclose(z_mix.grad, z_ref_dp.grad, atol=1e-5)

    # 3. Verify verifiable dual-script ASR reward rules
    assert compute_verifiable_asr_reward("", "", is_nonspeech=True) == pytest.approx(1.0)
    assert compute_verifiable_asr_reward("", "תודה רבה לצופים", is_nonspeech=True) < -0.6
    r_hebrish_good = compute_verifiable_asr_reward(
        "בדקתי את ה API ב GitHub", "בדקתי את ה API ב GitHub"
    )
    r_hebrish_bleed = compute_verifiable_asr_reward(
        "בדקתי את ה API ב GitHub", "בדקתי את הAPI בGitHub"
    )
    assert r_hebrish_good == pytest.approx(1.15, abs=1e-5)
    assert r_hebrish_bleed < r_hebrish_good - 0.30

    # 4. End-to-end StreamingRnntRecipe driving silence hallucination rate to 0.0%
    vocab_asr = 8
    # Batch of 4 clips: 2 distinct high-energy speech patterns -> [2, 3], 2 low-energy silence clips -> []
    mel = torch.zeros((4, 16, 16), dtype=torch.float32)
    mel[0, :, :8] = 1.5
    mel[1, :, :8] = 1.5
    mel[2, :, :] = 0.01  # non-speech silence
    mel[3, :, :] = -0.01  # non-speech ambient floor
    mel_lens = torch.tensor([16, 16, 16, 16], dtype=torch.int32)
    targets = torch.tensor([[2, 3], [2, 3], [0, 0], [0, 0]], dtype=torch.int32)
    target_lens = torch.tensor([2, 2, 0, 0], dtype=torch.int32)
    asr_batch = AudioRnntBatch(
        mel_features=mel,
        mel_lengths=mel_lens,
        targets=targets,
        target_lengths=target_lens,
    )

    def build_asr() -> StreamingFastConformerRNNT:
        m = StreamingFastConformerRNNT(
            vocab_size=vocab_asr,
            n_mels=16,
            d_encoder=32,
            d_pred=32,
            d_joint=32,
            n_heads=4,
            n_layers=1,
            blank_id=0,
        )
        # Seed initial bias toward token 2 so untrained model hallucinates on silence at step 0
        with torch.no_grad():
            m.joint_out.bias.fill_(-0.5)
            m.joint_out.bias[2] = 1.2
        return m

    asr_recipe = StreamingRnntRecipe(
        model_builder=build_asr,
        train_batches=[asr_batch],
        eval_slices={"speech_and_silence": [asr_batch]},
        lookahead_choices=(0, 3, 6),
        eval_lookahead=3,
    )
    asr_cfg = RunConfig(
        run_dir=tmp_path / "asr_run",
        total_steps=28,
        lr=6e-3,
        warmup_steps=2,
        eval_every=7,
        ckpt_every=14,
        higher_is_better=True,
    )
    asr_runner = CudaEngineRunner(asr_cfg)
    asr_rec = asr_runner.run(asr_recipe)
    assert asr_runner.gate.step0 is not None
    # At step 0, biased model hallucinated on silence (nonspeech_hallucination_rate > 0)
    step0_hal = asr_runner.gate.step0.slices["speech_and_silence"].aux[
        "nonspeech_hallucination_rate"
    ]
    assert step0_hal > 0.0
    # After training, best score climbs and silence hallucination drops to 0.0%
    assert asr_rec.best_primary is not None and asr_rec.best_primary > asr_runner.gate.step0.primary
    best_sd = torch.load(asr_cfg.run_dir / "best" / "weights.pt", weights_only=True)
    eval_m = build_asr()
    eval_m.load_state_dict(best_sd)
    final_metric = asr_recipe.evaluate_slice(
        TorchTrainState(model=eval_m), "speech_and_silence", [asr_batch]
    )
    assert final_metric.aux["nonspeech_hallucination_rate"] == 0.0


def test_slice7_autonomous_stage_chainer_leak_abort_and_sealed_manifest(tmp_path: Path) -> None:
    guard = LeakageGuard(shingle_k=6)
    guard.register_held_out_text("Solve the integral of sin(x)^3 * cos(x)^2 from 0 to pi.")

    # 1. Planted benchmark leak MUST abort before Stage 1 runs
    leaked_chainer = AutonomousStageChainer(
        pipeline_id="leaked-test",
        output_root=tmp_path / "leaked_out",
        leak_guard=guard,
        corpus_rows=[
            {"prompt": "Explain basic Python lists."},
            {"prompt": "Please solve the integral of sin(x)^3 * cos(x)^2 from 0 to pi step by step."},
        ],
    )
    dummy_stage = PipelineStageSpec(
        name="s1_sft",
        config=RunConfig(run_dir=tmp_path / "leaked_out" / "s1", total_steps=2),
        recipe_factory=lambda _: pytest.fail("Stage 1 recipe_factory should never be called on leak!"),
    )
    with pytest.raises(RuntimeError, match="LeakageGuard ABORTED"):
        leaked_chainer.execute([dummy_stage])
    assert not (tmp_path / "leaked_out" / "s1").exists()

    # 2. Clean 2-stage chain (Stage 1 LoRA SFT -> Stage 2 Offline Top-K KD -> SWA/WiSE-FT -> Seal)
    torch.manual_seed(707)
    vocab, d_model = 24, 24

    class TinyChainLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, d_model)
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.head = nn.Linear(d_model, vocab, bias=False)

        def forward_hidden(self, ids: torch.Tensor) -> torch.Tensor:
            return F.silu(self.q_proj(self.emb(ids)))

    base_template = TinyChainLM()
    inject_lora(base_template, target_suffixes=("q_proj",), rank=4, alpha=8.0)
    frozen_base_sd = {k: v.detach().clone() for k, v in base_template.state_dict().items()}

    ids = torch.randint(0, vocab, (4, 12))
    sft_batch = SftBatch(input_ids=ids, labels=ids)

    # Teacher Top-K targets aligned with shift_labels = ids[:, 1:] for Stage 2 KD
    shift_lbl = ids[:, 1:].reshape(-1)
    n_tok = shift_lbl.numel()
    k_top = 4
    tk_ids = torch.zeros((n_tok, k_top), dtype=torch.int64)
    tk_lp = torch.full((n_tok, k_top), -4.5, dtype=torch.float32)
    for i in range(n_tok):
        g = int(shift_lbl[i].item())
        for k in range(k_top):
            tk_ids[i, k] = (g + k) % vocab
        tk_lp[i, 0] = -0.08
    tail_p = (1.0 - tk_lp.exp().sum(dim=-1)).clamp(min=1e-5)
    kd_batch = OfflineTopKBatch(
        input_ids=ids,
        labels=ids,
        topk_ids=tk_ids.view(4, 11, k_top),
        topk_logprobs=tk_lp.view(4, 11, k_top),
        tail_prob=tail_p.view(4, 11),
    )

    def make_model_tuple(prev_weights: Path | None):
        m = TinyChainLM()
        inject_lora(m, target_suffixes=("q_proj",), rank=4, alpha=8.0)
        if prev_weights is not None:
            m.load_state_dict(torch.load(prev_weights, map_location="cpu", weights_only=True))
        else:
            m.load_state_dict(frozen_base_sd)
        return m, m.forward_hidden, m.head.weight

    warm_started_paths: list[Path | None] = []

    def s1_factory(prev: Path | None):
        warm_started_paths.append(prev)
        return SftPreferenceRecipe(
            model_builder=lambda: make_model_tuple(prev),
            train_batches=[sft_batch],
            eval_slices={"domain_a": [sft_batch], "general": [sft_batch]},
            chunk_size=32,
        )

    def s2_factory(prev: Path | None):
        warm_started_paths.append(prev)
        return OfflineTopKDistillRecipe(
            model_builder=lambda: make_model_tuple(prev),
            train_batches=[kd_batch],
            eval_slices={"domain_a": [sft_batch], "general": [sft_batch]},
            alpha_kl=0.5,
            chunk_size=32,
        )

    out_root = tmp_path / "clean_chain"
    stages = [
        PipelineStageSpec(
            name="stage1_sft",
            config=RunConfig(
                run_dir=out_root / "s1",
                total_steps=10,
                lr=8e-3,
                eval_every=5,
                ckpt_every=5,
                higher_is_better=True,
            ),
            recipe_factory=s1_factory,
        ),
        PipelineStageSpec(
            name="stage2_offline_kd",
            config=RunConfig(
                run_dir=out_root / "s2",
                total_steps=10,
                lr=5e-3,
                eval_every=5,
                ckpt_every=5,
                higher_is_better=True,
            ),
            recipe_factory=s2_factory,
        ),
    ]

    def eval_sd(sd: dict[str, torch.Tensor]) -> SliceScores:
        m, _, _ = make_model_tuple(None)
        m.load_state_dict(sd)
        with torch.no_grad():
            h = m.forward_hidden(ids[:, :-1])
            ce = float(chunked_linear_cross_entropy(h, m.head.weight, ids[:, 1:], chunk_size=32).item())
        sc = -ce
        return SliceScores(
            step=1,
            primary=sc,
            slices={
                "domain_a": SliceMetric(score=sc, count=48),
                "general": SliceMetric(score=sc, count=48),
            },
        )

    chainer = AutonomousStageChainer(
        pipeline_id="myron-chain-demo",
        output_root=out_root,
        leak_guard=guard,
        corpus_rows=[{"prompt": "Write a clean binary search in Python."}],
    )
    receipt = chainer.execute(
        stages=stages,
        base_state_dict_fn=lambda: frozen_base_sd,
        wise_ft_grid=[
            {"attn": 0.5, "other": 0.5},
            {"attn": 0.85, "other": 0.85},
            {"attn": 1.0, "other": 1.0},
        ],
        group_classifier=lambda name: "attn" if "q_proj" in name else "other",
        slice_evaluator_fn=eval_sd,
        final_parity_fn=lambda _: ParityReport(
            passed=True,
            max_state_abs_err=0.0,
            max_top5_logprob_err=1e-6,
            greedy_match_rate=1.0,
            max_mismatch_tie_margin=0.0,
            detail="OK",
        ),
    )

    assert warm_started_paths[0] is None
    assert warm_started_paths[1] is not None and warm_started_paths[1].exists()
    assert receipt.audit_passed is True
    assert receipt.final_serving_parity_passed is True
    assert set(receipt.stage_receipts.keys()) == {"stage1_sft", "stage2_offline_kd"}

    seal_dir = out_root / "sealed_checkpoint" / "v1"
    ok, errs = verify_sha256_manifest(seal_dir)
    assert ok, f"Manifest verification failed: {errs}"
    assert (out_root / "pipeline_receipt.json").exists()


@pytest.mark.skipif(not mlx_available(), reason="Apple MLX not installed in current Python env")
def test_mlx_engine_runner_shared_contract_smoke(tmp_path: Path) -> None:
    import mlx.core as mx
    import mlx.nn as mnn

    from myron.backends.mlx_metal.runner import MlxTrainState

    class TinyMlxModel(mnn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = mnn.Linear(8, 4)

        def __call__(self, x):
            return self.proj(x)

    x_b = mx.ones((4, 8))
    y_b = mx.array([0, 1, 2, 3])

    class TinyMlxRecipe:
        def build_state(self, cfg: RunConfig) -> MlxTrainState:
            return MlxTrainState(model=TinyMlxModel())

        def build_data(self, cfg: RunConfig):
            return [(x_b, y_b)], {"val": [(x_b, y_b)]}

        def parity_gate(self, state: MlxTrainState) -> ParityReport:
            return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

        def forward_and_loss(self, state: MlxTrainState, batch):
            logits = state.model(batch[0])
            loss = mx.mean(mnn.losses.cross_entropy(logits, batch[1]))
            return loss, {"ce": 0.0}

        def evaluate_slice(self, state: MlxTrainState, name: str, batches) -> SliceMetric:
            tot = 0.0
            for bx, by in batches:
                loss = mx.mean(mnn.losses.cross_entropy(state.model(bx), by))
                mx.eval(loss)
                tot += -float(loss.item())
            return SliceMetric(score=tot, count=4)

    cfg = RunConfig(
        run_dir=tmp_path / "mlx_smoke",
        total_steps=6,
        lr=2e-2,
        eval_every=3,
        ckpt_every=3,
        higher_is_better=True,
    )
    runner = MlxEngineRunner(cfg, lock_path=tmp_path / "mlx.lock")
    rec = runner.run(TinyMlxRecipe())
    assert rec.completed_steps == 6
    assert (cfg.run_dir / "best" / "weights.safetensors").exists()
