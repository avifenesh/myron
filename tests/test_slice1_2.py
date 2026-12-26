"""Deterministic unit, gradient-parity, leak-guard, pareto-gate, and kill/resume tests for Slices 1 & 2."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from myron.adapters import DeltaSidecar, LoRALinear, disable_adapters, inject_lora
from myron.backends.torch_cuda import CudaEngineRunner, LengthMatchedGroupSampler
from myron.backends.torch_cuda.kernels import chunked_linear_cross_entropy, fused_shortlist_topk_kl
from myron.backends.torch_cuda.samplers import measure_step_bubble
from myron.contracts import (
    LeakageGuard,
    ParityProbe,
    ValDeltaGate,
    build_sha256_manifest,
    load_topk_shard,
    pack_topk_logits,
    save_topk_shard,
    unpack_topk_logits,
    verify_serving_parity,
)
from myron.protocol import RunConfig, SliceMetric, SliceScores
from myron.recipes import PreferenceBatch, SftBatch, SftPreferenceRecipe
from myron.weight_ops import CpuEmaTracker, layerwise_wise_ft, sweep_layerwise_wise_ft, uniform_swa_soup


def test_leakage_guard_catches_shingles_audio_and_group_overlap(tmp_path: Path) -> None:
    guard = LeakageGuard(shingle_k=12, allowed_licenses={"Apache-2.0", "CC-BY-4.0"})
    eval_doc = " ".join(f"tok{i}" for i in range(40))
    eval_pcm = (np.sin(np.linspace(0, 50, 1600)) * 12000).astype(np.int16)

    guard.register_held_out_text(eval_doc, group_id="session_eval_01")
    guard.register_held_out_audio(eval_pcm, group_id="audio_eval_01")

    clean_rows = [
        {"split": "train", "group_id": "g_tr_1", "license": "Apache-2.0", "text": "completely disjoint training sentence alpha"},
        {"split": "val", "group_id": "g_va_1", "license": "CC-BY-4.0", "text": "completely disjoint validation sentence beta"},
        {"split": "train", "group_id": "g_tr_2", "license": "Apache-2.0", "text": "", "is_nonspeech": True},
    ]
    clean_receipt = guard.audit_rows(clean_rows, dataset_dir=tmp_path)
    assert clean_receipt.passed is True

    leaked_rows = [
        # Shares a 15-word span with eval_doc -> 12-gram shingle leak!
        {"split": "train", "group_id": "g_shared", "license": "Apache-2.0", "text": "prefix words " + " ".join(f"tok{i}" for i in range(10, 25))},
        # Overlaps group_id between train and val
        {"split": "val", "group_id": "g_shared", "license": "MIT-unknown", "text": "val text"},
        # Non-speech clip with non-empty transcript
        {"split": "train", "group_id": "g_ns", "license": "Apache-2.0", "text": "hallucinated label", "is_nonspeech": True},
        # Audio PCM MD5 collision
        {"split": "train", "group_id": "g_aud", "license": "Apache-2.0", "text": "clean speech", "audio_id": "clip_leak"},
    ]
    bad_receipt = guard.audit_rows(leaked_rows, audio_lookup={"clip_leak": eval_pcm})
    assert bad_receipt.passed is False
    assert bad_receipt.shingle_hits == 1
    assert bad_receipt.train_val_group_overlap == 1
    assert bad_receipt.pcm_md5_hits == 1
    assert bad_receipt.nonspeech_nonempty_hits == 1
    assert "MIT-unknown" in bad_receipt.disallowed_licenses


def test_bit_packed_topk_shard_compression_and_accuracy(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    t_len, k_top, vocab_size = 256, 128, 248_320
    tokens = rng.integers(0, vocab_size, size=(t_len,), dtype=np.int32)
    mask = rng.integers(0, 2, size=(t_len,), dtype=np.uint8)

    # Generate realistic Zipf-like teacher top-128 probabilities leaving ~2-5% tail mass
    raw_scores = -np.sort(rng.exponential(scale=2.2, size=(t_len, k_top)), axis=-1)[:, ::-1]
    probs = np.exp(raw_scores)
    probs = probs / (np.sum(probs, axis=-1, keepdims=True) * 1.035)
    logp = np.log(probs).astype(np.float32)
    # Include high vocab IDs > 65535 to test uint24 encoding
    ids = rng.integers(0, vocab_size, size=(t_len, k_top), dtype=np.int64)

    shard = pack_topk_logits(tokens, mask, ids, logp)
    ratio = shard.compression_ratio_vs_fp16(vocab_size)
    assert ratio > 950.0, f"Expected >950x compression vs dense fp16 248K vocab, got {ratio:.1f}x"

    shard_file = tmp_path / "shard_000.safetensors"
    save_topk_shard(shard, shard_file)
    reloaded = load_topk_shard(shard_file)
    u_ids, u_logp, u_tail = unpack_topk_logits(reloaded)

    assert np.array_equal(u_ids, ids)
    total_mass = np.sum(np.exp(u_logp), axis=-1) + u_tail
    assert np.allclose(total_mass, 1.0, atol=1e-4)
    mae_nats = float(np.mean(np.abs(u_logp - logp)))
    assert mae_nats < 0.025, f"Expected <0.025 nat MAE, got {mae_nats:.4f}"


def test_val_delta_gate_holds_on_single_slice_regression() -> None:
    gate = ValDeltaGate(higher_is_better=True)
    s0 = SliceScores(
        step=0,
        primary=4.166,
        slices={
            "agentic": SliceMetric(score=4.100, count=115),
            "prose": SliceMetric(score=3.950, count=110),
            "long_ctx_4k_plus": SliceMetric(score=4.020, count=64),  # <75 -> -0.020 tol
        },
    )
    d0 = gate.evaluate(s0)
    assert d0.promote_best is True

    # Step 100: agentic jumps +0.080 pulling primary up, but prose drops -0.025 (< -0.012 tol) -> HOLD!
    s100 = SliceScores(
        step=100,
        primary=4.190,
        slices={
            "agentic": SliceMetric(score=4.180, count=115),
            "prose": SliceMetric(score=3.925, count=110),
            "long_ctx_4k_plus": SliceMetric(score=4.005, count=64),  # -0.015 > -0.020 (ok)
        },
    )
    d100 = gate.evaluate(s100)
    assert d100.promote_best is False
    assert d100.save_best_raw is True
    assert len(d100.breaches) == 1 and d100.breaches[0][0] == "prose"
    assert "HOLD:prose" in d100.format_log_line()


def test_parity_gate_near_tie_vs_real_divergence() -> None:
    rng = np.random.default_rng(11)
    state_a = rng.standard_normal((16, 64)).astype(np.float32)
    state_b = state_a + 1e-5
    ids_a = np.tile(np.arange(5), (50, 1))
    ids_b = ids_a.copy()
    lp_a = np.tile(np.array([-0.20, -1.80, -3.10, -4.00, -5.00], dtype=np.float32), (50, 1))
    lp_b = lp_a.copy()

    # Position 7 has a genuine 0.01-nat near-tie where top-1 and top-2 swap
    lp_a[7] = np.array([-0.72, -0.73, -3.0, -4.0, -5.0], dtype=np.float32)
    lp_b[7] = np.array([-0.715, -0.725, -3.0, -4.0, -5.0], dtype=np.float32)
    ids_b[7, 0], ids_b[7, 1] = ids_a[7, 1], ids_a[7, 0]

    ok = verify_serving_parity(ParityProbe(state_a, ids_a, lp_a), ParityProbe(state_b, ids_b, lp_b))
    assert ok.passed is True

    # Introduce an unexplained non-tie swap (1.6 nat margin!) -> must FAIL
    ids_bad = ids_b.copy()
    ids_bad[12, 0] = 99
    bad = verify_serving_parity(ParityProbe(state_a, ids_a, lp_a), ParityProbe(state_b, ids_bad, lp_b))
    assert bad.passed is False


def test_length_matched_sampler_eliminates_straggler_bubble() -> None:
    rng = random.Random(99)
    # Skewed distribution from 512 to 16,384 tokens across 512 samples, 4 ranks, bs=2
    lengths = [int(512 * (2 ** rng.uniform(0, 5))) for _ in range(512)]
    naive_order = list(range(512))
    naive_rep = measure_step_bubble(naive_order, lengths, world_size=4, per_rank_batch_size=2)

    sampler = LengthMatchedGroupSampler(lengths, world_size=4, per_rank_batch_size=2, seed=99)
    matched_order = sampler.build_epoch_order(epoch=0)
    matched_rep = measure_step_bubble(matched_order, lengths, world_size=4, per_rank_batch_size=2)

    assert naive_rep.straggler_bubble_fraction > 0.30
    assert matched_rep.straggler_bubble_fraction < 0.025
    assert (naive_rep.straggler_bubble_fraction / matched_rep.straggler_bubble_fraction) > 12.0


def test_chunked_linear_ce_exact_gradient_parity() -> None:
    torch.manual_seed(17)
    n_tok, d_model, vocab = 97, 48, 512
    h_ref = torch.randn(n_tok, d_model, dtype=torch.float32, requires_grad=True)
    w_ref = torch.randn(vocab, d_model, dtype=torch.float32, requires_grad=True)
    b_ref = torch.randn(vocab, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, vocab, (n_tok,))
    targets[::5] = -100

    loss_ref = F.cross_entropy(F.linear(h_ref, w_ref, b_ref), targets, ignore_index=-100)
    loss_ref.backward()

    h_k = h_ref.detach().clone().requires_grad_(True)
    w_k = w_ref.detach().clone().requires_grad_(True)
    b_k = b_ref.detach().clone().requires_grad_(True)
    loss_k = chunked_linear_cross_entropy(h_k, w_k, targets, bias=b_k, ignore_index=-100, chunk_size=19)
    loss_k.backward()

    assert torch.allclose(loss_k, loss_ref, atol=1e-6)
    assert torch.allclose(h_k.grad, h_ref.grad, atol=1e-6)
    assert torch.allclose(w_k.grad, w_ref.grad, atol=1e-6)
    assert torch.allclose(b_k.grad, b_ref.grad, atol=1e-6)


@pytest.mark.parametrize("temperature", [1.0, 2.0])
def test_fused_shortlist_topk_kl_analytical_gradient_parity(temperature: float) -> None:
    torch.manual_seed(23)
    n_tok, d_model, vocab, k_top = 65, 32, 300, 24
    alpha_kl = 0.65

    h_ref = torch.randn(n_tok, d_model, dtype=torch.float32, requires_grad=True)
    w_ref = torch.randn(vocab, d_model, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, vocab, (n_tok,))
    targets[0::7] = -100

    # Build normalized teacher top-K + non-zero tail mass
    t_logits = torch.randn(n_tok, vocab, dtype=torch.float32) / temperature
    t_logp_full = F.log_softmax(t_logits, dim=-1)
    tk_lp, tk_ids = torch.topk(t_logp_full, k=k_top, dim=-1)
    p_tk = tk_lp.exp()
    t_tail = (1.0 - p_tk.sum(dim=-1)).clamp(min=0.0)

    # Autograd reference of bucketed Top-K + Tail KL + Hard CE
    z_ref = F.linear(h_ref, w_ref)
    valid = targets != -100
    ce_ref = F.cross_entropy(z_ref, targets, ignore_index=-100)

    u_ref = z_ref / temperature
    logq_full = F.log_softmax(u_ref, dim=-1)
    logq_tk = logq_full.gather(1, tk_ids)
    q_tk = logq_tk.exp()
    q_tail = (1.0 - q_tk.sum(dim=-1)).clamp(min=1e-7)
    kl_rows = (
        (p_tk * (tk_lp - logq_tk)).sum(dim=-1)
        + t_tail * (torch.log(t_tail.clamp(min=1e-12)) - torch.log(q_tail))
    ) * (temperature**2)
    kl_ref = kl_rows[valid].mean()
    tot_ref = (1.0 - alpha_kl) * ce_ref + alpha_kl * kl_ref
    tot_ref.backward()

    h_k = h_ref.detach().clone().requires_grad_(True)
    w_k = w_ref.detach().clone().requires_grad_(True)
    out_k = fused_shortlist_topk_kl(
        h_k,
        w_k,
        targets,
        tk_ids,
        tk_lp,
        t_tail,
        alpha_kl=alpha_kl,
        temperature=temperature,
        shortlist_m=16,
        chunk_size=17,
    )
    out_k.total_loss.backward()

    assert torch.allclose(out_k.total_loss, tot_ref, atol=1e-5)
    assert torch.allclose(out_k.ce_loss, ce_ref, atol=1e-5)
    assert torch.allclose(out_k.kl_loss, kl_ref, atol=1e-5)
    assert torch.allclose(h_k.grad, h_ref.grad, atol=1e-5)
    assert torch.allclose(w_k.grad, w_ref.grad, atol=1e-5)
    assert out_k.shortlist_ids.shape == (n_tok, 16)


def test_adapters_sidecar_zero_init_and_wise_ft() -> None:
    torch.manual_seed(31)
    x = torch.randn(2, 10, 32)
    sidecar = DeltaSidecar(hidden_size=32, bottleneck=8)
    y0, st = sidecar(x)
    # Exact 0.0 residual at initialization
    assert torch.equal(y0, x)
    assert st.shape == (2, 8)

    class TinyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(32, 32)
            self.v_proj = nn.Linear(32, 32)

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return self.v_proj(F.silu(self.q_proj(inp)))

    blk = TinyBlock()
    base_y = blk(x).detach()
    replaced = inject_lora(blk, target_suffixes=("q_proj", "v_proj"), rank=4, use_dora=True)
    assert replaced == 2
    assert isinstance(blk.q_proj, LoRALinear)

    # Perturb LoRA B so adapter output differs from base, then verify disable_adapters() restores base
    with torch.no_grad():
        blk.q_proj.lora_b.normal_(0, 0.2)
    adapted_y = blk(x).detach()
    assert not torch.allclose(adapted_y, base_y)
    with disable_adapters(blk):
        restored_y = blk(x).detach()
    assert torch.allclose(restored_y, base_y, atol=1e-6)

    # SWA soup + Layer-Wise WiSE-FT sweep
    sd_base = {"tower.w": torch.zeros(4, 4), "lm.w": torch.zeros(4, 4)}
    sd_ft1 = {"tower.w": torch.ones(4, 4) * 2.0, "lm.w": torch.ones(4, 4) * 4.0}
    sd_ft2 = {"tower.w": torch.ones(4, 4) * 4.0, "lm.w": torch.ones(4, 4) * 6.0}
    soup = uniform_swa_soup([sd_ft1, sd_ft2])
    assert torch.allclose(soup["tower.w"], torch.ones(4, 4) * 3.0)
    assert torch.allclose(soup["lm.w"], torch.ones(4, 4) * 5.0)

    merged = layerwise_wise_ft(
        sd_base,
        soup,
        {"tower": 0.5, "lm": 0.8},
        lambda k: "tower" if k.startswith("tower") else "lm",
    )
    assert torch.allclose(merged["tower.w"], torch.ones(4, 4) * 1.5)
    assert torch.allclose(merged["lm.w"], torch.ones(4, 4) * 4.0)


def test_cuda_runner_bit_exact_mid_run_kill_and_resume_and_manifest(tmp_path: Path) -> None:
    class ToyBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(64, 24)
            self.q_proj = nn.Linear(24, 24)
            self.head = nn.Linear(24, 64, bias=False)

    def make_model():
        torch.manual_seed(101)
        m = ToyBackbone()
        inject_lora(m, target_suffixes=("q_proj",), rank=4, alpha=8.0)
        return m, lambda ids: m.q_proj(m.emb(ids)), m.head.weight

    torch.manual_seed(202)
    batches = [
        SftBatch(
            input_ids=torch.randint(0, 64, (4, 12)),
            labels=torch.randint(0, 64, (4, 12)),
        )
        for _ in range(10)
    ]
    pref_batch = PreferenceBatch(
        chosen_ids=torch.randint(0, 64, (2, 10)),
        chosen_labels=torch.randint(0, 64, (2, 10)),
        rejected_ids=torch.randint(0, 64, (2, 10)),
        rejected_labels=torch.randint(0, 64, (2, 10)),
    )
    # Two preference batches so with grad_accum=2 every step holds one kind: SftPreferenceRecipe refuses a
    # step that mixes preference pairs and SFT tokens (no common loss unit).
    train_stream = batches[:4] + [pref_batch, pref_batch] + batches[4:]
    eval_slices = {"core": batches[:2], "prose": batches[2:4]}

    # 1. Uninterrupted 8-step run
    dir_full = tmp_path / "run_full"
    cfg_full = RunConfig(
        run_dir=dir_full,
        total_steps=8,
        lr=1e-3,
        warmup_steps=2,
        grad_accum=2,
        eval_every=4,
        ckpt_every=4,
        ema_decay=0.95,
        seed=555,
    )
    rec_full = CudaEngineRunner(cfg_full).run(
        SftPreferenceRecipe(make_model, train_stream, eval_slices, chunk_size=16, use_ref_dpo=True)
    )
    assert rec_full.completed_steps == 8

    # 2. Interrupted at step 4 (stop_at_step=4, keeping 8-step LR horizon) -> resumed in fresh runner
    dir_res = tmp_path / "run_resume"
    cfg_part1 = RunConfig(
        run_dir=dir_res,
        total_steps=8,
        stop_at_step=4,
        lr=1e-3,
        warmup_steps=2,
        grad_accum=2,
        eval_every=4,
        ckpt_every=4,
        ema_decay=0.95,
        seed=555,
    )
    rec_p1 = CudaEngineRunner(cfg_part1).run(
        SftPreferenceRecipe(make_model, train_stream, eval_slices, chunk_size=16, use_ref_dpo=True)
    )
    assert rec_p1.completed_steps == 4

    cfg_part2 = RunConfig(
        run_dir=dir_res,
        total_steps=8,
        lr=1e-3,
        warmup_steps=2,
        grad_accum=2,
        eval_every=4,
        ckpt_every=4,
        ema_decay=0.95,
        seed=555,
    )
    rec_p2 = CudaEngineRunner(cfg_part2).run(
        SftPreferenceRecipe(make_model, train_stream, eval_slices, chunk_size=16, use_ref_dpo=True)
    )
    assert rec_p2.completed_steps == 8
    assert abs(rec_full.final_loss - rec_p2.final_loss) < 1e-7

    manifest = build_sha256_manifest(dir_res / "best", asset_id="toy-sft-best", kind="checkpoints")
    assert manifest["file_count"] == 1
    assert (dir_res / "best" / "MANIFEST.json").exists()


def test_payload_token_weights_exact_gradient_parity() -> None:
    torch.manual_seed(99)
    bsz, seq, d_m, vocab = 2, 17, 16, 128
    h1 = torch.randn(bsz, seq, d_m, requires_grad=True)
    w1 = torch.randn(vocab, d_m, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)

    targets = torch.randint(0, vocab, (bsz, seq))
    targets[0, :4] = -100
    tok_w = torch.ones((bsz, seq), dtype=torch.float32)
    tok_w[:, -5:] = 3.5

    loss_chunked = chunked_linear_cross_entropy(h1, w1, targets, chunk_size=7, token_weights=tok_w)
    loss_chunked.backward()

    raw_ce = F.cross_entropy(F.linear(h2, w2).view(-1, vocab), targets.view(-1), ignore_index=-100, reduction="none")
    eff_w = tok_w.view(-1) * (targets.view(-1) != -100).float()
    loss_ref = (raw_ce * eff_w).sum() / eff_w.sum()
    loss_ref.backward()

    assert torch.allclose(loss_chunked, loss_ref, atol=1e-6)
    assert torch.allclose(h1.grad, h2.grad, atol=1e-5)  # type: ignore[arg-type]
    assert torch.allclose(w1.grad, w2.grad, atol=1e-5)  # type: ignore[arg-type]


def test_lora_wise_ft_exact_linear_weight_interpolation() -> None:
    from myron.adapters import extract_trainable_state_dict
    from myron.weight_ops import lora_wise_ft

    torch.manual_seed(123)
    base_lin = nn.Linear(16, 16, bias=False)
    w0 = base_lin.weight.detach().clone()
    lora_mod = LoRALinear(base_lin, rank=4, alpha=8.0)
    with torch.no_grad():
        lora_mod.lora_b.normal_(0, 0.3)
    w_ft = w0 + lora_mod.delta_weight(dtype=torch.float32)

    sd = extract_trainable_state_dict(lora_mod)
    alpha = 0.75
    scaled_sd = lora_wise_ft(sd, {"attn": alpha}, lambda _: "attn")
    lora_mod.load_state_dict(scaled_sd, strict=False)
    w_interp = w0 + lora_mod.delta_weight(dtype=torch.float32)
    w_expected = (1.0 - alpha) * w0 + alpha * w_ft
    assert torch.allclose(w_interp, w_expected, atol=1e-6)


def test_shortlist_kl_selective_token_alpha_and_weights_grad_parity() -> None:
    torch.manual_seed(2026)
    bsz, seq, d_m, vocab, k_top = 2, 11, 16, 96, 12
    targets = torch.randint(0, vocab, (bsz, seq))
    targets[0, :3] = -100

    teacher_logits = torch.randn(bsz, seq, vocab) * 1.4
    teacher_lp = F.log_softmax(teacher_logits, dim=-1)
    topk_lp, topk_ids = torch.topk(teacher_lp, k=k_top, dim=-1)
    tail_prob = (1.0 - topk_lp.exp().sum(dim=-1)).clamp(0.0, 1.0)

    tok_w = torch.ones((bsz, seq), dtype=torch.float32)
    tok_w[:, -4:] = 2.8
    tok_alpha = torch.full((bsz, seq), 0.05, dtype=torch.float32)
    tok_alpha[1, :] = 0.45
    tok_alpha[0, -4:] = 0.22

    for temp in (1.0, 1.4):
        h1 = torch.randn(bsz, seq, d_m, requires_grad=True)
        w1 = torch.randn(vocab, d_m, requires_grad=True)
        h2 = h1.detach().clone().requires_grad_(True)
        w2 = w1.detach().clone().requires_grad_(True)

        out = fused_shortlist_topk_kl(
            h1,
            w1,
            targets,
            topk_ids,
            topk_lp,
            tail_prob,
            alpha_kl=0.5,
            temperature=temp,
            chunk_size=5,
            token_weights=tok_w,
            token_alpha_kl=tok_alpha,
        )
        out.total_loss.backward()

        z_ref = F.linear(h2, w2)
        ce_vec = F.cross_entropy(z_ref.view(-1, vocab), targets.view(-1), ignore_index=-100, reduction="none")
        logq_t = F.log_softmax(z_ref / temp, dim=-1)
        logq_k = logq_t.gather(-1, topk_ids)
        q_k = logq_k.exp()
        p_k = topk_lp.exp()
        q_tail = (1.0 - q_k.sum(dim=-1)).clamp(min=1e-7, max=1.0)
        kl_vec = (
            (p_k * (topk_lp - logq_k)).sum(dim=-1)
            + tail_prob * (torch.log(tail_prob.clamp(min=1e-12)) - torch.log(q_tail))
        ).view(-1) * (temp * temp)
        eff_w = tok_w.view(-1) * (targets.view(-1) != -100).float()
        a_flat = tok_alpha.view(-1)
        loss_ref = (((1.0 - a_flat) * ce_vec + a_flat * kl_vec) * eff_w).sum() / eff_w.sum()
        loss_ref.backward()

        assert torch.allclose(out.total_loss, loss_ref, atol=1e-5)
        assert torch.allclose(h1.grad, h2.grad, atol=1e-5)  # type: ignore[arg-type]
        assert torch.allclose(w1.grad, w2.grad, atol=1e-5)  # type: ignore[arg-type]
