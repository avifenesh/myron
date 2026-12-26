"""Deterministic unit and convergence tests for Slice 3 (4-regime distillation + ULD)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from myron.adapters import inject_lora
from myron.backends.torch_cuda import CudaEngineRunner
from myron.backends.torch_cuda.kernels import (
    align_token_byte_spans,
    build_vocab_overlap_table,
    hybrid_cross_tokenizer_uld_loss,
)
from myron.contracts import pack_topk_logits, save_topk_shard
from myron.protocol import RunConfig
from myron.recipes import (
    NudgePromptItem,
    OfflineTopKBatch,
    OfflineTopKDistillRecipe,
    OnPolicyDistillBatch,
    OnlineOnPolicyDistillRecipe,
    SftBatch,
    SftPreferenceRecipe,
    SurgicalNudgeHarvester,
    compute_smpo_loss,
    encode_repaired_traces_to_batches,
    shard_to_offline_batch,
)


def test_cross_tokenizer_byte_span_alignment_full_coverage() -> None:
    # Text: "unbelievable performance!" (25 UTF-8 bytes)
    # Teacher pieces: ["un", "believ", "able", " perform", "ance", "!"] -> [2, 6, 4, 8, 4, 1]
    # Student pieces: ["unbel", "ievable", " per", "form", "ance!"]     -> [5, 7, 4, 4, 5]
    t_lens = [2, 6, 4, 8, 4, 1]
    s_lens = [5, 7, 4, 4, 5]
    spans = align_token_byte_spans(t_lens, s_lens)

    # Synchronized boundaries occur after "unbelievable" (12 B), " perform" (20 B), and "ance!" (25 B)
    assert len(spans) == 3
    assert (spans[0].t_start, spans[0].t_end, spans[0].s_start, spans[0].s_end) == (0, 3, 0, 2)
    assert (spans[1].t_start, spans[1].t_end, spans[1].s_start, spans[1].s_end) == (3, 4, 2, 4)
    assert (spans[2].t_start, spans[2].t_end, spans[2].s_start, spans[2].s_end) == (4, 6, 4, 5)


def test_hybrid_cross_tokenizer_uld_loss_converges_across_different_vocabs() -> None:
    torch.manual_seed(12)
    v_teacher, v_student, d_model, k_top = 180, 120, 32, 16

    # 40 shared surface pieces mapped across completely different token indices
    t_vocab = {f"piece_{i}": i * 2 for i in range(40)}
    s_vocab = {f"piece_{i}": 119 - i for i in range(40)}
    t2s_map = build_vocab_overlap_table(t_vocab, s_vocab, v_teacher)
    assert int((t2s_map >= 0).sum().item()) == 40

    t_byte_lens = [3, 4, 5, 2, 6, 4]  # sum = 24
    s_byte_lens = [7, 5, 8, 4]  # sum = 24 -> sync at 0 (start), 7 (t=2,s=1), 12 (t=3,s=2), 20 (t=5,s=3)
    spans = align_token_byte_spans(t_byte_lens, s_byte_lens)
    assert len(spans) == 4

    # Fixed sharp teacher Top-K distribution (scale 2.8) so student moves from uniform -> structured
    t_logits = torch.randn(len(t_byte_lens), v_teacher) * 2.8
    t_lp_full = F.log_softmax(t_logits, dim=-1)
    tk_lp, tk_ids = torch.topk(t_lp_full, k=k_top, dim=-1)
    t_tail = (1.0 - tk_lp.exp().sum(dim=-1)).clamp(min=0.0)

    s_targets = torch.randint(0, v_student, (len(s_byte_lens),))
    student_net = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
    student_head = nn.Linear(d_model, v_student, bias=False)
    nn.init.normal_(student_head.weight, std=0.02)  # Uniform initial student distribution
    x_in = torch.randn(len(s_byte_lens), d_model)

    opt = torch.optim.AdamW(list(student_net.parameters()) + list(student_head.parameters()), lr=2e-2)
    first_out = None
    last_out = None
    for _ in range(40):
        opt.zero_grad()
        h = student_net(x_in)
        out = hybrid_cross_tokenizer_uld_loss(
            student_hidden=h,
            student_lm_head=student_head.weight,
            student_targets=s_targets,
            aligned_spans=spans,
            teacher_topk_ids=tk_ids,
            teacher_topk_logprobs=tk_lp,
            teacher_tail_prob=t_tail,
            t2s_vocab_map=t2s_map,
            alpha_uld=0.85,
        )
        if first_out is None:
            first_out = out
        last_out = out
        out.total_loss.backward()
        opt.step()

    assert first_out is not None and last_out is not None
    assert last_out.total_loss.detach().item() < first_out.total_loss.detach().item() * 0.45
    assert last_out.matched_kl_loss.item() < first_out.matched_kl_loss.item()
    assert last_out.ot_l1_loss.item() < first_out.ot_l1_loss.item()


def test_offline_topk_kd_beats_hard_sft_on_teacher_kl(tmp_path: Path) -> None:
    torch.manual_seed(404)
    vocab, d_model, seq_len, k_top = 96, 32, 24, 16

    class MiniLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, d_model)
            self.q_proj = nn.Linear(d_model, d_model)
            self.v_proj = nn.Linear(d_model, d_model)
            self.head = nn.Linear(d_model, vocab, bias=False)

        def backbone(self, ids: torch.Tensor) -> torch.Tensor:
            x = self.emb(ids)
            return x + self.v_proj(F.silu(self.q_proj(x)))

    # Construct a rich multi-modal teacher
    teacher = MiniLM()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Harvest 12 sequences into real bit-packed Top-K safetensors shards + matching SFT batches
    kd_batches: list[OfflineTopKBatch] = []
    sft_batches: list[SftBatch] = []
    held_out_inputs: list[torch.Tensor] = []

    for i in range(16):
        seq = torch.randint(0, vocab, (seq_len,))
        with torch.no_grad():
            z = F.linear(teacher.backbone(seq.unsqueeze(0))[0], teacher.head.weight) / 1.3
            lp_full = F.log_softmax(z, dim=-1)
            # Sample hard targets from teacher so hard labels are noisy 1-hot samples of P_teacher!
            sampled_next = torch.multinomial(lp_full[:-1].exp(), num_samples=1).squeeze(-1)
            seq_aligned = torch.cat([seq[:1], sampled_next], dim=0)

            # Recompute teacher distributions on seq_aligned
            z_al = F.linear(teacher.backbone(seq_aligned.unsqueeze(0))[0], teacher.head.weight) / 1.3
            lp_al = F.log_softmax(z_al, dim=-1)
            tk_lp, tk_ids = torch.topk(lp_al, k=k_top, dim=-1)

        if i < 12:
            mask_np = np.ones((seq_len,), dtype=np.uint8)
            mask_np[:4] = 0
            # Capture shard convention: tokens = ids[:-1], row t predicts ids[t+1], mask target-aligned.
            shard = pack_topk_logits(
                seq_aligned[:-1].numpy().astype(np.int32),
                mask_np[1:],
                tk_ids[:-1].numpy(),
                tk_lp[:-1].numpy(),
            )
            p_shard = tmp_path / f"s_{i}.safetensors"
            save_topk_shard(shard, p_shard)
            kd_b = shard_to_offline_batch(p_shard, next_token=int(seq_aligned[-1]))
            kd_batches.append(kd_b)
            sft_batches.append(SftBatch(input_ids=kd_b.input_ids, labels=kd_b.labels))
        else:
            held_out_inputs.append(seq_aligned.unsqueeze(0))

    def build_fresh_student():
        torch.manual_seed(808)
        st = MiniLM()
        inject_lora(st, target_suffixes=("q_proj", "v_proj"), rank=8, alpha=16.0)
        return st, st.backbone, st.head.weight

    def eval_held_out_kl(student: MiniLM) -> float:
        kl_tot = 0.0
        with torch.no_grad():
            for inp in held_out_inputs:
                p_log = F.log_softmax(F.linear(teacher.backbone(inp[:, :-1]), teacher.head.weight) / 1.3, dim=-1)
                q_log = F.log_softmax(F.linear(student.backbone(inp[:, :-1]), student.head.weight) / 1.3, dim=-1)
                kl = (p_log.exp() * (p_log - q_log)).sum(dim=-1).mean()
                kl_tot += float(kl.item())
        return kl_tot / len(held_out_inputs)

    # Train Arm A: Hard-Label SFT
    sft_recipe = SftPreferenceRecipe(build_fresh_student, sft_batches, {"val": sft_batches[:2]}, chunk_size=32)
    CudaEngineRunner(RunConfig(run_dir=tmp_path / "arm_sft", total_steps=36, lr=8e-3, warmup_steps=4, eval_every=18, ckpt_every=36, seed=1)).run(sft_recipe)
    m_sft, _, _ = build_fresh_student()
    m_sft.load_state_dict(torch.load(tmp_path / "arm_sft" / "best" / "weights.pt", weights_only=True))
    kl_after_sft = eval_held_out_kl(m_sft)

    # Train Arm B: Offline Bit-Packed Top-K KD (0 GiB teacher VRAM during training)
    kd_recipe = OfflineTopKDistillRecipe(build_fresh_student, kd_batches, {"val": sft_batches[:2]}, alpha_kl=0.85, chunk_size=32)
    CudaEngineRunner(RunConfig(run_dir=tmp_path / "arm_kd", total_steps=36, lr=8e-3, warmup_steps=4, eval_every=18, ckpt_every=36, seed=1)).run(kd_recipe)
    m_kd, _, _ = build_fresh_student()
    m_kd.load_state_dict(torch.load(tmp_path / "arm_kd" / "best" / "weights.pt", weights_only=True))
    kl_after_kd = eval_held_out_kl(m_kd)

    assert kl_after_kd < kl_after_sft, f"Expected Top-K KD KL ({kl_after_kd:.4f}) < Hard SFT KL ({kl_after_sft:.4f})"


def test_online_zero_vram_self_distillation_and_mid_cot_surgical_nudge(tmp_path: Path) -> None:
    # 1. Test 0-GiB disable_adapters() online context self-distillation
    torch.manual_seed(55)
    vocab, d_model = 48, 24

    class TinyStudent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, d_model)
            self.q_proj = nn.Linear(d_model, d_model)
            self.head = nn.Linear(d_model, vocab, bias=False)

        def backbone(self, ids: torch.Tensor) -> torch.Tensor:
            return self.q_proj(self.emb(ids))

    def make_student():
        torch.manual_seed(66)
        m = TinyStudent()
        inject_lora(m, target_suffixes=("q_proj",), rank=4, alpha=8.0)
        return m, m.backbone, m.head.weight

    opd_batches = [
        OnPolicyDistillBatch(
            prompt_ids=torch.randint(0, vocab, (2, 5)),
            static_completion_ids=torch.randint(0, vocab, (2, 6)),
            teacher_prefix_ids=torch.randint(0, vocab, (2, 9)),  # Privileged longer context!
        )
        for _ in range(4)
    ]
    val_b = [SftBatch(input_ids=torch.randint(0, vocab, (2, 10)), labels=torch.randint(0, vocab, (2, 10)))]
    opd_recipe = OnlineOnPolicyDistillRecipe(
        make_student,
        opd_batches,
        {"core": val_b},
        teacher_scorer=None,  # Uses disable_adapters() 0-GiB self-distill!
        eos_token_id=1,  # TinyStudent has no config; completion tokens after id 1 carry no loss
        lmbda_on_policy=0.5,
        k_top=12,
        chunk_size=16,
    )
    rec = CudaEngineRunner(
        RunConfig(run_dir=tmp_path / "opd", total_steps=6, lr=5e-3, warmup_steps=1, eval_every=3, ckpt_every=6)
    ).run(opd_recipe)
    assert rec.completed_steps == 6

    # 2. Test SurgicalNudgeHarvester -> SftBatch + PreferenceBatch -> SMPO loss
    class MockStudentCompletionServer:
        def complete_raw(self, raw_prompt_prefix: str, max_tokens: int) -> str:
            # Without surgical nudge, student makes a sign slip; with nudge inside <think>, finishes accurately!
            if "Check sign on -3 * -4" in raw_prompt_prefix:
                return "Wait: -3 * -4 = +12, so 10 + 12 = 22.</think>\n22"
            return "<think>\nStep 1: compute 10 + (-3 * -4).\nStep 2: -3 * -4 = -12, so 10 - 12 = -2.</think>\n-2"

    items = [
        NudgePromptItem(item_id="math_01", rendered_prompt="User: Compute 10 + (-3 * -4).\nAssistant: ", gold_target="22"),
    ]
    harvester = SurgicalNudgeHarvester(
        engine=MockStudentCompletionServer(),
        verifier_fn=lambda item, _cot, ans: ans.strip() == item.gold_target,
        nudger_fn=lambda _item, cot, _ans: (cot.splitlines()[0], "Check sign on -3 * -4 before adding to 10."),
        max_repairs=2,
    )
    summary = harvester.harvest(items)
    assert len(summary.first_pass_correct) == 0
    assert len(summary.repaired_traces) == 1
    assert summary.repaired_traces[0].attempts_used == 1
    assert "<think>" in summary.repaired_traces[0].repaired_completion

    sft_out, pref_out = encode_repaired_traces_to_batches(
        summary.repaired_traces,
        encode_fn=lambda s: [ord(c) % vocab for c in s],
    )
    assert len(sft_out) == 1 and len(pref_out) == 1
    assert int((sft_out[0].labels == -100).sum().item()) == len(items[0].rendered_prompt)

    st_m, bb_fn, head_w = make_student()
    smpo_loss, smpo_met = compute_smpo_loss(bb_fn, head_w, pref_out[0], chunk_size=32)
    smpo_loss.backward()
    assert "pref_loss" in smpo_met and smpo_loss.item() > 0.0
