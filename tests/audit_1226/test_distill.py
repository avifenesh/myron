"""Audit 2026-12-26, area `distill`: white-box distillation (offline top-K shards, online GKD/OPD, ULD).

References:
- Hinton et al. 2015 KD: KL(softmax(z_t/T) || softmax(z_s/T)) * T^2, both sides tempered.
- TRL 1.20 `GKDTrainer.generalized_jsd_loss` (beta=0 -> forward KL(teacher||student)) and
  `DistillationTrainer` (completion_mask covers tokens up to and including the first EOS).
- Agarwal et al. 2024 (GKD), Thinking Machines "On-Policy Distillation" (2025).
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from myron.backends.torch_cuda.kernels.shortlist_kl import fused_shortlist_topk_kl
from myron.backends.torch_cuda.kernels.uld_loss import align_token_byte_spans
from myron.backends.torch_cuda.runner import TorchTrainState
from myron.contracts.shard_format import (
    decode_u24,
    encode_u24,
    load_topk_shard,
    pack_topk_logits,
    save_topk_shard,
    unpack_topk_logits,
)
from myron.recipes.distill_offline import (
    OfflineTopKBatch,
    OfflineTopKDistillRecipe,
    shard_to_offline_batch,
)
from myron.recipes.distill_online import OnlineOnPolicyDistillRecipe, OnPolicyDistillBatch


def _bucket_kl(p_lp: torch.Tensor, p_tail: torch.Tensor, ids: torch.Tensor, logq_full: torch.Tensor) -> torch.Tensor:
    """Dense reference: KL over (top-K support + one tail bucket), forward direction teacher||student."""
    logq_k = logq_full.gather(-1, ids)
    q_tail = (1.0 - logq_k.exp().sum(-1)).clamp(min=1e-7)
    p_k = p_lp.exp()
    kl = (p_k * (p_lp - logq_k)).sum(-1)
    tail = torch.where(p_tail > 1e-8, p_tail * (p_tail.clamp(min=1e-12).log() - q_tail.log()), torch.zeros_like(p_tail))
    return kl + tail


def _state(model: nn.Module, backbone_fn, head_w: torch.Tensor) -> TorchTrainState:
    return TorchTrainState(model=model, extra={"backbone_fn": backbone_fn, "lm_head_weight": head_w, "logit_softcap": None})


# ---------------------------------------------------------------------------------------------
# FINDING distill-1: cross-tokenizer ULD reads the distributions one row too late.
# Spans from `align_token_byte_spans` are in token coordinates: teacher token t_start and student
# token s_start begin at the same byte. The distributions conditioned on the same byte prefix are
# the ones that PREDICT those tokens: teacher row t_start-1 and student row s_start-1 (row r of
# `backbone(ids[:, :-1])` predicts token r+1). The recipe/kernel use rows t_start and s_start, whose
# prefixes end after tokens of different byte length, so the matched-KL compares distributions over
# different contexts.
# ---------------------------------------------------------------------------------------------
def test_distill1_uld_span_rows_share_byte_prefix() -> None:
    torch.manual_seed(0)
    vocab = 32
    t_lens = [2, 6, 4, 8, 4, 1]  # "un|believ|able| perform|ance|!"
    s_lens = [5, 7, 4, 4, 5]  # "unbel|ievable| per|form|ance!"
    spans = align_token_byte_spans(t_lens, s_lens)
    total = sum(t_lens)
    # Oracle "byte-level" model: the next-token distribution is a function of the byte prefix length only.
    f = F.log_softmax(torch.randn(total + 1, vocab) * 2.0, dim=-1)
    t_end = np.cumsum(t_lens)  # byte end of teacher token r (prefix seen by row r)
    s_end = np.cumsum(s_lens)

    lt, ls = len(t_lens), len(s_lens)
    t_rows = torch.stack([f[int(t_end[r])] for r in range(lt - 1)])  # teacher rows 0..lt-2
    s_rows = torch.stack([f[int(s_end[r])] for r in range(ls - 1)])  # student rows 0..ls-2

    ids_full = torch.arange(vocab).expand(lt - 1, vocab)
    batch = OfflineTopKBatch(
        input_ids=torch.randint(0, vocab, (1, ls)),
        labels=torch.randint(0, vocab, (1, ls)),
        topk_ids=ids_full.unsqueeze(0).clone(),
        topk_logprobs=t_rows.unsqueeze(0).clone(),
        tail_prob=torch.zeros(1, lt - 1),
        aligned_spans=tuple(spans),
    )
    head = torch.eye(vocab)

    def backbone(ids: torch.Tensor) -> torch.Tensor:
        return s_rows[: ids.shape[1]].unsqueeze(0)

    recipe = OfflineTopKDistillRecipe(
        model_builder=lambda: (nn.Linear(1, 1), backbone, head),
        train_batches=[],
        eval_slices={},
        alpha_kl=1.0,
        t2s_vocab_map=torch.arange(vocab),
    )
    _, metrics = recipe.forward_and_loss(_state(nn.Linear(1, 1), backbone, head), batch)
    # Student == teacher on every shared byte prefix, so a correctly aligned ULD is exactly 0.
    assert metrics["matched_kl"] < 1e-5, f"matched_kl={metrics['matched_kl']:.4f} on identical byte-level models"
    assert metrics["ot_l1"] < 1e-5, f"ot_l1={metrics['ot_l1']:.4f} on identical byte-level models"


# ---------------------------------------------------------------------------------------------
# FINDING distill-2: offline recipe tempers only the student when temperature != 1.
# Shards hold T=1 teacher log-probs (capture_topk_shards has no temperature), but
# fused_shortlist_topk_kl divides only the student logits by T and multiplies by T^2.
# Hinton KD tempers both. With K = V (exact support) the recipe must equal the dense reference.
# ---------------------------------------------------------------------------------------------
def test_distill2_offline_temperature_tempers_teacher_too() -> None:
    # Fix chosen: the teacher is tempered at capture time (capture_topk_shards(temperature=T), recorded
    # in the manifest and carried as OfflineTopKBatch.teacher_temperature). Re-tempering a stored top-K
    # plus tail is not exact, so a T=1 shard trained at T=2 must raise instead of matching the
    # dense Hinton reference; the Hinton parity is asserted on a shard captured at T=2.
    torch.manual_seed(1)
    vocab, d, length, temp = 40, 16, 9, 2.0
    z_t = torch.randn(1, length - 1, vocab) * 3.0
    t_lp = F.log_softmax(z_t, dim=-1)  # what a T=1 shard stores
    ids = torch.arange(vocab).expand(1, length - 1, vocab).clone()
    h = torch.randn(1, length - 1, d)
    head = torch.randn(vocab, d) * 0.5
    in_ids = torch.randint(0, vocab, (1, length))
    labels = in_ids.clone()
    labels[:, :3] = -100

    def backbone(x: torch.Tensor) -> torch.Tensor:
        return h[:, : x.shape[1]]

    recipe = OfflineTopKDistillRecipe(lambda: (nn.Linear(1, 1), backbone, head), [], {}, alpha_kl=1.0, temperature=temp)
    batch_t1 = OfflineTopKBatch(input_ids=in_ids, labels=labels, topk_ids=ids, topk_logprobs=t_lp, tail_prob=torch.zeros(1, length - 1))
    with pytest.raises(ValueError, match="temperature"):
        recipe.forward_and_loss(_state(nn.Linear(1, 1), backbone, head), batch_t1)

    batch_tT = OfflineTopKBatch(
        input_ids=in_ids,
        labels=labels,
        topk_ids=ids,
        topk_logprobs=F.log_softmax(z_t / temp, dim=-1),
        tail_prob=torch.zeros(1, length - 1),
        teacher_temperature=temp,
    )
    loss, metrics = recipe.forward_and_loss(_state(nn.Linear(1, 1), backbone, head), batch_tT)

    z_s = h @ head.t()
    valid = labels[:, 1:] != -100
    p_T = F.log_softmax(z_t / temp, dim=-1)
    q_T = F.log_softmax(z_s / temp, dim=-1)
    ref = ((p_T.exp() * (p_T - q_T)).sum(-1) * temp * temp)[valid].mean()
    assert math.isclose(float(loss), float(ref), rel_tol=1e-3), f"recipe={float(loss):.5f} hinton_ref={float(ref):.5f}"


def _load_slice9_helpers():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "test_slice9_usability_hf_cli.py"
    spec = importlib.util.spec_from_file_location("_slice9_helpers", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_distill2_capture_records_temperature_and_load_refuses_mismatch(tmp_path: Path) -> None:
    import json

    from myron.data import capture_topk_shards, load_offline_topk_batches

    s9 = _load_slice9_helpers()
    torch.manual_seed(7)
    tok = s9._DeterministicWordTokenizer()
    teacher = s9._QwenStyleCausalLM(vocab=128, d=24)
    rows = [{"id": "a", "prompt": "add two", "response": "<think>1+1</think>2"}]
    sdir = tmp_path / "shards"
    temp = 2.0
    capture_topk_shards(teacher, tok, rows, sdir, top_k=128, batch_size=1, max_length=64, dtype=torch.float32, device="cpu", temperature=temp)
    assert json.loads((sdir / "shard_manifest.json").read_text())["temperature"] == temp
    (b,) = load_offline_topk_batches(sdir, tokenizer=tok, temperature=temp)
    assert b.teacher_temperature == temp
    with torch.no_grad():
        z = teacher(input_ids=b.input_ids[:, :-1]).logits.float()
    ref_lp = F.log_softmax(z / temp, -1)
    got = torch.full_like(ref_lp, float("-inf")).scatter(-1, b.topk_ids, b.topk_logprobs)
    assert float((got.exp() - ref_lp.exp()).abs().max()) < 2e-3  # int8 quantization of the shard
    with pytest.raises(ValueError, match="temperature"):
        load_offline_topk_batches(sdir, tokenizer=tok, temperature=1.0)


# ---------------------------------------------------------------------------------------------
# FINDING distill-3: on-policy rollouts are trained past EOS.
# greedy_or_sampled_rollout always generates `static_completion_ids.shape[1]` tokens and the recipe
# puts KD on every one of them. TRL DistillationTrainer/GKDTrainer mask completion tokens after the
# first EOS (completion_mask = idx <= first_eos_idx). Here the student emits EOS first, so only that
# one position should carry loss.
# ---------------------------------------------------------------------------------------------
def test_distill3_online_on_policy_masks_after_eos() -> None:
    torch.manual_seed(2)
    vocab, eos, comp_len = 16, 3, 4
    nxt = {2: eos, eos: 7, 7: 7}

    emb = nn.Embedding(vocab, vocab)
    with torch.no_grad():
        emb.weight.fill_(-10.0)
        for a, b in nxt.items():
            emb.weight[a, b] = 10.0
    head = torch.eye(vocab)

    def backbone(ids: torch.Tensor) -> torch.Tensor:
        return emb(ids)

    t_lp_fixed = F.log_softmax(torch.randn(1, comp_len, vocab) * 2.0, dim=-1)

    def teacher_scorer(full_ids: torch.Tensor, c_len: int):
        return torch.arange(vocab).expand(1, c_len, vocab).clone(), t_lp_fixed[:, :c_len], torch.zeros(1, c_len)

    kwargs = dict(
        model_builder=lambda: (emb, backbone, head),
        train_batches=[],
        eval_slices={},
        teacher_scorer=teacher_scorer,
        lmbda_on_policy=1.0,
        rollout_temperature=0.0,
    )
    try:
        recipe = OnlineOnPolicyDistillRecipe(**kwargs, eos_token_id=eos)  # type: ignore[arg-type]
    except TypeError:
        recipe = OnlineOnPolicyDistillRecipe(**kwargs)  # type: ignore[arg-type]
    batch = OnPolicyDistillBatch(prompt_ids=torch.tensor([[1, 2]]), static_completion_ids=torch.zeros(1, comp_len, dtype=torch.long))
    loss, _ = recipe.forward_and_loss(_state(emb, backbone, head), batch)

    rollout = torch.tensor([[eos, 7, 7, 7]])
    h_comp = backbone(torch.cat([batch.prompt_ids, rollout], 1)[:, :-1])[:, 1:]
    masked = rollout.clone()
    masked[:, 1:] = -100  # TRL: tokens after the first EOS carry no loss
    ref = fused_shortlist_topk_kl(h_comp, head, masked, torch.arange(vocab).expand(1, comp_len, vocab), t_lp_fixed, torch.zeros(1, comp_len), alpha_kl=1.0)
    assert math.isclose(float(loss), float(ref.total_loss), rel_tol=1e-4), (
        f"recipe={float(loss):.4f} (KD on 4 tokens incl. 3 post-EOS) vs eos-masked ref={float(ref.total_loss):.4f}"
    )


# ---------------------------------------------------------------------------------------------
# FINDING distill-4: two incompatible meanings of TopKShard.asst_mask / tokens.
# capture_topk_shards (the only engine writer, CLI `capture-topk`) stores tokens = ids[:-1] and
# asst_mask[t] = (labels[t+1] != -100), i.e. the mask is already shifted onto the target. The
# public decoder `shard_to_offline_batch` treats asst_mask as token-aligned and shifts again, so a
# capture shard decoded through it drops KD/CE on the first assistant token and adds one past the end.
# ---------------------------------------------------------------------------------------------
def test_distill4_shard_to_offline_batch_matches_capture_convention(tmp_path: Path) -> None:
    ids = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17]])
    labels = torch.tensor([[-100, -100, -100, 13, 14, 15, -100, -100]])
    rows = ids.shape[1] - 1
    k = 4
    topk_ids = np.tile(np.arange(k, dtype=np.int32), (rows, 1))
    topk_lp = np.log(np.full((rows, k), 0.2, dtype=np.float32))
    # Exactly what capture_topk_shards writes for one row:
    flat_toks = ids[:, :-1].reshape(-1).numpy().astype(np.int32)
    flat_mask = (labels[:, 1:].reshape(-1).numpy() != -100).astype(np.uint8)
    p = tmp_path / "batch_0000.safetensors"
    save_topk_shard(pack_topk_logits(flat_toks, flat_mask, topk_ids, topk_lp), p)
    b = shard_to_offline_batch(p)
    got_targets = b.labels[:, 1:][b.labels[:, 1:] != -100].tolist()
    want_targets = labels[:, 1:][labels[:, 1:] != -100].tolist()
    assert got_targets == want_targets, f"decoded KD targets {got_targets} != capture targets {want_targets}"


def test_distill1_uld_batched_rows_use_flattened_offsets() -> None:
    """B=2 with per-row span lists: row 1 must read its own previous-token rows, not row 0's."""
    torch.manual_seed(10)
    vocab = 24
    t_lens = [[3, 2, 4, 1], [1, 4, 2, 3]]
    s_lens = [[5, 2, 3], [2, 3, 5]]
    lt, ls = 4, 3
    f = [F.log_softmax(torch.randn(11, vocab) * 2.0, dim=-1) for _ in range(2)]
    t_rows = torch.stack([torch.stack([f[b][int(e)] for e in np.cumsum(t_lens[b])[: lt - 1]]) for b in range(2)])
    s_rows = torch.stack([torch.stack([f[b][int(e)] for e in np.cumsum(s_lens[b])[: ls - 1]]) for b in range(2)])
    spans = tuple(tuple(align_token_byte_spans(t_lens[b], s_lens[b])) for b in range(2))
    batch = OfflineTopKBatch(
        input_ids=torch.randint(0, vocab, (2, ls)),
        labels=torch.randint(0, vocab, (2, ls)),
        topk_ids=torch.arange(vocab).expand(2, lt - 1, vocab).clone(),
        topk_logprobs=t_rows,
        tail_prob=torch.zeros(2, lt - 1),
        aligned_spans=spans,
    )
    head = torch.eye(vocab)

    def backbone(ids: torch.Tensor) -> torch.Tensor:
        return s_rows[:, : ids.shape[1]]

    recipe = OfflineTopKDistillRecipe(lambda: (nn.Linear(1, 1), backbone, head), [], {}, alpha_kl=1.0, t2s_vocab_map=torch.arange(vocab))
    _, metrics = recipe.forward_and_loss(_state(nn.Linear(1, 1), backbone, head), batch)
    assert metrics["matched_kl"] < 1e-5 and metrics["ot_l1"] < 1e-5, metrics


def test_distill3_static_completion_mask_excludes_padding() -> None:
    torch.manual_seed(12)
    vocab, d, p_len, c_len = 20, 8, 3, 5
    emb = nn.Embedding(vocab, d)
    head = torch.randn(vocab, d) * 0.5
    t_lp = F.log_softmax(torch.randn(2, c_len, vocab) * 2.0, dim=-1)

    def teacher_scorer(full_ids: torch.Tensor, cl: int):
        return torch.arange(vocab).expand(2, cl, vocab).clone(), t_lp[:, :cl], torch.zeros(2, cl)

    prompt = torch.randint(4, vocab, (2, p_len))
    comp = torch.randint(4, vocab, (2, c_len))
    cmask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    recipe = OnlineOnPolicyDistillRecipe(lambda: (emb, emb, head), [], {}, teacher_scorer=teacher_scorer, lmbda_on_policy=0.0, alpha_kl=0.5, mask_after_eos=False)
    loss, _ = recipe.forward_and_loss(_state(emb, emb, head), OnPolicyDistillBatch(prompt, comp, completion_mask=cmask))
    h_comp = emb(torch.cat([prompt, comp], 1)[:, :-1])[:, p_len - 1 :]
    tgt = torch.where(cmask, comp, torch.full_like(comp, -100))
    ref = fused_shortlist_topk_kl(h_comp, head, tgt, torch.arange(vocab).expand(2, c_len, vocab), t_lp, torch.zeros(2, c_len), alpha_kl=0.5)
    assert math.isclose(float(loss), float(ref.total_loss), rel_tol=1e-5)


# ---------------------------------------------------------------------------------------------
# FINDING distill-5: the online recipe is documented as OPD (reverse KL) but only had forward KL.
# `beta` now follows TRL GKD generalized_jsd_loss (0 forward, 1 reverse, else generalized JSD).
# Static path with K = V and alpha_kl = 1 must equal TRL at T = 1.
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_distill5_online_beta_matches_trl_generalized_jsd(beta: float) -> None:
    trl_gkd = pytest.importorskip("trl.experimental.gkd.gkd_trainer")
    torch.manual_seed(13)
    vocab, d, p_len, c_len = 24, 8, 3, 6
    student = nn.Embedding(vocab, d)
    s_head = nn.Parameter(torch.randn(vocab, d) * 0.7)
    teacher = nn.Embedding(vocab, d)
    t_head = torch.randn(vocab, d) * 0.7

    def teacher_scorer(full_ids: torch.Tensor, cl: int):
        with torch.no_grad():
            lp = F.log_softmax(teacher(full_ids[:, :-1])[:, -cl:] @ t_head.t(), -1)
        return torch.arange(vocab).expand(2, cl, vocab).clone(), lp, torch.zeros(2, cl)

    prompt = torch.randint(0, vocab, (2, p_len))
    comp = torch.randint(0, vocab, (2, c_len))
    cmask = torch.ones(2, c_len, dtype=torch.bool)
    cmask[0, -2:] = False
    recipe = OnlineOnPolicyDistillRecipe(
        lambda: (student, student, s_head), [], {}, teacher_scorer=teacher_scorer, lmbda_on_policy=0.0, alpha_kl=1.0, beta=beta, chunk_size=4,
        mask_after_eos=False,
    )
    loss, _ = recipe.forward_and_loss(_state(student, student, s_head), OnPolicyDistillBatch(prompt, comp, completion_mask=cmask))
    g_rec = torch.autograd.grad(loss, s_head)[0]

    full = torch.cat([prompt, comp], 1)
    s_logits = (student(full[:, :-1]) @ s_head.t())[:, p_len - 1 :]
    with torch.no_grad():
        t_logits = (teacher(full[:, :-1]) @ t_head.t())[:, p_len - 1 :]
    labels = torch.where(cmask, comp, torch.full_like(comp, -100))
    ref = trl_gkd.GKDTrainer.generalized_jsd_loss(s_logits, t_logits, labels=labels, beta=beta, temperature=1.0)
    g_ref = torch.autograd.grad(ref, s_head)[0]
    assert math.isclose(float(loss), float(ref), rel_tol=1e-4), (beta, float(loss), float(ref))
    torch.testing.assert_close(g_rec, g_ref, rtol=1e-3, atol=1e-6)


def test_distill5_bucketed_jsd_beta0_matches_fused_forward_kl() -> None:
    """K < V: the bucketed generalized-JSD path at beta=0 equals the fused top-K + tail forward KL."""
    from myron.recipes.distill_online import topk_tail_generalized_jsd

    torch.manual_seed(14)
    n, d, vocab, k, temp = 10, 8, 50, 6, 1.5
    h = torch.randn(1, n, d)
    w = torch.randn(vocab, d) * 0.6
    z_t = torch.randn(1, n, vocab) * 2.0
    t_lp, t_ids = F.log_softmax(z_t / temp, -1).topk(k, -1)
    tail = (1.0 - t_lp.exp().sum(-1)).clamp(min=0.0)
    tgt = torch.randint(0, vocab, (1, n))
    tgt[0, :2] = -100
    tot, _, _ = topk_tail_generalized_jsd(h, w, tgt, t_ids, t_lp, tail, beta=0.0, alpha_kl=0.7, temperature=temp, chunk_size=3)
    ref = fused_shortlist_topk_kl(h, w, tgt, t_ids, t_lp, tail, alpha_kl=0.7, temperature=temp)
    assert math.isclose(float(tot), float(ref.total_loss), rel_tol=1e-4)


def test_distill5_rollout_temperature_defaults_to_loss_temperature() -> None:
    r = OnlineOnPolicyDistillRecipe(lambda: None, [], {}, temperature=0.9)  # type: ignore[arg-type,return-value]
    assert r.rollout_temperature == 0.9


@pytest.mark.parametrize("temp", [1.0, 2.0])
@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_distill5_bucketed_jsd_full_vocab_matches_trl(beta: float, temp: float) -> None:
    """K = V with the teacher tail as 1 - sum(p_k) (tiny positive rounding): equals TRL (times T^2), finite."""
    trl_gkd = pytest.importorskip("trl.experimental.gkd.gkd_trainer")
    from myron.recipes.distill_online import topk_tail_generalized_jsd

    torch.manual_seed(15)
    n, d, vocab = 12, 16, 40
    h = torch.randn(n, d, requires_grad=True)
    w = torch.randn(vocab, d) * 0.5
    z_t = torch.randn(n, vocab) * 2.0
    tgt = torch.randint(0, vocab, (n,))
    tgt[3] = -100
    t_lp, t_ids = F.log_softmax(z_t / temp, -1).topk(vocab, -1)
    tail = (1.0 - t_lp.exp().sum(-1)).clamp(min=0.0)
    tot, _, jsd = topk_tail_generalized_jsd(h, w, tgt, t_ids, t_lp, tail, beta=beta, alpha_kl=1.0, temperature=temp, chunk_size=5)
    g = torch.autograd.grad(tot, h)[0]
    valid = tgt != -100
    ref = trl_gkd.GKDTrainer.generalized_jsd_loss(
        (h @ w.t())[valid][None], z_t[valid][None], beta=beta, temperature=temp, reduction="batchmean"
    ) / valid.sum() * temp * temp
    g_ref = torch.autograd.grad(ref, h)[0]
    assert math.isfinite(float(jsd))
    assert math.isclose(float(jsd), float(ref), rel_tol=1e-4), (float(jsd), float(ref))
    torch.testing.assert_close(g, g_ref, rtol=1e-3, atol=1e-6)


class _EosLM(nn.Module):
    def __init__(self, vocab: int, d: int, gen_eos=None, cfg_eos=None) -> None:
        super().__init__()
        from types import SimpleNamespace

        self.emb = nn.Embedding(vocab, d)
        self.head = nn.Parameter(torch.randn(vocab, d) * 0.5)
        self.config = SimpleNamespace(eos_token_id=cfg_eos)
        if gen_eos is not None:
            self.generation_config = SimpleNamespace(eos_token_id=gen_eos)

    def builder(self):
        return lambda: (self, self.emb, self.head)


def test_distill3_eos_falls_back_to_model_config(tmp_path: Path) -> None:
    from myron.protocol import RunConfig

    vocab, d, p_len, c_len = 16, 8, 3, 6
    cfg = RunConfig(run_dir=tmp_path)
    t_lp = F.log_softmax(torch.randn(1, c_len, vocab), -1)

    def scorer(full_ids: torch.Tensor, cl: int):
        return torch.arange(vocab).expand(1, cl, vocab).clone(), t_lp[:, :cl], torch.zeros(1, cl)

    def make(model: _EosLM, **kw):
        return OnlineOnPolicyDistillRecipe(model.builder(), [], {}, teacher_scorer=scorer, lmbda_on_policy=0.0, **kw)

    torch.manual_seed(16)
    m = _EosLM(vocab, d, gen_eos=[5, 9], cfg_eos=7)
    st = make(m).build_state(cfg)
    assert st.extra is not None and st.extra["eos_token_id"] == (5, 9)  # generation_config wins
    assert make(_EosLM(vocab, d, cfg_eos=7)).build_state(cfg).extra["eos_token_id"] == 7  # type: ignore[index]
    with pytest.raises(ValueError, match="EOS"):
        make(_EosLM(vocab, d)).build_state(cfg)
    make(_EosLM(vocab, d), mask_after_eos=False).build_state(cfg)

    # The resolved EOS masks a static completion exactly like an explicit eos_token_id.
    batch = OnPolicyDistillBatch(torch.tensor([[1, 2, 3]]), torch.tensor([[4, 9, 6, 5, 2, 2]]))
    loss_cfg, met = make(m).forward_and_loss(st, batch)
    loss_exp, _ = make(m, eos_token_id=[5, 9]).forward_and_loss(make(m, eos_token_id=[5, 9]).build_state(cfg), batch)
    assert met["completion_tokens"] == 2.0  # 4 and the first EOS (9)
    assert math.isclose(float(loss_cfg), float(loss_exp), rel_tol=1e-6)


def test_distill_online_loss_item_count_matches_one_big_batch() -> None:
    """Two micro-batches weighted by loss_item_count / total equal one batch holding both (runner contract)."""
    torch.manual_seed(17)
    vocab, d, p_len, c_len, eos = 20, 8, 3, 6, 2
    emb = nn.Embedding(vocab, d)
    head = nn.Parameter(torch.randn(vocab, d) * 0.5)
    t_lp_all = F.log_softmax(torch.randn(3, c_len, vocab) * 2.0, -1)

    def scorer_for(rows: slice):
        def scorer(full_ids: torch.Tensor, cl: int):
            b = full_ids.shape[0]
            return torch.arange(vocab).expand(b, cl, vocab).clone(), t_lp_all[rows, :cl], torch.zeros(b, cl)

        return scorer

    prompts = torch.randint(3, vocab, (3, p_len))
    comps = torch.randint(3, vocab, (3, c_len))
    comps[0, 1] = eos  # row 0 trains 2 tokens
    comps[2, 4] = eos  # row 2 trains 5 tokens
    cmask = torch.ones(3, c_len, dtype=torch.bool)
    cmask[1, 3:] = False  # row 1 trains 3 tokens

    def loss_and_count(rows: slice):
        r = OnlineOnPolicyDistillRecipe(lambda: (emb, emb, head), [], {}, teacher_scorer=scorer_for(rows), lmbda_on_policy=0.0, alpha_kl=0.6, eos_token_id=eos)
        st = _state(emb, emb, head)
        b = OnPolicyDistillBatch(prompts[rows], comps[rows], completion_mask=cmask[rows])
        n = r.loss_item_count(st, b)
        loss, _ = r.forward_and_loss(st, b)
        return loss, n

    l1, n1 = loss_and_count(slice(0, 1))
    l2, n2 = loss_and_count(slice(1, 3))
    big, n_big = loss_and_count(slice(0, 3))
    assert (n1, n2, n_big) == (2.0, 8.0, 10.0)
    combined = l1 * (n1 / (n1 + n2)) + l2 * (n2 / (n1 + n2))
    assert math.isclose(float(combined), float(big), rel_tol=1e-5)
    g_c = torch.autograd.grad(combined, head)[0]
    g_b = torch.autograd.grad(big, head)[0]
    torch.testing.assert_close(g_c, g_b, rtol=1e-4, atol=1e-6)


def test_distill_online_loss_item_count_caches_the_rollout(monkeypatch: pytest.MonkeyPatch) -> None:
    """On-policy: loss_item_count generates once; forward_and_loss trains on that same rollout."""
    import myron.recipes.distill_online as don

    vocab, d, c_len, eos = 16, 8, 4, 3
    emb = nn.Embedding(vocab, vocab)
    with torch.no_grad():
        emb.weight.fill_(-10.0)
        emb.weight[2, eos] = 10.0  # prompt [1, 2] -> EOS first
    calls = {"n": 0}
    real = don.greedy_or_sampled_rollout

    def counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(don, "greedy_or_sampled_rollout", counting)

    def scorer(full_ids: torch.Tensor, cl: int):
        return torch.arange(vocab).expand(1, cl, vocab).clone(), F.log_softmax(torch.zeros(1, cl, vocab), -1), torch.zeros(1, cl)

    r = OnlineOnPolicyDistillRecipe(lambda: (emb, emb, torch.eye(vocab)), [], {}, teacher_scorer=scorer, lmbda_on_policy=1.0, rollout_temperature=0.0, eos_token_id=eos)
    st = _state(emb, emb, torch.eye(vocab))
    b = OnPolicyDistillBatch(torch.tensor([[1, 2]]), torch.zeros(1, c_len, dtype=torch.long))
    assert r.loss_item_count(st, b) == 1.0
    _, met = r.forward_and_loss(st, b)
    assert calls["n"] == 1 and met["completion_tokens"] == 1.0 and met["on_policy"] == 1.0


# =============================================================================================
# coverage: correct
# The tests below check behaviour found CORRECT; keep or drop.
# =============================================================================================

# coverage: correct -- shard round trip: uint24 ids, int8 error-diffused logprobs, fp16 tail.
def test_cov_shard_roundtrip_error_and_tail_mass(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    vocab, rows, k = 151_936, 64, 128
    ids_ok = rng.integers(0, 1 << 24, size=(rows, k))
    assert np.array_equal(decode_u24(encode_u24(ids_ok)), ids_ok)
    z = torch.from_numpy(rng.standard_normal((rows, vocab)).astype(np.float32)) * 4.0
    z[:, :5] += 12.0  # peaked rows like an LLM teacher
    lp = F.log_softmax(z, -1)
    top_lp, top_id = torch.topk(lp, k, dim=-1)
    toks = rng.integers(0, vocab, size=rows).astype(np.int32)
    p = tmp_path / "s.safetensors"
    save_topk_shard(pack_topk_logits(toks, np.ones(rows, np.uint8), top_id.numpy(), top_lp.numpy()), p)
    r_ids, r_lp, r_tail = unpack_topk_logits(load_topk_shard(p))
    assert np.array_equal(r_ids, top_id.numpy())
    true_tail = (1.0 - top_lp.exp().sum(-1)).numpy()
    np.testing.assert_allclose(np.exp(r_lp).sum(-1) + r_tail, 1.0, atol=1e-5)
    assert np.max(np.abs(r_tail - true_tail)) < 1e-3
    # Quantization error on entries within 18 nats of top-1 (step 18/255 = 0.0706 nats).
    within = (top_lp[:, :1] - top_lp).numpy() < 18.0
    err = np.abs(r_lp - top_lp.numpy())[within]
    assert err.max() < 0.08, err.max()
    # KL on the bucketed support from quantization stays small.
    p_true = np.concatenate([top_lp.exp().numpy(), true_tail[:, None]], -1)
    p_rec = np.concatenate([np.exp(r_lp), r_tail[:, None]], -1)
    kl = (p_true * (np.log(np.maximum(p_true, 1e-30)) - np.log(np.maximum(p_rec, 1e-30)))).sum(-1)
    assert kl.max() < 2e-3, kl.max()


# coverage: correct -- offline recipe == dense top-K+tail forward KL, CE mix, per-token alpha & weights,
# normalization over valid (weighted) completion tokens, and gradient parity with autograd.
def test_cov_offline_recipe_matches_dense_bucket_kl() -> None:
    torch.manual_seed(4)
    vocab, d, length, k = 60, 12, 11, 8
    z_t = torch.randn(1, length - 1, vocab) * 2.5
    lp_full = F.log_softmax(z_t, -1)
    t_lp, t_ids = torch.topk(lp_full, k, -1)
    t_tail = (1.0 - t_lp.exp().sum(-1)).clamp(min=0.0)
    in_ids = torch.randint(0, vocab, (1, length))
    labels = in_ids.clone()
    labels[:, :4] = -100
    tok_w = torch.rand(1, length) + 0.5
    tok_a = torch.rand(1, length)
    h = torch.randn(1, length - 1, d, requires_grad=True)
    head = (torch.randn(vocab, d) * 0.4).requires_grad_(True)

    def backbone(x: torch.Tensor) -> torch.Tensor:
        return h[:, : x.shape[1]]

    batch = OfflineTopKBatch(in_ids, labels, t_ids, t_lp, t_tail, token_weights=tok_w, token_alpha_kl=tok_a)
    recipe = OfflineTopKDistillRecipe(lambda: (nn.Linear(1, 1), backbone, head), [], {}, alpha_kl=0.3)
    loss, _ = recipe.forward_and_loss(_state(nn.Linear(1, 1), backbone, head), batch)
    g_h, g_w = torch.autograd.grad(loss, (h, head))

    z_s = h @ head.t()
    logq = F.log_softmax(z_s, -1)
    tgt = labels[:, 1:]
    valid = tgt != -100
    ce = -logq.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    kl = _bucket_kl(t_lp, t_tail, t_ids, logq)
    a = tok_a[:, 1:]
    w = tok_w[:, 1:] * valid
    ref = (((1 - a) * ce + a * kl) * w).sum() / w.sum()
    r_h, r_w = torch.autograd.grad(ref, (h, head))
    assert math.isclose(float(loss), float(ref), rel_tol=1e-5)
    torch.testing.assert_close(g_h, r_h, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(g_w, r_w, rtol=1e-4, atol=1e-6)


# coverage: correct -- online static path with alpha_kl=1, T=1, K=V equals TRL GKD generalized_jsd_loss(beta=0)
# (forward KL), teacher scored on the same token ids, no gradient into the teacher.
def test_cov_online_offpolicy_equals_trl_gkd_beta0() -> None:
    trl_gkd = pytest.importorskip("trl.experimental.gkd.gkd_trainer")
    torch.manual_seed(5)
    vocab, d, p_len, c_len = 24, 8, 3, 5
    student = nn.Embedding(vocab, d)
    s_head = nn.Parameter(torch.randn(vocab, d) * 0.5)
    teacher = nn.Embedding(vocab, d)
    t_head = nn.Parameter(torch.randn(vocab, d) * 0.5)
    seen: dict[str, torch.Tensor] = {}

    def teacher_scorer(full_ids: torch.Tensor, cl: int):
        seen["ids"] = full_ids.clone()
        with torch.no_grad():
            lp = F.log_softmax(teacher(full_ids[:, :-1])[:, -cl:] @ t_head.t(), -1)
        return torch.arange(vocab).expand(1, cl, vocab).clone(), lp, torch.zeros(1, cl)

    # mask_after_eos=False: plumbing for the EOS-masking default, the TRL reference has no EOS truncation.
    recipe = OnlineOnPolicyDistillRecipe(lambda: (student, student, s_head), [], {}, teacher_scorer=teacher_scorer, lmbda_on_policy=0.0, alpha_kl=1.0, mask_after_eos=False)
    prompt = torch.randint(0, vocab, (1, p_len))
    comp = torch.randint(0, vocab, (1, c_len))
    loss, _ = recipe.forward_and_loss(_state(student, student, s_head), OnPolicyDistillBatch(prompt, comp))
    loss.backward()
    assert torch.equal(seen["ids"], torch.cat([prompt, comp], 1))
    assert teacher.weight.grad is None and t_head.grad is None

    full = torch.cat([prompt, comp], 1)
    s_logits = (student(full[:, :-1]) @ s_head.t())[:, p_len - 1 :]
    t_logits = (teacher(full[:, :-1]) @ t_head.t())[:, p_len - 1 :]
    ref = trl_gkd.GKDTrainer.generalized_jsd_loss(s_logits, t_logits, labels=comp, beta=0.0, temperature=1.0)
    assert math.isclose(float(loss), float(ref), rel_tol=1e-4), (float(loss), float(ref))


# coverage: correct -- end-to-end capture_topk_shards -> load_offline_topk_batches -> recipe on real Qwen3
# (teacher 1.7B, student 0.6B): row t of the shard is the teacher distribution predicting token t+1 (same row as
# the student's logits), KD only on assistant tokens, and the recipe KL equals the dense bucketed KL. Also measures
# teacher mass on padded vocab rows (151,669..151,935).
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cov_capture_e2e_alignment_qwen3(tmp_path: Path) -> None:
    transformers = pytest.importorskip("transformers")
    from myron.data import capture_topk_shards, load_offline_topk_batches

    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
        teacher = transformers.AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.float32).cuda().eval()
        student = transformers.AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float32).cuda().eval()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"Qwen3 weights unavailable: {exc}")
    rows = [
        {"messages": [{"role": "user", "content": "What is 17 + 25?"}, {"role": "assistant", "content": "<think>\n17 + 25 = 42.\n</think>\n\nThe answer is 42."}]},
        {"messages": [{"role": "user", "content": "Name a prime above 10."}, {"role": "assistant", "content": "<think>\n11 is prime.\n</think>\n\n11."}]},
    ]
    k = 64
    sdir = tmp_path / "shards"
    capture_topk_shards(teacher, tok, rows, sdir, top_k=k, batch_size=2, device="cuda", dtype=torch.float32)
    batches = load_offline_topk_batches(sdir, tokenizer=tok)
    assert len(batches) == 1
    b = batches[0]
    with torch.no_grad():
        ids = b.input_ids.cuda()
        t_logits = teacher(input_ids=ids[:, :-1]).logits.float()
        t_lp = F.log_softmax(t_logits, -1)
    valid = (b.labels[:, 1:] != -100).cuda()
    # Alignment: shard row t top-1 == teacher argmax at position t (predicting token t+1).
    assert torch.equal(b.topk_ids.cuda()[..., 0][valid], t_lp.argmax(-1)[valid])
    pad_mass = t_lp[..., len(tok):].exp().sum(-1)[valid].max().item()
    print(f"teacher max mass on padded vocab rows: {pad_mass:.3e}")
    assert pad_mass < 1e-6

    backbone = lambda x: student.model(input_ids=x).last_hidden_state  # noqa: E731
    head = student.lm_head.weight
    recipe = OfflineTopKDistillRecipe(lambda: (student, backbone, head), [], {}, alpha_kl=1.0)
    with torch.no_grad():
        cb = OfflineTopKBatch(b.input_ids.cuda(), b.labels.cuda(), b.topk_ids.cuda(), b.topk_logprobs.cuda(), b.tail_prob.cuda())
        loss, _ = recipe.forward_and_loss(_state(student, backbone, head), cb)
        logq = F.log_softmax(student(input_ids=ids[:, :-1]).logits.float(), -1)
        d_lp, d_ids = torch.topk(t_lp, k, -1)
        d_tail = (1.0 - d_lp.exp().sum(-1)).clamp(min=0.0)
        ref = _bucket_kl(d_lp, d_tail, d_ids, logq)[valid].mean()
    print(f"e2e recipe KL={float(loss):.5f} dense ref={float(ref):.5f}")
    assert math.isclose(float(loss), float(ref), rel_tol=2e-2)


# FIX loop1 for offline KD (`myron train --mode topk_kd`, grad_accum 2 by default): the recipe reports the
# items its loss averages over, so the runner's n_i/N weighting of micro-batch losses equals one big batch.
def test_fix_offline_kd_loss_item_count_gives_one_big_batch() -> None:
    torch.manual_seed(11)
    vocab, d, length, k = 50, 12, 10, 6
    h = torch.randn(2, length - 1, d, requires_grad=True)
    head = (torch.randn(vocab, d) * 0.4).requires_grad_(True)
    lp_full = F.log_softmax(torch.randn(2, length - 1, vocab) * 2.0, -1)
    t_lp, t_ids = torch.topk(lp_full, k, -1)
    t_tail = (1.0 - t_lp.exp().sum(-1)).clamp(min=0.0)
    in_ids = torch.randint(0, vocab, (2, length))
    labels = in_ids.clone()
    labels[0, :7] = -100  # row 0: 3 supervised targets, row 1: 8
    labels[1, :2] = -100
    tok_w = torch.rand(2, length) + 0.5

    def run(rows: slice) -> tuple[torch.Tensor, float]:
        def backbone(x: torch.Tensor) -> torch.Tensor:
            return h[rows, : x.shape[1]]

        recipe = OfflineTopKDistillRecipe(lambda: (nn.Linear(1, 1), backbone, head), [], {}, alpha_kl=0.4)
        batch = OfflineTopKBatch(
            in_ids[rows], labels[rows], t_ids[rows], t_lp[rows], t_tail[rows], token_weights=tok_w[rows]
        )
        loss, _ = recipe.forward_and_loss(_state(nn.Linear(1, 1), backbone, head), batch)
        return loss, recipe.loss_item_count(None, batch)

    (la, na), (lb, nb) = run(slice(0, 1)), run(slice(1, 2))
    accumulated = la * (na / (na + nb)) + lb * (nb / (na + nb))
    big, n_big = run(slice(0, 2))
    assert math.isclose(na + nb, n_big, rel_tol=1e-6)
    g_acc = torch.autograd.grad(accumulated, (h, head))
    g_big = torch.autograd.grad(big, (h, head))
    assert math.isclose(float(accumulated.detach()), float(big.detach()), rel_tol=1e-5)
    for a, b in zip(g_acc, g_big):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)
