"""PR 14 follow-up, group `distill`: eval-slice metric of the distillation recipes, SFT/preference
micro-batch weighting, and the frozen reference / teacher under a full fine-tune."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from myron.backends.torch_cuda.runner import TorchTrainState
from myron.contracts.val_delta import ValDeltaGate
from myron.protocol import SliceMetric, SliceScores
from myron.recipes.sft_pref import SftBatch

DEV = "cpu"


def _toy_eval_state(vocab: int = 32, dim: int = 8, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    emb = torch.randn(vocab, dim, generator=g)
    head = torch.randn(vocab, dim, generator=g)

    def backbone_fn(ids, attention_mask=None):
        return emb[ids]

    state = TorchTrainState(model=nn.Identity(), extra={"backbone_fn": backbone_fn, "lm_head_weight": head})
    return state, emb, head


def _sft_batch(rows: list[list[int]], supervised: bool = True) -> SftBatch:
    L = max(len(r) for r in rows)
    ids = torch.zeros((len(rows), L), dtype=torch.long)
    lbl = torch.full((len(rows), L), -100, dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r)
        if supervised:
            lbl[i, 1 : len(r)] = torch.tensor(r[1:])
    return SftBatch(input_ids=ids, labels=lbl)


def _token_weighted_ref(emb, head, batches) -> float:
    tot, n = 0.0, 0
    for b in batches:
        logits = emb[b.input_ids[:, :-1]] @ head.T
        tgt = b.labels[:, 1:]
        tot += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100, reduction="sum"))
        n += int((tgt != -100).sum())
    return -tot / n


def _distill_recipe_eval(kind: str):
    if kind == "offline":
        from myron.recipes.distill_offline import OfflineTopKDistillRecipe

        return OfflineTopKDistillRecipe.evaluate_slice, SimpleNamespace(slice_evaluator=None, chunk_size=16)
    from myron.recipes.distill_online import OnlineOnPolicyDistillRecipe

    return OnlineOnPolicyDistillRecipe.evaluate_slice, SimpleNamespace(chunk_size=16)


# Item 3: evaluate_slice of the distillation recipes averaged per-batch means and faked count = 16 * n_batches.
@pytest.mark.parametrize("kind", ["offline", "online"])
def test_pr14_distill_eval_slice_is_token_weighted(kind: str) -> None:
    state, emb, head = _toy_eval_state()
    short = _sft_batch([[5, 6]])  # 1 target token
    long = _sft_batch([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]] * 4)  # 44 target tokens
    fn, fake_self = _distill_recipe_eval(kind)
    m = fn(fake_self, state, "val", [short, long])
    ref = _token_weighted_ref(emb, head, [short, long])
    per_batch_mean = 0.5 * (_token_weighted_ref(emb, head, [short]) + _token_weighted_ref(emb, head, [long]))
    assert abs(ref - per_batch_mean) > 1e-2  # the two forms differ on this slice
    assert m.score == pytest.approx(ref, abs=1e-4), f"score={m.score} token-weighted={ref} batch-mean={per_batch_mean}"
    assert m.count == 5  # examples, the unit of ValDeltaGate's small-slice cutoff


@pytest.mark.parametrize("kind", ["offline", "online"])
def test_pr14_distill_eval_slice_without_targets_is_not_a_pass(kind: str) -> None:
    state, _, _ = _toy_eval_state()
    empty = [_sft_batch([[1, 2, 3, 4]] * 2, supervised=False)]
    fn, fake_self = _distill_recipe_eval(kind)
    m = fn(fake_self, state, "val", empty)
    assert math.isnan(m.score), f"a slice with no supervised token scored {m.score}"
    gate = ValDeltaGate(higher_is_better=True)
    gate.evaluate(SliceScores(step=0, primary=0.0, slices={"val": SliceMetric(score=-2.0, count=2)}))
    decision = gate.evaluate(SliceScores(step=1, primary=0.0, slices={"val": m}))
    assert decision.breaches, "an unsupervised slice passed the val-delta gate"


# Item 4: SftPreferenceRecipe.loss_item_count summed preference pairs and SFT tokens in one step.
def _pref_toy_builder(seed: int = 0, vocab: int = 16, dim: int = 8):
    def build():
        torch.manual_seed(seed)
        model = nn.Sequential()
        model.add_module("emb", nn.Embedding(vocab, dim))
        model.add_module("proj", nn.Linear(dim, dim, bias=False))
        model.add_module("head", nn.Linear(dim, vocab, bias=False))
        return model, (lambda ids, attention_mask=None: model.proj(model.emb(ids))), model.head.weight

    return build


def _pref_batch(seed: int = 3, vocab: int = 16):
    from myron.recipes.sft_pref import PreferenceBatch

    g = torch.Generator().manual_seed(seed)
    chosen = torch.randint(1, vocab, (2, 8), generator=g)
    rejected = torch.randint(1, vocab, (2, 8), generator=g)
    cl, rl = chosen.clone(), rejected.clone()
    cl[:, :3] = -100
    rl[:, :3] = -100
    return PreferenceBatch(chosen_ids=chosen, chosen_labels=cl, rejected_ids=rejected, rejected_labels=rl)


def _sft_toy_batch(seed: int = 4, vocab: int = 16, supervised: bool = True) -> SftBatch:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1, vocab, (2, 10), generator=g)
    lbl = ids.clone() if supervised else torch.full_like(ids, -100)
    if supervised:
        lbl[:, :4] = -100
    return SftBatch(input_ids=ids, labels=lbl)


def test_pr14_distill_mixed_sft_preference_step_raises(tmp_path) -> None:
    from myron.backends.torch_cuda import CudaEngineRunner
    from myron.protocol import RunConfig
    from myron.recipes.sft_pref import SftPreferenceRecipe

    stream = [_sft_toy_batch(), _pref_batch()]
    recipe = SftPreferenceRecipe(_pref_toy_builder(), stream, {}, chunk_size=8)
    cfg = RunConfig(run_dir=tmp_path / "mixed", total_steps=1, lr=1e-3, warmup_steps=0, grad_accum=2, eval_every=100, ckpt_every=100)
    with pytest.raises(ValueError, match="mixes PreferenceBatch and SftBatch"):
        CudaEngineRunner(cfg).run(recipe)


def test_pr14_distill_one_kind_per_step_still_trains(tmp_path) -> None:
    from myron.backends.torch_cuda import CudaEngineRunner
    from myron.protocol import RunConfig
    from myron.recipes.sft_pref import SftPreferenceRecipe

    # Kinds alternate between steps; an unsupervised SFT batch carries no weight, so it may share a step.
    stream = [_sft_toy_batch(), _sft_toy_batch(5), _pref_batch(), _sft_toy_batch(supervised=False)]
    recipe = SftPreferenceRecipe(_pref_toy_builder(), stream, {}, chunk_size=8)
    cfg = RunConfig(run_dir=tmp_path / "alt", total_steps=2, lr=1e-3, warmup_steps=0, grad_accum=2, eval_every=100, ckpt_every=100)
    rec = CudaEngineRunner(cfg).run(recipe)
    assert rec.completed_steps == 2


# Item 5a: DPO with a full fine-tune scored the reference with the policy itself (loss pinned at ln 2).
def _sum_logps(model: nn.Module, ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = model.head(model.proj(model.emb(ids[:, :-1]))).float()
    lab = labels[:, 1:]
    lp = F.log_softmax(logits, -1).gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * (lab != -100)).sum(-1)


def test_pr14_distill_full_finetune_dpo_uses_frozen_initial_reference() -> None:
    import copy

    from myron.recipes.sft_pref import SftPreferenceRecipe

    recipe = SftPreferenceRecipe(_pref_toy_builder(seed=1), [], {}, chunk_size=8, use_ref_dpo=True)
    state = recipe.build_state(None)  # type: ignore[arg-type]
    assert all(p.requires_grad for p in state.model.parameters())  # full fine-tune, no adapters
    initial = copy.deepcopy(state.model)
    batch = _pref_batch()
    opt = torch.optim.SGD(state.model.parameters(), lr=0.5)
    losses = []
    for _ in range(3):
        opt.zero_grad()
        loss, _ = recipe.forward_and_loss(state, batch)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    assert losses[0] == pytest.approx(math.log(2.0), abs=1e-6)  # policy == reference at step 0
    loss, _ = recipe.forward_and_loss(state, batch)
    loss = loss.detach()
    assert abs(float(loss) - math.log(2.0)) > 1e-3, f"DPO loss stuck at ln 2: {losses + [float(loss)]}"

    # TRL sigmoid DPO against the frozen step-0 copy (DPOTrainer without PEFT).
    with torch.no_grad():
        m = state.model
        pc, pr = _sum_logps(m, batch.chosen_ids, batch.chosen_labels), _sum_logps(m, batch.rejected_ids, batch.rejected_labels)
        rc = _sum_logps(initial, batch.chosen_ids, batch.chosen_labels)
        rr = _sum_logps(initial, batch.rejected_ids, batch.rejected_labels)
        ref = -F.logsigmoid(0.1 * ((pc - rc) - (pr - rr))).mean()
    torch.testing.assert_close(loss, ref, atol=1e-5, rtol=1e-5)


def test_pr14_distill_dpo_model_reference_refuses_full_finetune() -> None:
    from myron.recipes.sft_pref import compute_smpo_loss

    model, bb, w = _pref_toy_builder()()
    with pytest.raises(ValueError, match="outside adapters"):
        compute_smpo_loss(bb, w, _pref_batch(), model_for_ref_dpo=model, chunk_size=8)


# Item 5b: online self-distillation with a full fine-tune used the live policy as its teacher.
def test_pr14_distill_full_finetune_self_distill_teacher_is_frozen_initial_model() -> None:
    import copy

    from myron.recipes.distill_online import OnlineOnPolicyDistillRecipe, OnPolicyDistillBatch, extract_topk_from_model

    recipe = OnlineOnPolicyDistillRecipe(
        _pref_toy_builder(seed=2), [], {}, lmbda_on_policy=0.0, alpha_kl=1.0, k_top=16, chunk_size=8, mask_after_eos=False
    )
    state = recipe.build_state(None)  # type: ignore[arg-type]
    initial = copy.deepcopy(state.model)
    g = torch.Generator().manual_seed(9)
    batch = OnPolicyDistillBatch(
        prompt_ids=torch.randint(1, 16, (2, 5), generator=g),
        static_completion_ids=torch.randint(1, 16, (2, 6), generator=g),
    )
    _, met0 = recipe.forward_and_loss(state, batch)
    assert met0["kl_loss"] == pytest.approx(0.0, abs=1e-5)  # student == teacher at step 0
    before = {n: p.detach().clone() for n, p in state.model.named_parameters()}
    with torch.no_grad():  # a training update moves the student away from the step-0 teacher
        for p in state.model.parameters():
            p.add_(0.3 * torch.randn(p.shape, generator=g))
        after = {n: p.detach().clone() for n, p in state.model.named_parameters()}
    loss, met = recipe.forward_and_loss(state, batch)
    assert met["kl_loss"] > 1e-3, f"teacher followed the policy: kl={met['kl_loss']}"
    for n, p in state.model.named_parameters():  # the teacher pass leaves the live weights in place
        assert torch.equal(p.detach(), after[n]) and not torch.equal(p.detach(), before[n])

    def initial_teacher(full_ids, comp_len):
        return extract_topk_from_model(
            lambda ids: initial.proj(initial.emb(ids)), initial.head.weight, full_ids, completion_len=comp_len, k_top=16, chunk_size=8
        )

    ref_recipe = OnlineOnPolicyDistillRecipe(
        _pref_toy_builder(seed=2), [], {}, teacher_scorer=initial_teacher,
        lmbda_on_policy=0.0, alpha_kl=1.0, k_top=16, chunk_size=8, mask_after_eos=False,
    )
    ref_loss, _ = ref_recipe.forward_and_loss(state, batch)
    torch.testing.assert_close(loss.detach(), ref_loss.detach(), atol=1e-6, rtol=1e-6)
    loss.backward()
    assert all(p.grad is not None for p in state.model.parameters())
