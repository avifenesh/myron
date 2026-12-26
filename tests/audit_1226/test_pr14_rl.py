"""PR 14 follow-up, group rl: full fine-tune KL reference, replay with flat groups, RL slice eval."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from myron.adapters import inject_lora
from myron.adapters.lora import disable_adapters
from myron.recipes import GrpoGroupPromptBatch, OnlineGrpoRecipe, compute_group_advantages
from myron.recipes.rl_grpo import RolloutTrajectoryGroup
from myron.recipes.sft_pref import SftBatch


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 16, d_model: int = 24) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def backbone(self, ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        e = self.emb(ids)
        steps = torch.arange(1, ids.shape[1] + 1, dtype=e.dtype).view(1, -1, 1)
        return self.q_proj(e + e.cumsum(dim=1) / steps)


def _lora_builder(seed: int = 5):
    def build():
        torch.manual_seed(seed)
        m = _TinyLM()
        inject_lora(m, target_suffixes=("q_proj",), rank=4, alpha=8.0)
        with torch.no_grad():
            for mod in m.modules():
                if hasattr(mod, "lora_b"):
                    mod.lora_b.normal_(0.0, 0.3)
        return m, m.backbone, m.head.weight

    return build


def _token_lp(bb, w, full: torch.Tensor, labels: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    logits = F.linear(bb(full[:, :-1]), w).float() / temperature
    tgt = labels[:, 1:]
    lp = torch.log_softmax(logits, dim=-1).gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return torch.where(tgt != -100, lp, torch.zeros_like(lp))


# --------------------------------------------------------------------------------------------
# 1. Full fine-tune reference with a builder that returns the same model object every call
# --------------------------------------------------------------------------------------------


def _wrapped_qwen(tie: bool):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from myron.hf import wrap_hf_causal_lm

    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, max_position_embeddings=64, attn_implementation="eager",
        tie_word_embeddings=tie,
    )
    model = Qwen3ForCausalLM(cfg).float()
    w = wrap_hf_causal_lm(
        model, lora_r=4, dtype=torch.float32, device="cpu", attn_implementation=None,
        gradient_checkpointing=False, load_tokenizer=False,
    )
    w.model.model.norm.weight.requires_grad_(True)  # a trainable weight outside the adapters
    return w


@pytest.mark.parametrize("tie", [False, True])
def test_pr14_rl_full_finetune_reference_with_as_builder(tie: bool) -> None:
    """WrappedCausalLM.as_builder() returns the same model on every call. 8e4658e built the reference with
    a second builder call, so ref_model was the policy and requires_grad_(False) froze the policy."""
    w = _wrapped_qwen(tie)
    build = w.as_builder()
    recipe = OnlineGrpoRecipe(
        model_builder=build,
        prompt_batches=[GrpoGroupPromptBatch(prompt_ids=torch.tensor([[1, 2]]), prompt_meta=(0,))],
        eval_slices={}, reward_verifier=lambda c, m: 0.0, group_size=2, gen_len=6, rollout_temperature=1.0,
        mode="grpo", kl_beta=0.1, chunk_size=16,
    )
    state = recipe.build_state(None)  # type: ignore[arg-type]
    policy = state.model
    trainable = [n for n, p in policy.named_parameters() if p.requires_grad]
    assert "model.norm.weight" in trainable and any("lora" in n for n in trainable)
    ref = state.extra["frozen_ref"]
    live_ptrs = {p.data_ptr() for p in policy.parameters()}
    assert ref.snapshot and not any(frozen.data_ptr() in live_ptrs for _, frozen in ref.snapshot)

    g = torch.Generator().manual_seed(3)
    full = torch.randint(0, 64, (2, 9), generator=g)
    labels = full.clone()
    labels[:, :3] = -100
    valid = labels[:, 1:] != -100
    with torch.no_grad():
        init_lp = _token_lp(w.backbone_fn, w.lm_head_weight, full, labels)
    traj = RolloutTrajectoryGroup(full, labels, init_lp.clone(), torch.tensor([[1.0, 0.0]]))
    recipe._generate_group_rollouts = lambda st, b, **k: traj  # type: ignore[method-assign]

    with torch.no_grad():
        for p in policy.parameters():
            if p.requires_grad:
                p.add_(0.3 * torch.randn_like(p))
    _, met = recipe.forward_and_loss(state, recipe._prompt_pool[0])
    assert met["kl_div"] > 1e-4

    with torch.no_grad():
        with ref.active():
            ref_lp = recipe._score(state, traj, labels[:, 1:])
        pol_lp = recipe._score(state, traj, labels[:, 1:])
        moved_lp = _token_lp(w.backbone_fn, w.lm_head_weight, full, labels)
    torch.testing.assert_close(ref_lp[valid], init_lp[valid])
    # Scoring the reference leaves the policy's own (moved) weights in place.
    torch.testing.assert_close(pol_lp[valid], moved_lp[valid])
    assert (pol_lp[valid] - init_lp[valid]).abs().max() > 1e-3
    assert all(p.requires_grad for n, p in policy.named_parameters() if n in trainable)


# --------------------------------------------------------------------------------------------
# 2. SFT replay with flat groups: the replay term keeps its own normaliser
# --------------------------------------------------------------------------------------------


def _replay_batch(seed: int, n_sup: list[int]) -> SftBatch:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 16, (len(n_sup), 10), generator=g)
    labels = ids.clone()
    for i, n in enumerate(n_sup):
        labels[i, : 10 - n] = -100
    return SftBatch(input_ids=ids, labels=labels)


def _traj(model, rewards: list[float], seed: int) -> RolloutTrajectoryGroup:
    g = torch.Generator().manual_seed(seed)
    full = torch.randint(0, 16, (2, 8), generator=g)
    labels = full.clone()
    labels[:, :2] = -100
    labels[1, 6:] = -100  # ragged completions
    with torch.no_grad():
        old = _token_lp(model.backbone, model.head.weight, full, labels)
    return RolloutTrajectoryGroup(full, labels, old, torch.tensor([rewards]))


def _run_one_step(tmp_path, recipe: OnlineGrpoRecipe) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], nn.Module]:
    """One optimizer step through CudaEngineRunner; returns the gradients the optimizer saw by name."""
    from myron.backends.torch_cuda.runner import CudaEngineRunner
    from myron.protocol import RunConfig

    holder: dict[str, nn.Module] = {}
    orig_build = recipe.build_state

    def build_state(cfg):
        st = orig_build(cfg)
        holder["model"] = st.model
        return st

    recipe.build_state = build_state  # type: ignore[method-assign]
    grads: dict[str, torch.Tensor] = {}

    def pre_hook(opt, args, kwargs):
        for n, p in holder["model"].named_parameters():
            if p.requires_grad and p.grad is not None:
                grads[n] = p.grad.detach().clone()

    from torch.optim.optimizer import register_optimizer_step_pre_hook

    handle = register_optimizer_step_pre_hook(pre_hook)
    try:
        cfg = RunConfig(run_dir=tmp_path / "run", total_steps=1, lr=1e-2, warmup_steps=0, grad_accum=2,
                        eval_every=0, ckpt_every=0, max_grad_norm=0.0, weight_decay=0.0)
        builder_init = {n: p.detach().clone() for n, p in recipe.model_builder()[0].named_parameters()}
        CudaEngineRunner(cfg).run(recipe)
    finally:
        handle.remove()
    return grads, builder_init, holder["model"]


def _replay_sum_and_count(model, rp: SftBatch) -> tuple[torch.Tensor, float]:
    logits = F.linear(model.backbone(rp.input_ids[:, :-1]), model.head.weight).float()
    tgt = rp.labels[:, 1:]
    s = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100, reduction="sum")
    return s, float((tgt != -100).sum())


def _recipe(build, batches, replays, trajs, *, kl_beta: float = 0.1, max_resample_rounds: int = 3):
    recipe = OnlineGrpoRecipe(
        model_builder=build, prompt_batches=batches, eval_slices={}, reward_verifier=lambda c, m: 0.0,
        group_size=2, gen_len=6, rollout_temperature=1.0, mode="grpo", kl_beta=kl_beta, chunk_size=8,
        replay_batches=replays, replay_weight=0.3, filter_zero_variance_groups=True,
        max_resample_rounds=max_resample_rounds,
    )
    recipe._generate_group_rollouts = lambda st, b, **k: trajs[id(b)]  # type: ignore[method-assign]
    return recipe


def test_pr14_rl_replay_trains_when_all_groups_are_flat(tmp_path) -> None:
    """8e4658e: every group flat and filtered gave loss_item_count 0, so the runner skipped the step and the
    replay CE never trained. Now the step is replay_weight * token mean CE over both micro-batches."""
    build = _lora_builder()
    ref_model = build()[0]
    batches = [
        GrpoGroupPromptBatch(prompt_ids=torch.tensor([[1, 2]]), prompt_meta=(0,)),
        GrpoGroupPromptBatch(prompt_ids=torch.tensor([[3, 4]]), prompt_meta=(1,)),
    ]
    replays = [_replay_batch(11, [3, 8]), _replay_batch(12, [2])]
    trajs = {id(b): _traj(ref_model, [0.5, 0.5], 20 + i) for i, b in enumerate(batches)}
    grads, init, model = _run_one_step(tmp_path, _recipe(build, batches, replays, trajs))

    s0, n0 = _replay_sum_and_count(ref_model, replays[0])
    s1, n1 = _replay_sum_and_count(ref_model, replays[1])
    (0.3 * (s0 + s1) / (n0 + n1)).backward()
    want = {n: p.grad for n, p in ref_model.named_parameters() if p.requires_grad}
    assert set(grads) == set(want)
    for n in want:
        torch.testing.assert_close(grads[n], want[n], rtol=1e-5, atol=1e-7)
    moved = [n for n, p in model.named_parameters() if p.requires_grad and not torch.equal(p.detach(), init[n])]
    assert moved, "the optimizer step did not change any trainable parameter"


def test_pr14_rl_replay_and_policy_terms_normalised_separately(tmp_path) -> None:
    """Micro-batch A flat (no policy items), B active. The step is the GRPO loss over B's items plus
    replay_weight * (CE_sum_A + CE_sum_B) / (tokens_A + tokens_B). 8e4658e dropped A's replay and gave
    B's replay the policy share."""
    build = _lora_builder()
    ref_model = build()[0]
    batches = [
        GrpoGroupPromptBatch(prompt_ids=torch.tensor([[1, 2]]), prompt_meta=(0,)),
        GrpoGroupPromptBatch(prompt_ids=torch.tensor([[3, 4]]), prompt_meta=(1,)),
    ]
    replays = [_replay_batch(11, [3, 8]), _replay_batch(12, [2])]
    t_flat = _traj(ref_model, [0.5, 0.5], 20)
    t_act = _traj(ref_model, [1.0, 0.0], 21)
    trajs = {id(batches[0]): t_flat, id(batches[1]): t_act}
    grads, _, _ = _run_one_step(tmp_path, _recipe(build, batches, replays, trajs, max_resample_rounds=0))

    # GRPO by hand for B: ratio exp(new - old), clip [0.8, 1.28], k3 KL to the adapter-disabled base,
    # per-sequence token mean, then mean over sequences.
    beta = 0.1
    mask = (t_act.response_labels[:, 1:] != -100).float()
    new = _token_lp(ref_model.backbone, ref_model.head.weight, t_act.full_ids, t_act.response_labels)
    with torch.no_grad(), disable_adapters(ref_model):
        ref = _token_lp(ref_model.backbone, ref_model.head.weight, t_act.full_ids, t_act.response_labels)
    adv = compute_group_advantages(t_act.rewards)[0].reshape(-1, 1)
    ratio = torch.exp(new - t_act.old_token_logprobs)
    per_tok = -torch.min(ratio * adv, torch.clamp(ratio, 0.8, 1.28) * adv)
    per_tok = per_tok + beta * (torch.exp(ref - new) - (ref - new) - 1)
    l_policy = ((per_tok * mask).sum(-1) / mask.sum(-1)).mean()
    s0, n0 = _replay_sum_and_count(ref_model, replays[0])
    s1, n1 = _replay_sum_and_count(ref_model, replays[1])
    (l_policy + 0.3 * (s0 + s1) / (n0 + n1)).backward()
    want = {n: p.grad for n, p in ref_model.named_parameters() if p.requires_grad}
    assert set(grads) == set(want)
    for n in want:
        torch.testing.assert_close(grads[n], want[n], rtol=1e-5, atol=1e-7)


# --------------------------------------------------------------------------------------------
# 3. RL evaluate_slice: token-weighted, and an empty slice is not a pass
# --------------------------------------------------------------------------------------------


def _eval_recipe():
    return OnlineGrpoRecipe(
        model_builder=_lora_builder(),
        prompt_batches=[GrpoGroupPromptBatch(prompt_ids=torch.tensor([[1, 2]]), prompt_meta=(0,))],
        eval_slices={}, reward_verifier=lambda c, m: 0.0, group_size=2, gen_len=6, rollout_temperature=1.0,
        mode="grpo", kl_beta=0.0, chunk_size=8,
    )


def test_pr14_rl_evaluate_slice_is_token_weighted() -> None:
    """8e4658e averaged batch means (count = batches * 16). The slice score is the token mean log-prob."""
    recipe = _eval_recipe()
    state = recipe.build_state(None)  # type: ignore[arg-type]
    model = state.model
    batches = [_replay_batch(31, [1]), _replay_batch(32, [9, 7, 8])]
    with torch.no_grad():
        sums, toks = zip(*(_replay_sum_and_count(model, b) for b in batches))
        got = recipe.evaluate_slice(state, "s", batches)
    want = -float(sum(sums)) / float(sum(toks))
    assert got.score == pytest.approx(want, rel=1e-5)
    assert got.count == 4  # examples, as SftPreferenceRecipe.evaluate_slice


def test_pr14_rl_empty_slice_is_not_a_pass() -> None:
    from myron.contracts.val_delta import ValDeltaGate
    from myron.protocol import SliceScores

    recipe = _eval_recipe()
    state = recipe.build_state(None)  # type: ignore[arg-type]
    full = [_replay_batch(31, [4, 5])]
    empty = SftBatch(input_ids=full[0].input_ids, labels=torch.full_like(full[0].labels, -100))
    with torch.no_grad():
        m_full = recipe.evaluate_slice(state, "s", full)
        m_empty = recipe.evaluate_slice(state, "s", [empty])
    assert math.isnan(m_empty.score)
    gate = ValDeltaGate()
    gate.evaluate(SliceScores(step=0, primary=m_full.score, slices={"s": m_full}))
    dec = gate.evaluate(SliceScores(step=1, primary=m_full.score, slices={"s": m_empty}))
    assert [b[0] for b in dec.breaches] == ["s"]


# --------------------------------------------------------------------------------------------
# PR 14 round 3: the GRPO reference must score the initial model for any backbone_fn shape
# --------------------------------------------------------------------------------------------


class _Trunk(nn.Module):
    def __init__(self, vocab: int = 16, d_model: int = 24) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        e = self.emb(ids)
        steps = torch.arange(1, ids.shape[1] + 1, dtype=e.dtype).view(1, -1, 1)
        return self.proj(e + e.cumsum(dim=1) / steps)


class _TrunkLM(nn.Module):
    def __init__(self, alias: bool) -> None:
        super().__init__()
        self.trunk = _Trunk()
        self.head = nn.Linear(24, 16, bias=False)
        if alias:
            self.alias = self.trunk  # one submodule registered under two names

    def backbone(self, ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.trunk(ids)


class _ClosureLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.e = nn.Embedding(16, 24)
        self.l = nn.Linear(24, 24, bias=False)
        self.head = nn.Linear(24, 16, bias=False)


def _full_ft_builder(kind: str):
    """A builder that returns the same full fine-tune model on every call (as WrappedCausalLM.as_builder)."""
    torch.manual_seed(7)
    if kind == "module_backbone":  # backbone_fn is a module inside the policy
        m = _TrunkLM(alias=False)
        out = (m, m.trunk, m.head.weight)
    elif kind == "aliased_submodule":
        m = _TrunkLM(alias=True)
        out = (m, m.backbone, m.head.weight)
    else:  # a closure that holds a Parameter directly
        m = _ClosureLM()
        w = m.l.weight

        def bb(ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
            return m.e(ids) @ w

        out = (m, bb, m.head.weight)
    return lambda: out


def _full_ft_trajs(build, batches):
    import copy

    model, bb, head = build()
    trajs = {}
    for i, b in enumerate(batches):
        g = torch.Generator().manual_seed(30 + i)
        full = torch.randint(0, 16, (2, 8), generator=g)
        labels = full.clone()
        labels[:, :2] = -100
        with torch.no_grad():
            old = _token_lp(bb, head, full, labels)
        trajs[id(b)] = RolloutTrajectoryGroup(full, labels, old, torch.tensor([[1.0, 0.0]]))
    init = copy.deepcopy(model)
    return trajs, init


def _init_lp(kind: str, init: nn.Module, full: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if kind == "module_backbone":
        bb = init.trunk
    elif kind == "aliased_submodule":
        bb = init.backbone
    else:

        def bb(ids: torch.Tensor) -> torch.Tensor:
            return init.e(ids) @ init.l.weight

    return _token_lp(bb, init.head.weight, full, labels)


@pytest.mark.parametrize("kind", ["module_backbone", "aliased_submodule", "closure_parameter"])
def test_pr14_rl_full_finetune_reference_any_backbone_shape(tmp_path, kind: str, monkeypatch) -> None:
    """ddff29a: functional_call swapped a module reachable under two names twice, so the restore left the frozen
    copy inside the policy and the trunk stopped training; a closure holding a Parameter scored it live. Through
    the real runner: every trainable weight moves, and the reference the loss sees is the initial model."""
    import myron.recipes.rl_grpo as rl
    from myron.backends.torch_cuda.runner import CudaEngineRunner
    from myron.protocol import RunConfig

    build = _full_ft_builder(kind)
    batches = [GrpoGroupPromptBatch(prompt_ids=torch.tensor([[1, 2]]), prompt_meta=(0,))]
    trajs, init = _full_ft_trajs(build, batches)
    seen: list[tuple[torch.Tensor, torch.Tensor]] = []
    real = rl.compute_rl_policy_loss

    def capture(**kw):
        if kw.get("ref_token_logprobs") is not None:
            seen.append((kw["ref_token_logprobs"].detach().clone(), kw["valid_mask"].detach().clone()))
        return real(**kw)

    monkeypatch.setattr(rl, "compute_rl_policy_loss", capture)
    recipe = OnlineGrpoRecipe(
        model_builder=build, prompt_batches=batches, eval_slices={}, reward_verifier=lambda c, m: 0.0,
        group_size=2, gen_len=6, rollout_temperature=1.0, mode="grpo", kl_beta=0.1, chunk_size=8,
    )
    recipe._generate_group_rollouts = lambda st, b, **k: trajs[id(b)]  # type: ignore[method-assign]
    cfg = RunConfig(run_dir=tmp_path / "run", total_steps=6, lr=5e-2, warmup_steps=0, grad_accum=1,
                    eval_every=0, ckpt_every=0, max_grad_norm=0.0, weight_decay=0.0)
    CudaEngineRunner(cfg).run(recipe)

    model = build()[0]
    stuck = [n for (n, p), (_, q) in zip(model.named_parameters(), init.named_parameters()) if torch.equal(p, q)]
    assert not stuck, f"trainable weights that never moved: {stuck}"
    assert all(p.requires_grad for p in model.parameters())
    traj = trajs[id(batches[0])]
    want = _init_lp(kind, init, traj.full_ids, traj.response_labels)
    assert len(seen) == 6
    for ref_lp, mask in seen:
        torch.testing.assert_close(ref_lp * mask, want * mask, rtol=1e-5, atol=1e-6)


def test_pr14_rl_reference_pass_that_raises_restores_the_policy(tmp_path) -> None:
    """If the reference pass raises inside the backbone, the policy keeps its live weights (aliased submodule)."""
    from myron.protocol import RunConfig

    m, bb, head = _full_ft_builder("aliased_submodule")()
    armed = {"on": False}

    def raising_bb(ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        if armed["on"]:
            armed["on"] = False  # the first scoring call after arming is the reference pass
            raise RuntimeError("reference pass failed")
        return bb(ids)

    def build():
        return m, raising_bb, head

    batches = [GrpoGroupPromptBatch(prompt_ids=torch.tensor([[1, 2]]), prompt_meta=(0,))]
    trajs, _ = _full_ft_trajs(build, batches)
    recipe = OnlineGrpoRecipe(
        model_builder=build, prompt_batches=batches, eval_slices={}, reward_verifier=lambda c, m_: 0.0,
        group_size=2, gen_len=6, rollout_temperature=1.0, mode="grpo", kl_beta=0.1, chunk_size=8,
    )
    recipe._generate_group_rollouts = lambda st, b, **k: trajs[id(b)]  # type: ignore[method-assign]
    state = recipe.build_state(RunConfig(run_dir=tmp_path / "run", total_steps=1))
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.25)  # the live policy now differs from the step-0 snapshot
    live = {n: (p.data_ptr(), p.detach().clone()) for n, p in m.named_parameters()}
    armed["on"] = True
    with pytest.raises(RuntimeError, match="reference pass failed"):
        recipe.forward_and_loss(state, batches[0])
    for n, p in m.named_parameters():
        assert p.data_ptr() == live[n][0], n
        torch.testing.assert_close(p.detach(), live[n][1], rtol=0, atol=0)
    loss, _ = recipe.forward_and_loss(state, batches[0])  # and the next pass works
    assert torch.isfinite(loss)


class _TiedLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(16, 24)
        self.proj = nn.Linear(24, 24)

    def backbone(self, ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.proj(self.emb(ids))


@pytest.mark.parametrize("detached", [True, False])
def test_pr14_rl_reference_refuses_a_head_that_aliases_a_trainable_weight(detached: bool) -> None:
    """A head handed over as `emb.weight.detach()` (a tied embedding) shares storage with a trainable weight but is
    not that parameter: the snapshot swap misses it and the reference scored it live. It now raises; the parameter
    itself is accepted."""
    from myron.recipes.sft_pref import FrozenReference

    torch.manual_seed(3)
    m = _TiedLM()
    head = m.emb.weight.detach() if detached else m.emb.weight
    recipe = OnlineGrpoRecipe(
        model_builder=lambda: (m, m.backbone, head),
        prompt_batches=[GrpoGroupPromptBatch(prompt_ids=torch.tensor([[1, 2]]), prompt_meta=(0,))],
        eval_slices={}, reward_verifier=lambda c, m_: 0.0, group_size=2, gen_len=6, rollout_temperature=1.0,
        mode="grpo", kl_beta=0.1, chunk_size=8,
    )
    if detached:
        with pytest.raises(ValueError, match="shares storage with the trainable parameter 'emb.weight'"):
            recipe.build_state(None)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="shares storage"):
            FrozenReference(m, extra=(head,))  # the DPO reference and the self-distillation teacher use this
    else:
        assert "frozen_ref" in recipe.build_state(None).extra  # type: ignore[arg-type]
