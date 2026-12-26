"""Audit 2026-12-26, suspected items: each test states its reference.

s1 Tether grad accumulation over token-budget micro-batches vs one big batch.
s2 Tether clipping: one global-norm clip over all trainable params (torch clip_grad_norm_).
s3 Tether LR schedule length vs the optimizer steps the loop takes with --max-batch-tokens.
s4 dflash2 per-step loss mean ignores skipped rows.
s5 CUDA runner AdamW: no weight decay on biases / norm weights (HF Trainer.get_decay_parameter_names).
s6 RL full fine-tune with beta > 0 keeps a frozen initial reference (TRL GRPOTrainer).
s7 DAPO soft overlong punishment uses the requested L_cache (DAPO eq. 13, TRL get_soft_overlong_punishment).
"""

from __future__ import annotations

import random

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from myron.tether import train as tt
from myron.tether.model import Qwen4TetherConfig, TrilinearCandidateSelector, compute_dpace_tether_loss

V, D, K, A, TK = 64, 16, 4, 3, 8


HEAD = 0.5 * torch.randn(V, D, generator=torch.Generator().manual_seed(9))


def _micro(bsz: int, full_frac: float, seed: int, sharp: float = 2.0, agree: bool = False) -> dict[str, torch.Tensor]:
    """Valid slots form a prefix per anchor (targets past the sequence end are invalid), as in Tether.
    With `agree` the teacher's top-k is the student's own (high DPACE survival), else random (floor)."""
    g = torch.Generator().manual_seed(seed)
    full = torch.rand(bsz, A, generator=g) < full_frac
    cut = torch.where(full, torch.full((bsz, A), K), torch.randint(1, K, (bsz, A), generator=g))
    m = torch.arange(K).view(1, 1, K) < cut.unsqueeze(-1)
    out = {
        "bh": sharp * torch.randn(bsz, A, K, D, generator=g),
        "dl": 0.1 * torch.randn(bsz, A, K, D, generator=g),
        "u": torch.randn(bsz, A, K, D, generator=g),
        "th": torch.randn(bsz, A, K, D, generator=g),
        "ids": torch.stack([torch.randperm(V, generator=g)[:TK] for _ in range(bsz * A * K)]).reshape(bsz, A, K, TK),
        "tlp": F.log_softmax(sharp * torch.randn(bsz, A, K, TK, generator=g), -1),
        "bonus": torch.randint(0, V, (bsz, A), generator=g),
        "prefix": torch.randint(0, V, (bsz, A, K - 1), generator=g),
        "mask": m,
    }
    if agree:
        top = torch.topk(out["bh"] @ HEAD.T, TK, dim=-1)
        out["ids"], out["tlp"] = top.indices, F.log_softmax(top.values, -1)
    return out


class _Toy(nn.Module):
    """Trunk outputs as parameters (one slice per micro-batch) plus an optional trilinear selector."""

    def __init__(self, parts: list[dict[str, torch.Tensor]], selector: bool, sizes: list[int]) -> None:
        super().__init__()
        self.sizes = sizes
        self.bh = nn.Parameter(torch.cat([p["bh"] for p in parts]))
        self.dl = nn.Parameter(torch.cat([p["dl"] for p in parts]))
        if selector:
            torch.manual_seed(3)
            cfg = Qwen4TetherConfig(vocab_size=V, d_draft=D, hidden_size=D, selector_rank=8, selector_top_k=TK)
            self.candidate_selector = TrilinearCandidateSelector(cfg)
        else:
            self.candidate_selector = None


def _loss(model: _Toy, data: dict[str, torch.Tensor], sl: slice, head: torch.Tensor, **kw):
    sel = model.candidate_selector
    k_fb = K if (sel is not None or kw.get("feedback_from_slot0")) else K - 1
    return compute_dpace_tether_loss(
        model.bh[sl], None if sel is not None else model.dl[sl][:, :, :k_fb], data["th"][sl], data["ids"][sl], data["tlp"][sl],
        head, data["mask"][sl], u_slots=data["u"][sl] if sel is not None else None,
        bonus_ids=data["bonus"][sl] if sel is not None else None,
        teacher_prefix_ids=data["prefix"][sl] if sel is not None else None,
        candidate_selector=sel, shortlist_k=TK, **kw,
    )


def _grads(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


@pytest.mark.parametrize("variant", ["selector", "feedback_from_slot0", "slot1_feedback"])
def test_s1_tether_accumulation_equals_one_big_batch(variant: str) -> None:
    """Reference: one forward/backward on the concatenated window (each loss term divides by its weight
    sum over the whole window). Micro-batches differ in size and in supervised-slot fraction, like
    token-budget batches. 8ea57b5 weighted each micro-batch mean by its valid-slot count."""
    # Micro-batch A: short rows, many anchors cut by the sequence end, a soft teacher (low survival);
    # micro-batch B: one long row, every slot valid, a sharp teacher.
    parts = [_micro(4, 0.3, 1, sharp=0.5), _micro(1, 1.0, 2, sharp=3.0, agree=True)]
    sizes = [4, 1]
    data = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    head = HEAD
    kw = {"feedback_from_slot0": variant != "slot1_feedback"}
    selector = variant == "selector"
    model = _Toy(parts, selector, sizes)
    slices = [slice(0, 4), slice(4, 5)]

    loss, _ = _loss(model, data, slice(0, 5), head, **kw)
    loss.backward()
    ref = _grads(model)
    model.zero_grad(set_to_none=True)

    # Old rule (8ea57b5): mean loss times valid-slot count, divided by the window's count.
    counts = [float(data["mask"][sl].sum()) for sl in slices]
    for sl, n in zip(slices, counts):
        loss_i, _ = _loss(model, data, sl, head, **kw)
        (loss_i * n / sum(counts)).backward()
    old_err = float((_grads(model) - ref).norm() / ref.norm())
    model.zero_grad(set_to_none=True)

    if variant == "slot1_feedback":
        # Two denominators on shared trunk parameters: refused rather than approximated.
        with pytest.raises(ValueError, match="feedback_from_slot0"):
            _loss(model, data, slices[0], head, count_weighted=True, **kw)
        return

    trunk = sel = 0.0
    for sl in slices:
        loss_i, met = _loss(model, data, sl, head, count_weighted=True, **kw)
        trunk += met["trunk_count"]
        sel += met.get("selector_count", 0.0)
        loss_i.backward()
    assert tt.finish_tether_accumulation(model, trunk, sel, world_size=1)
    new_err = float((_grads(model) - ref).norm() / ref.norm())
    print(f"s1[{variant}] relative grad error: valid-count rule {old_err:.4f}, weight-sum rule {new_err:.2e}")
    assert old_err > 1e-2
    torch.testing.assert_close(_grads(model), ref, atol=1e-5, rtol=1e-4)


def test_s2_tether_clip_is_one_global_norm() -> None:
    """Reference: torch.nn.utils.clip_grad_norm_ over all trainable params once per optimizer step.
    8ea57b5 clipped the trunk and the dense selector separately to 1.0 each and value-clipped the codebooks."""
    parts = [_micro(1, 1.0, 1)]
    model = _Toy(parts, True, [1])
    torch.manual_seed(0)
    for p in model.parameters():
        p.grad = torch.randn_like(p) * 3.0
    ref = [p.grad.clone() for p in model.parameters()]
    ref_norm = float(torch.stack([g.norm() for g in ref]).norm())
    coef = min(1.0, 1.0 / (ref_norm + 1e-6))  # torch clip_grad_norm_ rule
    norm = tt.clip_tether_grad_norm(model, 1.0)
    assert norm == pytest.approx(ref_norm, rel=1e-5)
    for p, r in zip(model.parameters(), ref):
        torch.testing.assert_close(p.grad, r * coef)
    total = torch.cat([p.grad.flatten() for p in model.parameters()]).norm()
    assert float(total) == pytest.approx(1.0, rel=1e-5)


def test_s3_tether_schedule_length_matches_loop_steps() -> None:
    """Reference: total optimizer steps = steps the epoch loop really takes. 8ea57b5 used
    len(rows) // (batch_size * world * accum), which ignores token-budget packing."""
    rng = random.Random(0)
    rows = [([1] * min(4096, max(64, int(rng.lognormvariate(6.0, 0.9)))), [True], "d") for _ in range(4000)]
    bs, mbt, world, accum, epochs = 16, 16384, 1, 4, 2
    plans = [
        tt.plan_epoch_batches(rows, ep, batch_size=bs, max_batch_tokens=mbt, dp_world_size=world, grad_accum=accum)
        for ep in range(epochs)
    ]
    loop_steps = sum(len(p) for p in plans) // (world * accum)
    old_steps = max(1, len(rows) // (bs * world * accum)) * epochs
    print(f"s3: loop takes {loop_steps} optimizer steps; 8ea57b5 schedule length {old_steps}")
    assert old_steps < loop_steps  # the old schedule (and the loop's stop) ended early
    assert tt.tether_total_steps(plans, world * accum) == loop_steps
    for p in plans:
        assert len(p) % (world * accum) == 0
        assert all(len(b) * max(len(x[0]) for x in b) <= mbt or len(b) == 1 for b in p)


def test_s4_dflash2_skipped_rows_return_none_before_any_loss() -> None:
    """dflash2 main divides the summed grads by `nseq`, the rows whose seq_loss is not None (fixed in
    1b07e4c); a row without anchor candidates returns None and never reaches the normaliser."""
    from types import SimpleNamespace

    from myron.dflash2.train import seq_loss

    cfg = SimpleNamespace(block=4)
    taps = torch.zeros(5, 2)
    out = seq_loss(None, cfg, None, taps, None, [1, 2, 3, 4, 5], 5, False, 4, 4.0, random.Random(0), 1.0, 1.0, True)
    assert out is None


def test_s5_runner_weight_decay_skips_bias_and_norms() -> None:
    """Reference: transformers 5.27.1 Trainer.get_decay_parameter_names."""
    transformers = pytest.importorskip("transformers")
    from myron.backends.torch_cuda.runner import adamw_param_groups, decay_parameter_names

    cfg = transformers.Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, attention_bias=True,
    )
    model = transformers.AutoModelForCausalLM.from_config(cfg)
    hf = set(transformers.Trainer.get_decay_parameter_names(None, model))
    assert decay_parameter_names(model) == hf
    assert any("bias" in n for n, _ in model.named_parameters())

    groups = adamw_param_groups(model, 0.1)
    wd_of = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
    for name, p in model.named_parameters():
        assert wd_of[id(p)] == (0.1 if name in hf else 0.0), name

    class Custom(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4)
            self.ln = nn.LayerNorm(4)
            self.rms = nn.RMSNorm(4)

    assert decay_parameter_names(Custom()) == {"proj.weight"}


def test_s5_runner_builds_grouped_adamw_with_config_betas(tmp_path) -> None:
    from myron.backends.torch_cuda import runner
    from myron.protocol import ParityReport, RunConfig

    class Recipe:
        def build_state(self, cfg):
            torch.manual_seed(0)
            net = nn.Sequential(nn.Linear(3, 3), nn.LayerNorm(3), nn.Linear(3, 1, bias=False))
            self.state = runner.TorchTrainState(net, None)
            return self.state

        def parity_gate(self, state):
            return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

        def build_data(self, cfg):
            return [torch.ones(2, 3)] * 4, {}

        def forward_and_loss(self, state, batch):
            return state.model(batch).square().mean(), {}

    rec = Recipe()
    cfg = RunConfig(tmp_path, total_steps=1, eval_every=0, ckpt_every=0, warmup_steps=0, weight_decay=0.05,
                    adam_betas=(0.9, 0.999))
    runner.CudaEngineRunner(cfg).run(rec)
    opt = rec.state.optimizer
    by_wd = {g["weight_decay"]: g for g in opt.param_groups}
    net = rec.state.model
    assert {id(p) for p in by_wd[0.05]["params"]} == {id(net[0].weight), id(net[2].weight)}
    assert {id(p) for p in by_wd[0.0]["params"]} == {id(net[0].bias), id(net[1].weight), id(net[1].bias)}
    assert all(g["betas"] == (0.9, 0.999) for g in opt.param_groups)


def _rl_recipe(build, kl_beta: float = 0.1):
    from myron.recipes import GrpoGroupPromptBatch, OnlineGrpoRecipe

    return OnlineGrpoRecipe(
        model_builder=build,
        prompt_batches=[GrpoGroupPromptBatch(prompt_ids=torch.tensor([[1, 2]]), prompt_meta=(0,))],
        eval_slices={}, reward_verifier=lambda c, m: 0.0, group_size=2, gen_len=6, rollout_temperature=1.0,
        mode="grpo", kl_beta=kl_beta, chunk_size=8,
    )


def _rl_traj(bb, w):
    from myron.backends.torch_cuda.kernels import chunked_token_logprobs
    from myron.recipes.rl_grpo import RolloutTrajectoryGroup

    g = torch.Generator().manual_seed(4)
    full = torch.randint(0, 16, (2, 8), generator=g)
    labels = full.clone()
    labels[:, :2] = -100
    with torch.no_grad():
        old = chunked_token_logprobs(bb(full[:, :-1]), w, labels[:, 1:], chunk_size=8)
    return RolloutTrajectoryGroup(full, labels, old, torch.tensor([[1.0, 0.0]]))


class TinyLM(nn.Module):
    def __init__(self, vocab: int = 16, d_model: int = 24) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def backbone(self, ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        e = self.emb(ids)
        steps = torch.arange(1, ids.shape[1] + 1, dtype=e.dtype).view(1, -1, 1)
        return self.q_proj(e + e.cumsum(dim=1) / steps)


def _builder(lora: bool, train_head: bool = False):
    def build():
        torch.manual_seed(5)
        m = TinyLM()
        if lora:
            from myron.adapters import inject_lora

            inject_lora(m, target_suffixes=("q_proj",), rank=4, alpha=8.0)
            m.head.weight.requires_grad_(train_head)
        return m, m.backbone, m.head.weight

    return build


def test_s6_full_finetune_reference_is_frozen_initial_model() -> None:
    """Reference: TRL GRPOTrainer with beta > 0 and no PEFT scores ref logprobs with a frozen copy of the
    initial model. 8ea57b5 used `disable_adapters` on a model without adapters: ref == policy, KL == 0."""
    from myron.backends.torch_cuda.kernels import chunked_token_logprobs

    build = _builder(lora=False)
    recipe = _rl_recipe(build)
    state = recipe.build_state(None)  # type: ignore[arg-type]
    with torch.no_grad():
        for p in state.model.parameters():
            p.add_(0.2 * torch.randn_like(p))  # the policy has moved away from step 0
    traj = _rl_traj(state.extra["backbone_fn"], state.extra["lm_head_weight"])
    recipe._generate_group_rollouts = lambda st, b, **k: traj  # type: ignore[method-assign]
    _, met = recipe.forward_and_loss(state, recipe._prompt_pool[0])
    assert met["kl_div"] > 1e-4

    init, bb0, w0 = build()
    with torch.no_grad():
        want = chunked_token_logprobs(bb0(traj.full_ids[:, :-1]), w0, traj.response_labels[:, 1:], chunk_size=8)
        with state.extra["frozen_ref"].active():
            got = recipe._score(state, traj, traj.response_labels[:, 1:])
    valid = traj.response_labels[:, 1:] != -100
    torch.testing.assert_close(got[valid], want[valid])
    assert all(p.requires_grad for p in state.model.parameters())  # the policy itself stays trainable


def test_s6_lora_reference_stays_adapter_disabled_base() -> None:
    state = _rl_recipe(_builder(lora=True)).build_state(None)  # type: ignore[arg-type]
    assert "frozen_ref" not in state.extra
    # A trainable weight outside the adapters is not undone by disabling them: keep a frozen snapshot.
    state2 = _rl_recipe(_builder(lora=True, train_head=True)).build_state(None)  # type: ignore[arg-type]
    assert "frozen_ref" in state2.extra
    assert "frozen_ref" not in _rl_recipe(_builder(lora=False), kl_beta=0.0).build_state(None).extra  # type: ignore[arg-type]


def _trl_soft_overlong(n: int, lmax: int, lcache: int) -> float:
    if n <= lmax - lcache:
        return 0.0
    if n <= lmax:
        return (lmax - lcache - n) / lcache
    return -1.0


def test_s7_dapo_overlong_buffer_uses_requested_cache() -> None:
    """DAPO eq. 13 / TRL soft_overlong_punishment with L_max = 4096, L_cache = 4096. 8ea57b5 capped
    L_cache at L_max // 2 = 2048: no penalty below 2048 tokens and a steeper ramp after."""
    from myron.recipes import apply_dapo_overlong_penalty

    lmax = lcache = 4096
    for n in (1000, 2048, 3000, 4096):
        got = apply_dapo_overlong_penalty(0.0, n, True, lmax, overlong_buffer=lcache, max_penalty=1.0)
        assert got == pytest.approx(_trl_soft_overlong(n, lmax, lcache)), n
    with pytest.raises(ValueError, match="overlong_buffer"):
        apply_dapo_overlong_penalty(0.0, 10, True, 100, overlong_buffer=200, max_penalty=1.0)


# ---------------------------------------------------------------------------------------------
# s5b: the MLX runner decayed every trainable parameter (biases and norm weights too)
# ---------------------------------------------------------------------------------------------


def test_s5b_mlx_runner_weight_decay_skips_bias_and_norms(tmp_path) -> None:
    mx = pytest.importorskip("mlx.core")
    import mlx.nn as mnn
    import numpy as np

    from myron.backends.mlx_metal.runner import MlxEngineRunner, MlxTrainState
    from myron.protocol import ParityReport, RunConfig

    holder = {}

    class _Net(mnn.Module):
        def __init__(self):
            super().__init__()
            self.proj = mnn.Linear(4, 4, bias=True)
            self.norm = mnn.RMSNorm(4)

        def __call__(self, x):
            return self.norm(self.proj(x))

    class _Recipe:
        def build_state(self, cfg):
            m = _Net()
            m.proj.bias = mx.ones((4,))
            holder["m"] = m
            holder["w0"] = np.array(m.proj.weight)
            return MlxTrainState(model=m)

        def parity_gate(self, state):
            return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

        def build_data(self, cfg):
            return [mx.ones((1, 4))], {}

        def forward_and_loss(self, state, batch):
            return 0.0 * state.model(batch).sum(), {}  # zero gradient: only decoupled decay moves weights

    cfg = RunConfig(
        run_dir=tmp_path, total_steps=1, lr=0.5, warmup_steps=0, min_lr_ratio=1.0,
        weight_decay=0.2, max_grad_norm=0.0, eval_every=0, ckpt_every=0,
    )
    MlxEngineRunner(cfg).run(_Recipe())
    m = holder["m"]
    np.testing.assert_allclose(np.array(m.proj.weight), holder["w0"] * (1 - 0.5 * 0.2), rtol=1e-6)
    np.testing.assert_allclose(np.array(m.proj.bias), np.ones(4), rtol=0, atol=0)
    np.testing.assert_allclose(np.array(m.norm.weight), np.ones(4), rtol=0, atol=0)
