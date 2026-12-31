"""Audit 2026-12-29, group `routed`: routed MTP, routed likelihood and the Qwen style recipe."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

from myron.backends.torch_cuda.runner import CudaEngineRunner, TorchTrainState
from myron.protocol import RunConfig
from myron.recipes.healed_drafter import HealedDrafterRecipe, HealedRealOpenMTP
from myron.recipes.orthogonal_signature import (
    OrthogonalSignatureClassifier,
    OrthogonalSignatureRecipe,
    SignatureBatch,
)
from myron.recipes.routed_likelihood import (
    RoutedAuthorCausalLM,
    RoutedLikelihoodBatch,
    RoutedLikelihoodRecipe,
)
from myron.recipes.routed_mtp import (
    RoutedAuthorMTP,
    RoutedMTPBatch,
    RoutedMTPRecipe,
    compute_routed_mtp_loss,
)

VOCAB, HIDDEN = 96, 64


class _Trunk(nn.Module):
    """Three residual layers, each row and position on its own, that expose every hidden state."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, HIDDEN)
        self.q_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.v_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.o_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def forward(self, inputs_embeds: torch.Tensor, **kwargs) -> SimpleNamespace:
        states = [inputs_embeds]
        for layer in (self.q_proj, self.v_proj, self.o_proj):
            states.append(states[-1] + torch.tanh(layer(states[-1])))
        return SimpleNamespace(last_hidden_state=states[-1], hidden_states=tuple(states))


class _CausalLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _Trunk()
        self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)


# ---------------------------------------------------------------------------
# L3-1 and RC5-1: RoutedAuthorMTP stepped its drafter block, norms and depth fusion in the
# trunk's BF16 or FP16, so small AdamW updates rounded away (BF16) or became NaN (FP16).
# ---------------------------------------------------------------------------


def _mtp(dtype: torch.dtype) -> RoutedAuthorMTP:
    torch.manual_seed(3)
    return RoutedAuthorMTP(_CausalLM().to(dtype), n_authors=4, horizons=3, n_heads=4, rank=4, alpha=8.0)


def _mtp_batch() -> RoutedMTPBatch:
    ids = torch.randint(1, VOCAB, (4, 12), generator=torch.Generator().manual_seed(5))
    # Every author is a candidate of some row, so every routed tensor gets a gradient.
    authors = torch.tensor([[0, 1, 2], [1, 2, 3], [2, 3, 0], [3, 0, 1]])
    return RoutedMTPBatch(input_ids=ids, attention_mask=torch.ones_like(ids), candidate_authors=authors)


def _mtp_recipe(model: RoutedAuthorMTP) -> RoutedMTPRecipe:
    return RoutedMTPRecipe(lambda cfg: TorchTrainState(model=model), lambda cfg: ([_mtp_batch()], {}))


def _train_mtp(model: RoutedAuthorMTP, run_dir: Path, steps: int) -> None:
    """The runner's AdamW at the default learning rate, held at its peak."""
    cfg = RunConfig(run_dir=run_dir, total_steps=steps, warmup_steps=0, min_lr_ratio=1.0, eval_every=0, ckpt_every=0)
    assert CudaEngineRunner(cfg).run(_mtp_recipe(model)).completed_steps == steps


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mtp_trains_fp32_weights_and_computes_in_the_trunk_dtype(dtype) -> None:
    model = _mtp(dtype)
    low = {k: p.dtype for k, p in model.named_parameters() if p.requires_grad and p.dtype != torch.float32}
    assert not low, f"{len(low)} trainable tensors are not FP32: {low}"
    assert {p.dtype for p in model.parameters() if not p.requires_grad} == {dtype}
    # The rotary frequencies must not pass through the trunk dtype either.
    assert torch.equal(model.mtp_block.inv_freq, _mtp(torch.float32).mtp_block.inv_freq)

    batch = _mtp_batch()
    states, embedded = model.encode_trunk(batch.input_ids, batch.attention_mask)
    fused = model.fuse_trunk(states)
    drafted = model.mtp_block(fused, embedded, batch.attention_mask, torch.arange(4), horizon_idx=1)
    assert fused.dtype == drafted.dtype == dtype


def test_mtp_on_a_bf16_trunk_keeps_every_small_adamw_update(tmp_path) -> None:
    model = _mtp(torch.bfloat16)
    start = {k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad}
    _train_mtp(model, tmp_path, steps=20)
    after = dict(model.named_parameters())
    moved = {k: (after[k].detach() != before).float().mean().item() for k, before in start.items()}
    stuck = {k: round(share, 3) for k, share in moved.items() if share < 0.99}
    assert not stuck, f"share of entries that changed in 20 steps: {stuck}"


def test_mtp_on_an_fp16_trunk_stays_finite(tmp_path) -> None:
    model = _mtp(torch.float16)
    _train_mtp(model, tmp_path, steps=1)
    broken = [k for k, p in model.named_parameters() if p.requires_grad and not torch.isfinite(p).all()]
    assert not broken, f"NaN or inf after one optimizer step: {broken}"
    assert _mtp_recipe(model).parity_gate(TorchTrainState(model=model)).passed
    assert torch.isfinite(compute_routed_mtp_loss(model, _mtp_batch())[0])


def test_mtp_run_stops_when_the_whole_model_was_cast_below_fp32(tmp_path) -> None:
    model = _mtp(torch.bfloat16).to(torch.bfloat16)
    with pytest.raises(RuntimeError, match="below FP32"):
        _train_mtp(model, tmp_path, steps=1)


# ---------------------------------------------------------------------------
# RC5-5: RoutedLikelihoodRecipe averaged the sibling pair win rate over eval batches, so the
# same rows gave another value when the last batch was short.
# ---------------------------------------------------------------------------


def test_an_empty_mtp_slice_is_not_measured() -> None:
    """It stopped the run with "need at least one array to concatenate"; the other recipes report NaN over 0 rows."""
    model = _mtp(torch.float32)
    metric = _mtp_recipe(model).evaluate_slice(TorchTrainState(model=model), "dev", [])
    assert math.isnan(metric.score) and metric.count == 0


def _likelihood_model() -> RoutedAuthorCausalLM:
    torch.manual_seed(0)
    model = RoutedAuthorCausalLM(_CausalLM(), n_authors=4, n_prefix_tokens=2, rank=4)
    with torch.no_grad():
        for layer in model.routed_layers:
            layer.lora_b.normal_(0.0, 0.3)
    return model.eval()


@torch.no_grad()
def test_sibling_pair_win_is_the_share_of_rows_for_every_batching() -> None:
    model = _likelihood_model()
    ids = torch.randint(1, VOCAB, (6, 8))
    mask = torch.ones_like(ids)
    scores = torch.stack(
        [model.sequence_mean_logprobs(ids, mask, torch.full((6,), author))[0] for author in range(4)], dim=1
    )
    # Three rows whose true author scores highest, then three whose true author scores lowest.
    wins = torch.arange(6) < 3
    true = torch.where(wins, scores.argmax(1), scores.argmin(1))
    sibling = torch.where(wins, scores.argmin(1), scores.argmax(1))
    recipe = RoutedLikelihoodRecipe(lambda cfg: TorchTrainState(model=model), lambda cfg: ([], {}))
    seen = {}
    for sizes in ((6,), (5, 1), (4, 2), (1, 1, 4)):
        rows = zip(*(x.split(sizes) for x in (ids, mask, true, sibling)))
        metric = recipe.evaluate_slice(
            TorchTrainState(model=model), "held_out", [RoutedLikelihoodBatch(*row) for row in rows]
        )
        assert metric.count == 6
        seen[sizes] = metric.aux["sibling_pair_win"]
    assert seen == dict.fromkeys(seen, 0.5)


# ---------------------------------------------------------------------------
# RC5-6: an eval slice without rows scored 0.0, which passed the gate and promoted best/. It has no score, which would
# hold every checkpoint, so the run stops before it trains.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("held_out", ["no batches", "a batch without rows"])
def test_empty_likelihood_slice_stops_the_run_before_it_trains(tmp_path, held_out) -> None:
    ids = torch.randint(1, VOCAB, (4, 8), generator=torch.Generator().manual_seed(1))
    rows = (ids, torch.ones_like(ids), torch.tensor([0, 1, 2, 3]), torch.tensor([1, 2, 3, 0]))
    batches = [] if held_out == "no batches" else [RoutedLikelihoodBatch(*(x[:0] for x in rows))]
    recipe = RoutedLikelihoodRecipe(
        lambda cfg: TorchTrainState(model=_likelihood_model()),
        lambda cfg: ([RoutedLikelihoodBatch(*rows)], {"held_out": batches}),
    )
    cfg = RunConfig(
        run_dir=tmp_path, total_steps=2, warmup_steps=0, eval_every=1, ckpt_every=0, primary_metric="held_out"
    )
    with pytest.raises(ValueError, match="nothing to score in held_out,"):
        CudaEngineRunner(cfg).run(recipe)
    assert (tmp_path / "log.jsonl").read_text() == "" and not (tmp_path / "best").exists()
    metric = recipe.evaluate_slice(recipe.build_state(cfg), "held_out", batches)
    assert math.isnan(metric.score) and metric.count == 0


def test_a_slice_that_is_empty_after_step_0_is_named(tmp_path) -> None:
    """A generator gives its batches once. The gate holds what it cannot score, and the run says why."""
    ids = torch.randint(1, VOCAB, (4, 8), generator=torch.Generator().manual_seed(1))
    rows = RoutedLikelihoodBatch(ids, torch.ones_like(ids), torch.tensor([0, 1, 2, 3]), torch.tensor([1, 2, 3, 0]))
    recipe = RoutedLikelihoodRecipe(
        lambda cfg: TorchTrainState(model=_likelihood_model()),
        lambda cfg: ([rows], {"held_out": iter([rows]), "again": [rows]}),
    )
    cfg = RunConfig(run_dir=tmp_path, total_steps=2, warmup_steps=0, eval_every=2, ckpt_every=0, primary_metric="again")
    with pytest.warns(UserWarning, match="score of held_out is NaN at step 2, .* holds this checkpoint: there is nothing"):
        assert CudaEngineRunner(cfg).run(recipe).best_step == 0


def test_empty_signature_and_drafter_slices_have_no_score() -> None:
    """Review of 30 December: these two recipes still scored such a slice 0.0."""
    clf, drafter = MagicMock(spec=OrthogonalSignatureClassifier), MagicMock(spec=HealedRealOpenMTP)
    for model in (clf, drafter):
        model.parameters.side_effect = lambda: iter([torch.zeros(1)])
        model.training = False
    clf.head = SimpleNamespace(scale=lambda: torch.tensor(1.0), n_target_classes=3)
    clf.return_value = (torch.zeros(2, 3), None, torch.zeros(2, 4))
    ids = torch.ones(2, 4, dtype=torch.long)
    unlabelled = SignatureBatch(ids, torch.ones_like(ids), torch.tensor([-100, 7]), torch.zeros(2), torch.arange(2))
    signature = OrthogonalSignatureRecipe(MagicMock(), MagicMock())
    for recipe, model, batches in (
        (signature, clf, []),
        (signature, clf, [unlabelled]),
        (HealedDrafterRecipe(MagicMock(), MagicMock()), drafter, []),
    ):
        metric = recipe.evaluate_slice(TorchTrainState(model=model), "held_out", batches)
        assert math.isnan(metric.score) and metric.count == 0


def _scored_rows(kind, rows):
    """evaluate_slice of a recipe on some of six rows, of which the last two have nothing that could be scored."""
    ids = torch.randint(1, VOCAB, (6, 8), generator=torch.Generator().manual_seed(2))
    mask, author = torch.ones_like(ids), torch.tensor([0, 1, 2, 3, 0, 1])
    if kind == "likelihood":
        mask[4:] = 0
        model = _likelihood_model()
        recipe = RoutedLikelihoodRecipe(MagicMock(), MagicMock())
        batch = RoutedLikelihoodBatch(ids[rows], mask[rows], author[rows], (author[rows] + 1) % 4)
    elif kind == "mtp":
        mask[4:, 1:] = 0  # one token has no next one
        model = _mtp(torch.float32)
        recipe = _mtp_recipe(model)
        batch = RoutedMTPBatch(ids[rows], mask[rows], author[rows, None])
    else:
        model = MagicMock(spec=HealedRealOpenMTP, training=False)
        model.parameters.side_effect = lambda: iter([torch.zeros(1)])
        logprobs = torch.tensor([-1.0, -3.0, -2.0, -4.0, 0.0, 0.0])[rows, None, None]
        model.forward_anchors.return_value = {"logprobs": logprobs, "top1": (logprobs > -2).float(), "valid": logprobs < 0}
        recipe, batch = HealedDrafterRecipe(MagicMock(), MagicMock()), MagicMock(is_target_writer=torch.arange(6)[rows] % 2 == 0)
    return recipe.evaluate_slice(TorchTrainState(model=model), "held_out", [batch])


@torch.no_grad()
@pytest.mark.parametrize("kind", ["likelihood", "mtp", "drafter"])
def test_a_row_with_nothing_to_score_does_not_count(kind) -> None:
    """All authors had the same score for it, and for the drafter it was the best score that a row can have."""
    metric = _scored_rows(kind, slice(0, 6))
    assert metric.count == 4 and metric == _scored_rows(kind, slice(0, 4))
    metric = _scored_rows(kind, slice(4, 6))
    assert math.isnan(metric.score) and metric.count == 0


def test_a_drafter_slice_of_rivals_only_is_not_measured() -> None:
    """Its score was 0.0 at every step."""
    metric = _scored_rows("drafter", [1, 3])
    assert math.isnan(metric.score) and metric.count == 0
    assert _scored_rows("drafter", [0, 2]).score == 0.5  # top-1 accuracy, where there are no rivals


# ---------------------------------------------------------------------------
# Qwen style recipe: tiny random backbones of the two architectures it trains.
# ---------------------------------------------------------------------------

ROWS = [([5, 6, 7, 8, 9, 10], 0), ([11, 12, 13, 14, 15, 16], 1), ([17, 18, 19, 20, 21, 22], 2)]


def _qwen(name: str, layers: int = 4) -> nn.Module:
    """Frozen, as the pack loader returns it. Every fourth block is attention, the others gated DeltaNet."""
    pytest.importorskip("peft")
    common = dict(
        vocab_size=64, hidden_size=32, num_hidden_layers=layers, num_attention_heads=2, num_key_value_heads=1,
        head_dim=16, linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
        linear_num_value_heads=4, max_position_embeddings=64, eos_token_id=3,
    )
    if name == "q4":
        qwen4 = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
        build = qwen4.Qwen4MoeTextModel
        config = qwen4.Qwen4MoeTextConfig(
            **common, moe_intermediate_size=16, shared_expert_intermediate_size=16, num_experts=4,
            num_experts_per_tok=2, hc_count=4, hc_lowrank=8, indexer_n_heads=2, indexer_kv_heads=1,
            indexer_head_dim=16, indexer_budget=16, indexer_compress_ratio=4,
        )
    else:
        qwen38 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
        build = qwen38.Qwen3_5TextModel
        config = qwen38.Qwen3_5TextConfig(**common, intermediate_size=48)
    config.use_cache = False
    torch.manual_seed(0)
    return build(config).requires_grad_(False)


def _classifier(base: nn.Module, **options) -> nn.Module:
    from myron.recipes.qwen_style.model import Classifier

    torch.manual_seed(1)
    return Classifier(base, rank=2, labels=3, **options).train()


@pytest.fixture
def affine():
    """The modules behind `myron.quant.affine`, on a machine without Triton too.

    They import Triton for kernels that nothing here calls, so without Triton a stand-in replaces it
    during the import. What was imported that way is dropped again after the test.
    """
    pytest.importorskip("peft")
    names = (
        "myron.quant.affine.checkpoint", "myron.quant.affine.qwen", "myron.recipes.qwen_style.adapter",
    )
    if "triton" in sys.modules or importlib.util.find_spec("triton") is not None:
        yield SimpleNamespace(**{n.rsplit(".", 1)[1]: importlib.import_module(n) for n in names})
        return
    before = set(sys.modules)
    with pytest.MonkeyPatch.context() as patch:
        for name in ("triton", "triton.language"):
            patch.setitem(sys.modules, name, MagicMock())
        loaded = {n.rsplit(".", 1)[1]: importlib.import_module(n) for n in names}
    yield SimpleNamespace(**loaded)
    for name in set(sys.modules) - before:
        if name.startswith(("myron.quant.affine", "myron.recipes.qwen_style.adapter")):
            parent, child = name.rsplit(".", 1)
            del sys.modules[name]
            vars(sys.modules.get(parent, SimpleNamespace())).pop(child, None)


# ---------------------------------------------------------------------------
# RC5-2: Qwen4 carries four residual streams until its final mixer. The pooled readout sized
# the head for one, so the first forward of `--model q4 --pool-layers 10,20,30,40` raised.
# ---------------------------------------------------------------------------


def test_pooled_readout_reads_every_qwen4_residual_stream() -> None:
    from myron.recipes.qwen_style.data import batch
    from myron.recipes.qwen_style.train import StyleRecipe

    model = _classifier(_qwen("q4"), pool_layers=[0, 2, 4])
    recipe = StyleRecipe(model, ROWS, [], micro=1, accumulate=2, epochs=1, head_lr=5e-4)
    assert recipe.parity_gate(TorchTrainState(model)).passed  # the first forward of a run

    inputs = batch(ROWS, device="cpu")
    mask = inputs["attention_mask"].unsqueeze(-1)
    states = model.backbone(
        input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], output_hidden_states=True
    ).hidden_states
    means = [(states[i] * mask).sum(1) / mask.sum(1) for i in (0, 2, 4)]
    assert [m.shape[-1] for m in means] == [4 * 32, 4 * 32, 32]
    features = torch.cat([m * torch.rsqrt(m.pow(2).mean(-1, keepdim=True) + 1e-6) for m in means], -1)
    torch.testing.assert_close(model(**inputs)["logits"], model.head(features))


def test_pooled_qwen4_adapter_reloads_with_the_same_logits(affine, tmp_path) -> None:
    from myron.recipes.qwen_style.data import batch

    model = _classifier(_qwen("q4"), pool_layers=[1, 2, 3, 4]).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.normal_(0.0, 0.1)
    inputs = batch(ROWS, device="cpu")
    expected = model(**inputs)["logits"]
    assert expected.shape == (3, 3)
    affine.adapter.save(model, tmp_path / "a", name="q4", profile="a100", label_names=["x", "y", "z"])
    loaded, labels = affine.adapter.load(_qwen("q4"), tmp_path / "a", name="q4", profile="a100")
    assert labels == ["x", "y", "z"]
    assert torch.equal(loaded(**inputs)["logits"], expected)


# ---------------------------------------------------------------------------
# RC5-4: activation checkpointing made the embedding output require grad, so `--last-layers N`
# still recomputed and back-propagated every block.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["q38", "q4"])
def test_last_layers_stops_backpropagation_below_the_first_adapter(name) -> None:
    from myron.recipes.qwen_style.data import batch

    inputs = batch(ROWS, device="cpu")
    grads = {}
    for checkpoint in (False, True):
        model = _classifier(_qwen(name), last_layers=2, checkpoint=checkpoint)
        with torch.no_grad():
            for k, p in model.named_parameters():
                if ".lora_B." in k:
                    p.normal_(0.0, 0.1)
        calls = [0] * 4
        for i, layer in enumerate(model.backbone.get_base_model().layers):
            layer.mlp.register_forward_pre_hook(lambda *_, i=i: calls.__setitem__(i, calls[i] + 1))
        model(**inputs)["loss"].backward()
        # Backward replays a checkpointed block, so a second call means the block was back-propagated.
        assert calls == ([1, 1, 2, 2] if checkpoint else [1, 1, 1, 1])
        grads[checkpoint] = {k: p.grad for k, p in model.named_parameters() if p.requires_grad}
        assert {k.split(".layers.")[1][0] for k in grads[checkpoint] if ".lora_" in k} == {"2", "3"}
    for k, expected in grads[False].items():
        assert expected.any() and torch.equal(grads[True][k], expected), k


# ---------------------------------------------------------------------------
# RC5-3: --verify-updates compared the scheduled learning rate with the peak rate, so it stopped
# every run that also used --warmup or --min-lr-ratio.
# ---------------------------------------------------------------------------


@pytest.fixture
def train_style(affine, monkeypatch, tmp_path):
    """`myron train-style` itself, on CPU: only the CUDA check, the tokenizer and the pack are stand-ins."""
    from myron.recipes.qwen_style import train

    class TorchWithCuda:
        cuda = SimpleNamespace(
            is_available=lambda: True, get_device_capability=lambda: (9, 0), get_device_name=lambda: "test"
        )

        def __getattr__(self, name):
            return getattr(torch, name)

    def load(root, name, profile):
        base = _qwen(name)
        base.embed_tokens = affine.qwen.HostWords(base.embed_tokens.weight.detach())
        base.drinkme_manifest_sha256 = "a" * 64
        return base

    def encode(text, add_special_tokens):
        return SimpleNamespace(ids=[ord(c) % 64 for c in text])

    monkeypatch.setattr(train, "torch", TorchWithCuda())
    monkeypatch.setattr(train, "configure_attention", lambda name: None)
    monkeypatch.setattr(affine.checkpoint, "load", load)
    monkeypatch.setattr(affine.qwen, "tokenizer", lambda name, root: SimpleNamespace(encode=encode))
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "drinkme.json").write_text("{}")
    train_rows = ["amber", "birch", "cedar", "delta", "ember", "fjord", "grove", "haven"]
    for split, texts in (("train", train_rows), ("valid", ["ivory", "jetty", "knoll"])):
        lines = [json.dumps({"text": text, "label": i % 3}) for i, text in enumerate(texts)]
        (tmp_path / f"{split}.jsonl").write_text("\n".join(lines) + "\n")
    (tmp_path / "labels.json").write_text(json.dumps(["x", "y", "z"]))

    def run(model, *flags):
        args = train.add_arguments(argparse.ArgumentParser()).parse_args([
            "--model", model, "--profile", "a100", "--source", str(pack), "--train", str(tmp_path / "train.jsonl"),
            "--validation", str(tmp_path / "valid.jsonl"), "--labels", str(tmp_path / "labels.json"),
            "--out", str(tmp_path / "run"), "--length", "8", "--accumulate", "2", "--rank", "2", *flags,
        ])
        assert train.run(args) == 0
        return json.loads((tmp_path / "run" / "history.json").read_text())

    return run


@pytest.mark.parametrize(
    "schedule", [("--warmup", "3"), ("--min-lr-ratio", "0.1"), ("--warmup", "3", "--min-lr-ratio", "0.1")]
)
def test_verify_updates_accepts_the_learning_rate_schedule(train_style, schedule) -> None:
    history = train_style("q38", "--epochs", "2", "--verify-updates", *schedule)
    checks = history["verification"]
    assert history["completed_steps"] == checks["steps"] == 8 and checks["frozen_unchanged"]
    given = dict(zip(schedule[::2], map(float, schedule[1::2])))
    assert checks["warmup"] == given.get("--warmup", 0)
    assert checks["min_lr_ratio"] == given.get("--min-lr-ratio", 1.0)


def test_update_audit_reports_a_rate_that_leaves_the_schedule(affine, tmp_path) -> None:
    from myron.recipes.qwen_style.train import StyleRecipe
    from myron.recipes.qwen_style.verify import UpdateAudit

    class Drift(StyleRecipe):
        def forward_and_loss(self, state, samples):
            if self.audit.steps == 2:
                state.optimizer.param_groups[1]["lr"] *= 1.01
            return super().forward_and_loss(state, samples)

    model = _classifier(_qwen("q38"))
    cfg = RunConfig(
        run_dir=tmp_path, total_steps=4, lr=1e-3, warmup_steps=2, min_lr_ratio=0.1, eval_every=0, ckpt_every=0
    )
    audit = UpdateAudit(model, ROWS, 1e-3, 5e-3)
    recipe = Drift(model, ROWS, [], micro=1, accumulate=2, epochs=2, head_lr=5e-3, audit=audit)
    with pytest.raises(ValueError, match="learning rate at step 3"):
        CudaEngineRunner(cfg).run(recipe)


def test_readme_command_for_qwen4_trains_and_verifies(train_style) -> None:
    history = train_style(
        "q4", "--epochs", "4", "--warmup", "2", "--min-lr-ratio", "0.1", "--pool-layers", "1,2,3,4",
        "--last-layers", "2", "--verify-updates",
    )
    assert history["completed_steps"] == 16 and history["pool_layers"] == [1, 2, 3, 4]
    assert history["verification"]["frozen_unchanged"]
