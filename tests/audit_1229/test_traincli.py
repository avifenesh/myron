"""Audit 2026-12-29, area traincli: myron train, myron harvest and the Hugging Face bridge.

The real entry points on CPU, with a character tokenizer and tiny models.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import json
import re
import shlex
import shutil
import threading
import time
from collections import OrderedDict
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from myron import cli
from myron.adapters.lora import LoRALinear, inject_lora
from myron.adapters.sidecars import DeltaSidecar
from myron.backends.torch_cuda.runner import CudaEngineRunner
from myron.cli import train_causal_lm
from myron.data import build_eval_slices, build_sft_batches, capture_topk_shards, tokenize_chat_dataset
from myron.hf import WrappedCausalLM, merge_peft_wise_ft, save_peft_pretrained, wrap_hf_causal_lm
from myron.protocol import RunConfig
from myron.recipes.sft_pref import SftPreferenceRecipe, token_mean_logprob_slice


VOCAB = 4 + 128


class _CharTokenizer:
    """One token per ASCII character, and one each for <think>, </think> and the end of a turn."""

    pad_token_id, eos_token_id = 0, 1
    special = {"<|im_end|>": 1, "<think>": 2, "</think>": 3}

    def encode(self, text, add_special_tokens=False):
        ids = []
        for part in re.split(r"(<\|im_end\|>|</?think>)", text):
            ids += [self.special[part]] if part in self.special else [4 + ord(c) for c in part]
        return ids

    def decode(self, ids, skip_special_tokens=False):
        special = {} if skip_special_tokens else {i: text for text, i in self.special.items()}
        return "".join(chr(i - 4) if i >= 4 else special.get(i, "") for i in ids)


class _Trunk(nn.Module):
    def __init__(self, vocab, d):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.embed(input_ids)
        return SimpleNamespace(last_hidden_state=self.norm(h + self.o_proj(F.silu(self.q_proj(h)))))


class _ToyLM(nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.model = _Trunk(VOCAB, 24)
            self.lm_head = nn.Linear(24, VOCAB, bias=False)

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(logits=self.lm_head(self.model(input_ids).last_hidden_state))


TRAIN = [
    {
        "prompt": f"write machine code function variant {i} with distinct specification alpha beta case",
        "response": "<think>plan</think>89F8C3",
    }
    for i in range(6)
]
PAIRS = [{"prompt": f"pref prompt {i}", "chosen": "<think>ok</think>4801F8C3", "rejected": "bad"} for i in range(4)]
EVAL = [
    {"prompt": "what is the determinant of this unrelated held out matrix", "response": "89C3", "slice": "dev_math"},
    {"prompt": "translate these bytes into assembly", "response": "F8C3", "slice": "dev_mc"},
]


def _train(out_dir, *, base_seed=0, model=None, **options):
    defaults = dict(
        mode="sft", train_jsonl=TRAIN, eval_jsonl=EVAL, tokenizer=_CharTokenizer(), lora_r=4, lora_alpha=8.0,
        total_steps=12, batch_size=2, grad_accum=1, lr=5e-3, dtype=torch.float32, gradient_checkpointing=False,
    )
    return train_causal_lm(model or _ToyLM(base_seed), out_dir=out_dir, **(defaults | options))


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _adapter(directory):
    return load_file(str(Path(directory) / "adapter_model.safetensors"))


def _same(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _receipt(run):
    return json.loads((run / "stage_receipt.json").read_text(encoding="utf-8"))


def _files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


# R10-1: a run directory belongs to one run. The runner resumes any checkpoint it finds there.


@pytest.mark.parametrize(
    ("field", "change"),
    [
        ("train_sha256", {"train_jsonl": [{**r, "prompt": r["prompt"].replace("alpha", "gamma")} for r in TRAIN]}),
        ("eval_sha256", {"eval_jsonl": EVAL[:1]}),
        ("base_sha256", {"base_seed": 1}),
        ("mode", {"mode": "smpo", "train_jsonl": PAIRS}),
        ("lr", {"lr": 1e-4}),
        ("seed", {"seed": 7}),
        ("weight_decay", {"weight_decay": 0.1}),
        ("lora_alpha", {"lora_alpha": 4.0}),
        ("small_slice_tol", {"small_slice_tol": -1.0}),
    ],
)
def test_r10_1_other_inputs_or_settings_do_not_resume(tmp_path, field, change):
    run = tmp_path / "run"
    _train(run)
    before = _files(run)
    with pytest.raises(ValueError, match=rf"\b{field}\b.* -> .*--out-dir"):
        _train(run, **change)
    assert _files(run) == before


def _stop_after(monkeypatch, steps):
    """Interrupt the run inside the step after this many."""
    real, seen = SftPreferenceRecipe.forward_and_loss, []

    def forward_and_loss(self, state, batch):
        seen.append(batch)
        if len(seen) > steps:
            raise KeyboardInterrupt
        return real(self, state, batch)

    monkeypatch.setattr(SftPreferenceRecipe, "forward_and_loss", forward_and_loss)


def test_r10_1_an_interrupted_run_resumes_to_the_same_result(tmp_path, monkeypatch, capsys):
    straight, straight_peft = _train(tmp_path / "straight")
    run = tmp_path / "run"
    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        _stop_after(patch, 6)
        _train(run, ckpt_every=4)
    capsys.readouterr()
    # Memory, checkpoint and export options do not change what is trained.
    resumed, peft = _train(run, ckpt_every=3, chunk_size=256, export_peft_dir=tmp_path / "export")
    assert re.search(r"resum.* step 4 of 12", capsys.readouterr().err)
    assert _same(_adapter(peft), _adapter(straight_peft))
    assert (resumed.completed_steps, resumed.best_step, resumed.best_primary, resumed.final_loss) == (
        12, straight.best_step, straight.best_primary, straight.final_loss
    )
    assert _receipt(run)["resumed_from_step"] == 4 and _receipt(tmp_path / "straight")["resumed_from_step"] == 0


def test_r10_1_a_finished_run_keeps_its_receipt_when_it_is_run_again(tmp_path):
    run = tmp_path / "run"
    first, peft = _train(run)
    receipt, adapter = _receipt(run), _adapter(peft)
    assert first.final_loss > 0 and first.elapsed_seconds > 0
    again, peft = _train(run, export_peft_dir=tmp_path / "export")
    assert again == first
    assert _receipt(run) == {**receipt, "peft_adapter_dir": str(tmp_path / "export")}
    assert _same(_adapter(peft), adapter)


def test_r10_1_a_failed_export_can_be_finished(tmp_path, monkeypatch):
    straight, straight_peft = _train(tmp_path / "straight")

    def full(*args, **kwargs):
        raise OSError("disk full")

    run = tmp_path / "run"
    with monkeypatch.context() as patch, pytest.raises(OSError, match="disk full"):
        patch.setattr(WrappedCausalLM, "save_peft_pretrained", full)
        _train(run)
    rec, peft = _train(run)
    assert (rec.completed_steps, rec.final_loss) == (12, straight.final_loss)
    assert _same(_adapter(peft), _adapter(straight_peft))


@pytest.mark.parametrize(("steps", "seed"), [((12,), 7), ((6, 12), 42)], ids=["other seed", "other schedule"])
def test_r10_1_a_receipt_of_an_earlier_run_is_not_taken_over(tmp_path, monkeypatch, steps, seed):
    run = tmp_path / "run"
    for total_steps in steps:
        earlier, _ = _train(run, total_steps=total_steps)
    shutil.rmtree(run / "ckpt")

    def full(*args, **kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as patch, pytest.raises(OSError, match="disk full"):
        patch.setattr(WrappedCausalLM, "save_peft_pretrained", full)
        _train(run, seed=seed)
    rec, _ = _train(run, seed=seed)
    straight, _ = _train(tmp_path / "straight", seed=seed)
    assert rec.final_loss == straight.final_loss != earlier.final_loss


def test_r10_1_a_receipt_stays_with_its_adapter_until_the_next_export(tmp_path, monkeypatch):
    run = tmp_path / "run"
    _, peft = _train(run)
    receipt, adapter = _receipt(run), _adapter(peft)
    # Campaign scripts delete the checkpoint of a finished run.
    shutil.rmtree(run / "ckpt")
    with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
        _stop_after(patch, 0)
        _train(run, seed=7)
    assert _same(_adapter(peft), adapter) and _receipt(run) == receipt
    _train(run, seed=7)
    assert not _same(_adapter(peft), adapter) and _receipt(run)["seed"] == 7


def test_r10_1_total_steps_may_grow_but_not_fall_behind_the_checkpoint(tmp_path, capsys):
    run = tmp_path / "run"
    _train(run)
    with pytest.raises(ValueError, match="step 12.*total_steps=6"):
        _train(run, total_steps=6)
    capsys.readouterr()
    rec, _ = _train(run, total_steps=24)
    assert "step 12 of 24" in capsys.readouterr().err
    receipt = _receipt(run)
    assert rec.completed_steps == receipt["total_steps"] == 24 and receipt["resumed_from_step"] == 12
    # The learning rate of the first 12 steps followed a 12-step schedule.
    assert receipt["total_steps_changes"] == [{"at_step": 12, "from": 12, "to": 24}]


def test_the_order_of_the_lora_targets_is_no_setting(tmp_path):
    """Review of 30 December: a set, which has no order of its own, was refused by the next process."""
    run = {"out_dir": tmp_path / "run", "ckpt_every": 2}
    _train(total_steps=2, lora_targets=("q_proj", "o_proj"), **run)
    for steps, targets in ((4, ["o_proj", "q_proj"]), (6, {"q_proj", "o_proj"})):
        assert _train(total_steps=steps, lora_targets=targets, **run)[0].completed_steps == steps
    with pytest.raises(ValueError, match="lora_targets"):
        _train(total_steps=8, lora_targets=("q_proj",), **run)


def test_r10_1_a_checkpoint_of_unknown_origin_is_refused(tmp_path):
    run = tmp_path / "run"
    _train(run)
    (run / "run_identity.json").unlink(missing_ok=True)
    with pytest.raises(ValueError, match="run_identity.json"):
        _train(run)
    shutil.rmtree(run / "ckpt")
    assert _train(run)[0].completed_steps == 12


def _two_rank_refusal(rank, root):
    dist.init_process_group(
        "gloo", init_method=(root / "rendezvous").as_uri(), world_size=2, rank=rank, timeout=timedelta(seconds=60)
    )
    try:
        _train(root / "run", total_steps=2)
        with pytest.raises(ValueError, match="lr 0.005 -> 0.0001"):
            _train(root / "run", total_steps=2, lr=1e-4)
        rec, _ = _train(root / "run", total_steps=2)
        (root / f"rank{rank}.json").write_text(json.dumps([rec.completed_steps, rec.final_loss]))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.is_available(), reason="the gloo ranks run on CPU")
def test_r10_1_every_rank_refuses(tmp_path):
    mp.spawn(_two_rank_refusal, args=(tmp_path,), nprocs=2, join=True)
    r0, r1 = (json.loads((tmp_path / f"rank{r}.json").read_text()) for r in (0, 1))
    assert r0 == r1 and r0[0] == 2 and r0[1] > 0


# L4-2: --seed covers the adapter's own start, which is drawn before the runner seeds.


def test_l4_2_the_seed_fixes_the_adapter_and_is_recorded(tmp_path):
    def run(name, ambient, seed):
        torch.manual_seed(ambient)
        return _adapter(_train(tmp_path / name, seed=seed, total_steps=2)[1])

    a, b, c = run("a", 1, 42), run("b", 2, 42), run("c", 1, 7)
    assert _same(a, b) and not _same(a, c)
    assert (_receipt(tmp_path / "a")["seed"], _receipt(tmp_path / "c")["seed"]) == (42, 7)
    settings = {"lr": 5e-3, "warmup_steps": 1, "weight_decay": 0.01, "batch_size": 2, "ema_decay": 0.9, "total_steps": 2}
    assert settings.items() <= _receipt(tmp_path / "a").items()


# R10-3 and R10-4: the exported adapter is the one the receipt describes.


def _score(peft_dir):
    wrapped = wrap_hf_causal_lm(
        _ToyLM(), lora_r=0, dtype=torch.float32, device="cpu", gradient_checkpointing=False, load_tokenizer=False
    )
    wrapped.load_peft_pretrained(peft_dir)
    wrapped.model.eval()
    slices = build_eval_slices(_CharTokenizer(), EVAL, batch_size=2)
    with torch.no_grad():
        scores = [token_mean_logprob_slice(wrapped.backbone_fn, wrapped.lm_head_weight, b).score for b in slices.values()]
    return sum(scores) / len(scores)


@pytest.mark.parametrize("ema_decay", [0.9, 0.0])
@pytest.mark.parametrize(
    ("tolerance", "source", "field"),
    [(-10.0, "val_delta_best", "best_primary"), (10.0, "best_raw_val_delta_held", "best_raw_primary")],
)
def test_r10_3_the_exported_adapter_has_the_reported_score(tmp_path, ema_decay, tolerance, source, field):
    run = tmp_path / "run"
    rec, peft = _train(run, ema_decay=ema_decay, large_slice_tol=tolerance, small_slice_tol=tolerance)
    assert _receipt(run)["exported_checkpoint_source"] == source
    assert _score(peft) == pytest.approx(getattr(rec, field), abs=1e-6)


def test_r10_4_eval_every_zero_exports_the_trained_weights(tmp_path):
    run = tmp_path / "run"
    rec, peft = _train(run, eval_every=0)
    assert _receipt(run)["exported_checkpoint_source"] == "final_step"
    trained = torch.load(run / "ckpt/latest/trainer_state.pt", map_location="cpu", weights_only=False)["model"]
    exported = _adapter(peft)
    for name in ("q_proj", "o_proj"):
        lora_b = exported[f"base_model.model.model.{name}.lora_B.weight"]
        assert lora_b.abs().sum() > 0 and torch.equal(lora_b, trained[f"model.{name}.lora_b"])
    # Nothing scored the trained weights, so the receipt must not offer a score for them.
    assert rec.best_primary is None and rec.best_raw_primary is None


# R10-5: an export replaces its own files and nothing else.


def _lora_net():
    net = nn.Sequential(OrderedDict(q_proj=nn.Linear(8, 8)))
    inject_lora(net, ("q_proj",), rank=2)
    net.side = DeltaSidecar(8, 4)
    return net


@pytest.mark.parametrize("wise_ft", [{}, {"wise_ft_attn_alpha": 0.9, "wise_ft_mlp_alpha": 0.8}])
@pytest.mark.parametrize("inside_the_run", [True, False])
def test_r10_5_train_keeps_what_the_export_directory_holds(tmp_path, wise_ft, inside_the_run):
    run = tmp_path / "run"
    dest = run if inside_the_run else tmp_path / "adapters"
    other = dest / "other_adapter" / "adapter_model.safetensors"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"another adapter")
    for _ in range(2):
        rec, peft = _train(run, export_peft_dir=dest, **wise_ft)
        assert rec.completed_steps == 12 and peft == dest
        assert other.read_bytes() == b"another adapter"
        assert {"log.jsonl", "ckpt/latest/trainer_state.pt", "best_raw/weights.pt", "stage_receipt.json"} <= _files(run).keys()
        assert {"adapter_model.safetensors", "adapter_config.json"} <= _files(dest).keys()


def test_r10_5_a_new_export_removes_only_stale_export_files(tmp_path):
    net = _lora_net()
    out = save_peft_pretrained(net, tmp_path / "ad", extra_meta={"version": 1})
    assert _files(out).keys() == {
        "adapter_model.safetensors", "adapter_config.json", "myron_sidecars.safetensors", "myron_meta.json"
    }
    (out / "notes.txt").write_text("keep")
    del net.side
    with torch.no_grad():
        net.q_proj.lora_b.fill_(0.5)
    save_peft_pretrained(net, out)
    # The loader reads myron_sidecars.safetensors whenever it is there.
    assert _files(out).keys() == {"adapter_model.safetensors", "adapter_config.json", "notes.txt"}
    assert _adapter(out)["base_model.model.q_proj.lora_B.weight"].eq(0.5).all()


def test_r10_5_a_failed_export_leaves_the_last_one(tmp_path, monkeypatch):
    net = _lora_net()
    out = save_peft_pretrained(net, tmp_path / "ad")
    before = _files(tmp_path)

    def full(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("myron.hf.save_file", full)
    # A first export that fails leaves no directory that could pass for an adapter.
    for target in (out, tmp_path / "adapters" / "v0"):
        with pytest.raises(OSError, match="disk full"):
            save_peft_pretrained(net, target)
    assert _files(tmp_path) == before and {p.name for p in tmp_path.rglob("*") if p.is_dir()} == {"ad", "adapters"}
    with pytest.raises(ValueError, match="found 0 LoRALinear"):
        save_peft_pretrained(nn.Linear(2, 2), tmp_path / "none")
    assert not (tmp_path / "none").exists()


def test_r10_5_a_merge_into_an_old_export_drops_its_sidecars(tmp_path):
    net = _lora_net()
    old = save_peft_pretrained(net, tmp_path / "old")
    del net.side
    new = save_peft_pretrained(net, tmp_path / "new")
    (old / "notes.txt").write_text("keep")
    merge_peft_wise_ft([new], old, attn_alpha=0.5, mlp_alpha=0.5)
    assert _files(old).keys() == {"adapter_model.safetensors", "adapter_config.json", "myron_meta.json", "notes.txt"}
    # A merge in place keeps them: they are part of its input.
    with_side = save_peft_pretrained(_lora_net(), tmp_path / "with_side")
    merge_peft_wise_ft([with_side], with_side, attn_alpha=0.5, mlp_alpha=0.5)
    assert "myron_sidecars.safetensors" in _files(with_side)


# R10-7: a model carries one set of Myron adapters.


def test_r10_7_a_second_wrap_is_refused(tmp_path):
    model = _ToyLM()
    _train(tmp_path / "first", model=model)
    adapters = [n for n, m in model.named_modules() if isinstance(m, LoRALinear)]
    assert adapters == ["model.q_proj", "model.o_proj"]
    with pytest.raises(ValueError, match="already carries LoRA"):
        _train(tmp_path / "second", model=model)
    for targets in ("all-linear", ("q_proj",)):
        with pytest.raises(ValueError, match="already carries LoRA"):
            wrap_hf_causal_lm(model, lora_targets=targets, device="cpu", gradient_checkpointing=False, load_tokenizer=False)
    # The refusal leaves the first wrap as it was.
    assert [n for n, m in model.named_modules() if isinstance(m, LoRALinear)] == adapters
    assert {n for n, p in model.named_parameters() if p.requires_grad} == {
        f"{name}.{part}" for name in adapters for part in ("lora_a", "lora_b")
    }


# R10-8: rows without a supervised token are counted, and an eval slice does not vanish.

LONG = " ".join(f"word{i}" for i in range(90))


def test_r10_8_rows_without_a_target_are_counted():
    rows = [
        {"id": "ok", "prompt": "short question", "response": "42"},
        {"id": "long", "prompt": LONG, "response": "42"},
        {"id": "open", "messages": [{"role": "user", "content": "short question"}]},
    ]
    with pytest.warns(UserWarning, match="skipped 2/3"):
        encoded = tokenize_chat_dataset(_CharTokenizer(), rows, max_length=200)
    assert [e.row_id for e in encoded] == ["ok"]
    assert [row_id for row_id, _ in encoded.skipped_rows] == ["long", "open"]
    assert "max_length=200" in encoded.skipped_rows[0][1] and "assistant" in encoded.skipped_rows[1][1]


@pytest.mark.filterwarnings("ignore:tokenize_chat_dataset")
@pytest.mark.parametrize(
    "rows",
    [
        [{**r, "prompt": LONG} for r in EVAL],
        [EVAL[0], {**EVAL[1], "prompt": LONG}],
        [EVAL[0], {"slice": "dev_mc", "messages": [{"role": "user", "content": "no answer here"}]}],
    ],
    ids=["every slice", "one of two slices", "no assistant turn"],
)
def test_r10_8_a_slice_that_lost_every_row_stops_the_run(tmp_path, rows):
    with pytest.raises(ValueError, match="dev_mc.*max_length=200"):
        _train(tmp_path / "run", eval_jsonl=rows, max_length=200)


class _NoTemplateTokenizer(_CharTokenizer):
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        raise ValueError("chat_template is not set")


def test_r10_8_the_error_does_not_blame_the_rows_alone(tmp_path):
    with pytest.warns(UserWarning, match="first: row_00000: .*chat_template is not set"):
        with pytest.raises(ValueError, match="dev_math, dev_mc.* the warning before this names the first reason"):
            _train(tmp_path / "run", tokenizer=_NoTemplateTokenizer())
    with pytest.raises(ValueError, match="eval_jsonl has no rows"):
        _train(tmp_path / "run", eval_jsonl=_jsonl(tmp_path / "empty.jsonl", []))


def test_r10_8_the_receipt_counts_dropped_rows(tmp_path):
    train, held_out = TRAIN + [{**TRAIN[0], "prompt": LONG}], EVAL + [{**EVAL[0], "prompt": LONG}]
    with pytest.warns(UserWarning, match="skipped 1/7") as seen:
        _train(tmp_path / "run", train_jsonl=train, eval_jsonl=held_out, max_length=200, total_steps=2)
    assert any("skipped 1/3" in str(w.message) for w in seen)
    assert _receipt(tmp_path / "run")["dropped_rows"] == {"train": 1, "eval": {"dev_math": 1}}


# R10-9: Top-K shards are audited too, from the JSONL they were captured from or from their own token ids.


@pytest.fixture
def shards(tmp_path):
    source = _jsonl(tmp_path / "train.jsonl", [{**r, "group_id": f"g{i}"} for i, r in enumerate(TRAIN)])
    out = tmp_path / "shards"
    capture_topk_shards(_ToyLM(), _CharTokenizer(), source, out, top_k=16, batch_size=2, dtype=torch.float32, device="cpu")
    clean = _jsonl(tmp_path / "clean.jsonl", EVAL)
    same_group = _jsonl(tmp_path / "same_group.jsonl", [{**EVAL[0], "group_id": "g0"}])

    def train(name, **options):
        return _train(tmp_path / name, **({"mode": "topk_kd", "train_jsonl": None, "shard_dir": out} | options))

    return SimpleNamespace(source=source, clean=clean, same_group=same_group, train=train)


@pytest.mark.parametrize(
    "row",
    [
        {"prompt": TRAIN[0]["prompt"], "response": "89F8C3"},
        {"prompt": "WRITE machine code, function variant 0", "response": "C3"},
        {"prompt": "an unrelated question", "response": f"see also: {TRAIN[0]['prompt']}"},
    ],
    ids=["same prompt", "shorter than a shingle", "in the answer"],
)
def test_r10_9_topk_kd_refuses_an_eval_file_that_overlaps_the_shards(tmp_path, shards, row):
    leaked = _jsonl(tmp_path / "leaked.jsonl", [EVAL[0], {**row, "slice": "dev_mc"}])
    with pytest.raises(RuntimeError, match="LeakageGuard blocked training: the Top-K shards .* share text with eval_jsonl"):
        shards.train("leaky", eval_jsonl=leaked)
    assert not (tmp_path / "leaky").exists()
    assert shards.train("clean", eval_jsonl=shards.clean)[0].completed_steps == 12


def _without_source_digest(directory):
    """Shards as pack_myron_shards_from_hidden.py writes them: the manifest does not name their source."""
    path = directory / "shard_manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["source_dataset_sha256"]
    path.write_text(json.dumps(manifest))


@pytest.mark.parametrize("train_jsonl", [None, TRAIN[1:]], ids=["none", "in memory"])
def test_r10_9_shards_without_a_source_digest_are_audited(tmp_path, shards, train_jsonl):
    _without_source_digest(tmp_path / "shards")
    leaked = _jsonl(tmp_path / "leaked.jsonl", [{"prompt": TRAIN[0]["prompt"], "response": "C3"}])
    with pytest.raises(RuntimeError, match="the Top-K shards .* share text with eval_jsonl"):
        shards.train("leaky", eval_jsonl=leaked, train_jsonl=train_jsonl)
    assert shards.train("clean", eval_jsonl=shards.clean, train_jsonl=train_jsonl)[0].completed_steps == 12


class _HanTokenizer(_CharTokenizer):
    """Puts Chinese characters on the ids of the control characters."""

    table = str.maketrans({c: chr(i) for i, c in enumerate("什么是机器学习中最常用的优化算法请详细说明", start=11)})
    back = {v: chr(k) for k, v in table.items()}

    def encode(self, text, add_special_tokens=False):
        return super().encode(text.translate(self.table))

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.back.get(c, c) for c in super().decode(ids, skip_special_tokens))


class _FoldingTokenizer(_CharTokenizer):
    """A chat template without a system role, as in Gemma 3: the system prompt opens the first user turn."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        lead, turns = "", []
        for m in messages:
            if m["role"] == "system":
                lead = m["content"] + "\n\n"
            else:
                turns.append(f"<turn>{m['role']}\n{lead}{m['content']}<|im_end|>\n")
                lead = ""
        return "".join(turns) + ("<turn>assistant\n" if add_generation_prompt else "")


class _UnmarkedTokenizer(_CharTokenizer):
    """A chat template that writes nothing before a user turn."""

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        turns = [f"answer: {m['content']}<|im_end|>\n" if m["role"] == "assistant" else f"{m['content']}\n" for m in messages]
        return "".join(turns) + ("answer: " if add_generation_prompt else "")


def _kd_and_sft(tmp_path, tokenizer, trained, held_out):
    """Whether topk_kd on shards alone, and sft on the rows, refuse an eval file."""
    rows = [{"response": "Paris"} | row for row in trained]
    source, held_out = _jsonl(tmp_path / "rows.jsonl", rows), _jsonl(tmp_path / "eval.jsonl", held_out)
    shard_dir = tmp_path / "shards"
    capture_topk_shards(_ToyLM(), tokenizer, source, shard_dir, top_k=16, batch_size=2, dtype=torch.float32, device="cpu")
    refused = []
    for mode, inputs in (("topk_kd", {"train_jsonl": None, "shard_dir": shard_dir}), ("sft", {"train_jsonl": source})):
        try:
            _train(tmp_path / mode, mode=mode, tokenizer=tokenizer, eval_jsonl=held_out, total_steps=2, **inputs)
            refused.append(False)
        except RuntimeError as exc:
            assert "LeakageGuard blocked training" in str(exc)
            refused.append(True)
    return refused


@pytest.mark.parametrize(
    ("tokenizer", "trained", "prompt", "leaked"),
    [
        (_CharTokenizer(), [{"prompt": "capital of France"}], "Capital of France?", True),
        (_CharTokenizer(), [{"prompt": "17*23?"}], "17*23?", True),
        (_CharTokenizer(), [{"system": "Be brief.", "prompt": "17*23?"}], "17*23?", True),
        (
            _CharTokenizer(),
            [{"messages": [
                {"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"},
                {"role": "user", "content": "17*23?"}, {"role": "assistant", "content": "391"},
            ]}],
            "17*23?",
            True,
        ),
        # Inside a longer question or an answer, a few words are chance.
        (_CharTokenizer(), [{"prompt": "tell me the capital of France", "response": "17*23?"}], "capital of France", False),
        (_HanTokenizer(), [{"prompt": "什么是机器学习"}], "什么是机器学习", True),
        (_HanTokenizer(), [{"prompt": "什么是机器学习中最常用的优化算法请详细说明"}], "什么是机器学习中最常用的优化算法请详细说明", True),
        (_HanTokenizer(), [{"prompt": "什么是优化算法请详细说明"}], "优化算法", False),
        (_FoldingTokenizer(), [{"system": "Be brief.", "prompt": "17*23?"}], "17*23?", True),
        (_FoldingTokenizer(), [{"prompt": "17*23?"}], "17*23?", True),
        (_FoldingTokenizer(), [{"system": "Be brief.", "prompt": "what is 17*23?"}], "17*23?", False),
    ],
    ids=[
        "case", "digits", "system prompt", "second turn", "inside a sentence", "short Chinese", "Chinese sentence",
        "inside Chinese", "folded system prompt", "folding template", "inside a folded turn",
    ],
)
def test_r10_9_a_short_prompt_is_judged_as_in_sft(tmp_path, tokenizer, trained, prompt, leaked):
    assert _kd_and_sft(tmp_path, tokenizer, trained, [{"prompt": prompt, "response": "x"}]) == [leaked, leaked]


def test_r10_9_what_the_shards_cannot_show_is_said(tmp_path, capsys):
    held_out = [{"id": "q1", "prompt": "17*23?", "response": "391"}, {"prompt": EVAL[0]["prompt"], "response": "C3"}]
    trained = [{"prompt": "17*23?"}]
    # Nothing marks where a user turn starts, so the short prompt cannot be judged. SFT reads the rows.
    assert _kd_and_sft(tmp_path, _UnmarkedTokenizer(), trained, held_out) == [False, True]
    err = capsys.readouterr().err
    assert "Not compared with eval_jsonl: ids or groups (1), prompts under four words (1). " in err and "as train_jsonl" in err


def _record_source(text, source):
    """Run the `myron data mark` command that a message prints, with its two placeholders filled in."""
    command = shlex.split(re.search(r"`myron (data mark .*?)`", text)[1])
    assert cli.main([{"ID": "kd_shards", "JSONL": str(source)}.get(word, word) for word in command]) == 0


@pytest.mark.parametrize("temporary", [True, False], ids=["temporary shards", "shards without a marker"])
def test_r10_9_the_way_out_for_shards_without_a_source_digest_works(tmp_path, capsys, shards, temporary):
    marker = tmp_path / "shards" / "EPHEMERAL-DISTILL.txt"
    _without_source_digest(marker.parent)
    if not temporary:
        marker.unlink()
    # These words stand inside a longer training prompt, which the audit of the rows accepts.
    inside = _jsonl(tmp_path / "inside.jsonl", [{"prompt": "machine code function variant 0", "response": "C3"}])
    for train_jsonl in (None, shards.source):
        with pytest.raises(RuntimeError, match="manifest does not name the JSONL") as refused:
            shards.train("run", eval_jsonl=inside, train_jsonl=train_jsonl)
    _record_source(str(refused.value), shards.source)
    assert marker.exists() == temporary
    capsys.readouterr()
    assert shards.train("run", eval_jsonl=inside, train_jsonl=shards.source)[0].completed_steps == 12
    assert "eval_jsonl" not in capsys.readouterr().err


def test_r10_9_the_note_says_what_was_compared_with_which_file(tmp_path, capsys, shards):
    _without_source_digest(tmp_path / "shards")
    ids = _jsonl(tmp_path / "ids.jsonl", [{**EVAL[0], "id": "q1"}])

    def note(name, train_jsonl):
        shards.train(name, eval_jsonl=ids, train_jsonl=train_jsonl, total_steps=2)
        return capsys.readouterr().err

    alone, beside = note("alone", None), note("beside", shards.source)
    assert "Not compared with eval_jsonl: ids or groups (1). " in alone
    assert "Not compared" not in beside
    assert "Compared with eval_jsonl through train_jsonl alone: ids or groups (1). " in beside
    for text in (alone, beside):
        assert "manifest does not name the JSONL" in text
        _record_source(text, shards.source)
        assert "eval_jsonl" not in note(f"after_{text is beside}", shards.source)
        _without_source_digest(tmp_path / "shards")


def test_r10_9_nothing_is_said_when_everything_was_compared(tmp_path, capsys, shards):
    shards.train("all", eval_jsonl=_jsonl(tmp_path / "eval.jsonl", [{"prompt": "17*23?", "response": "391"}]), total_steps=2)
    shards.train("rows", eval_jsonl=_jsonl(tmp_path / "ids.jsonl", [{**EVAL[0], "id": "q1"}]), train_jsonl=shards.source, total_steps=2)
    assert "Not compared" not in capsys.readouterr().err


def test_r10_9_the_captured_jsonl_is_audited_row_by_row(tmp_path, shards):
    # Its rows have fields that tokens do not keep, such as a group.
    with pytest.raises(RuntimeError, match="LeakageGuard blocked training: exact_hits=0, shingle_hits=0, group_overlap=1"):
        shards.train("same_group", eval_jsonl=shards.same_group, train_jsonl=shards.source)
    assert shards.train("clean", eval_jsonl=shards.clean, train_jsonl=shards.source)[0].completed_steps == 12


def test_r10_9_another_jsonl_does_not_vouch_for_the_shards(tmp_path, shards):
    other = _jsonl(tmp_path / "other.jsonl", TRAIN[1:])
    with pytest.raises(ValueError, match="Stale distillation shards"):
        shards.train("other", eval_jsonl=shards.clean, train_jsonl=other)
    # Without an eval file there is nothing to audit.
    assert shards.train("no_eval", eval_jsonl=None, train_jsonl=other)[0].completed_steps == 12


def test_r10_9_a_jsonl_beside_shards_of_unknown_origin_is_not_enough(tmp_path, shards):
    out = tmp_path / "from_memory"
    capture_topk_shards(_ToyLM(), _CharTokenizer(), TRAIN, out, top_k=16, batch_size=2, dtype=torch.float32, device="cpu")
    leaked = _jsonl(tmp_path / "leaked.jsonl", [{"prompt": TRAIN[0]["prompt"], "response": "C3"}])
    other = _jsonl(tmp_path / "other.jsonl", TRAIN[1:])
    with pytest.raises(RuntimeError, match="the Top-K shards .* share text with eval_jsonl"):
        shards.train("leaky", shard_dir=out, eval_jsonl=leaked, train_jsonl=other)


@pytest.mark.parametrize("held_rows", [2, 30])
def test_what_comes_with_a_question_is_no_leak_in_shards(tmp_path, held_rows):
    """Review of 30 December: the audit of the rows passed and the audit of their shards then refused them."""
    rule = "You write machine code. Think step by step, then give nothing but the final bytes in hexadecimal digits."
    rows = [{**r, "system": rule} for r in TRAIN]
    held = [{**EVAL[0], "prompt": f"Which opcode returns the constant {i}?", "system": rule} for i in range(held_rows)]
    capture_topk_shards(
        _ToyLM(), _CharTokenizer(), rows, tmp_path / "shards", top_k=16, batch_size=2, dtype=torch.float32, device="cpu"
    )
    run = {"mode": "topk_kd", "train_jsonl": None, "shard_dir": tmp_path / "shards", "total_steps": 2, "max_length": 512}
    clean = _jsonl(tmp_path / "clean.jsonl", held)
    leaked = _jsonl(tmp_path / "leaked.jsonl", [{**held[0], "prompt": TRAIN[0]["prompt"]}, *held[1:]])
    assert _train(tmp_path / "run", eval_jsonl=clean, **run)[0].completed_steps == 2
    with pytest.raises(RuntimeError, match="share text with eval_jsonl"):
        _train(tmp_path / "leaky", eval_jsonl=leaked, **run)


def test_the_instruction_of_a_task_set_is_no_leak(tmp_path):
    """Rows of one task set share their instruction, in the JSONL and in its Top-K shards."""
    ask = "Which opcode does this comment describe?"
    rows = [{"instruction": ask, "input": f"put {i} in eax", "output": f"B80{i}0000"} for i in range(6)]
    held = [{"instruction": ask, "input": f"add {i} to the counter", "output": f"83C{i}"} for i in range(9)]
    train = _jsonl(tmp_path / "train.jsonl", rows)
    capture_topk_shards(
        _ToyLM(), _CharTokenizer(), rows, tmp_path / "shards", top_k=16, batch_size=2, dtype=torch.float32, device="cpu"
    )
    shards = {"mode": "topk_kd", "train_jsonl": None, "shard_dir": tmp_path / "shards"}
    clean = _jsonl(tmp_path / "clean.jsonl", held)
    leaked = _jsonl(tmp_path / "leaked.jsonl", [{**held[0], "input": rows[3]["input"]}, *held[1:]])
    for name, source in (("rows", {"train_jsonl": train}), ("shards", shards)):
        assert _train(tmp_path / name, eval_jsonl=clean, total_steps=2, **source)[0].completed_steps == 2
        with pytest.raises(RuntimeError, match="LeakageGuard blocked training"):
            _train(tmp_path / f"leaky_{name}", eval_jsonl=leaked, total_steps=2, **source)


def test_the_preflight_audit_names_the_way_to_compare_one_column(tmp_path):
    rule = "You write machine code. Think step by step, then give nothing but the final bytes in hexadecimal digits."
    sides = {
        f"{side}_jsonl": _jsonl(
            tmp_path / f"{side}.jsonl",
            [{"prompt": f"{rule} Routine: {side} {i}", "task": f"{side} {i}", "response": "C3"} for i in range(3)],
        )
        for side in ("train", "eval")
    }
    with pytest.raises(RuntimeError, match="exact_hits=0, shingle_hits=3, .*--audit-field"):
        _train(tmp_path / "all", **sides)
    assert _train(tmp_path / "one", audit_field="task", total_steps=2, **sides)[0].completed_steps == 2


# R10-2 and L7-8: a cached verdict holds only under the settings that produced it.


@pytest.fixture
def harvest(tmp_path, monkeypatch, capsys):
    """Run myron harvest on one output file. state.reply(model, messages, max_tokens) is the teacher.

    state.budgets has the thinking budget of each call.
    """
    import myron.harvester as hv

    state = SimpleNamespace(asked=[], budgets=[], reply=None)

    class Teacher:
        def __init__(self, *, base_url, api_key, model, governor):
            self.model_cascade, self.governor = tuple(model), governor

        def complete(self, messages, *, max_tokens, thinking_budget_tokens=None, cancel_event=None, **_):
            state.asked.append(messages[1]["content"])
            state.budgets.append(thinking_budget_tokens)
            text, cut = state.reply(self.model_cascade[0], messages, max_tokens)
            return hv.ChatCompletionResult(
                content=text, model_used=self.model_cascade[0], cutoff_reason=cut, completion_tokens=len(text)
            )

    monkeypatch.setattr(hv, "OpenAICompatibleHarvestClient", Teacher)
    monkeypatch.setenv("AUDIT_KEY", "x")

    def run(*flags, answers=("391",)):
        rows = [{"id": f"t{i}", "prompt": f"question {i}?", "answer": a} for i, a in enumerate(answers)]
        state.asked.clear()
        state.budgets.clear()
        code = cli.main([
            "harvest", "--input-jsonl", str(_jsonl(tmp_path / "in.jsonl", rows)), "--output-jsonl", str(tmp_path / "out.jsonl"),
            "--api-key-env", "AUDIT_KEY", "--base-url", "http://127.0.0.1:9", "--concurrency", "1", *flags,
        ])
        assert code == 0
        written = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
        return SimpleNamespace(
            asked=list(state.asked), budgets=list(state.budgets), written={r["id"]: r["response"] for r in written}, err=capsys.readouterr().err,
            receipt=json.loads((tmp_path / "out.receipt.json").read_text()),
        )

    return SimpleNamespace(state=state, run=run)


def test_r10_2_cached_traces_are_verified_again(harvest):
    harvest.state.reply = lambda model, messages, cap: (r"\boxed{5}", "")
    assert harvest.run().written == {"t0": r"\boxed{5}"}
    strict = harvest.run("--boxed-exact")
    assert strict.asked and strict.written == {} and strict.receipt["verified_admitted"] == 0
    # With the first settings back, the trace that was paid for is good again.
    loose = harvest.run()
    assert loose.asked == [] and loose.written == {"t0": r"\boxed{5}"}


def test_r10_2_a_corrected_answer_key_changes_both_verdicts(harvest):
    harvest.state.reply = lambda model, messages, cap: (r"\boxed{5}", "")
    assert harvest.run("--boxed-exact", answers=("5", "391")).written == {"t0": r"\boxed{5}"}
    swapped = harvest.run("--boxed-exact", answers=("391", "5"))
    assert swapped.written == {"t1": r"\boxed{5}"} and set(swapped.asked) == {"question 0?", "question 1?"}


def test_r10_2_a_raised_cap_is_tried(harvest):
    harvest.state.reply = lambda model, messages, cap: ("17*23 = 3", "length") if cap < 1000 else ("391", "")
    short = harvest.run("--max-solve-tokens", "64")
    assert short.written == {} and "max_tokens=64 " in short.err and "raise --max-solve-tokens" in short.err
    full = harvest.run("--max-solve-tokens", "32768")
    assert full.asked and full.written == {"t0": "391"} and full.err == ""


def test_r10_2_a_budget_from_the_control_file_counts(harvest, tmp_path):
    harvest.state.reply = lambda model, messages, cap: ("wrong", "")
    control = tmp_path / "control.json"
    control.write_text(json.dumps({"thinking_budget_tokens": 400}))
    flags = ("--boxed-exact", "--thinking-budget", "1200", "--control-file", str(control))
    assert len(harvest.run(*flags).asked) == 2
    assert harvest.run(*flags).asked == []
    control.unlink()
    assert len(harvest.run(*flags).asked) == 2


def test_r10_2_the_hint_names_the_limit_that_cut_the_reply(harvest):
    harvest.state.reply = lambda model, messages, cap: ("391", "thinking_budget")
    cut = harvest.run("--thinking-budget", "600")
    assert "600 tokens" in cut.err and "raise --thinking-budget" in cut.err and "--max-solve-tokens" not in cut.err


def _set_budget(control, tokens):
    control.write_text(json.dumps({"thinking_budget_tokens": tokens}))


def test_r10_2_a_budget_raised_during_a_call_is_tried_on_the_next_run(harvest, tmp_path):
    control = tmp_path / "control.json"
    _set_budget(control, 400)

    def reply(model, messages, cap):
        if harvest.state.budgets[-1] == 4000:
            return "391", ""
        _set_budget(control, 4000)
        return "39", "thinking_budget"

    harvest.state.reply = reply
    flags = ("--max-turns", "1", "--thinking-budget", "400", "--control-file", str(control))
    first, second, third = (harvest.run(*flags) for _ in range(3))
    assert first.budgets == [400] and first.receipt["effective_thinking_budget_final"] == 4000
    assert second.budgets == [4000] and second.written == {"t0": "391"} and second.err == ""
    assert third.asked == []
    assert "a thinking budget of 400 tokens" in first.err
    assert f"asks again with 4000 tokens from thinking_budget_tokens in {control}" in first.err


def test_r10_2_each_turn_counts_with_its_own_budget(harvest, tmp_path):
    control, status = tmp_path / "control.json", tmp_path / "status.json"
    _set_budget(control, 2000)

    def reply(model, messages, cap):
        if len(harvest.state.budgets) == 1:
            _set_budget(control, 400)
            for _ in range(200):  # until the harvester has read it
                if json.loads(status.read_text())["effective_thinking_budget_tokens"] == 400:
                    break
                time.sleep(0.05)
        return r"\boxed{5}", ""

    harvest.state.reply = reply
    flags = ("--boxed-exact", "--control-file", str(control), "--status-file", str(status))
    assert harvest.run(*flags).budgets == [2000, 400]
    # Neither budget alone gives the attempts that were rejected.
    harvest.state.reply = lambda model, messages, cap: (r"\boxed{5}", "")
    _set_budget(control, 2000)
    assert harvest.run(*flags).budgets == [2000, 2000]
    assert harvest.run(*flags).budgets == []
    _set_budget(control, 400)
    assert harvest.run(*flags).budgets == [400, 400]


def test_r10_2_the_hint_names_the_budget_of_the_control_file(harvest, tmp_path):
    control = tmp_path / "control.json"
    _set_budget(control, 400)
    harvest.state.reply = lambda model, messages, cap: ("39", "thinking_budget")
    cut = harvest.run("--thinking-budget", "2000", "--control-file", str(control))
    assert cut.budgets == [400, 400]
    assert "2 teacher call(s) on 1 item(s) stopped at a thinking budget of 400 tokens" in cut.err
    assert f"raise thinking_budget_tokens in {control} " in cut.err and "--thinking-budget" not in cut.err


def test_r10_2_the_hint_names_the_budget_the_yield_governor_left(harvest, monkeypatch):
    import myron.harvester as hv

    # The governor is off unless a caller of the harvester sets a floor.
    monkeypatch.setattr(hv, "HarvestPolicyConfig", functools.partial(hv.HarvestPolicyConfig, min_token_yield_floor=0.30))

    def reply(model, messages, cap):
        # Short answers after much reasoning make the governor lower the budget.
        return (r"\boxed{391}" + " " * 400, "") if harvest.state.budgets[-1] == 2000 else ("39", "thinking_budget")

    harvest.state.reply = reply
    flags, answers = ("--boxed-exact", "--max-turns", "1", "--thinking-budget", "2000"), ("391",) * 12
    first = harvest.run(*flags, answers=answers)
    lowered = sorted({b for b in first.budgets if b < 2000})
    assert len(lowered) > 1 and f"a thinking budget of {lowered[0]} to {lowered[-1]} tokens" in first.err
    assert "asks again with 2000 tokens from --thinking-budget" in first.err
    second = harvest.run(*flags, answers=answers)
    assert second.budgets and len(second.written) == len(answers) and second.err == ""


@pytest.fixture
def stream(monkeypatch):
    """The HTTP side of the harvest client. stream.reply(request body) gives the reasoning and the answer to stream."""
    state = SimpleNamespace(sent=[], reply=None)

    def urlopen(request, timeout=None):
        body = json.loads(request.data)
        state.sent.append((body["model"], body.get("thinking_budget")))
        reasoning, answer = state.reply(body)
        deltas = [{"reasoning_content": reasoning}] * bool(reasoning) + [{"content": answer}] * bool(answer)
        lines = [b"data: " + json.dumps({"choices": [{"delta": d}]}).encode() + b"\n" for d in deltas]
        return contextlib.nullcontext(lines)

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setenv("AUDIT_KEY", "x")
    return state


def _harvest_http(tmp_path, capsys, *flags):
    rows = _jsonl(tmp_path / "in.jsonl", [{"id": "t0", "prompt": "17*23?", "answer": "391"}])
    assert cli.main([
        "harvest", "--input-jsonl", str(rows), "--output-jsonl", str(tmp_path / "out.jsonl"), "--api-key-env", "AUDIT_KEY",
        "--base-url", "http://127.0.0.1:9", "--concurrency", "1", "--max-turns", "1", "--boxed-exact", *flags,
    ]) == 0
    return json.loads((tmp_path / "out.receipt.json").read_text()), capsys.readouterr().err


def test_r10_2_reasoning_stopped_by_the_client_is_a_cutoff_and_not_a_failed_call(tmp_path, capsys, stream):
    # This server ignores thinking_budget, so the client ends the stream itself.
    stream.reply = lambda body: ("hmm " * 2000, "") if body["max_tokens"] < 36000 else ("hmm " * 2000, r"\boxed{391}")
    receipt, err = _harvest_http(tmp_path, capsys, "--thinking-budget", "400")
    assert (receipt["rejected_unsolved"], receipt["call_failed"], receipt["length_cutoffs"]) == (1, 0, 1)
    assert "a thinking budget of 400 tokens" in err and "raise --thinking-budget" in err and "calls failed" not in err
    # The same budget would end the same way. A larger one is tried.
    _harvest_http(tmp_path, capsys, "--thinking-budget", "400")
    assert stream.sent == [("qwen4-max", 400)]
    receipt, err = _harvest_http(tmp_path, capsys, "--thinking-budget", "4000")
    assert receipt["verified_admitted"] == 1 and err == "" and stream.sent[1:] == [("qwen4-max", 4000)]


def test_r10_2_a_cascade_with_one_failed_model_gives_no_verdict(tmp_path, capsys, stream):
    def reply(body):
        if body["model"] == "down":
            raise TimeoutError("timed out")
        return "hmm " * 2000, ""

    stream.reply = reply
    receipt, err = _harvest_http(tmp_path, capsys, "--thinking-budget", "400", "--model", "down,long")
    assert {model for model, _ in stream.sent} == {"down", "long"}
    assert receipt["call_failed"] == 1 and "Run the same command again" in err


def test_r10_2_a_model_enabled_again_is_tried(tmp_path, capsys, stream):
    control = tmp_path / "control.json"
    control.write_text(json.dumps({"disabled_models": ["strong"]}))
    stream.reply = lambda body: ("", r"\boxed{391}" if body["model"] == "strong" else r"\boxed{5}")
    flags = ("--model", "weak,strong", "--control-file", str(control))
    assert _harvest_http(tmp_path, capsys, *flags)[0]["rejected_unsolved"] == 1
    assert _harvest_http(tmp_path, capsys, *flags)[0]["rejected_unsolved"] == 1
    assert [model for model, _ in stream.sent] == ["weak"]
    control.write_text(json.dumps({"disabled_models": ["weak"]}))
    assert _harvest_http(tmp_path, capsys, *flags)[0]["verified_admitted"] == 1
    assert [model for model, _ in stream.sent] == ["weak", "strong"]


def test_r10_2_a_compacted_trace_keeps_the_settings_it_was_solved_with(tmp_path):
    import myron.harvester as hv

    class Teacher:
        model_cascade = ("teacher",)

        def complete(self, messages, *, temperature, max_tokens, enable_thinking, top_logprobs=None):
            words = "short linear derivation here" if "compacting" in messages[0]["content"] else "long " * 60
            return hv.ChatCompletionResult(content=f"<think>{words}</think>391", model_used="teacher")

    cache = tmp_path / "cache.jsonl"

    def harvest(**caps):
        policy = hv.HarvestPolicyConfig(max_concurrency=1, temperature_ladder=(0.0,), **caps)
        run = hv.VerifiedDistillHarvester(Teacher(), lambda spec, reply: ("391" in reply, {}), lambda *a: "retry", policy=policy)
        run.harvest([hv.HarvestItemSpec("a", "general", "sys", "17*23?")], cache_jsonl=cache)
        return json.loads(cache.read_text().splitlines()[-1])

    solved = harvest(thinking_budget_tokens=400)
    compacted = harvest(thinking_budget_tokens=900, cot_max_words=20)
    assert compacted["cot_compacted"] and not solved["cot_compacted"]
    for name in ("solve_settings", "thinking_budgets"):
        assert compacted[name] == solved[name]
    assert solved["thinking_budgets"] == [400]


@pytest.fixture
def guided(tmp_path):
    """Harvest one item whose turn fails, so the oracle-guided call decides. state.reply(prompt, max_tokens) answers it."""
    import myron.harvester as hv

    state = SimpleNamespace(caps=[], reply=None)

    class Teacher:
        model_cascade = ("teacher",)

        def complete(self, messages, *, temperature, max_tokens, enable_thinking, top_logprobs=None):
            prompt, text, cut = messages[1]["content"], "5", ""
            if "Verification Hint" in prompt:
                state.caps.append(max_tokens)
                text, cut = state.reply(prompt, max_tokens)
            return hv.ChatCompletionResult(content=text, model_used="teacher", cutoff_reason=cut)

    def run(hint="17*23=391", verifier=lambda spec, reply: (reply.endswith(r"\boxed{391}"), {}), **policy):
        state.caps.clear()
        settings = hv.HarvestPolicyConfig(
            max_concurrency=1, temperature_ladder=(0.0,), fallback_policy="oracle_guided_teacher", **policy
        )
        harvester = hv.VerifiedDistillHarvester(
            Teacher(), verifier, lambda *a: "retry", policy=settings, oracle_hint_fn=lambda spec: hint
        )
        (trace,), receipt = harvester.harvest([hv.HarvestItemSpec("a", "general", "sys", "17*23?")], tmp_path / "cache.jsonl")
        return SimpleNamespace(caps=list(state.caps), trace=trace, receipt=receipt)

    return SimpleNamespace(state=state, run=run)


DERIVED = "<think>" + "step " * 40 + "</think>"


@pytest.mark.parametrize(
    ("before", "after", "solves"),
    [
        ({"max_compact_tokens": 1000}, {"max_compact_tokens": 8000}, lambda prompt, cap: cap == 8000),
        ({}, {"cot_max_words": 300}, lambda prompt, cap: "under 300 words" in prompt),
        ({}, {"hint": "17*20 + 17*3"}, lambda prompt, cap: "17*20" in prompt),
        ({"hint": None}, {}, lambda prompt, cap: True),
    ],
    ids=["cap", "words", "other hint", "first hint"],
)
def test_r10_2_a_guided_rejection_does_not_outlive_its_request(guided, before, after, solves):
    guided.state.reply = lambda prompt, cap: (DERIVED + r"\boxed{391}", "") if solves(prompt, cap) else (DERIVED, "length")
    asked = 0 if "hint" in before else 1
    first = guided.run(**before)
    assert len(first.caps) == asked and first.receipt.rejected_unsolved == 1 and first.receipt.length_cutoffs == asked
    assert guided.run(**before).caps == []
    solved = guided.run(**after)
    assert len(solved.caps) == 1 and solved.trace.provenance == "oracle_guided_teacher_derivation"


def test_r10_2_a_guided_reply_is_judged_again(guided):
    guided.state.reply = lambda prompt, cap: (DERIVED + "391", "")
    assert guided.run().receipt.rejected_unsolved == 1
    assert guided.run().caps == []
    loose = guided.run(verifier=lambda spec, reply: (reply.endswith("391"), {}))
    assert loose.caps == [950] and loose.receipt.verified_admitted == 1


def test_r10_2_a_guided_reply_without_a_derivation_is_not_paid_for_twice(guided):
    guided.state.reply = lambda prompt, cap: (r"<think>it says so</think>\boxed{391}", "")
    assert guided.run().receipt.rejected_unsolved == 1
    assert guided.run().caps == []


def test_l7_8_a_failed_guided_call_is_retried(guided):
    def down(prompt, cap):
        raise RuntimeError("HTTP 503 on teacher")

    guided.state.reply = down
    failed = guided.run()
    assert failed.receipt.call_failed == 1 and failed.trace.provenance == "call_failed"
    assert "HTTP 503" in failed.trace.failed_attempts[-1]
    guided.state.reply = lambda prompt, cap: (DERIVED + r"\boxed{391}", "")
    assert guided.run().receipt.verified_admitted == 1


@pytest.mark.parametrize("change", [("--model", "better"), ("--system-prompt", "GOOD"), ("--max-turns", "3")])
def test_r10_2_a_rejection_does_not_outlive_its_settings(harvest, change):
    def reply(model, messages, cap):
        good = model == "better" or messages[0]["content"] == "GOOD" or len(messages) > 4
        return (r"\boxed{391}" if good else r"\boxed{5}"), ""

    harvest.state.reply = reply
    first = harvest.run("--boxed-exact")
    assert len(first.asked) == 2 and first.receipt["rejected_unsolved"] == 1
    assert harvest.run("--boxed-exact").asked == []
    assert harvest.run("--boxed-exact", *change).written == {"t0": r"\boxed{391}"}
    # Back under the first settings the verified trace still stands.
    assert harvest.run("--boxed-exact").asked == []


def test_a_rejection_from_before_the_settings_were_stored_is_kept(harvest, tmp_path):
    """Review of 30 December: the first harvest on an older cache paid for every rejection in it again."""
    harvest.state.reply = lambda model, messages, cap: (r"\boxed{5}", "")
    assert harvest.run("--boxed-exact", answers=("391", "7")).receipt["rejected_unsolved"] == 2
    cache = tmp_path / "out.cache.jsonl"
    rows = [json.loads(line) for line in cache.read_text().splitlines()]
    _jsonl(cache, [{k: v for k, v in row.items() if k not in ("solve_settings", "thinking_budgets")} for row in rows])
    again = harvest.run("--boxed-exact", answers=("391", "7"))
    assert again.asked == [] and again.receipt["rejected_unsolved"] == 2
    # An attempt that the corrected answer key accepts is worth asking for again.
    assert set(harvest.run("--boxed-exact", answers=("391", "5")).asked) == {"question 1?"}


def test_cached_answers_are_checked_at_the_harvest_concurrency(tmp_path):
    """Review of 30 December: a rerun ran the verifier on one cached answer after the other."""
    import myron.harvester as hv

    teacher = SimpleNamespace(complete=lambda messages, **_: hv.ChatCompletionResult(content="391", model_used="teacher"))
    items = [hv.HarvestItemSpec(f"t{i}", "general", "sys", f"question {i}?") for i in range(8)]

    def admitted(verifier):
        policy = hv.HarvestPolicyConfig(max_concurrency=4, temperature_ladder=(0.0,))
        run = hv.VerifiedDistillHarvester(teacher, verifier, lambda *a: "retry", policy=policy)
        return run.harvest(items, cache_jsonl=tmp_path / "cache.jsonl")[1].verified_admitted

    assert admitted(lambda item, reply: (True, {})) == 8
    together = threading.Barrier(4)
    assert admitted(lambda item, reply: (together.wait(timeout=5) >= 0, {})) == 8


def test_l7_8_failed_calls_are_retried_and_wrong_answers_are_not(harvest):
    def outage(model, messages, cap):
        if messages[1]["content"] != "question 1?":
            raise RuntimeError("Harvest cascade exhausted (['teacher']); last error: HTTP 401 on teacher")
        return r"\boxed{5}", ""

    harvest.state.reply = outage
    answers = ("391", "7", "391")
    down = harvest.run("--boxed-exact", answers=answers)
    assert down.written == {} and down.receipt["rejected_unsolved"] == 1 and down.receipt["call_failed"] == 2
    assert down.receipt["provenance_breakdown"] == {"call_failed": 2, "rejected_unsolved": 1}
    assert "2 item(s)" in down.err and "HTTP 401 on teacher" in down.err

    harvest.state.reply = lambda model, messages, cap: (r"\boxed{391}", "")
    up = harvest.run("--boxed-exact", answers=answers)
    assert up.asked == ["question 0?", "question 2?"] and up.written.keys() == {"t0", "t2"}
    assert up.receipt["call_failed"] == 0 and up.err == ""


def test_l7_8_a_ladder_cut_short_by_a_failed_call_is_not_a_rejection(harvest):
    def flaky(model, messages, cap):
        if len(messages) > 2:
            raise RuntimeError("HTTP 503 on teacher")
        return r"\boxed{5}", ""

    harvest.state.reply = flaky
    assert harvest.run("--boxed-exact").receipt["call_failed"] == 1
    harvest.state.reply = lambda model, messages, cap: (r"\boxed{391}" if len(messages) > 2 else r"\boxed{5}", "")
    assert harvest.run("--boxed-exact").written == {"t0": r"\boxed{391}"}


def test_r10_2_a_broken_verifier_stops_before_any_paid_call(tmp_path):
    import myron.harvester as hv

    class Teacher:
        calls = 0

        def complete(self, messages, *, temperature, max_tokens, enable_thinking, top_logprobs=None):
            Teacher.calls += 1
            return hv.ChatCompletionResult(content="391", model_used="teacher")

    def harvest(verifier):
        policy = hv.HarvestPolicyConfig(max_concurrency=1, temperature_ladder=(0.0,))
        run = hv.VerifiedDistillHarvester(Teacher(), verifier, lambda *a: "retry", policy=policy)
        return run.harvest([hv.HarvestItemSpec("a", "general", "sys", "17*23?")], cache_jsonl=tmp_path / "cache.jsonl")

    def broken(spec, reply):
        raise RuntimeError("sandbox is down")

    assert harvest(lambda spec, reply: (True, {}))[1].verified_admitted == 1
    with pytest.raises(RuntimeError, match="item 'a' in .*cache.jsonl: RuntimeError: sandbox is down"):
        harvest(broken)
    assert Teacher.calls == 1


# L3-2: weights loaded from modules_to_save train in fp32 on a bf16 base.


def _llama():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=VOCAB, hidden_size=48, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=256, tie_word_embeddings=False, attn_implementation="eager",
    )
    return transformers.LlamaForCausalLM(config).eval()


def _peft_adapter(base, directory, modules_to_save):
    """An adapter whose saved modules differ from the base. Returns PEFT's fp32 model."""
    peft = pytest.importorskip("peft")
    config = peft.LoraConfig(
        r=4, lora_alpha=8, target_modules=["q_proj"], modules_to_save=modules_to_save, init_lora_weights=False
    )
    model = peft.get_peft_model(copy.deepcopy(base), config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "modules_to_save" in name:
                p.add_(0.01 * torch.randn_like(p))
    model.save_pretrained(str(directory))
    return model


def _wrap_bf16(base):
    return wrap_hf_causal_lm(
        copy.deepcopy(base).to(torch.bfloat16), lora_r=0, dtype=torch.bfloat16, device="cpu",
        gradient_checkpointing=False, load_tokenizer=False,
    )


def test_l3_2_a_loaded_head_trains_on_a_bf16_base(tmp_path):
    base = _llama()
    _peft_adapter(base, tmp_path / "ad", ["lm_head"])
    wrapped = _wrap_bf16(base)
    wrapped.load_peft_pretrained(tmp_path / "ad")
    assert {p.dtype for p in wrapped.model.parameters() if p.requires_grad} == {torch.float32}
    assert wrapped.lm_head_weight is wrapped.model.lm_head.weight
    start = wrapped.lm_head_weight.detach().clone()
    batches = build_sft_batches(_CharTokenizer(), TRAIN, batch_size=2)
    config = RunConfig(tmp_path / "run", total_steps=20, lr=1e-5, warmup_steps=1, eval_every=0, ckpt_every=0)
    CudaEngineRunner(config).run(SftPreferenceRecipe(wrapped.as_builder(), batches, {}))
    # Every vocabulary row gets a gradient from the softmax. In bf16 one entry in nine moved.
    assert (wrapped.lm_head_weight != start).float().mean() > 0.99


@pytest.mark.parametrize("name", ["lm_head", "embed_tokens", "norm"])
def test_l3_2_the_saved_module_runs_inside_the_bf16_model(tmp_path, name):
    base = _llama()
    reference = _peft_adapter(base, tmp_path / "ad", [name])
    wrapped = _wrap_bf16(base)
    ids = torch.randint(0, 128, (2, 12), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        plain = wrapped.model(ids).logits
        wrapped.load_peft_pretrained(tmp_path / "ad")
        logits = wrapped.model(ids).logits
        split = F.linear(wrapped.backbone_fn(ids).to(wrapped.lm_head_weight.dtype), wrapped.lm_head_weight)
        expected = reference(input_ids=ids).logits
        assert logits.dtype == torch.bfloat16 and not torch.equal(logits, plain)
        assert torch.equal(copy.deepcopy(wrapped.model)(ids).logits, logits)
        # The split check allows for a model whose logits are bf16, whatever the head's dtype.
        wrap_hf_causal_lm(
            copy.deepcopy(wrapped.model), lora_r=0, device="cpu", gradient_checkpointing=False, load_tokenizer=False
        )
        for got in (logits, split):
            assert (got.float() - expected).abs().max() < 0.02
        assert wrapped.model.generate(ids, max_new_tokens=3, do_sample=False, pad_token_id=0).shape == (2, 15)

    # The export carries the loaded weights, not their bf16 rounding.
    saved, again = _adapter(tmp_path / "ad"), _adapter(wrapped.save_peft_pretrained(tmp_path / "again"))
    assert saved.keys() == again.keys()
    for key in saved:
        assert torch.equal(again[key], saved[key]), key

    # A merged checkpoint keeps the dtype of its base.
    merged = wrapped.merge_and_save_pretrained(tmp_path / "merged")
    assert {t.dtype for f in merged.glob("*.safetensors") for t in load_file(str(f)).values()} == {torch.bfloat16}
    with torch.no_grad():
        assert torch.equal(wrapped.model(ids).logits, logits)
    assert {p.dtype for p in wrapped.model.parameters() if p.requires_grad} == {torch.float32}

    # The next adapter finds the original module again.
    _peft_adapter(base, tmp_path / "lora_only", None)
    fresh = _wrap_bf16(base)
    for model in (wrapped, fresh):
        model.load_peft_pretrained(tmp_path / "lora_only")
    with torch.no_grad():
        assert torch.equal(wrapped.model(ids).logits, fresh.model(ids).logits)
    assert {p.dtype for p in wrapped.model.model.parameters() if not p.requires_grad} == {torch.bfloat16}
