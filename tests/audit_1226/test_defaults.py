"""Audit 2026-12-26, area `defaults`: evaluation code and silent defaults.

Every test named test_dN_* encodes the reference behaviour and fails on the current code.
Tests under "# coverage: correct" pass and document behaviour checked and found right.
"""

from __future__ import annotations

import io
import json
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from myron.contracts.val_delta import ValDeltaGate
from myron.protocol import RunConfig, SliceMetric, SliceScores, StageReceipt

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _qwen3_tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    except Exception as exc:  # pragma: no cover - offline without the cache
        pytest.skip(f"Qwen3 tokenizer unavailable: {exc}")


def _labeled_text(tok, ids, labels) -> str:
    return tok.decode([t for t, lab in zip(ids, labels) if lab != -100])


# ---------------------------------------------------------------------------
# D1: multi-turn assistant masks overrun into the next user turn on Qwen3 templates.
# The Qwen3 template renders reasoning (or an empty <think></think>) only for assistant
# turns after the last user query. tokenize_chat_dataset measures each assistant span on
# a prefix render where that turn is the last one, so e_idx is longer than the turn in
# the full render. Labels then cover <|im_start|>user... of the next turn.
# Reached by: `myron train` (sft train batches and eval slices), `myron capture-topk`,
# build_preference_batches.
# ---------------------------------------------------------------------------


def test_d1_multiturn_plain_answers_do_not_label_next_user_turn():
    from myron.data import tokenize_chat_dataset

    tok = _qwen3_tok()
    row = {
        "messages": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "The answer is 4."},
            {"role": "user", "content": "And 3+3?"},
            {"role": "assistant", "content": "The answer is 6."},
        ]
    }
    ex = tokenize_chat_dataset(tok, [row], max_length=4096)[0]
    labeled = _labeled_text(tok, ex.input_ids, ex.labels)
    assert "<|im_start|>user" not in labeled and "3+3" not in labeled, labeled


def test_d1_multiturn_reasoning_history_labels_next_user_turn():
    from myron.data import tokenize_chat_dataset

    tok = _qwen3_tok()
    row = {
        "messages": [
            {"role": "user", "content": "What is 2+2?"},
            {
                "role": "assistant",
                "content": "<think>\nAdd two and two. Two plus two makes four, check by counting.\n</think>\n\nThe answer is 4.",
            },
            {"role": "user", "content": "And 3+3? Please explain the counting."},
            {"role": "assistant", "content": "The answer is 6."},
        ]
    }
    ex = tokenize_chat_dataset(tok, [row], max_length=4096)[0]
    labeled = _labeled_text(tok, ex.input_ids, ex.labels)
    assert "<|im_start|>user" not in labeled and "explain the counting" not in labeled, labeled


# ---------------------------------------------------------------------------
# D2: Tether multi-turn tokenization drops the turn boundary tokens.
# tokenize_conversation_with_assistant_mask slices p_ids[prev_len:] assuming the
# previous full render is a prefix of the next prompt render. With Qwen3-style
# templates it is not (the last assistant turn carries <think>\n\n</think>\n\n),
# so the second user turn loses "<|im_end|>\n<|im_start|>user".
# Reached by: `myron tether` training data (tether/train.py).
# ---------------------------------------------------------------------------


def test_d2_tether_multiturn_keeps_turn_boundaries():
    from myron.tether.train import tokenize_conversation_with_assistant_mask

    tok = _qwen3_tok()
    rec = {
        "effort": "off",
        "turns": [
            {"user": "What is two plus two? Explain.", "assistant_content": "The answer is four. " * 6},
            {"user": "And three plus three?", "assistant_content": "The answer is six. " * 6},
        ],
    }
    out = tokenize_conversation_with_assistant_mask(tok, rec, 4096)
    assert out is not None
    ids, mask = out
    text = tok.decode(ids)
    assert text.count("<|im_start|>user") == 2, text
    assert text.count("<|im_end|>") >= 4, text


# ---------------------------------------------------------------------------
# D3: SftPreferenceRecipe.evaluate_slice fabricates the slice count and
# averages per-batch means.
# count = max(1, n_batches) * 16, not the number of examples. ValDeltaGate uses this
# count to pick small (N<75) vs large slice tolerance. The score is the mean of
# per-batch token means, not the token-weighted mean NLL of the slice.
# Reached by: `myron train` (all modes with --eval-jsonl; OfflineTopKDistillRecipe too
# if it shares the evaluator).
# ---------------------------------------------------------------------------


def _toy_eval_state(vocab=32, dim=8, seed=0):
    from myron.backends.torch_cuda.runner import TorchTrainState

    g = torch.Generator().manual_seed(seed)
    emb = torch.randn(vocab, dim, generator=g).to(DEV)
    head = torch.randn(vocab, dim, generator=g).to(DEV)

    def backbone_fn(ids, attention_mask=None):
        return emb[ids]

    return TorchTrainState(model=nn.Identity(), extra={"backbone_fn": backbone_fn, "lm_head_weight": head}), emb, head


def _batch(rows, pad=0):
    from myron.recipes.sft_pref import SftBatch

    L = max(len(r) for r in rows)
    ids = torch.full((len(rows), L), pad, dtype=torch.long)
    lbl = torch.full((len(rows), L), -100, dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r)
        lbl[i, 1 : len(r)] = torch.tensor(r[1:])
    return SftBatch(input_ids=ids, labels=lbl)


def test_d3_eval_slice_count_is_number_of_examples():
    from myron.recipes.sft_pref import SftPreferenceRecipe

    state, _, _ = _toy_eval_state()
    # 20 examples in 5 batches of 4 (CLI default batch_size=4)
    batches = [_batch([[1, 2, 3, 4]] * 4) for _ in range(5)]
    fake_self = SimpleNamespace(slice_evaluator=None, chunk_size=16)
    m = SftPreferenceRecipe.evaluate_slice(fake_self, state, "val", batches)
    gate = ValDeltaGate(large_slice_tol=-0.015, small_slice_tol=-0.025)
    assert m.count == 20, (
        f"count={m.count} for 20 examples -> tolerance {gate.tolerance_for('val', m.count)} "
        f"instead of the small-slice {gate.tolerance_for('val', 20)}"
    )


def test_d3_eval_slice_score_is_token_weighted_mean_logprob():
    from myron.recipes.sft_pref import SftPreferenceRecipe

    state, emb, head = _toy_eval_state()
    short = _batch([[5, 6]])  # 1 target token
    long = _batch([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]] * 4)  # 44 target tokens
    fake_self = SimpleNamespace(slice_evaluator=None, chunk_size=16)
    m = SftPreferenceRecipe.evaluate_slice(fake_self, state, "val", [short, long])

    tot, n = 0.0, 0
    for b in (short, long):
        ids, lbl = b.input_ids.to(DEV), b.labels.to(DEV)
        logits = emb[ids[:, :-1]] @ head.T
        tgt = lbl[:, 1:]
        tot += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgt.reshape(-1), ignore_index=-100, reduction="sum"))
        n += int((tgt != -100).sum())
    ref = -tot / n
    assert m.score == pytest.approx(ref, abs=1e-4), f"score={m.score} token-weighted reference={ref}"


# ---------------------------------------------------------------------------
# D4: runner primary metric. An unknown --primary-metric silently falls back to the
# count-weighted mean; the CLI help says the default is the uniform slice mean.
# Reached by: every CudaEngineRunner with eval slices (`myron train --primary-metric`).
# ---------------------------------------------------------------------------


class _FixedSliceRecipe:
    def __init__(self, metrics):
        self.metrics = metrics

    def evaluate_slice(self, state, name, batches):
        return self.metrics[name]


def _run_validation(tmp_path, primary_metric, metrics):
    from myron.backends.torch_cuda.runner import CudaEngineRunner, TorchTrainState

    cfg = RunConfig(run_dir=tmp_path, primary_metric=primary_metric)
    runner = CudaEngineRunner(cfg)
    state = TorchTrainState(model=nn.Linear(2, 2))
    log = io.StringIO()
    runner._run_validation(0, _FixedSliceRecipe(metrics), state, {k: [] for k in metrics}, log)
    return json.loads(log.getvalue().strip().splitlines()[-1])


def test_d4_unknown_primary_metric_is_rejected(tmp_path):
    metrics = {"math": SliceMetric(0.5, 10), "code": SliceMetric(0.9, 1000)}
    with pytest.raises((KeyError, ValueError)):
        _run_validation(tmp_path, "gsm8k", metrics)  # typo / missing slice


def test_d4_default_primary_is_uniform_slice_mean_as_documented(tmp_path):
    from myron.cli import build_parser

    help_txt = next(
        a.help for a in build_parser()._subparsers._group_actions[0].choices["train"]._actions
        if "--primary-metric" in a.option_strings
    )
    assert "uniform slice mean" in help_txt
    metrics = {"math": SliceMetric(0.5, 10), "code": SliceMetric(0.9, 1000)}
    rec = _run_validation(tmp_path, "primary", metrics)
    assert rec["primary"] == pytest.approx(0.7), f"primary={rec['primary']} (count-weighted), help says uniform mean"


# ---------------------------------------------------------------------------
# D5: ValDeltaGate lets a NaN slice and a vanished slice pass non-regression.
# Reached by: every runner using the gate (train CLI, chainer, WiSE-FT sweep).
# ---------------------------------------------------------------------------


def test_d5_nan_slice_is_a_breach():
    gate = ValDeltaGate()
    gate.evaluate(SliceScores(0, 0.5, {"math": SliceMetric(0.5, 200), "code": SliceMetric(0.5, 200)}))
    d = gate.evaluate(SliceScores(10, 0.6, {"math": SliceMetric(0.6, 200), "code": SliceMetric(float("nan"), 200)}))
    assert d.breaches and not d.promote_best, d


def test_d5_missing_slice_is_a_breach():
    gate = ValDeltaGate()
    gate.evaluate(SliceScores(0, 0.5, {"math": SliceMetric(0.5, 200), "code": SliceMetric(0.5, 200)}))
    d = gate.evaluate(SliceScores(10, 0.6, {"math": SliceMetric(0.6, 200)}))
    assert d.breaches and not d.promote_best, d


# ---------------------------------------------------------------------------
# D6: harvester ignores finish_reason == "length". A teacher answer cut at
# max_tokens is returned with cutoff_reason "" and admitted by the default CLI
# verifier (non-empty). Reached by: `myron harvest`.
# ---------------------------------------------------------------------------


class _Resp:
    def __init__(self, body: bytes = b"", lines=None):
        self._body = body
        self._lines = lines or []

    def read(self):
        return self._body

    def __iter__(self):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_d6_client_reports_length_cutoff_non_streaming(monkeypatch):
    import myron.harvester as hv

    body = json.dumps(
        {
            "choices": [{"message": {"content": "Step 1: compute 17*23 = 3", "reasoning_content": ""}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1500},
        }
    ).encode()
    monkeypatch.setattr(hv.urllib.request, "urlopen", lambda req, timeout=None: _Resp(body))
    c = hv.OpenAICompatibleHarvestClient("http://x/v1", "k", "teacher", use_streaming=False)
    r = c.complete([{"role": "user", "content": "q"}], temperature=0.0, max_tokens=1500, enable_thinking=False)
    assert r.cutoff_reason == "length", r


def test_d6_client_reports_length_cutoff_streaming(monkeypatch):
    import myron.harvester as hv

    ev1 = {"choices": [{"delta": {"content": "Step 1: compute"}, "finish_reason": None}]}
    ev2 = {"choices": [{"delta": {}, "finish_reason": "length"}], "usage": {"prompt_tokens": 10, "completion_tokens": 1500}}
    lines = [f"data: {json.dumps(ev1)}\n".encode(), f"data: {json.dumps(ev2)}\n".encode(), b"data: [DONE]\n"]
    monkeypatch.setattr(hv.urllib.request, "urlopen", lambda req, timeout=None: _Resp(lines=lines))
    c = hv.OpenAICompatibleHarvestClient("http://x/v1", "k", "teacher", use_streaming=True)
    r = c.complete([{"role": "user", "content": "q"}], temperature=0.0, max_tokens=1500, enable_thinking=False)
    assert r.cutoff_reason == "length", r


def test_d6_harvester_rejects_truncated_teacher_output():
    import myron.harvester as hv

    class Client:
        def complete(self, messages, *, temperature, max_tokens, enable_thinking, top_logprobs=None):
            return hv.ChatCompletionResult(
                content="Let me work through this. First, 17*23 = 3", model_used="t", cutoff_reason="length"
            )

    def verifier(spec, resp):  # the `myron harvest` default verifier without --boxed-exact
        return (bool(resp.strip()), {"reason": "non_empty"})

    pol = hv.HarvestPolicyConfig(max_concurrency=1, temperature_ladder=(0.0,), cot_max_words=0)
    h = hv.VerifiedDistillHarvester(Client(), verifier, lambda s, r, i: "retry", policy=pol)
    traces, _ = h.harvest([hv.HarvestItemSpec("a", "general", "sys", "17*23?")])
    assert not any(t.verified for t in traces), traces


# ---------------------------------------------------------------------------
# D7a: `myron harvest` crashes before any request: _cmd_harvest passes
# max_turns=args.max_turns to HarvestPolicyConfig, which has no such field
# (turn count is len(temperature_ladder)). --max-turns is therefore unusable too.
# D7b: HarvestPolicyConfig.cot_max_words=220 silently rewrites every verified CoT
# longer than 220 words with a non-thinking compaction call; `myron harvest` has no
# flag to turn it off. max_solve_tokens=1500 is likewise fixed (no CLI flag).
# ---------------------------------------------------------------------------


def _fake_harvest_client(long_reasoning, seen_max_tokens):
    import myron.harvester as hv

    class FakeClient:
        def __init__(self, *a, **kw):
            self.governor = kw.get("governor")

        def complete(self, messages, *, temperature, max_tokens, enable_thinking, top_logprobs=None):
            seen_max_tokens.append(max_tokens)
            if str(messages[0]["content"]).startswith("You are compacting"):
                return hv.ChatCompletionResult(content="<think>\nshort summary of it\n</think>\n\nThe answer is 4", model_used="t")
            return hv.ChatCompletionResult(content="The answer is 4", reasoning_content=long_reasoning, model_used="t")

    return FakeClient


def test_d7a_harvest_cli_runs(tmp_path, monkeypatch):
    import myron.harvester as hv
    from myron import cli

    monkeypatch.setattr(hv, "OpenAICompatibleHarvestClient", _fake_harvest_client("short", []))
    monkeypatch.setenv("AUDIT_FAKE_KEY", "x")
    inp = tmp_path / "in.jsonl"
    inp.write_text(json.dumps({"id": "a", "prompt": "2+2?"}) + "\n")
    out = tmp_path / "out.jsonl"
    rc = cli.main(["harvest", "--input-jsonl", str(inp), "--output-jsonl", str(out),
                   "--api-key-env", "AUDIT_FAKE_KEY", "--base-url", "http://127.0.0.1:9", "--concurrency", "1"])
    assert rc == 0 and out.exists()


def test_d7b_default_policy_keeps_teacher_reasoning_verbatim():
    import myron.harvester as hv

    long_reasoning = " ".join(f"step{i}" for i in range(300))
    seen = []
    client = _fake_harvest_client(long_reasoning, seen)()

    def verifier(spec, resp):  # `myron harvest` default verifier
        return (bool(resp.strip()), {"reason": "non_empty"})

    # Same fields `myron harvest` sets; everything else is the dataclass default.
    pol = hv.HarvestPolicyConfig(max_concurrency=1, thinking_budget_tokens=1200, compaction_models=())
    h = hv.VerifiedDistillHarvester(client, verifier, lambda s, r, i: "retry", policy=pol)
    traces, _ = h.harvest([hv.HarvestItemSpec("a", "general", "sys", "2+2?")])
    assert traces and traces[0].verified
    assert "step299" in traces[0].response, (
        f"teacher reasoning replaced by compaction: {traces[0].response[:80]!r}; "
        f"cot_max_words={pol.cot_max_words}, solve max_tokens={seen[0]}"
    )


# ---------------------------------------------------------------------------
# D8: `myron dflash2 regen` caps every regenerated response at --max-new 4096,
# thinking mode included. Qwen3 model cards recommend 32768 output tokens
# (38912 for hard math/code). The cap truncates most thinking traces before
# </think>, so the drafter never trains on the post-reasoning distribution.
# ---------------------------------------------------------------------------


def test_d8_dflash2_regen_default_output_cap_fits_thinking(tmp_path, monkeypatch):
    captured = []

    class SP:
        def __init__(self, **kw):
            captured.append(kw)

    class Out:
        def __init__(self):
            self.outputs = [SimpleNamespace(token_ids=[1, 2, 3], finish_reason="length")]

    class LLM:
        def __init__(self, **kw):
            self.kw = kw

        def generate(self, reqs, params, use_tqdm=False):
            return [Out() for _ in reqs]

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM, fake_vllm.SamplingParams = LLM, SP
    fake_vllm.TokensPrompt = lambda prompt_token_ids: prompt_token_ids
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    import transformers

    class Tok:
        def apply_chat_template(self, msgs, add_generation_prompt, tokenize, enable_thinking):
            return [1, 2, 3]

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: Tok())
    pr = tmp_path / "p.jsonl"
    pr.write_text(json.dumps({"messages": [{"role": "user", "content": "prove it"}]}) + "\n")
    monkeypatch.setattr(sys, "argv", ["regen", "--model", "m", "--prompts", str(pr), "--out-dir", str(tmp_path / "o"), "--nothink-frac", "0"])
    from myron.dflash2 import regen

    regen.main()
    assert captured and captured[0]["max_tokens"] >= 32768, captured[0]


# ---------------------------------------------------------------------------
# D9: harvest_on_policy_replay (public API) truncates long prompts from the right
# with a hard-coded max_length=1536, cutting the <|im_start|>assistant header, and
# keeps generations that hit max_new_tokens=1536 without EOS as replay rows with no
# truncation flag.
# ---------------------------------------------------------------------------


class _FakeGen(nn.Module):
    def __init__(self, filler_id):
        super().__init__()
        self.p = nn.Parameter(torch.zeros(1))
        self.generation_config = SimpleNamespace(eos_token_id=[151645, 151643])
        self.filler_id = filler_id
        self.seen = []

    def generate(self, input_ids, attention_mask=None, max_new_tokens=16, **kw):
        self.seen.append(input_ids.detach().cpu())
        fill = torch.full((input_ids.shape[0], max_new_tokens), self.filler_id, dtype=input_ids.dtype, device=input_ids.device)
        return torch.cat([input_ids, fill], dim=1)


def test_d9_replay_long_prompt_keeps_generation_header():
    from myron.data import harvest_on_policy_replay

    tok = _qwen3_tok()
    model = _FakeGen(tok.convert_tokens_to_ids("Hello"))
    prompt = "Summarize the following document. " + "word " * 2500
    harvest_on_policy_replay(model, tok, [{"prompt": prompt}], max_new_tokens=4, device=DEV)
    tail = tok.decode(model.seen[0][0, -3:].tolist())
    assert tail.endswith("<|im_start|>assistant\n"), repr(tail)


def test_d9_replay_flags_or_drops_generations_cut_at_max_new_tokens():
    from myron.data import harvest_on_policy_replay

    tok = _qwen3_tok()
    model = _FakeGen(tok.convert_tokens_to_ids("Hello"))
    rows = harvest_on_policy_replay(model, tok, [{"prompt": "Count to a million."}], max_new_tokens=8, device=DEV)
    assert not rows or rows[0].get("truncated") is True, rows


# ---------------------------------------------------------------------------
# D10: qwen_style predict truncates text at --length 512 regardless of the length the
# classifier was trained with (history.json "length"); verify.py uses the trained length.
# Reached by: `python -m myron.recipes.qwen_style.predict` after `myron train-style --length N`.
# ---------------------------------------------------------------------------


def test_d10_predict_uses_trained_length(tmp_path, monkeypatch):
    pytest.importorskip("myron.quant.affine.qwen")
    import myron.recipes.qwen_style.predict as pred
    from myron.recipes.qwen_style import adapter as adapter_mod
    from myron.recipes.qwen_style import data as data_mod

    run = tmp_path / "run"
    (run / "adapter").mkdir(parents=True)
    (run / "adapter" / "style.json").write_text(json.dumps({"model": "q4", "profile": "l4"}))
    (run / "history.json").write_text(json.dumps({"length": 2048}))
    seen = []

    class Model:
        def __call__(self, **inputs):
            seen.append(inputs["input_ids"].shape[1])
            return {"logits": torch.zeros(1, 2)}

    monkeypatch.setattr(pred, "tokenizer", lambda name, src: SimpleNamespace(
        encode=lambda text, add_special_tokens=False: SimpleNamespace(ids=list(range(1, len(text.split()) + 1)))))
    monkeypatch.setattr(pred, "load_base", lambda *a, **k: object())
    monkeypatch.setattr(pred, "Shards", lambda *a, **k: object())
    monkeypatch.setattr(adapter_mod, "load", lambda *a, **k: (Model(), ["a", "b"]))
    monkeypatch.setattr(pred, "batch", lambda rows: data_mod.batch(rows, device="cpu"))
    text = " ".join(["tok"] * 1000)
    monkeypatch.setattr(sys, "argv", ["predict", "--source", str(tmp_path), "--adapter", str(run / "adapter"), "--text", text])
    pred.main()
    assert seen == [1000], f"classifier saw {seen} tokens of a 1000-token text trained at length 2048"


# ---------------------------------------------------------------------------
# D11: AutonomousStageChainer's WiSE-FT gate is ValDeltaGate(higher_is_better=True)
# whatever the stages' RunConfig.higher_is_better. With a loss metric the sweep
# rejects the best candidate and keeps the worse checkpoint.
# Reached by: myron.fleet.chainer.AutonomousStageChainer.execute with a wise_ft_grid.
# ---------------------------------------------------------------------------


def test_d11_chainer_wise_ft_respects_lower_is_better(tmp_path, monkeypatch):
    import myron.fleet.chainer as ch

    class FakeRunner:
        def __init__(self, cfg, gate=None):
            self.cfg = cfg

        def run(self, recipe):
            (self.cfg.run_dir / "best").mkdir(parents=True, exist_ok=True)
            torch.save({"w": torch.ones(4)}, self.cfg.run_dir / "best" / "weights.pt")
            return StageReceipt(1, False, 0.0, None, None, 0.0)

    monkeypatch.setattr(ch, "CudaEngineRunner", FakeRunner)
    cfg = RunConfig(run_dir=tmp_path / "s1", higher_is_better=False, primary_metric="loss")
    stage = ch.PipelineStageSpec("s1", cfg, lambda prev: None)

    def evaluator(sd):
        loss = float(((sd["w"] - 0.5) ** 2).mean())
        return SliceScores(0, loss, {})

    rec = ch.AutonomousStageChainer("p", tmp_path / "out").execute(
        [stage],
        base_state_dict_fn=lambda: {"w": torch.zeros(4)},
        wise_ft_grid=[{"all": 0.5}],
        group_classifier=lambda k: "all",
        slice_evaluator_fn=evaluator,
    )
    assert rec.wise_ft_winner_alphas == {"all": 0.5}, rec.wise_ft_winner_alphas


# ---------------------------------------------------------------------------
# D12: verify_serving_parity passes an empty probe and never compares ranks 2..5
# (the report field is max_top5_logprob_err). Public API only; no recipe calls it.
# ---------------------------------------------------------------------------


def test_d12_parity_rejects_empty_probe():
    from myron.contracts.parity import ParityProbe, verify_serving_parity

    e = ParityProbe(np.zeros((0,), np.float32), np.zeros((0, 5), np.int64), np.zeros((0, 5), np.float32))
    assert not verify_serving_parity(e, e).passed


def test_d12_parity_checks_top5_logprobs_beyond_top1():
    from myron.contracts.parity import ParityProbe, verify_serving_parity

    ids = np.tile(np.arange(5, dtype=np.int64), (8, 1))
    lp_t = np.tile(np.array([-0.1, -3.0, -4.0, -5.0, -6.0], np.float32), (8, 1))
    lp_s = lp_t.copy()
    lp_s[:, 1:] += 2.5  # serving tail mass badly off (e.g. temperature or softcap mismatch)
    st = np.zeros((8, 4), np.float32)
    rep = verify_serving_parity(ParityProbe(st, ids, lp_t), ParityProbe(st, ids, lp_s))
    assert not rep.passed, rep


# ---------------------------------------------------------------------------
# coverage: correct
# ---------------------------------------------------------------------------


def test_coverage_gate_lower_is_better_direction():
    gate = ValDeltaGate(higher_is_better=False)
    gate.evaluate(SliceScores(0, 2.0, {"a": SliceMetric(2.0, 200)}))
    d = gate.evaluate(SliceScores(1, 1.5, {"a": SliceMetric(1.5, 200)}))
    assert d.promote_best and not d.breaches and d.slice_deltas["a"] == pytest.approx(0.5)
    d = gate.evaluate(SliceScores(2, 1.4, {"a": SliceMetric(2.1, 200)}))
    assert d.breaches and not d.promote_best


def test_coverage_eval_batches_right_padded_labels_from_template():
    from myron.data import build_eval_slices

    tok = _qwen3_tok()
    rows = [
        {"prompt": "hi", "response": "hello there friend", "slice": "s"},
        {"prompt": "a much longer prompt " * 5, "response": "ok", "slice": "s"},
    ]
    b = build_eval_slices(tok, rows, batch_size=2)["s"][0]
    pad = tok.pad_token_id
    for r in range(2):
        row = b.input_ids[r].tolist()
        if pad in row:
            first = row.index(pad)
            assert all(t == pad for t in row[first:])  # right padding only
            assert all(x == -100 for x in b.labels[r, first:].tolist())
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    assert any(x == im_end for x in b.labels.flatten().tolist())  # turn terminator is trained
