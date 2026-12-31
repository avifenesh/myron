"""Audit 2026-12-29, group `exl3`: the EXL3 stream helpers and the 1214 pipeline scripts.

ExLlamaV3 needs CUDA, so a stand-in package takes its place. Its tokenizer wraps a real `tokenizers` model and keeps
the rule of exllamav3 1.7.4 (exllamav3/tokenizer/tokenizer.py): `encode` writes special tokens out as plain text
unless `encode_special_tokens=True`, while added tokens that are not flagged special always match.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import sys
import types
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

SOURCES = ("c4", "code", "multilingual", "technical", "wiki", "tiny")
SPECIAL = ("<|endoftext|>", "<|im_start|>", "<|im_end|>")
TAGS = ("<think>", "</think>", "<tool_call>", "</tool_call>")


def chatml_backend():
    """Byte-level BPE that merges a pair of newlines, as Qwen's does, with the ChatML markers flagged special."""
    pytest.importorskip("tokenizers")
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers

    vocab = {ch: i for i, ch in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocab["ĊĊ"] = len(vocab)
    hf = Tokenizer(models.BPE(vocab=vocab, merges=[("Ċ", "Ċ")]))
    hf.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    hf.add_special_tokens(list(SPECIAL))
    hf.add_tokens([AddedToken(tag, special=False) for tag in TAGS])
    return hf


class StandInTokenizer:
    def __init__(self, hf):
        self.tokenizer = hf

    def encode(self, text, add_bos=False, add_eos=False, encode_special_tokens=False):
        self.tokenizer.encode_special_tokens = not encode_special_tokens
        return torch.tensor([self.tokenizer.encode(text, add_special_tokens=False).ids], dtype=torch.long)


def _config(directory):
    return SimpleNamespace(directory=directory, eos_token_id=chatml_backend().token_to_id("<|im_end|>"),
                           stc=SimpleNamespace(begin_deferred_load=lambda: None, end_deferred_load=lambda: None,
                                               close=lambda: None))


def _tokenizer(cfg):
    from tokenizers import Tokenizer

    return StandInTokenizer(Tokenizer.from_file(os.path.join(cfg.directory, "tokenizer.json")))


@pytest.fixture
def exl3(monkeypatch, tmp_path):
    """Install the stand-in package. Each bundled text source yields rows filled with its index in SOURCES."""
    names = ("exllamav3", "exllamav3.conversion", "exllamav3.conversion.calibration_data", "exllamav3.modules",
             "exllamav3.modules.quant", "exllamav3.modules.quant.exl3")
    mods = {name: types.ModuleType(name) for name in names}
    for name, mod in mods.items():
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, name, mod)
        parent, _, leaf = name.rpartition(".")
        if parent:
            setattr(mods[parent], leaf, mod)
    package = mods["exllamav3"]
    package.Config = SimpleNamespace(from_directory=_config)
    package.Tokenizer = SimpleNamespace(from_config=_tokenizer)
    package.Model = None

    def rows_of(text, rows, columns, tokenizer):
        return [torch.full((1, columns), int(text), dtype=torch.long) for _ in range(rows)]

    home = tmp_path / "exllamav3"
    (home / "standard_cal_data").mkdir(parents=True)
    for i, name in enumerate(SOURCES):
        (home / "standard_cal_data" / f"{name}.utf8").write_text(str(i))
    cal = mods["exllamav3.conversion.calibration_data"]
    cal.__file__ = str(home / "calibration_data.py")
    cal.shuffle_lines = cal.split_raw = cal.split_wiki = cal.split_tiny = rows_of
    return package


def conversation(i, domain="prose"):
    return {"domain": domain, "messages": [
        {"role": "user", "content": f"question {i} " + "q" * 60},
        {"role": "assistant", "content": f"answer {i} " + "a" * 80},
    ]}


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return str(path)


@pytest.fixture
def corpus(exl3, tmp_path):
    """Arguments for 4 text rows and 4 chat rows of 64 tokens, with the files they need."""
    (tmp_path / "tok").mkdir()
    chatml_backend().save(str(tmp_path / "tok" / "tokenizer.json"))
    return dict(
        tok_dir=str(tmp_path / "tok"),
        eval_jsonl=write_jsonl(tmp_path / "eval.jsonl", [conversation(i) for i in range(2)]),
        cal_chat_jsonl=write_jsonl(tmp_path / "chat.jsonl", [conversation(100 + i) for i in range(6)]),
        out_cache_pt=str(tmp_path / "work" / "cal_eval.pt"),
        cal_text_rows=4, cal_chat_rows=4, cal_cols=64,
    )


# ---------------------------------------------------------------------------
# Q4-1: the generic ChatML path and the decision-token probe wrote control tokens as text.
# Reference: the ids of the rendered template, tokenized in one piece with special tokens on.
# ---------------------------------------------------------------------------


def test_generic_chatml_matches_the_rendered_template():
    from myron.quant.exl3_stream import render_chat_record

    hf = chatml_backend()
    messages = [
        {"role": "user", "content": "\nhi"},  # the template's newline and this one are a single token
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "and\n\nnow?"},
        {"role": "assistant", "content": "<think>\nhm\n</think>\n\nfine"},
    ]
    ids, mask = render_chat_record({"system": "Be brief.", "messages": messages}, None, StandInTokenizer(hf))

    turns = [{"role": "system", "content": "Be brief."}, *messages]
    rendered = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in turns)
    hf.encode_special_tokens = False
    assert ids == hf.encode(rendered, add_special_tokens=False).ids

    scored = [ids[pos + 1] for pos, on in enumerate(mask) if on]
    replies = "".join(f"{m['content']}<|im_end|>\n" for m in messages if m["role"] == "assistant")
    assert scored == hf.encode(replies, add_special_tokens=False).ids


def test_a_reply_is_tokenized_apart_from_its_header():
    """The model writes its reply after "<|im_start|>assistant\n", so a leading newline is its own first token."""
    from myron.quant.exl3_stream import render_chat_record

    hf = chatml_backend()
    ids, mask = render_chat_record({"messages": [{"role": "assistant", "content": "\nok"}]}, None, StandInTokenizer(hf))
    hf.encode_special_tokens = False
    header, reply = (hf.encode(t, add_special_tokens=False).ids for t in ("<|im_start|>assistant\n", "\nok<|im_end|>\n"))
    assert ids == header + reply
    assert mask == [0] * (len(header) - 1) + [1] * len(reply)


def test_marker_text_inside_a_message_stays_text():
    from myron.quant.exl3_stream import render_chat_record

    hf = chatml_backend()
    record = {"messages": [{"role": "user", "content": "what does <|im_end|> do?"},
                           {"role": "assistant", "content": "<|im_end|> closes a turn after <|im_start|>."}]}
    ids, _ = render_chat_record(record, None, StandInTokenizer(hf))
    assert ids.count(hf.token_to_id("<|im_start|>")) == ids.count(hf.token_to_id("<|im_end|>")) == 2


def test_generic_chatml_renders_text_turns_only():
    from myron.quant.exl3_stream import render_chat_record

    hf = chatml_backend()
    tok = StandInTokenizer(hf)
    user = {"role": "user", "content": "go"}
    empty, _ = render_chat_record({"messages": [user, {"role": "assistant", "content": ""}]}, None, tok)
    null, _ = render_chat_record({"messages": [user, {"role": "assistant", "content": None}]}, None, tok)
    assert null == empty
    for turn in ({"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "f"}}]},
                 {"role": "assistant", "content": "4", "reasoning_content": "2 + 2"},
                 {"role": "user", "content": [{"type": "text", "text": "go"}]}):
        with pytest.raises(ValueError, match="encoding_qwen4.py"):
            render_chat_record({"messages": [user, turn]}, None, tok)


def test_panel_chat_rows_and_decision_ids_carry_control_tokens(corpus):
    from myron.quant.exl3_stream import build_disjoint_cal_and_chat_eval

    payload = build_disjoint_cal_and_chat_eval(**corpus)
    ids = {t: chatml_backend().token_to_id(t) for t in SPECIAL + TAGS}
    assert [int((s == ids["<|im_start|>"]).sum()) for s in payload["eval_seqs"]] == [2, 2]
    assert [int((s == ids["<|im_end|>"]).sum()) for s in payload["eval_seqs"]] == [2, 2]
    chat_rows = payload["cal_ids"][corpus["cal_text_rows"]:]
    assert int((chat_rows == ids["<|im_start|>"]).sum()) > 0
    assert payload["decision_token_ids"] == sorted(v for t, v in ids.items() if t != "<|im_start|>")


# ---------------------------------------------------------------------------
# Q4-2, L4-4, Q4-5: the calibration/evaluation cache ignored its inputs, and a missing or short chat file silently
# shrank the calibration set.
# ---------------------------------------------------------------------------


def test_unchanged_inputs_reuse_the_cached_rows(corpus, tmp_path, monkeypatch):
    from myron.quant import exl3_stream

    first = exl3_stream.build_disjoint_cal_and_chat_eval(**corpus)
    monkeypatch.setattr(exl3_stream, "render_chat_record", None)  # a cache hit renders nothing
    moved = tmp_path / "moved.jsonl"
    os.replace(corpus["cal_chat_jsonl"], moved)
    again = exl3_stream.build_disjoint_cal_and_chat_eval(**{**corpus, "cal_chat_jsonl": str(moved)})
    assert torch.equal(first["cal_ids"], again["cal_ids"])
    assert again["inputs"]["cal_chat_jsonl"] == hashlib.sha256(moved.read_bytes()).hexdigest()


@pytest.mark.parametrize("changed", ["eval_jsonl", "cal_chat_jsonl", "no chat file", "tokenizer", "text_sources",
                                     "cal_text_rows", "cal_chat_rows", "cal_cols", "eval_per_domain", "eval_max_len"])
def test_cached_rows_are_refused_when_an_input_changed(corpus, tmp_path, changed):
    from myron.quant.exl3_stream import build_disjoint_cal_and_chat_eval

    build_disjoint_cal_and_chat_eval(**corpus)
    rerun = dict(corpus)
    if changed in ("eval_jsonl", "cal_chat_jsonl"):
        rerun[changed] = write_jsonl(tmp_path / "other.jsonl", [conversation(50 + i) for i in range(6)])
    elif changed == "no chat file":
        rerun["cal_chat_jsonl"] = None
    elif changed == "tokenizer":
        hf = chatml_backend()
        hf.add_tokens(["zz"])
        hf.save(os.path.join(corpus["tok_dir"], "tokenizer.json"))
    elif changed == "text_sources":
        (tmp_path / "exllamav3" / "standard_cal_data" / "wiki.utf8").write_text("9")
    else:
        rerun[changed] = {"cal_text_rows": 5, "cal_chat_rows": 3, "cal_cols": 32, "eval_per_domain": 1,
                          "eval_max_len": 128}[changed]
    with pytest.raises(ValueError, match="inputs changed") as refused:
        build_disjoint_cal_and_chat_eval(**rerun)
    assert (changed if changed != "no chat file" else "cal_chat_jsonl") in str(refused.value)


def test_a_generic_chatml_cache_without_an_input_record_is_refused(corpus):
    from myron.quant.exl3_stream import build_disjoint_cal_and_chat_eval

    os.makedirs(os.path.dirname(corpus["out_cache_pt"]))
    torch.save({"cal_ids": torch.zeros(8, 64, dtype=torch.long)}, corpus["out_cache_pt"])
    with pytest.raises(ValueError, match="Cannot verify"):
        build_disjoint_cal_and_chat_eval(**corpus)


def test_an_interrupted_save_does_not_block_the_next_run(corpus, monkeypatch):
    from myron.quant.exl3_stream import build_disjoint_cal_and_chat_eval

    def cut(payload, path):
        Path(path).write_bytes(b"PK\x03\x04 half a file")
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", cut)
        with pytest.raises(OSError, match="No space"):
            build_disjoint_cal_and_chat_eval(**corpus)
    assert build_disjoint_cal_and_chat_eval(**corpus)["cal_ids"].shape == (8, 64)


@pytest.mark.parametrize("keep", [0, 1000])
def test_a_cache_that_an_older_version_left_cut_short_is_built_again(corpus, keep):
    """Older versions wrote it in place, so a stop or a full disk could leave its first part."""
    from myron.quant.exl3_stream import build_disjoint_cal_and_chat_eval

    whole = build_disjoint_cal_and_chat_eval(**corpus)
    os.truncate(corpus["out_cache_pt"], keep)
    again = build_disjoint_cal_and_chat_eval(**corpus)
    assert torch.equal(again["cal_ids"], whole["cal_ids"]) and again["inputs"] == whole["inputs"]
    assert torch.load(corpus["out_cache_pt"])["decision_token_ids"] == whole["decision_token_ids"]


@pytest.mark.parametrize("path", ["chat_cal.jsnol", ""])
def test_a_chat_calibration_path_that_does_not_exist_is_an_error(corpus, path):
    from myron.quant.exl3_stream import build_disjoint_cal_and_chat_eval

    with pytest.raises(FileNotFoundError, match="chat calibration"):
        build_disjoint_cal_and_chat_eval(**{**corpus, "cal_chat_jsonl": path})
    assert not os.path.exists(corpus["out_cache_pt"])


def test_a_short_chat_file_is_an_error(corpus, tmp_path):
    from myron.quant.exl3_stream import build_disjoint_cal_and_chat_eval

    short = write_jsonl(tmp_path / "short.jsonl", [conversation(i) for i in (100, 101)])  # one row each
    with pytest.raises(ValueError, match="4 text rows and 4 chat rows of 64 tokens, found 4 and 2"):
        build_disjoint_cal_and_chat_eval(**{**corpus, "cal_chat_jsonl": short})
    assert not os.path.exists(corpus["out_cache_pt"])


def test_calibration_without_a_chat_file_says_so(corpus, capsys):
    from myron.quant.exl3_stream import build_disjoint_cal_and_chat_eval

    payload = build_disjoint_cal_and_chat_eval(**{**corpus, "cal_chat_jsonl": None})
    assert payload["cal_ids"].shape == (4, 64)
    assert "4 text rows and 0 chat rows" in capsys.readouterr().out


class LanguageModelStandIn:
    """One block over a fixed embedding, enough for the BF16 reference and the sensitivity probe to run on CPU."""

    loads = 0

    @classmethod
    def from_config(cls, cfg):
        return cls()

    def __init__(self):
        self.table = torch.randn(300, 300, generator=torch.Generator().manual_seed(0))
        mlp = SimpleNamespace(forward=lambda x, params, out_dtype=None: x)
        self.modules = [SimpleNamespace(key="model.language_model.layers.0", modules=[mlp])]

    def load(self, **kwargs):
        type(self).loads += 1

    def unload(self):
        pass

    def forward(self, ids, params):
        return self.modules[0].modules[-1].forward(self.table[ids[0]], params)[None]


def test_bf16_reference_and_sensitivity_are_refused_for_other_inputs(exl3, tmp_path, monkeypatch):
    from myron.quant.qwen4_4090_proof import compute_bf16_chat_eval_ref_and_alpha

    exl3.Model = LanguageModelStandIn
    monkeypatch.setattr(LanguageModelStandIn, "loads", 0)
    (tmp_path / "bf16").mkdir()
    (tmp_path / "bf16" / "config.json").write_text("{}")
    cal = torch.arange(6 * 32).reshape(6, 32)
    seqs, masks = [torch.arange(40), torch.arange(50)], [torch.ones(39, dtype=torch.uint8), torch.ones(49, dtype=torch.uint8)]
    ref, alpha = str(tmp_path / "ref.pt"), str(tmp_path / "alpha.json")

    def run(cal=cal, seqs=seqs, masks=masks, **kwargs):
        return compute_bf16_chat_eval_ref_and_alpha(str(tmp_path / "bf16"), cal, seqs, masks, ref, alpha, **kwargs)

    measured = run()
    assert run() == measured and LanguageModelStandIn.loads == 1

    for changed in (dict(cal=cal + 1), dict(sigma=0.2)):
        with pytest.raises(ValueError, match="inputs changed .*alpha.json"):
            run(**changed)
    for changed in (dict(seqs=[seqs[0], seqs[1] + 1]), dict(masks=[masks[0], masks[1] * 0])):
        with pytest.raises(ValueError, match="inputs changed .*ref.pt"):
            run(**changed)
    (tmp_path / "bf16" / "config.json").write_text('{"other": true}')
    with pytest.raises(ValueError, match="inputs changed"):
        run()

    # Written before inputs were recorded.
    Path(alpha).write_text(json.dumps({"sigma": 0.1, "tokens": 192, "alpha": {"0": 0.123}}))
    (tmp_path / "bf16" / "config.json").write_text("{}")
    with pytest.warns(UserWarning, match="alpha.json has no record"):
        assert run() == {0: 0.123}


def test_proof_script_requires_chat_calibration_and_reports_its_inputs(corpus, tmp_path, monkeypatch):
    from myron.quant import gpu_lease, qwen4_4090_proof

    monkeypatch.setattr(gpu_lease, "lease_gpu", lambda gpu: contextlib.nullcontext("GPU-stand-in"))
    monkeypatch.setattr(qwen4_4090_proof, "compute_bf16_chat_eval_ref_and_alpha", lambda *a: {0: 1.0})
    monkeypatch.setattr(qwen4_4090_proof, "build_drinkme_qwen4_4090", lambda **kwargs: {})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.delenv("DRINKME_QWEN4_CAL_JSONL", raising=False)
    os.rename(corpus["tok_dir"], tmp_path / "turboderp_4.17bpw")
    argv = ["--bf16", str(tmp_path / "bf16"), "--comp-dir", str(tmp_path), "--work-dir", str(tmp_path / "work"),
            "--eval-jsonl", corpus["eval_jsonl"], "--out-ckpt", str(tmp_path / "out"), "--gpus", "0"]
    with pytest.raises(SystemExit):
        qwen4_4090_proof.main(argv)

    chat = tmp_path / "long.jsonl"
    write_jsonl(chat, [{"messages": [{"role": "user", "content": f"{i} " + "q" * 2100}]} for i in range(72)])
    assert qwen4_4090_proof.main([*argv, "--cal-chat-jsonl", str(chat)]) == 0
    inputs = json.loads((tmp_path / "work" / "qwen4_fidelity.json").read_text())["inputs"]
    assert inputs["calibration_shape"] == [144, 2048]
    assert inputs["cal_chat_jsonl"] == {"path": str(chat), "sha256": hashlib.sha256(chat.read_bytes()).hexdigest()}
    assert inputs["eval_jsonl"]["path"] == corpus["eval_jsonl"]


# ---------------------------------------------------------------------------
# Q4-6: the layer probe cut its source-ordered rows by position, so it was tested on wiki and tiny text only, and its
# prior sample was the first row.
# ---------------------------------------------------------------------------


class CudaOnCpu(torch.overrides.TorchFunctionMode):
    """Send tensors that ask for a CUDA device to the CPU, so code written for one GPU runs here."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        def cpu(a):
            return torch.device("cpu") if isinstance(a, torch.device) and a.type == "cuda" else a

        return func(*map(cpu, args), **{k: cpu(v) for k, v in (kwargs or {}).items()})


@pytest.fixture
def probe(exl3, tmp_path, monkeypatch):
    """Run the real probe on one stand-in MoE layer whose input at each token is the one-hot text source of its row.

    Returns the probe's result, the sources of the rows captured for the fit and for the test, and the prior samples.
    """
    from myron.quant import exl3_stream, sauce_encoder

    captured, priors = [], []

    def linear(n_in, n_out, seed):
        weight = torch.randn(n_in, n_out, generator=torch.Generator().manual_seed(seed))
        return SimpleNamespace(in_features=n_in, out_features=n_out,
                               inner=SimpleNamespace(get_weight_tensor=lambda: weight))

    class Block:
        key, caps = "model.language_model.layers.12", {}
        modules = [SimpleNamespace(
            forward=None, router_pre_norm=None, routing_cfg=None, num_experts=1,
            gates=[linear(6, 4, 1)], ups=[linear(6, 4, 2)], downs=[linear(4, 6, 3)],
            routing_fn=lambda n, cfg, x, params: (torch.zeros(n, 1, dtype=torch.long), torch.ones(n, 1)),
        )]

        def load(self, device):
            captured.append([])

        def unload(self):
            pass

        def prepare_for_device(self, x, params):
            return x

        def forward(self, ids, params):
            captured[-1].append(SOURCES[int(ids[0, 0])])
            return self.modules[-1].forward(torch.nn.functional.one_hot(ids, 6).float(), params)

    class Packed:
        def __init__(self, cfg, n_in, n_out, suh, svh, trellis, mul1, out_dtype, key):
            self.weight = trellis

        def forward(self, x, params):
            return x.float() @ self.weight

    def encode(w1, w3, w2, x, gate, token_weights, prior, *args, k_gu, k_d, **kwargs):
        priors.append(prior)
        return {name: {"suh": torch.ones(1), "svh": torch.ones(1), "trellis": w.t() * (1 + 2.0 ** -k)}
                for name, w, k in (("w1", w1, k_gu), ("w3", w3, k_gu), ("w2", w2, k_d))}

    exl3.Model = SimpleNamespace(from_config=lambda cfg: SimpleNamespace(modules=[Block()],
                                                                         prepare_inputs=lambda ids, params: None))
    sys.modules["exllamav3.modules.quant.exl3"].LinearEXL3 = Packed
    monkeypatch.setattr(sauce_encoder, "encode_swiglu_expert_sauce", encode)

    def run(cal_ids):
        with CudaOnCpu():
            result = exl3_stream.probe_exl3_layer_2d_eps("bf16", cal_ids, layer_id=12, work_dir=str(tmp_path / "probe"))
        return result, captured[0], captured[1], priors
    return run


def test_layer_probe_is_tested_on_the_sources_it_was_fitted_on(probe):
    from myron.quant.exl3_stream import get_clean_exl3_text_rows

    cal_ids = torch.cat(get_clean_exl3_text_rows(None, 36, columns=1024))  # as cli.cmd_probe_2d calls it
    result, fit, held_out, priors = probe(cal_ids)
    assert (len(fit), len(held_out)) == (24, 12)
    for source, rows in Counter(fit + held_out).items():
        assert source in fit and (source in held_out or rows < 3)

    # The prior stands for the whole layer input, so it is drawn from every fitted row, not from the first one.
    assert {SOURCES[i] for i in priors[0].argmax(dim=1).tolist()} == set(fit) and len(priors[0]) == 1024

    rows = result["rows"]
    assert [SOURCES[int(cal_ids[r, 0])] for r in rows["fit"]] == fit
    assert [SOURCES[int(cal_ids[r, 0])] for r in rows["held_out"]] == held_out
    assert result["eps_2d"]["3.0/3.0"] > result["eps_2d"]["4.0/4.0"] > result["eps_2d"]["5.0/5.0"] > 0


@pytest.mark.parametrize("n_rows", [9, 11, 12, 13, 35, 36, 100, 144])
def test_probe_rows_cover_every_block_of_three(n_rows):
    from myron.quant.exl3_stream import split_probe_rows

    fit, held_out = split_probe_rows(n_rows)
    used = sorted(fit + held_out)
    assert len(used) == len(set(used)) == min(36, n_rows)
    assert used[0] == 0 and used[-1] >= n_rows - n_rows / len(used) - 1  # spread over the whole set
    assert len(fit) == max(8, 2 * len(used) // 3) and held_out
    kept = [row in fit for row in used]
    assert all(any(kept[i:i + 2]) for i in range(len(kept) - 1))
    if n_rows >= 12:
        assert all(not all(kept[i:i + 3]) for i in range(len(kept) - 2))


def test_probe_refuses_too_few_rows_before_loading_the_model(probe):
    with pytest.raises(ValueError, match="at least 9 calibration rows, got 8"):
        probe(torch.zeros(8, 1024, dtype=torch.long))


# ---------------------------------------------------------------------------
# Q4-3: the drafter step kept its first copy of the Hessian captures forever and accepted a missing --hcap directory.
# ---------------------------------------------------------------------------

RANK0, RANK1 = "mtp.0.ffn.down_proj.rank0.pt", "mtp.0.ffn.down_proj.rank1.pt"


def capture(folder, name, value):
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"H": torch.full((2, 2), float(value)), "rows": 10}, folder / "partial")
    os.replace(folder / "partial", folder / name)  # a new file under the same name, as an atomic writer leaves it


def hessians(folder):
    return {p.name: torch.load(p)["H"][0, 0].item() for p in Path(folder).glob("*.pt")}


def test_complete_captures_follow_the_capture_directory(tmp_path):
    from myron.quant.encode_drafter_1214 import ensure_full_hcap

    src, out = tmp_path / "hcap", tmp_path / "drafter" / "hcap_complete"
    capture(src, RANK1, 1)
    capture(src, "old.rank1.pt", 7)
    assert ensure_full_hcap(str(src), str(out)) == str(out)
    assert hessians(out) == {RANK0: 1, RANK1: 1, "old.rank0.pt": 7, "old.rank1.pt": 7}

    capture(src, RANK0, 5)  # the real capture arrives
    capture(src, RANK1, 9)  # and the other one is taken again
    for path in src.glob("old.*"):
        path.unlink()
    ensure_full_hcap(str(src), str(out))
    assert hessians(out) == hessians(src) == {RANK0: 5, RANK1: 9}


@pytest.mark.parametrize("present, missing", [(RANK1, RANK0), (RANK0, RANK1)])
def test_a_mirrored_rank_is_reported(tmp_path, capsys, present, missing):
    from myron.quant.encode_drafter_1214 import ensure_full_hcap

    src, out = tmp_path / "hcap", tmp_path / "hcap_complete"
    capture(src, present, 3)
    ensure_full_hcap(str(src), str(out))
    assert hessians(out) == {present: 3, missing: 3}
    assert missing in capsys.readouterr().out
    assert json.loads((out / "mirrored.json").read_text()) == {missing: present}

    capture(src, missing, 4)
    ensure_full_hcap(str(src), str(out))
    assert json.loads((out / "mirrored.json").read_text()) == {} and capsys.readouterr().out == ""


def test_captures_are_required(tmp_path):
    from myron.quant.encode_drafter_1214 import ensure_full_hcap

    with pytest.raises(FileNotFoundError, match="missing"):
        ensure_full_hcap(str(tmp_path / "missing"), str(tmp_path / "out"))
    capture(tmp_path, RANK1, 1)
    with pytest.raises(ValueError, match="itself"):
        ensure_full_hcap(str(tmp_path), str(tmp_path))
    assert hessians(tmp_path) == {RANK1: 1}


def test_captures_on_another_filesystem_are_copied(tmp_path, monkeypatch):
    from myron.quant.encode_drafter_1214 import ensure_full_hcap

    def link(src, dst, **kwargs):
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(os, "link", link)
    capture(tmp_path / "hcap", RANK0, 1)
    capture(tmp_path / "hcap", RANK1, 2)
    ensure_full_hcap(str(tmp_path / "hcap"), str(tmp_path / "out"))
    assert hessians(tmp_path / "out") == {RANK0: 1, RANK1: 2}


@pytest.fixture
def drafter(tmp_path, monkeypatch):
    """The real drafter step around two stand-in encoder scripts that write down the rank0 Hessian they were given."""
    from myron.quant import encode_drafter_1214, gpu_lease

    (tmp_path / "scripts").mkdir()
    for name in ("p4_drafter.py", "p4_drafter_experts.py"):
        (tmp_path / "scripts" / name).write_text(
            "import os, sys, torch\n"
            "from pathlib import Path\n"
            "if os.environ.get('FAIL_IN') == Path(__file__).name: raise RuntimeError('stopped')\n"
            f"H = torch.load(Path(sys.argv[2], {RANK0!r}))['H']\n"
            "Path(sys.argv[3]).write_text(str(H[0, 0].item()))\n")
    monkeypatch.setattr(gpu_lease, "lease_gpu", lambda gpu: contextlib.nullcontext("GPU-stand-in"))
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    def run(fail_in="", ckpt="ckpt"):
        monkeypatch.setenv("FAIL_IN", fail_in)
        encode_drafter_1214.main(["--hcap", str(tmp_path / "hcap"), "--scripts", str(tmp_path / "scripts"),
                                  "--ckpt", str(tmp_path / ckpt), "--out-dir", str(tmp_path / "out")])
        return [(tmp_path / "out" / f"mtp_{part}.safetensors").read_text() for part in ("dense_k5", "experts_k3")]
    return run


def test_a_drafter_step_stopped_early_uses_the_captures_of_the_rerun(drafter, tmp_path):
    capture(tmp_path / "hcap", RANK1, 1)
    with pytest.raises(RuntimeError, match="stopped"):
        drafter(fail_in="p4_drafter.py")
    capture(tmp_path / "hcap", RANK0, 5)
    assert drafter() == ["5.0", "5.0"]


def test_finished_drafter_weights_are_tied_to_their_captures(drafter, tmp_path):
    capture(tmp_path / "hcap", RANK1, 1)
    with pytest.raises(RuntimeError, match="stopped"):
        drafter(fail_in="p4_drafter_experts.py")
    assert drafter() == ["1.0", "1.0"]  # same captures: the dense part is kept, the experts are encoded
    assert drafter(fail_in="p4_drafter.py") == ["1.0", "1.0"]  # nothing left to encode

    capture(tmp_path / "hcap", RANK0, 5)
    for _ in range(2):
        with pytest.raises(ValueError, match="mtp_dense_k5.safetensors .* fresh --out-dir"):
            drafter()


def test_finished_drafter_weights_are_tied_to_their_checkpoint(drafter, tmp_path, capsys):
    for name, weights in (("ckpt", b"one"), ("other", b"two")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "model.safetensors").write_bytes(weights)
    capture(tmp_path / "hcap", RANK1, 1)
    assert drafter() == drafter(fail_in="p4_drafter.py") == ["1.0", "1.0"]
    with pytest.raises(ValueError, match="mtp_dense_k5.safetensors was not encoded from the checkpoint .*other"):
        drafter(ckpt="other")

    # A record from before the checkpoint was in it still counts for the captures.
    record = tmp_path / "out" / "hcap_sha256.json"
    record.write_text(json.dumps({k: v for k, v in json.loads(record.read_text()).items() if k != "checkpoint"}))
    capsys.readouterr()
    assert drafter(fail_in="p4_drafter.py") == ["1.0", "1.0"]
    assert "WARNING" in capsys.readouterr().out
    capture(tmp_path / "hcap", RANK0, 5)
    with pytest.raises(ValueError, match="captures now in"):
        drafter()


# ---------------------------------------------------------------------------
# Q4-7: the live gauntlet crashed on a malformed tool call and saved its results only after the last task.
# ---------------------------------------------------------------------------

GOOD_CALLS = ('{"host": "node-0"}', '{"host": "node-1"}', '{"ckpt_name": "x"}')


@pytest.fixture
def gauntlet(tmp_path, monkeypatch):
    """The real gauntlet around a scripted model. `before(n)` runs ahead of generation n, counted from 1."""
    from myron.quant import live_gauntlet_1214

    out, calls = tmp_path / "results" / "live_gauntlet_results.json", []

    def install(arguments=GOOD_CALLS, text="ok", before=lambda n: None):
        def generate_chat(messages, tools=None, thinking_mode="chat", max_new_tokens=384):
            calls.append(messages)
            before(len(calls))
            message = {"role": "assistant", "content": text}
            if tools and messages[-1]["role"] == "user":
                names = ("get_gpu_telemetry", "get_gpu_telemetry", "query_checkpoint_manifest")
                message = {"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function", "id": f"c{i}", "function": {"name": name, "arguments": args}}
                    for i, (name, args) in enumerate(zip(names, arguments, strict=True))]}
            elif tools:
                message["content"] = "node-0 runs at 30.8 C and the checkpoint has a mean KLD of 0.01462"
            return {"prompt_tokens": 10, "generated_tokens": 5, "hit_eos": True, "prefill_s": 0.1, "decode_tok_s": None,
                    "raw_completion": message["content"], "parsed_message": message}

        monkeypatch.setattr(live_gauntlet_1214, "build_pp4_exl3_engine", lambda *args, **kwargs: generate_chat)

    def run(**script):
        install(**script)
        return live_gauntlet_1214.run_gauntlet("ckpt", "ref", "scripts", str(out))

    return SimpleNamespace(install=install, run=run, calls=calls, out=out)


def test_a_correct_tool_turn_still_passes(gauntlet):
    summary = gauntlet.run()
    task = summary["tasks"]["task3_parallel_tools"]
    assert task["passed"] and task["num_parallel_calls"] == 3 and len(gauntlet.calls) == 8
    answers = [m for m in gauntlet.calls[3] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in answers] == ["c0", "c1", "c2"]
    assert json.loads(answers[0]["content"])["host"] == "node-0"
    assert (summary["passed_count"], summary["total_tasks"]) == (1, 7)


@pytest.mark.parametrize("arguments", ['{"host": node-0}', '{"host": "node-0"', '"node-0"', '{"host": 0}', "null"])
def test_a_malformed_tool_call_fails_its_task_and_the_rest_run(gauntlet, arguments):
    summary = gauntlet.run(arguments=(arguments, *GOOD_CALLS[1:]))
    task = summary["tasks"]["task3_parallel_tools"]
    assert task["passed"] is False and len(task["malformed_calls"]) == 1 and "error" not in task
    assert len(summary["tasks"]) == summary["total_tasks"] == 7
    assert len(gauntlet.calls) == 7  # the second tool turn is skipped
    assert json.loads(gauntlet.out.read_text(encoding="utf-8")) == summary


def test_an_exception_in_one_task_is_recorded_and_the_rest_run(gauntlet, capsys):
    def before(n):
        if n == 6:
            raise RuntimeError("CUDA error")

    summary = gauntlet.run(before=before)
    assert summary["tasks"]["task5_cuda_debug"] == {"passed": False, "error": "RuntimeError: CUDA error"}
    assert len(summary["tasks"]) == 7 and len(gauntlet.calls) == 8
    assert "Traceback" in capsys.readouterr().err


def test_results_are_on_disk_after_every_task(gauntlet):
    def before(n):
        if n == 5:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        gauntlet.run(before=before)
    saved = json.loads(gauntlet.out.read_text(encoding="utf-8"))
    assert list(saved["tasks"]) == ["task1_math_thinking", "task2_code_exec", "task3_parallel_tools"]
    assert saved["total_tasks"] == 7


@pytest.mark.parametrize("text", ["", "raise SystemExit(3)", '{"architecture": "\\ud83d"}'])
def test_hostile_model_text_only_fails_its_tasks(gauntlet, text):
    summary = gauntlet.run(text=text)
    assert len(summary["tasks"]) == 7 and not any("error" in t for t in summary["tasks"].values())
    assert summary["passed_count"] == 1  # the tool task, whose turns are scripted
    assert json.loads(gauntlet.out.read_text(encoding="utf-8")) == summary


@pytest.mark.parametrize("arguments, crash_at, status", [(GOOD_CALLS, None, 0), (("{", *GOOD_CALLS[1:]), None, 0),
                                                         (GOOD_CALLS, 1, 1)])
def test_only_a_crashed_task_changes_the_exit_status(gauntlet, monkeypatch, arguments, crash_at, status):
    from myron.quant import gpu_lease, live_gauntlet_1214

    def before(n):
        if n == crash_at:
            raise RuntimeError("CUDA error")

    gauntlet.install(arguments=arguments, before=before)
    monkeypatch.setattr(gpu_lease, "lease_gpu", lambda gpu: contextlib.nullcontext("GPU-stand-in"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert live_gauntlet_1214.main(["--out", str(gauntlet.out)]) == status


# ---------------------------------------------------------------------------
# Q4-8: decode_tok_s left out the step that returned EOS and reported the prefill rate when nothing was decoded.
# ---------------------------------------------------------------------------


@pytest.fixture
def engine(exl3, monkeypatch):
    """The real engine over stand-ins for its packages and a model without layers. Only the model moves the clock:
    10 s for the prompt, which yields `first`, and 0.5 s for each decode step, which yields the next id. EOS is 2."""
    safetensors = pytest.importorskip("safetensors")
    transformers = pytest.importorskip("transformers")
    from myron.quant import live_gauntlet_1214

    class Anything:
        def __init__(self, *args, **kwargs):
            pass

    class Checkpoint(Anything):
        def get(self, name, device):
            return torch.zeros(4)

    class HeadFile(contextlib.nullcontext):
        def __init__(self, *args, **kwargs):
            super().__init__(self)

        def keys(self):
            return ["head.trellis", "head.suh", "head.svh"]

        def get_tensor(self, key):
            return torch.zeros(2, 2, 1)

    tokenizer = SimpleNamespace(eos_token_id=2, decode=lambda ids: " ".join(map(str, ids)))
    model = SimpleNamespace(get_window_topk_idxs=None, shared_attn=SimpleNamespace())
    engram = SimpleNamespace(EngramLayout=SimpleNamespace(from_args=lambda args: None),
                             NgramHashState=lambda *args: SimpleNamespace(cache=torch.zeros(1)))
    refmodel = dict.fromkeys(("DiskEngramEmbedding", "_NoTable", "_block_without_experts", "_dequant_block_fp8",
                              "_load_state"))
    refmodel.update(Checkpoint=Checkpoint, load_reference=lambda ref: (model, None, engram),
                    model_args=lambda *args: SimpleNamespace(n_layers=0))
    encoding = dict(encode_messages=lambda messages, thinking_mode: "prompt", tokenize_prompt=lambda text, tok: [5, 6, 7],
                    parse_message_from_completion_text=lambda text, thinking_mode: {"role": "assistant", "content": text})
    for name, attrs in (("dsv41q", {}), ("dsv41q.overlay", {"overlay_block": None}), ("dsv41q.refmodel", refmodel),
                        ("encoding", encoding)):
        module = types.ModuleType(name)
        module.__path__ = []
        vars(module).update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["exllamav3.modules.quant.exl3"].LinearEXL3 = Anything
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(safetensors, "safe_open", HeadFile)
    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda path: tokenizer))
    for owner, name in ((torch, "set_default_dtype"), (torch, "set_default_device"), (torch.cuda, "set_device"),
                        (torch.cuda, "synchronize")):
        monkeypatch.setattr(owner, name, lambda *args: None)

    clock = [0.0]
    monkeypatch.setattr(live_gauntlet_1214, "time", SimpleNamespace(time=lambda: 0.0, perf_counter=lambda: clock[0]))
    generate_chat = live_gauntlet_1214.build_pp4_exl3_engine("ckpt", "ref", "scripts")
    step = generate_chat.__closure__[generate_chat.__code__.co_freevars.index("forward_step")]

    def run(decoded, max_new_tokens=400, first=11):
        ids = iter([first, *decoded])

        def forward_step(input_ids, start_pos):
            clock[0] += 10.0 if len(input_ids) > 1 else 0.5
            return next(ids)

        step.cell_contents = forward_step
        return generate_chat([{"role": "user", "content": "hi"}], max_new_tokens=max_new_tokens)
    return run


@pytest.mark.parametrize("decoded, max_new_tokens, generated", [
    (range(20, 60), 20, 20),        # stopped by the limit after 19 decode steps
    ([20, 21, 22, 23, 2], 400, 5),  # EOS in the fifth
    ([2], 400, 1),                  # EOS in the first
])
def test_decode_rate_counts_every_timed_step(engine, decoded, max_new_tokens, generated):
    result = engine(decoded, max_new_tokens)
    assert result["generated_tokens"] == generated and result["hit_eos"] == (max_new_tokens == 400)
    assert result["decode_tok_s"] == 2.0


def test_no_decode_rate_without_a_decode_step(engine):
    result = engine([], max_new_tokens=1)
    assert result["generated_tokens"] == 1 and result["prefill_s"] == 10.0
    assert result["decode_tok_s"] is None


@pytest.mark.parametrize("rejection", [AssertionError("Invalid thinking format"), ValueError("Parameter format error")])
def test_text_the_official_parser_rejects_is_kept_as_a_wrong_answer(engine, monkeypatch, rejection):
    """DeepSeek's encoding/encoding.py asserts the message layout and raises ValueError inside tool calls."""
    def reject(text, thinking_mode):
        raise rejection

    monkeypatch.setattr(sys.modules["encoding"], "parse_message_from_completion_text", reject)
    result = engine([20, 21, 2])
    assert result["parse_error"] == f"{type(rejection).__name__}: {rejection}"
    assert result["raw_completion"] == "11 20 21" and result["parsed_message"]["content"] == ""


def test_an_empty_reply_reaches_the_parser_with_one_eos(engine):
    """The parser refuses text after the first EOS, so a second one would turn an empty reply into a format error."""
    result = engine([], first=2)
    assert result["hit_eos"] and result["decode_tok_s"] is None
    assert result["parsed_message"]["content"] == "2" and result["parse_error"] is None


# ---------------------------------------------------------------------------
# Q1-3: solve_1214 wrote a plan that does not fit the two-Spark door and exited 0.
# ---------------------------------------------------------------------------


@pytest.fixture
def solve(tmp_path, monkeypatch):
    """The real solve_1214 on synthetic routing statistics. Only the solver sweep, which feeds the report, is left out."""
    from myron.quant import solve_1214
    from myron.quant.allocator import default_v41_alpha, synthetic_calibration_stats
    from myron.quant.doors import MODELS

    model = MODELS["dsv41-flash-1214"]
    (tmp_path / "stats").mkdir()
    for layer, st in synthetic_calibration_stats(model, seed=1214).items():
        (tmp_path / "stats" / f"layer_{layer:02d}.json").write_text(json.dumps({
            "layer": layer, "tokens": st.tokens, "count": st.counts, "out_energy": st.out_energy, "tshare": st.tshare,
            "decision_tshare": st.decision_share}))
    (tmp_path / "alpha.json").write_text(json.dumps({"alpha": default_v41_alpha(model.num_layers)}))
    monkeypatch.setattr(solve_1214.RecursiveQuantSolver, "solve",
                        lambda self, max_rounds: SimpleNamespace(rounds=[], pareto_frontier=[]))
    files = {name: tmp_path / "out" / f"{name}.json" for name in ("plan", "ctrl", "report")}

    def run(*options):
        argv = ["--stats", str(tmp_path / "stats"), "--alpha", str(tmp_path / "alpha.json"), *options]
        for name, path in files.items():
            argv += [f"--out-{name}", str(path)]
        return solve_1214.main(argv), files
    return run


def test_a_plan_that_does_not_fit_the_door_is_not_written(solve, capsys):
    status, files = solve("--bpw", "3.2", "--decode-bpw", "3.4")
    assert status == 1
    assert not files["plan"].exists() and not files["ctrl"].exists()
    flagship = json.loads(files["report"].read_text())["flagship_2d_sauce"]
    assert flagship["feasible"] is False and "exceeds door ceiling" in flagship["prune_reasons"][0]
    err = capsys.readouterr().err
    assert flagship["prune_reasons"][0] in err and "No plan written" in err


def test_the_default_plan_fits_and_is_written(solve):
    status, files = solve()
    assert status == 0
    assert json.loads(files["plan"].read_text())["summary"]["bpw"] == pytest.approx(2.79, abs=1e-3)
    assert json.loads(files["ctrl"].read_text())["summary"]["encoder_sauce"] == "stock"
    report = json.loads(files["report"].read_text())
    assert report["flagship_2d_sauce"]["feasible"] and report["flagship_2d_sauce"]["prune_reasons"] == []


def test_a_failed_write_leaves_the_previous_plan(solve, monkeypatch):
    from myron.quant import solve_1214

    _, files = solve()
    before = files["plan"].read_bytes()
    exported = solve_1214.export_exl3_moe_plan
    monkeypatch.setattr(solve_1214, "export_exl3_moe_plan",
                        lambda *args, **kwargs: {**exported(*args, **kwargs), "layers": {"0": object()}})
    with pytest.raises(TypeError):
        solve()
    assert files["plan"].read_bytes() == before
