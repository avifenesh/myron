"""Audit 2026-12-29, group `proof`: the Qwen4 EXL3 build and its score.

ExLlamaV3 needs CUDA, so a stand-in package takes its place. The measuring, the caches and the scoring are the real code.
"""

from __future__ import annotations

import builtins
import contextlib
import io
import json
import os
import re
import shutil
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
safetensors = pytest.importorskip("safetensors")

import safetensors.torch  # noqa: E402


# ---------------------------------------------------------------------------
# A process that dies in the middle of its work
# ---------------------------------------------------------------------------


class Killed(BaseException):
    """The process ended here. Not an Exception, so the code under test cannot take it for an error."""


def _half_copy(real, src, dst):
    data = Path(src).read_bytes()
    Path(dst).write_bytes(data[: len(data) // 2])


def _half_removed(real, path, **kwargs):
    for entry in sorted(Path(path).iterdir())[::2]:
        entry.unlink()


# Operation: (module, position of the path it writes, what it leaves when it stops half way).
WRITES = {
    "open": (builtins, 0, lambda real, *args, **kwargs: real(*args, **kwargs).close()),
    "io.open": (io, 0, lambda real, *args, **kwargs: real(*args, **kwargs).close()),
    "mkdir": (os, 0, None),
    "unlink": (os, 0, None),
    "link": (os, 1, None),
    "replace": (os, 1, None),
    "copy2": (shutil, 1, _half_copy),
    "rmtree": (shutil, 0, _half_removed),
    # safetensors writes a hidden file beside its target and renames it.
    "save_file": (safetensors.torch, 1, lambda real, tensors, path: Path(path).with_name(".tmpAbC123").write_bytes(b"cut")),
    "save": (torch, 1, lambda real, value, path: Path(path).write_bytes(b"PK\x03\x04")),
}


@contextlib.contextmanager
def killed(monkeypatch, at=None, half=False):
    """Run the block like a process that dies at one of its writes to the disk, before it or half way through.

    `at` is the number of the write, or its name and target. From there on nothing reaches the disk, the cleanup of the
    code under test included. Yields the writes so far."""
    seen, state = [], SimpleNamespace(dead=False, inside=0)

    def guard(kind, module, position, leave_half):
        name = kind.rpartition(".")[2]
        real = getattr(module, name)

        def call(*args, **kwargs):
            mode = kwargs.get("mode") or (args[1] if len(args) > 1 else "r")
            if state.inside or (name == "open" and not set("wax+") & set(mode)):
                return real(*args, **kwargs)
            if state.dead:
                raise Killed(seen[-1])
            seen.append((name, os.path.basename(str(args[position]))))
            state.inside += 1
            try:
                if at in (len(seen), seen[-1]):
                    state.dead = True
                    if half:
                        leave_half(real, *args, **kwargs)
                    raise Killed(seen[-1])
                return real(*args, **kwargs)
            finally:
                state.inside -= 1

        patch.setattr(module, name, call)

    with monkeypatch.context() as patch:
        for kind, (module, position, leave_half) in WRITES.items():
            guard(kind, module, position, leave_half)
        yield seen


def stops(seen):
    """Where to stop: the first, middle and last write of each kind, before it and, where that differs, half way."""
    kinds = {}
    for at, (name, target) in enumerate(seen, 1):
        kinds.setdefault((name, re.sub(r"\d+", "#", target)), []).append(at)
    for (name, _), ats in kinds.items():
        for at in sorted({ats[0], ats[len(ats) // 2], ats[-1]}):
            yield at, False
            if WRITES[name][2] is not None:
                yield at, True


def files_in(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(Path(root).rglob("*")) if p.is_file()}


# ---------------------------------------------------------------------------
# Stand-ins for ExLlamaV3
# ---------------------------------------------------------------------------


@pytest.fixture
def exl3(monkeypatch, tmp_path):
    names = ("exllamav3", "exllamav3.conversion", "exllamav3.conversion.calibration_data")
    mods = {name: types.ModuleType(name) for name in names}
    for name, mod in mods.items():
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, name, mod)
        parent, _, leaf = name.rpartition(".")
        if parent:
            setattr(mods[parent], leaf, mod)
    (tmp_path / "exl3" / "standard_cal_data").mkdir(parents=True)
    mods["exllamav3.conversion.calibration_data"].__file__ = str(tmp_path / "exl3" / "calibration_data.py")
    package = mods["exllamav3"]
    stc = SimpleNamespace(begin_deferred_load=lambda: None, end_deferred_load=lambda: None, close=lambda: None)
    package.Config = SimpleNamespace(from_directory=lambda d: SimpleNamespace(directory=d, stc=stc))
    package.Tokenizer = SimpleNamespace(from_config=lambda cfg: None)
    package.Cache = lambda model, max_num_tokens: SimpleNamespace(get_all_tensors=lambda: [])
    package.Generator = None
    return package


class LanguageModel:
    """Next-token logits that depend on the last token only, with most of the mass on a few tokens."""

    loads = 0

    @classmethod
    def from_config(cls, cfg):
        return cls()

    def __init__(self):
        g = torch.Generator().manual_seed(0)
        rank = torch.stack([torch.randperm(4096, generator=g) for _ in range(256)]).float()
        self.table = -3 * (rank + 1).log() + 0.3 * torch.randn(rank.shape, generator=g)
        mlp = SimpleNamespace(forward=lambda x, params, out_dtype=None: x)
        self.modules = [SimpleNamespace(key="model.language_model.layers.0", modules=[mlp])]

    def load(self, **kwargs):
        type(self).loads += 1

    def unload(self):
        pass

    def forward(self, ids, params):
        return self.modules[0].modules[-1].forward(self.table[ids[0]], params)[None]


@pytest.fixture
def language_model(exl3, monkeypatch):
    exl3.Model = LanguageModel
    monkeypatch.setattr(LanguageModel, "loads", 0)
    return LanguageModel


class OnCpu(torch.overrides.TorchFunctionMode):
    """Run code written for one CUDA device on the CPU."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        def here(value):
            return torch.device("cpu") if isinstance(value, torch.device) and value.type == "cuda" else value

        return func(*map(here, args), **{k: here(v) for k, v in (kwargs or {}).items()})


@pytest.fixture
def reference(language_model, tmp_path):
    """Arguments for the BF16 reference and the layer sensitivities, on a panel of two conversations."""
    (tmp_path / "bf16").mkdir()
    (tmp_path / "bf16" / "config.json").write_text("{}")
    seqs = [torch.randint(0, 256, (n,), generator=torch.Generator().manual_seed(n)) for n in (300, 200)]
    return SimpleNamespace(
        bf16=str(tmp_path / "bf16"), cal=torch.arange(4 * 32).reshape(4, 32), seqs=seqs,
        masks=[torch.ones(len(s) - 1, dtype=torch.uint8) for s in seqs],
        ref=str(tmp_path / "ref.pt"), alpha=str(tmp_path / "alpha.json"),
    )


def measure(r, sigma=0.1, **changed):
    from myron.quant.qwen4_4090_proof import compute_bf16_chat_eval_ref_and_alpha

    a = SimpleNamespace(**{**vars(r), **changed})
    return compute_bf16_chat_eval_ref_and_alpha(a.bf16, a.cal, a.seqs, a.masks, a.ref, a.alpha, sigma=sigma)


# ---------------------------------------------------------------------------
# L3-3: the reference kept its top-128 log-probabilities in float16
# ---------------------------------------------------------------------------


def test_a_model_scored_against_its_own_reference_has_no_divergence(reference, monkeypatch):
    from myron.quant.qwen4_4090_proof import evaluate_on_4090_cap

    for name in ("set_device", "empty_cache", "reset_peak_memory_stats", "set_per_process_memory_fraction"):
        monkeypatch.setattr(torch.cuda, name, lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(total_memory=24 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda dev: "stand-in")
    for name in ("memory_allocated", "max_memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, lambda dev: 0)
    measure(reference)
    with OnCpu():
        score = evaluate_on_4090_cap("self", "ckpt", reference.seqs, reference.masks, ["a", "b"], reference.ref)
    assert score["scored_positions"] == 299 + 199 and score["top1_agreement"] == 1.0
    assert (score["kld_mean"], score["kld_p99"]) == (0.0, 0.0)


@pytest.mark.parametrize("recorded", [True, False], ids=["with an input record", "without one"])
def test_a_float16_reference_is_measured_again(reference, language_model, capsys, recorded):
    alpha = measure(reference)
    exact = torch.load(reference.ref)
    old = {**exact, "top_lps": [lp.to(torch.float16) for lp in exact["top_lps"]]}
    if not recorded:
        del old["inputs"]
    torch.save(old, reference.ref)
    capsys.readouterr()

    assert measure(reference) == alpha  # the sensitivities were not touched, so they are not measured again
    out = capsys.readouterr().out
    assert reference.ref in out and "float16" in out and "alpha_qwen4" not in out
    again = torch.load(reference.ref)
    assert [lp.dtype for lp in again["top_lps"]] == [torch.float32] * 2
    assert all(map(torch.equal, again["top_lps"], exact["top_lps"])) and again["inputs"] == exact["inputs"]
    assert language_model.loads == 2
    measure(reference)
    assert language_model.loads == 2


def test_a_float16_reference_of_other_inputs_is_refused_before_the_model_is_loaded(reference, language_model):
    measure(reference)
    old = torch.load(reference.ref)
    torch.save({**old, "top_lps": [lp.to(torch.float16) for lp in old["top_lps"]]}, reference.ref)
    with pytest.raises(ValueError, match=r"inputs changed \(panel\).*ref\.pt"):
        measure(reference, seqs=[reference.seqs[0], reference.seqs[1] + 1])
    assert language_model.loads == 1 and torch.load(reference.ref)["top_lps"][0].dtype == torch.float16


def test_an_interrupted_measurement_leaves_no_half_written_cache(reference, monkeypatch):
    with killed(monkeypatch) as seen:
        expected = measure(reference)
    caches = [Path(reference.ref), Path(reference.alpha)]
    whole = [torch.load(caches[0])["top_lps"], json.loads(caches[1].read_text())]
    for at, half in stops(seen):
        for path in caches:
            path.unlink(missing_ok=True)
        with pytest.raises(Killed), killed(monkeypatch, at, half):
            measure(reference)
        assert measure(reference) == expected, (seen[at - 1], half)
        assert all(map(torch.equal, torch.load(caches[0])["top_lps"], whole[0]))
        assert json.loads(caches[1].read_text()) == whole[1]
    assert sorted(p.name for p in caches[0].parent.iterdir() if p.is_file()) == ["alpha.json", "ref.pt"]


def test_caches_that_an_older_version_left_cut_short_are_measured_again(reference):
    expected = measure(reference)
    ref, alpha = Path(reference.ref), Path(reference.alpha)
    whole, exact = alpha.read_text(), torch.load(ref)["top_lps"]
    for cut in (ref.read_bytes()[: ref.stat().st_size // 2], b""):
        ref.write_bytes(cut)
        alpha.write_text("")
        assert measure(reference) == expected
        assert alpha.read_text() == whole and all(map(torch.equal, torch.load(ref)["top_lps"], exact))


# ---------------------------------------------------------------------------
# Q7-1: caches keep a record of their inputs since aee5e5d. Those from before it have none.
# ---------------------------------------------------------------------------


@pytest.fixture
def old_panel(exl3, tmp_path):
    """Arguments for the calibration rows and the panel, with a cache as it was written before inputs were recorded."""
    tok = tmp_path / "comp" / "turboderp_4.17bpw"
    tok.mkdir(parents=True)
    (tok / "config.json").write_text("{}")
    (tok / "encoding_qwen4.py").write_text("")
    for name in ("eval.jsonl", "chat.jsonl"):
        (tmp_path / name).write_text("{}\n")
    (tmp_path / "work").mkdir()
    args = dict(tok_dir=str(tok), eval_jsonl=str(tmp_path / "eval.jsonl"), cal_chat_jsonl=str(tmp_path / "chat.jsonl"),
                out_cache_pt=str(tmp_path / "work" / "clean_cal144_and_chat_eval_qwen4.pt"),
                cal_text_rows=72, cal_chat_rows=72, cal_cols=2048)
    seqs = [torch.arange(40), torch.arange(100, 150)]
    payload = {"cal_ids": torch.arange(144 * 2048).reshape(144, 2048) % 256, "eval_seqs": seqs,
               "eval_masks": [torch.ones(len(s) - 1, dtype=torch.uint8) for s in seqs], "eval_domains": ["prose", "code"],
               "decision_token_ids": [2], "eval_domain_counts": {"prose": 1, "code": 1}}
    torch.save(payload, args["out_cache_pt"])
    return SimpleNamespace(args=args, payload=payload)


def test_a_panel_without_an_input_record_is_used_with_a_warning(old_panel):
    from myron.quant.exl3_stream import build_disjoint_cal_and_chat_eval

    with pytest.warns(UserWarning, match="clean_cal144_and_chat_eval_qwen4.pt.*inputs"):
        panel = build_disjoint_cal_and_chat_eval(**old_panel.args)
    assert torch.equal(panel["cal_ids"], old_panel.payload["cal_ids"]) and panel["decision_token_ids"] == [2]


def test_a_panel_without_an_input_record_is_refused_when_it_shows_other_inputs(old_panel):
    from myron.quant.exl3_stream import build_disjoint_cal_and_chat_eval

    # The chat file was missing or short, which older versions passed over.
    torch.save({**old_panel.payload, "cal_ids": old_panel.payload["cal_ids"][:72]}, old_panel.args["out_cache_pt"])
    with pytest.raises(ValueError, match=r"inputs changed \(calibration_shape\).*qwen4\.pt"):
        build_disjoint_cal_and_chat_eval(**old_panel.args)
    # Without the model's own encoder, older versions wrote the control tokens of the chats as plain text.
    torch.save(old_panel.payload, old_panel.args["out_cache_pt"])
    os.unlink(os.path.join(old_panel.args["tok_dir"], "encoding_qwen4.py"))
    with pytest.raises(ValueError, match=r"qwen4\.pt.*ChatML"):
        build_disjoint_cal_and_chat_eval(**old_panel.args)


def test_sensitivities_without_an_input_record_are_used_with_a_warning(reference, language_model):
    measure(reference)
    # What the version before the record wrote.
    Path(reference.alpha).write_text(json.dumps({"sigma": 0.1, "tokens": 128, "alpha": {"0": 0.123}}, indent=2))
    with pytest.warns(UserWarning, match="alpha.json.*inputs"):
        assert measure(reference) == {0: 0.123}
    with pytest.raises(ValueError, match=r"inputs changed \(sigma\).*alpha\.json"):  # it names its noise level
        measure(reference, sigma=0.2)
    assert language_model.loads == 1


def test_a_work_directory_from_before_the_input_record_runs_to_its_report(old_panel, reference, monkeypatch, tmp_path):
    from myron.quant import gpu_lease, qwen4_4090_proof

    work = Path(old_panel.args["out_cache_pt"]).parent
    (work / "alpha_sensitivity_qwen4.json").write_text(json.dumps({"sigma": 0.1, "tokens": 6144, "alpha": {"0": 0.5}}))
    torch.save({"top_ids": [], "top_lps": [torch.zeros(1, 128, dtype=torch.float16)], "nll": [], "mean_nll": 1.0,
                "scored_positions": 1}, work / "bf16_zero_leak_eval_ref_qwen4.pt")
    built = {}
    monkeypatch.setattr(gpu_lease, "lease_gpu", lambda gpu: contextlib.nullcontext("GPU-stand-in"))
    monkeypatch.setattr(qwen4_4090_proof, "build_drinkme_qwen4_4090", lambda **kwargs: built.update(kwargs) or {})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    argv = ["--bf16", reference.bf16, "--comp-dir", str(tmp_path / "comp"), "--work-dir", str(work), "--gpus", "0",
            "--eval-jsonl", old_panel.args["eval_jsonl"], "--cal-chat-jsonl", old_panel.args["cal_chat_jsonl"],
            "--out-ckpt", str(tmp_path / "none"), "--competitor-specs", "none"]
    with pytest.warns(UserWarning) as warned:
        assert qwen4_4090_proof.main(argv) == 0
    assert [name for name in ("clean_cal144", "alpha_sensitivity") if any(name in str(w.message) for w in warned)] \
        == ["clean_cal144", "alpha_sensitivity"]
    assert built["alpha"] == {0: 0.5} and torch.equal(built["cal_ids"], old_panel.payload["cal_ids"])
    assert torch.load(work / "bf16_zero_leak_eval_ref_qwen4.pt")["top_lps"][0].dtype == torch.float32
    report = json.loads((work / "qwen4_fidelity.json").read_text())
    # The report must not vouch for files that the panel may not come from.
    assert report["inputs"]["eval_jsonl"] == {"path": old_panel.args["eval_jsonl"], "sha256": None}
    assert report["inputs"]["cal_chat_jsonl"]["sha256"] is None
    assert report["eval_panel"]["conversations"] == 2
    assert report["eval_panel"]["sha256"] == torch.load(work / "bf16_zero_leak_eval_ref_qwen4.pt")["inputs"]["panel"]
