"""Audit 2026-12-29, group `proof`: the Qwen4 EXL3 build and its score, the GPU lease and the replay directory.

ExLlamaV3 needs CUDA, so a stand-in package takes its place, and a script takes the place of nvidia-smi. The encoded
shards are small files written here. Resume, assembly, manifest, scoring, locks and bindings are the real code.
"""

from __future__ import annotations

import builtins
import contextlib
import errno
import fcntl
import hashlib
import io
import json
import os
import pwd
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import types
import warnings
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
    package.Config = SimpleNamespace(from_directory=lambda d: SimpleNamespace(directory=d, stc=stc, eos_token_id=2))
    package.Tokenizer = SimpleNamespace(from_config=lambda cfg: Markers())
    package.Cache = lambda model, max_num_tokens: SimpleNamespace(get_all_tensors=lambda: [])
    package.Generator = None
    return package


class Markers:
    """A tokenizer with Qwen's control tokens. It writes those flagged special as text unless told otherwise."""

    ids = {"<|endoftext|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4, "<tool_call>": 5, "</tool_call>": 6}

    def encode(self, text, add_bos=False, encode_special_tokens=False):
        if text in self.ids and (encode_special_tokens or "|" not in text):
            return torch.tensor([[self.ids[text]]])
        return torch.tensor([list(text.encode())])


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
               "decision_token_ids": [2, 3, 4, 5, 6], "eval_domain_counts": {"prose": 1, "code": 1}}
    torch.save(payload, args["out_cache_pt"])
    return SimpleNamespace(args=args, payload=payload)


def test_a_panel_without_an_input_record_is_used_with_a_warning(old_panel):
    from myron.quant.exl3_stream import build_disjoint_cal_and_chat_eval

    with pytest.warns(UserWarning, match="clean_cal144_and_chat_eval_qwen4.pt.*inputs"):
        panel = build_disjoint_cal_and_chat_eval(**old_panel.args)
    assert torch.equal(panel["cal_ids"], old_panel.payload["cal_ids"])


def test_a_panel_from_the_older_token_probe_is_used_and_the_warning_names_what_it_lacks(old_panel):
    """A build that is under way in this directory is bound to the ids of the panel."""
    from myron.quant.exl3_stream import build_disjoint_cal_and_chat_eval

    with pytest.warns(UserWarning, match=r"decision tokens.*without \[1\].*fresh work directory"):
        assert build_disjoint_cal_and_chat_eval(**old_panel.args)["decision_token_ids"] == [2, 3, 4, 5, 6]
    torch.save({**old_panel.payload, "decision_token_ids": [1, 2, 3, 4, 5, 6]}, old_panel.args["out_cache_pt"])
    with pytest.warns(UserWarning, match="inputs") as warned:
        build_disjoint_cal_and_chat_eval(**old_panel.args)
    assert not any("decision tokens" in str(w.message) for w in warned)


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


# ---------------------------------------------------------------------------
# Q7-3, L6-9, L5-4, Q7-2: an interrupted assembly lost the encoded shards and sealed files that were cut short
# ---------------------------------------------------------------------------

SHARDS = [f"model-exl3-L{l:02d}.safetensors" for l in range(40)] + ["model-exl3-head.safetensors"]
EXPERT = "model.language_model.layers.{}.mlp.experts.0.gate_proj.trellis"


class Encoding(Exception):
    """The build went to the GPU to encode a shard."""


class Build:
    """The real build on small files. Encoding a shard raises Encoding, so only finished shards let it get past."""

    def __init__(self, root):
        self.root, self.base, self.out = root, root / "base", root / "out"

    def __call__(self, base=None):
        from myron.quant.qwen4_4090_proof import build_drinkme_qwen4_4090

        return build_drinkme_qwen4_4090(str(self.root / "bf16"), str(base or self.base), str(self.out),
                                        torch.zeros((2, 16), dtype=torch.long), [1], {l: 1.0 for l in range(40)},
                                        worker_gpus=[0])

    def copy(self, root):
        shutil.rmtree(root, ignore_errors=True)
        shutil.copytree(self.root, root)
        return Build(root)

    def lost(self):
        """Encoded shards that are neither in the work directory nor in the checkpoint."""
        places = [self.out / "_layers_tmp", self.out]
        return [name for name in SHARDS if not any((d / name).is_file() and (d / name).read_bytes() == self.shards[name]
                                                   for d in places)]


@pytest.fixture
def build(exl3, monkeypatch, tmp_path):
    """All 41 shards are encoded and wait in the work directory. Assembly has not begun."""
    from myron.quant import exl3_stream
    from myron.quant.qwen4_4090_proof import write_sha256_manifest

    loaded = []

    class Module:
        caps = {}

        def __init__(self, key):
            self.key, self.modules = key, [None, None, None, SimpleNamespace(forward=None)]

        def load(self, device):
            loaded.append(self.key)
            if self.key == "lm_head":
                raise Encoding("lm_head")

        def unload(self):
            pass

    class Model:
        def __init__(self):
            self.modules = [Module(f"model.language_model.layers.{l}") for l in range(40)] + [Module("lm_head")]

        @classmethod
        def from_config(cls, cfg):
            return cls()

        def prepare_inputs(self, ids, params):  # the first step of a layer's calibration
            raise Encoding(loaded[-1])

    def create_quantization_config_json(directory):  # in place, like the real one
        quant = json.loads(Path(directory, "config.json").read_text())["quantization_config"]
        with open(os.path.join(directory, "quantization_config.json"), "w") as f:
            f.write(json.dumps({**quant, "tensor_storage": {}}))

    exl3.Model = Model
    quant_config = types.ModuleType("exllamav3.conversion.quant_config")
    quant_config.create_quantization_config_json = create_quantization_config_json
    monkeypatch.setitem(sys.modules, quant_config.__name__, quant_config)
    monkeypatch.setattr(exl3_stream, "overlay_exl3_moe_layer", lambda **kwargs: None)
    monkeypatch.setattr(exl3_stream, "advance_exl3_module_states", lambda model, module, states, ids: states)
    real_open = safetensors.safe_open
    monkeypatch.setattr(safetensors, "safe_open", lambda path, framework="pt", device="cpu": real_open(path, framework=framework))

    run = Build(tmp_path / "run")
    save = safetensors.torch.save_file
    base, bf16 = run.base, run.root / "bf16"
    base.mkdir(parents=True)
    bf16.mkdir()
    (bf16 / "config.json").write_text("{}")
    kept = "model.language_model.layers.{}.self_attn.q_proj.trellis"
    weights = {f"model-0000{i}.safetensors": {EXPERT.format(i): torch.zeros(8), kept.format(i): torch.arange(64.0) + i}
               for i in (1, 2)}
    weights["model-00003.safetensors"] = {"model.language_model.norm.weight": torch.arange(32.0)}
    for name, tensors in weights.items():
        save(tensors, str(base / name))
    index = {key: name for name, tensors in weights.items() for key in tensors}
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    save({"table": torch.arange(256.0)}, str(base / "ngram_embedding.safetensors"))
    save({"stale": torch.ones(1)}, str(base / SHARDS[5]))  # of an earlier build, not in the index
    (base / "config.json").write_text(json.dumps({"quantization_config": {"bits": 4}}))
    (base / "tokenizer.json").write_text(json.dumps({"vocab": {f"tok{i}": i for i in range(100)}}))
    (base / "generation_config.json").write_text(json.dumps({"eos_token_id": [1, 2]}))
    (base / "README.md").write_text("the card of the base")
    write_sha256_manifest(str(base))

    with pytest.raises(Encoding, match="layers.0"):  # nothing is encoded yet: this run binds the inputs
        run()
    loaded.clear()
    for l, name in enumerate(SHARDS):
        key = "lm_head.trellis" if l == 40 else EXPERT.format(l)
        save({key: torch.full((8,), float(l))}, str(run.out / "_layers_tmp" / name))
    Build.shards = {name: (run.out / "_layers_tmp" / name).read_bytes() for name in SHARDS}
    Build.loaded = loaded
    return run


@pytest.fixture
def two_file_systems(monkeypatch):
    def link(src, dst, **kwargs):
        raise OSError(errno.EXDEV, "Invalid cross-device link", str(src))

    monkeypatch.setattr(os, "link", link)


def manifest(out):
    return dict(reversed(line.split("  ", 1)) for line in (out / "MANIFEST.sha256").read_text().splitlines())


def check_sealed(out):
    files = {name: data for name, data in files_in(out).items() if name not in ("MANIFEST.sha256", "DONE_MARKER.json")
             and not name.startswith(".")}
    assert manifest(out) == {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}


@pytest.mark.parametrize("links", [True, False], ids=["one file system", "two file systems"])
def test_a_rerun_completes_an_assembly_that_was_killed_anywhere(build, monkeypatch, request, links):
    if not links:
        request.getfixturevalue("two_file_systems")
    whole = build.copy(build.root.with_name("whole"))
    with killed(monkeypatch) as seen:
        info = whole()
    check_sealed(whole.out)
    expected, base = files_in(whole.out), files_in(build.base)
    assert {*SHARDS, "base-model-00001.safetensors", "model-00003.safetensors", "tokenizer.json", "quantization_config.json"} \
        <= set(expected)

    wrong = []
    for at, half in stops(seen):
        run = build.copy(build.root.with_name("again"))
        with pytest.raises(Killed), killed(monkeypatch, at, half):
            run()
        stop = f"write {at} {seen[at - 1]}{' half way' if half else ''}"
        if run.lost():
            wrong.append(f"{stop}: lost {run.lost()}")
        try:
            if run() != info or files_in(run.out) != expected:
                wrong.append(f"{stop}: the rerun differs in "
                             f"{sorted(set(files_in(run.out).items()) ^ set(expected.items()))}"[:300])
        except Exception as e:
            wrong.append(f"{stop}: the rerun stopped with {type(e).__name__}: {e}")
        if files_in(run.base) != base:
            wrong.append(f"{stop}: the base checkpoint changed")
    assert not wrong, "\n".join(wrong)


def test_finished_shards_go_straight_to_the_assembly(build):
    build()
    assert build.loaded == []
    check_sealed(build.out)


def test_an_assembly_that_an_older_version_left_behind_is_completed(build):
    # It had moved the shards and removed the work directory before it was stopped.
    for name in SHARDS:
        os.replace(build.out / "_layers_tmp" / name, build.out / name)
    (build.out / "_layers_tmp").rmdir()
    build()
    assert not build.lost() and (build.out / "DONE_MARKER.json").exists()
    check_sealed(build.out)


def test_only_missing_and_cut_shards_are_encoded_again(build):
    work = build.out / "_layers_tmp"
    # A whole copy in the checkpoint beats a cut one in the work directory.
    shutil.copy(work / SHARDS[3], build.out / SHARDS[3])
    (work / SHARDS[3]).write_bytes(build.shards[SHARDS[3]][:-7])
    build.copy(build.root.with_name("other"))()
    other = build.root.with_name("other") / "out"
    assert (other / SHARDS[3]).read_bytes() == build.shards[SHARDS[3]]

    (work / SHARDS[7]).write_bytes(build.shards[SHARDS[7]][:-7])
    with pytest.raises(Encoding, match=r"layers\.7$"):
        build()
    (work / SHARDS[7]).write_bytes(build.shards[SHARDS[7]])
    (work / SHARDS[40]).unlink()
    with pytest.raises(Encoding, match="lm_head"):
        build()
    assert build.lost() == [SHARDS[40]]


@pytest.mark.parametrize("name", ["ngram_embedding.safetensors", "model-00003.safetensors", "tokenizer.json"])
def test_a_copy_that_an_older_version_left_cut_short_is_made_again(build, name):
    data = (build.base / name).read_bytes()
    (build.out / name).write_bytes(data[: len(data) // 2])
    info = build()
    assert (build.out / name).read_bytes() == data
    assert info["ple_file_bytes"] == (build.base / "ngram_embedding.safetensors").stat().st_size
    check_sealed(build.out)


@pytest.mark.parametrize("damage", [lambda data: data[:-1] + b"?", lambda data: b"\0" * (len(data) - 9)], ids=["hash", "size"])
@pytest.mark.parametrize("name", ["ngram_embedding.safetensors", "model-00003.safetensors"])
def test_weights_that_are_not_those_of_the_base_are_copied_again(build, name, damage):
    data = (build.base / name).read_bytes()
    (build.out / name).write_bytes(damage(data))
    build()
    assert (build.out / name).read_bytes() == data
    check_sealed(build.out)


@pytest.mark.parametrize("name", ["ngram_embedding.safetensors", "model-00003.safetensors", "tokenizer.json"])
def test_a_checkpoint_that_an_older_version_sealed_over_a_cut_copy_is_repaired(build, name, capsys):
    from myron.quant.qwen4_4090_proof import write_sha256_manifest

    info, expected = build(), files_in(build.out)
    cut = expected[name][: len(expected[name]) // 2]
    (build.out / name).unlink()
    (build.out / name).write_bytes(cut)
    write_sha256_manifest(str(build.out))
    (build.out / "DONE_MARKER.json").write_text(json.dumps(info))
    capsys.readouterr()
    assert build() == info and files_in(build.out) == expected
    assert name in capsys.readouterr().out


def test_a_quantization_config_that_was_cut_short_is_not_sealed(build, monkeypatch, capsys):
    def full_disk(directory):
        Path(directory, "quantization_config.json").write_text('{"tensor_storage": {"model.la')
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(sys.modules["exllamav3.conversion.quant_config"], "create_quantization_config_json", full_disk)
    build()
    assert "No space left on device" in capsys.readouterr().out
    assert not (build.out / "quantization_config.json").exists()
    check_sealed(build.out)


def test_a_done_marker_that_a_full_disk_left_empty_does_not_count(build):
    info, expected = build(), files_in(build.out)
    (build.out / "DONE_MARKER.json").write_text("")
    assert build() == info and files_in(build.out) == expected


def test_a_finished_checkpoint_is_returned_as_it_is(build):
    info = build()
    build.loaded.clear()
    # Changed after the build. The files belong to the user now.
    (build.out / "generation_config.json").write_text('{"eos_token_id": 7}')
    (build.out / "tokenizer.json").write_text("{}")
    (build.out / "README.md").write_text("my card")
    (build.out / "ngram_embedding.safetensors").unlink()
    safetensors.torch.save_file({"table": torch.ones(8)}, str(build.out / "ngram_embedding.safetensors"))
    before = {p: p.stat().st_mtime_ns for p in build.out.iterdir()}, files_in(build.out)
    assert build() == info
    for path in build.base.glob("*.safetensors"):  # the weights of the base are not needed any more
        path.unlink()
    assert build() == info and build.loaded == []
    assert ({p: p.stat().st_mtime_ns for p in build.out.iterdir()}, files_in(build.out)) == before


def test_a_side_file_put_there_by_hand_is_kept(build):
    (build.out / "generation_config.json").write_text('{"eos_token_id": 7}')
    build()
    assert (build.out / "generation_config.json").read_text() == '{"eos_token_id": 7}'
    check_sealed(build.out)


def test_a_quantization_config_put_there_by_hand_is_kept_without_the_function_that_writes_it(build, monkeypatch):
    monkeypatch.setitem(sys.modules, "exllamav3.conversion.quant_config", None)  # ImportError, as in older releases
    (build.out / "quantization_config.json").write_text('{"bits": 4}')
    build()
    assert (build.out / "quantization_config.json").read_text() == '{"bits": 4}'
    check_sealed(build.out)


def test_a_base_with_its_ngram_table_in_another_file_can_be_built(build):
    (build.base / "ngram_embedding.safetensors").rename(build.base / "ple.safetensors")
    assert build()["ple_file_bytes"] is None
    assert build()["ple_file_bytes"] is None  # from the marker
    check_sealed(build.out)


def test_weights_behind_symbolic_links_are_taken_over_as_files(build, monkeypatch):
    """The layout of the Hugging Face cache: a snapshot of links that point to blobs relative to their directory."""
    link = os.link  # link(2) on Linux makes a second name of a symbolic link itself. On macOS that has to be asked for.
    monkeypatch.setattr(os, "link", lambda src, dst: link(src, dst, follow_symlinks=False))
    blobs = build.root / "blobs"
    blobs.mkdir()
    for path in list(build.base.glob("*.safetensors")):
        path.rename(blobs / path.name)
        path.symlink_to(Path("..") / "blobs" / path.name)
    build()
    assert not any(p.is_symlink() for p in build.out.iterdir())
    assert (build.out / "model-00003.safetensors").samefile(blobs / "model-00003.safetensors")
    check_sealed(build.out)


def test_a_binding_that_was_cut_short_is_written_again(monkeypatch, tmp_path):
    from myron.quant.qwen4_4090_proof import bind_build_inputs

    inputs = {"plan": {0: (3.5, 4.0)}, "head_k": 6}
    with killed(monkeypatch) as seen:
        bind_build_inputs(tmp_path / "whole", inputs)
    for at, half in stops(seen):
        out = tmp_path / f"{at}{half}"
        with pytest.raises(Killed), killed(monkeypatch, at, half):
            bind_build_inputs(out, inputs)
        bind_build_inputs(out, inputs)
        assert files_in(out) == files_in(tmp_path / "whole")
        with pytest.raises(ValueError, match="inputs changed"):
            bind_build_inputs(out, {**inputs, "head_k": 8})
    # An older version wrote it in place, so a full disk could leave it empty.
    (out / ".drinkme-build.json").write_text("")
    bind_build_inputs(out, inputs)
    assert files_in(out) == files_in(tmp_path / "whole")
    (out / ".drinkme-build.json").write_text("")
    (out / "_layers_tmp").mkdir()
    with pytest.raises(ValueError, match="Cannot verify"):
        bind_build_inputs(out, inputs)


# ---------------------------------------------------------------------------
# Q7-5, Q7-4, L6-6: the lease failed on devices without a memory reading, and its lock followed TMPDIR
# ---------------------------------------------------------------------------


@pytest.fixture
def smi(monkeypatch, tmp_path):
    """A stand-in nvidia-smi. It prints `now`, and from its second call on `then`, if that is given."""
    table, later = tmp_path / "smi", tmp_path / "smi.later"
    script = tmp_path / "bin" / "nvidia-smi"
    script.parent.mkdir()
    script.write_text(f'#!/bin/sh\ncat "{table}"\n[ ! -f "{later}" ] || mv "{later}" "{table}"\n')
    script.chmod(0o755)
    monkeypatch.setenv("PATH", str(script.parent), prepend=os.pathsep)

    def show(now, then=None):
        table.write_text(now + "\n")
        if then is not None:
            later.write_text(then + "\n")

    show("0, GPU-aaaa, 45, 3")
    return show


@pytest.fixture
def session(monkeypatch, tmp_path):
    """A login session of an account with its own home and TMPDIR."""
    s = SimpleNamespace(home=tmp_path / "home", tmp=tmp_path / "tmp")
    s.home.mkdir()
    s.tmp.mkdir()
    s.old_lock = s.tmp / "drinkme-gpu-locks" / "GPU-aaaa.lock"  # where versions before this change lock
    s.lock = s.home / ".cache" / "myron" / "gpu-locks" / "GPU-aaaa.lock"
    monkeypatch.setattr(pwd, "getpwuid", lambda uid: SimpleNamespace(pw_dir=str(s.home)))
    for name in ("DRINKME_GPU_UUID_LOCK_DIR", "DRINKME_GPU_INDEX_LOCK_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TMPDIR", str(s.tmp))
    monkeypatch.setattr(tempfile, "tempdir", None)
    return s


HOLD = """
import pwd, sys, types
pwd.getpwuid = lambda uid: types.SimpleNamespace(pw_dir=sys.argv[1])
from myron.quant.gpu_lease import lease_gpu
with lease_gpu(0):
    print("held", flush=True)
    sys.stdin.read()
"""


@contextlib.contextmanager
def other_session(home, **env):
    """Another process that holds the lease of GPU 0."""
    with subprocess.Popen([sys.executable, "-c", HOLD, str(home)], env={**os.environ, **env}, text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        assert process.stdout.readline() == "held\n"
        yield
        process.stdin.close()
        assert process.wait(timeout=60) == 0


def leased(**kwargs):
    from myron.quant.gpu_lease import lease_gpu

    with lease_gpu(0, **kwargs) as uuid:
        return uuid


def busy(path):
    """Whether a process that locks `path` as the lease does is refused."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def test_sessions_with_different_tmpdir_and_home_exclude_each_other(smi, session, tmp_path):
    (tmp_path / "elsewhere").mkdir()
    with other_session(session.home, TMPDIR=str(tmp_path / "elsewhere"), HOME=str(tmp_path / "elsewhere")):
        with pytest.raises(RuntimeError, match="lock busy"):
            leased()
    assert leased() == "GPU-aaaa"
    assert stat.S_IMODE(session.lock.parent.stat().st_mode) == 0o700


def test_a_process_of_an_older_version_is_excluded_too(smi, session):
    from myron.quant.gpu_lease import lease_gpu

    session.old_lock.parent.mkdir()
    with open(session.old_lock, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match=re.escape(f"lock busy at {session.old_lock.resolve()}")):
            leased()
        assert not busy(session.lock)  # the refused lease left nothing locked
    with lease_gpu(0):
        assert busy(session.old_lock)
    assert not busy(session.old_lock)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write to every file")
@pytest.mark.parametrize("shared", [False, True], ids=["TMPDIR", "DRINKME_GPU_UUID_LOCK_DIR"])
def test_a_card_that_another_account_uses_is_refused_until_it_is_free(smi, session, monkeypatch, tmp_path, shared):
    lock = session.old_lock  # accounts have their own home and share /tmp
    if shared:
        lock = tmp_path / "shared" / "GPU-aaaa.lock"
        monkeypatch.setenv("DRINKME_GPU_UUID_LOCK_DIR", str(lock.parent))
    (tmp_path / "other").mkdir()
    with other_session(tmp_path / "other"):
        lock.chmod(0o444)  # what the usual umask leaves an account in the file of another one
        with pytest.raises(RuntimeError, match=f"lock busy at .*{lock.parent.name}/GPU-aaaa.lock"):
            leased()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert leased() == "GPU-aaaa"


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write to every file")
def test_a_lock_directory_of_another_account_that_has_no_file_for_the_card(smi, session, monkeypatch, tmp_path):
    (tmp_path / "shared").mkdir(mode=0o555)
    monkeypatch.setenv("DRINKME_GPU_UUID_LOCK_DIR", str(tmp_path / "shared"))
    with pytest.raises(PermissionError, match="GPU-aaaa.lock"):
        leased()
    monkeypatch.delenv("DRINKME_GPU_UUID_LOCK_DIR")
    assert leased() == "GPU-aaaa"  # this version makes the place under TMPDIR, and other accounts can add files to it
    assert stat.S_IMODE(session.old_lock.parent.stat().st_mode) == 0o1777


def test_jobs_that_start_at_the_same_moment_hold_both_locks(smi, session, monkeypatch):
    from myron.quant.gpu_lease import lease_gpu

    mkdir = os.mkdir

    def second(path, *args, **kwargs):
        if Path(path).name == session.old_lock.parent.name:
            mkdir(path)  # the other job
        mkdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", second)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with lease_gpu(0):
            assert busy(session.lock) and busy(session.old_lock)


@pytest.mark.parametrize("shared", [False, True], ids=["TMPDIR", "DRINKME_GPU_UUID_LOCK_DIR"])
def test_other_accounts_can_open_the_lock_file_whatever_the_umask(smi, session, monkeypatch, tmp_path, shared):
    lock = session.old_lock
    if shared:
        lock = tmp_path / "shared" / "GPU-aaaa.lock"
        monkeypatch.setenv("DRINKME_GPU_UUID_LOCK_DIR", str(lock.parent))
    before = os.umask(0o077)
    try:
        assert leased() == "GPU-aaaa"
    finally:
        os.umask(before)
    assert stat.S_IMODE(lock.stat().st_mode) == 0o666


def test_the_lock_directories_from_the_environment_are_used(smi, session, monkeypatch, tmp_path):
    from myron.quant.gpu_lease import lease_gpu

    shared, by_index = tmp_path / "shared", tmp_path / "by-index"
    monkeypatch.setenv("DRINKME_GPU_UUID_LOCK_DIR", str(shared))
    with lease_gpu(0):
        assert busy(shared / "GPU-aaaa.lock")
        with pytest.raises(RuntimeError, match="lock busy"):
            leased()
    monkeypatch.setenv("DRINKME_GPU_UUID_LOCK_DIR", "")  # an empty value turns this lock off
    monkeypatch.setenv("DRINKME_GPU_INDEX_LOCK_DIR", str(by_index))
    with lease_gpu(0):
        assert leased() == "GPU-aaaa"  # a directory that does not exist is not used
        by_index.mkdir()
        with lease_gpu(0):
            assert busy(by_index / "gpu0.lock")
    assert not session.lock.parent.exists() and not session.old_lock.parent.exists()


@pytest.mark.parametrize("problem", ["no home", "no account", "no lock support"])
def test_a_home_that_cannot_hold_locks_does_not_stop_the_lease(smi, session, monkeypatch, problem):
    from myron.quant.gpu_lease import lease_gpu

    if problem == "no home":
        session.home.rmdir()
        session.home.write_text("")
    elif problem == "no account":  # docker run --user 1234
        def getpwuid(uid):
            raise KeyError(f"getpwuid(): uid not found: {uid}")

        monkeypatch.setattr(pwd, "getpwuid", getpwuid)
        monkeypatch.setenv("HOME", "/dev/null")
    else:  # a network file system without locks
        flock = fcntl.flock

        def without_locks(fd, how):
            if session.lock.exists() and os.fstat(fd if isinstance(fd, int) else fd.fileno()).st_ino == session.lock.stat().st_ino:
                raise OSError(errno.ENOLCK, "No locks available")
            return flock(fd, how)

        monkeypatch.setattr(fcntl, "flock", without_locks)
    with pytest.warns(UserWarning, match="DRINKME_GPU_UUID_LOCK_DIR"), lease_gpu(0) as uuid:
        assert uuid == "GPU-aaaa" and busy(session.old_lock)
    session.old_lock.unlink()
    session.old_lock.parent.rmdir()
    session.old_lock.parent.write_text("")
    with pytest.raises(RuntimeError, match="DRINKME_GPU_UUID_LOCK_DIR"):
        leased()


def test_an_older_lock_directory_that_cannot_be_used_does_not_stop_the_lease(smi, session):
    from myron.quant.gpu_lease import lease_gpu

    session.old_lock.parent.write_text("")  # the same error class as a directory of another account
    with pytest.warns(UserWarning, match="GPU-aaaa.*locked only in .*DRINKME_GPU_UUID_LOCK_DIR"), lease_gpu(0) as uuid:
        assert uuid == "GPU-aaaa" and busy(session.lock)


def test_lock_directories_that_are_one_place_are_locked_once(smi, session):
    session.lock.parent.mkdir(parents=True)
    session.old_lock.parent.symlink_to(session.lock.parent)
    assert leased() == "GPU-aaaa"


def test_the_memory_is_read_again_once_the_lock_is_held(smi, session):
    smi("0, GPU-aaaa, 45, 3", then="0, GPU-aaaa, 45, 900")  # a process without a lease started in between
    with pytest.raises(RuntimeError, match="Unleased process holds 900"):
        leased()
    smi("0, GPU-aaaa, 45, 20000", then="0, GPU-aaaa, 45, 3")  # the last holder just finished
    assert leased() == "GPU-aaaa"


@pytest.mark.parametrize("missing", ["[N/A]", "N/A", "[Not Supported]"])
def test_a_device_that_does_not_report_its_memory_can_be_leased(smi, session, missing):
    from myron.quant.gpu_lease import check_gpu_thermals

    smi(f"0, GPU-aaaa, 45, {missing}\n1, GPU-bbbb, 50, 7")
    assert [c["mem_mib"] for c in check_gpu_thermals()] == [None, 7.0]
    with pytest.warns(UserWarning, match="GPU-aaaa.*memory"):
        assert leased() == "GPU-aaaa"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert leased(require_idle_mib=None) == "GPU-aaaa"


def test_a_device_that_does_not_report_its_temperature_can_be_leased(smi, session):
    smi("0, GPU-aaaa, [N/A], 3")
    with pytest.warns(UserWarning, match="GPU-aaaa.*temperature.*90"):
        assert leased() == "GPU-aaaa"
    smi("0, GPU-aaaa, [N/A], 900")
    with pytest.warns(UserWarning, match="temperature"), pytest.raises(RuntimeError, match="Unleased process holds 900"):
        leased()


@pytest.mark.parametrize("row, error", [
    ("0, GPU-aaaa, 91, [N/A]", "safety ceiling"), ("0, GPU-aaaa, [Unknown Error], 3", "Unknown Error"),
    ("0, GPU-aaaa, 45, [Unknown Error]", "Unknown Error"), ("0, GPU-aaaa, 45, 900", "Unleased process"),
])
def test_a_hot_failing_or_used_card_is_refused(smi, session, row, error):
    smi(row)
    with pytest.raises((RuntimeError, ValueError), match=error):
        leased()


# ---------------------------------------------------------------------------
# Q7-6: a start that stopped between the marker of the replay directory and its binding blocked every later start
# ---------------------------------------------------------------------------


def replay_case(root, kind):
    """The arguments of a first start, and the directory it must choose."""
    work, drive = root / "work", root / "drive"
    slots = {"default": work / "states", "override": root / "scratch", "legacy": drive / "states"}[kind]
    work.mkdir(parents=True)
    drive.mkdir()
    if kind == "legacy":  # an older run left its slots on the retained drive
        slots.mkdir()
        (slots / "kd-exl3-0000-s41.safetensors").write_bytes(b"batch")
        (work / "inputs.json").write_text("{}")
    return (work, drive, str(slots) if kind == "override" else None), slots


@pytest.mark.parametrize("kind", ["default", "override", "legacy"])
def test_a_first_start_that_was_stopped_anywhere_can_be_repeated(tmp_path, monkeypatch, kind):
    from myron.quant.replay_storage import replay_directory

    args, _ = replay_case(tmp_path / "whole", kind)
    with killed(monkeypatch) as seen:
        replay_directory(*args)
    assert ("open", ".replay-id") in seen and seen[-1] == ("replace", "replay.json")
    for at, half in stops(seen):
        args, slots = replay_case(tmp_path / f"{at}{half}", kind)
        with pytest.raises(Killed), killed(monkeypatch, at, half):
            replay_directory(*args)
        assert replay_directory(*args) == slots, (seen[at - 1], half)
        assert replay_directory(*args) == slots
        binding = json.loads((args[0] / "replay.json").read_text())
        assert binding == {"directory": str(slots), "id": (slots / ".replay-id").read_text()} and len(binding["id"]) == 32
        assert sorted(p.name for p in args[0].iterdir() if p != slots) == \
            (["inputs.json", "replay.json"] if kind == "legacy" else ["replay.json"])
        assert kind != "legacy" or (slots / "kd-exl3-0000-s41.safetensors").read_bytes() == b"batch"


@pytest.mark.parametrize("kind", ["default", "override", "legacy"])
def test_a_marker_that_is_not_from_this_start_is_refused_with_the_way_out(tmp_path, kind):
    from myron.quant.replay_storage import replay_directory

    args, slots = replay_case(tmp_path, kind)
    slots.mkdir(exist_ok=True)
    (slots / ".replay-id").write_text("0" * 32)  # another run, or what an interrupted start of an older version left
    for _ in range(2):
        with pytest.raises(RuntimeError, match=r"\.replay-id.*[Dd]elete"):
            replay_directory(*args)
    assert (slots / ".replay-id").read_text() == "0" * 32
    (slots / ".replay-id").unlink()
    assert replay_directory(*args) == slots


def test_a_stopped_start_does_not_tie_the_run_to_its_replay_directory(tmp_path, monkeypatch):
    from myron.quant.replay_storage import replay_directory

    (work, drive, first), _ = replay_case(tmp_path, "override")
    with pytest.raises(Killed), killed(monkeypatch, at=("replace", "replay.json")):
        replay_directory(work, drive, first)
    assert Path(first, ".replay-id").exists() and not (work / "replay.json").exists()
    assert replay_directory(work, drive, str(tmp_path / "other")) == tmp_path / "other"
    assert replay_directory(work, drive) == tmp_path / "other"


def test_files_that_appear_after_a_stopped_start_are_not_taken_over(tmp_path, monkeypatch):
    from myron.quant.replay_storage import replay_directory

    args, slots = replay_case(tmp_path, "override")
    with pytest.raises(Killed), killed(monkeypatch, at=("replace", "replay.json")):
        replay_directory(*args)
    (slots / "kd-exl3-0000-s41.safetensors").write_bytes(b"of another run")
    with pytest.raises(RuntimeError, match="must be empty"):
        replay_directory(*args)
