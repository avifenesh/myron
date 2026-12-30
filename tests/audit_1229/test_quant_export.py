"""Regressions for `myron quant export` from the audit of 2026-12-29.

cli.main, compressed.export, the gates, the vLLM worker and the receipts are the real ones, on CPU. Stand-ins
replace what cannot run here: llm-compressor's oneshot, the vllm package the worker imports, and llama.cpp's
converter and binaries. Each stand-in writes output that names the inputs it was given.

The file is not called test_export.py because tests/quant has one, and pytest cannot collect two test modules
with the same name in one run.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from myron.quant.export import calib, cli, gate, gguf, receipt  # noqa: E402

TAGS = ("cal", "held", "cal2x", "held2x")
VOCAB = {"<unk>": 0, "<eos>": 1}
for _tag in TAGS:
    VOCAB.update({f"{_tag}{i}": len(VOCAB) + i for i in range(150)})

# A checkpoint's scores follow from one of its tensors: the final norm sets the log-prob of every actual token
# and which token ranks first.
VLLM = '''
from pathlib import Path
from types import SimpleNamespace

from safetensors.numpy import load_file

__version__ = "0.35.0+standin"


class SamplingParams(SimpleNamespace):
    pass


class LLM:
    def __init__(self, model, **kwargs):
        print("INFO 12-29 loading", model)
        with open(Path(__file__).with_name("calls.log"), "a") as log:
            log.write(model + "\\n")
        self.norm = float(load_file(Path(model) / "model.safetensors")["model.norm.weight"].mean())

    def generate(self, prompts, params):
        if isinstance(prompts[0], str):
            return [SimpleNamespace(outputs=[SimpleNamespace(text=" Paris")])]
        rest = {2000 + j: SimpleNamespace(logprob=-20.0 - j, rank=3 + j) for j in range(params.prompt_logprobs - 2)}
        first = {1000 + round(10 * self.norm): SimpleNamespace(logprob=-0.1, rank=1)}
        return [SimpleNamespace(prompt_logprobs=[None] + [
            {**first, tok: SimpleNamespace(logprob=-self.norm, rank=2), **rest} for tok in p.prompt_token_ids[1:]])
            for p in prompts]
'''

# llama.cpp's converter ("python") and tools. Each output spells out what it was made from.
TOOL = '''#!PYTHON -S
import hashlib
import os
import sys
from pathlib import Path

root, name, args = Path("ROOT"), os.path.basename(sys.argv[0]), sys.argv[1:]


def value(flag):
    return args[args.index(flag) + 1]


def read(path):
    return Path(path).read_text()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8]


def log(line):
    with open(root / "calls.log", "a") as f:
        f.write(line + "\\n")


def save(path, text):
    trap = root / ("fail-" + name)
    if trap.exists():  # the tool dies half way through its output, once
        trap.unlink()
        Path(path).write_text(text[:len(text) // 2])
        sys.exit("disk full")
    Path(path).write_text(text)


if name == "python":
    source = Path(args[1])
    template = " with chat template" if (source / "chat_template.jinja").exists() else ""
    log("convert")
    save(value("--outfile"), "BF16[" + read(source / "weights.txt") + template + "]")
elif "--version" in args:
    sys.exit(print("version: 1.2.0 (build 13368, commit " + read(root / "built-from") + ")", file=sys.stderr))
elif name == "llama-imatrix":
    ctx, asked = int(value("-c")), int(value("--chunks"))
    used = min(asked, len(read(value("-f")).split()) // ctx)
    print(f"compute_imatrix: computing over {used} chunks, n_ctx={ctx}, batch_size=2048, n_seq=4", file=sys.stderr)
    log(f"imatrix -c {ctx} --chunks {asked}")
    save(value("-o"), "imatrix[" + read(value("-m")) + " on " + digest(value("-f")) + "]")
elif name == "llama-quantize":
    matrix = " " + read(value("--imatrix")) if "--imatrix" in args else ""
    log("quantize")
    save(args[-2], args[-1] + "[" + read(args[-3]) + matrix + "]")
elif name == "llama-perplexity" and "--kl-divergence" in args:
    log("kl " + read(value("-m")) + " against " + read(value("--kl-divergence-base")))
    mean = read(root / "mean-kl")
    print(f"Mean PPL(Q) : 7.0\\nMean PPL(base) : 6.9\\nMean    KLD:   {mean}\\nMaximum KLD:   0.1\\n"
          "99.9%   KLD:   0.02\\n99.0%   KLD:   0.01\\nSame top p: 99.0")
elif name == "llama-perplexity":
    log("base logits")
    save(value("--kl-divergence-base"), "logits[" + read(value("-m")) + " on " + digest(value("-f")) + "]")
else:
    print("Paris")
'''


def _executable(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def _stub(monkeypatch, name, **attrs):
    module = types.ModuleType(name)
    vars(module).update(attrs)
    monkeypatch.setitem(sys.modules, name, module)


class Lab:
    """Everything an export needs, on CPU. `damage` scales the final norm of every compressed export."""

    def __init__(self, root, monkeypatch):
        self.root, self.damage = root, 1.0
        self.cal, self.held, self.cal2, self.held2 = (self.text(tag) for tag in TAGS)
        env = root / "vllm-env"
        self.vllm_log = _executable(env / "vllm" / "__init__.py", VLLM).with_name("calls.log")
        _executable(env / "vllm" / "inputs.py", "from types import SimpleNamespace as TokensPrompt\n")
        self.vllm_python = _executable(env / "python",
                                       f'#!/bin/sh\nPYTHONPATH="{env}" exec "{sys.executable}" -B "$@"\n')
        self.llama = self.checkout(root / "llama.cpp")
        _stub(monkeypatch, "datasets", Dataset=SimpleNamespace(from_dict=lambda rows: rows))
        _stub(monkeypatch, "llmcompressor", oneshot=self._oneshot)
        _stub(monkeypatch, "llmcompressor.modifiers")
        _stub(monkeypatch, "llmcompressor.modifiers.quantization", GPTQModifier=dict, QuantizationModifier=dict)

    def _oneshot(self, model, recipe, **kwargs):
        model.model.norm.weight.data.mul_(self.damage)

    def checkout(self, root, commit=gguf.LLAMA_CPP_COMMIT, built=None):
        """A llama.cpp checkout at `commit` whose tools say they were built from `built`."""
        for part in ("objects", "refs"):
            (root / ".git" / part).mkdir(parents=True)
        (root / ".git" / "HEAD").write_text(commit + "\n")
        (root / "built-from").write_text((built or commit)[:9])
        (root / "mean-kl").write_text("0.001")
        tool = TOOL.replace("PYTHON", sys.executable).replace("ROOT", str(root))
        for name in gguf.TOOLS:
            _executable(root / "build" / "bin" / name, tool)
        _executable(root / ".venv-convert" / "bin" / "python", tool)
        return root

    def text(self, tag, rows=20):
        rng, path = random.Random(tag), self.root / f"{tag}.jsonl"
        path.write_text("".join(json.dumps({"text": " ".join(f"{tag}{rng.randrange(150)}" for _ in range(40))}) + "\n"
                                for _ in range(rows)))
        return path

    def model(self, name, norm=1.0):
        from tokenizers import Tokenizer, models, pre_tokenizers
        path = self.root / name
        config = transformers.LlamaConfig(vocab_size=len(VOCAB), hidden_size=8, intermediate_size=8,
                                          num_hidden_layers=1, num_attention_heads=1, max_position_embeddings=64)
        model = transformers.LlamaForCausalLM(config)
        torch.nn.init.constant_(model.model.norm.weight, norm)
        model.save_pretrained(path)
        words = Tokenizer(models.WordLevel(VOCAB, unk_token="<unk>"))
        words.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        transformers.PreTrainedTokenizerFast(
            tokenizer_object=words, unk_token="<unk>", eos_token="<eos>").save_pretrained(path)
        (path / "weights.txt").write_text(name)
        return path

    def export(self, model, fmts, out, *extra, cal=None, held=None, calib=("4", "16")):
        """Exit status of the CLI, with small windows."""
        sizes = ["--calib-samples", calib[0], "--calib-length", calib[1]] if calib else []
        return cli.main([str(model), "--format", fmts, "--out", str(out), "--calibration", str(cal or self.cal),
                         "--heldout", str(held or self.held), "--gate-windows", "4", "--gate-length", "16",
                         "--vllm-python", str(self.vllm_python), "--llama-cpp", str(self.llama),
                         "--skip-disk-check", *sizes, *extra])

    @staticmethod
    def _take(log):
        lines = log.read_text().splitlines() if log.exists() else []
        log.unlink(missing_ok=True)
        return lines

    def scored(self):
        """Checkpoints vLLM loaded since the last call."""
        return self._take(self.vllm_log)

    def llama_calls(self):
        return self._take(self.llama / "calls.log")


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.delenv("MYRON_LLAMA_CPP", raising=False)
    return Lab(tmp_path, monkeypatch)


def record(out, fmt):
    return json.loads((out / fmt / "myron-export.json").read_text())


def leftovers(out):
    return [p for p in (out / ".work").rglob("*") if p.is_file()] if (out / ".work").exists() else []


# --- Q10-1, L4-1, L5-1, L6-2, L7-2: nothing an earlier run left in OUT/.work may reach a later export


def test_a_format_exported_again_is_scored_again(lab, tmp_path):
    model, out = lab.model("model-A"), tmp_path / "exports"
    assert lab.export(model, "fp8", out) == 0
    assert record(out, "fp8")["verdict"]["verdict"] == "PASS"

    shutil.rmtree(out / "fp8")
    lab.damage = 5.0
    lab.scored()
    assert lab.export(model, "fp8", out, "--ignore", "re:.*mlp.*") == 0
    assert str(out / "fp8") in lab.scored()
    again = record(out, "fp8")
    assert again["verdict"]["verdict"] == "FAIL" and again["gate"]["top1_agreement_pct"] == 0
    assert again["gate"]["ppl_quant"] == pytest.approx(np.exp(5.0), rel=1e-4)


def test_another_model_in_the_same_root_is_compared_with_its_own_bf16_scores(lab, tmp_path):
    out, clean = tmp_path / "exports", tmp_path / "clean"
    assert lab.export(lab.model("model-A"), "fp8", out) == 0
    second = lab.model("model-B", norm=2.0)
    assert lab.export(second, "nvfp4", out, held=lab.held2) == 0
    assert lab.export(second, "nvfp4", clean, held=lab.held2) == 0
    shared = record(out, "nvfp4")
    assert shared["gate"]["ppl_base"] == pytest.approx(np.exp(2.0), rel=1e-4)
    assert shared["verdict"]["verdict"] == "PASS"
    assert shared["gate"] == record(clean, "nvfp4")["gate"]


@pytest.mark.parametrize("extra", [(), ("--keep-work",)], ids=["default", "keep-work"])
def test_a_second_gguf_model_uses_its_own_base_imatrix_and_texts(lab, tmp_path, extra):
    out, clean, second = tmp_path / "exports", tmp_path / "clean", lab.model("model-B")
    texts = dict(cal=lab.cal2, held=lab.held2)
    assert lab.export(lab.model("model-A"), "gguf-q4_k_m", out, *extra) == 0
    lab.llama_calls()
    assert lab.export(second, "gguf-q4_k_m", out, *extra, **texts) == 0
    shared = lab.llama_calls()
    assert lab.export(second, "gguf-q4_k_m", clean, *extra, **texts) == 0
    made, expected = ((root / "gguf-q4_k_m" / "model-B-Q4_K_M.gguf").read_text() for root in (out, clean))
    assert made == expected and "model-A" not in made
    # The gate lines name the quantized file, the BF16 base and a digest of the text that was scored.
    assert [c for c in shared if c.startswith("kl")] == [c for c in lab.llama_calls() if c.startswith("kl")]


def test_an_interrupted_run_leaves_nothing_for_the_next_one(lab, tmp_path, monkeypatch):
    model, out = lab.model("step-1000"), tmp_path / "exports"

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(gguf, "quantize", interrupted)
        with pytest.raises(KeyboardInterrupt):
            lab.export(model, "gguf-q8_0", out)
    assert leftovers(out) == []
    (model / "weights.txt").write_text("step-2000")
    assert lab.export(model, "gguf-q8_0", out) == 0
    assert "step-2000" in (out / "gguf-q8_0" / "step-1000-Q8_0.gguf").read_text()


@pytest.mark.parametrize("tool", ["python", "llama-imatrix"])
def test_half_an_output_of_a_failed_tool_is_not_used_by_the_next_format(lab, tmp_path, tool):
    model, out, clean = lab.model("model-A"), tmp_path / "exports", tmp_path / "clean"
    (lab.llama / f"fail-{tool}").touch()
    assert lab.export(model, "gguf-q5_k_m,gguf-q4_k_m", out) == 1
    assert "disk full" in record(out, "gguf-q5_k_m")["failed"]
    assert lab.export(model, "gguf-q4_k_m", clean) == 0
    made, expected = ((root / "gguf-q4_k_m" / "model-A-Q4_K_M.gguf").read_text() for root in (out, clean))
    assert made == expected


def test_vllm_scores_runs_the_worker_even_when_the_file_exists(tmp_path):
    npz = tmp_path / "fp8-vllm.npz"
    np.savez(npz, sample=np.array("an earlier export"))
    with pytest.raises(FileNotFoundError):
        gate.vllm_scores(tmp_path / "no-such-python", "new-export", [[1, 2, 3]], npz)
    failing = _executable(tmp_path / "python", "#!/bin/sh\necho out of memory; exit 1\n")
    with pytest.raises(RuntimeError, match="out of memory"):
        gate.vllm_scores(failing, "new-export", [[1, 2, 3]], npz)
    assert not npz.exists()


def test_gguf_gate_scores_the_base_and_text_it_is_given(lab, tmp_path):
    base, quant = tmp_path / "base.gguf", tmp_path / "quant.gguf"
    quant.write_text("quant")
    seen = []
    for weights, text in (("first", lab.held), ("second", lab.held), ("second", lab.held2)):
        base.write_text(weights)
        gguf.gate(lab.llama / "build" / "bin", base, quant, text, tmp_path)
        seen.append([c for c in lab.llama_calls() if c.startswith("kl")][-1])
    assert len(set(seen)) == 3 and "logits[first" in seen[0] and "logits[second" in seen[1]


def test_formats_of_one_run_share_the_bf16_work(lab, tmp_path):
    model, out = lab.model("model-A"), tmp_path / "exports"
    assert lab.export(model, "fp8,nvfp4,gguf-q5_k_m,gguf-q4_k_m", out) == 0
    assert lab.scored() == [str(model), str(model), str(out / "fp8"), str(out / "nvfp4")]
    calls = [c.split()[0] for c in lab.llama_calls()]
    assert [calls.count(c) for c in ("convert", "imatrix", "base", "quantize", "kl")] == [1, 1, 1, 2, 2]


def test_work_files_stay_only_when_asked_for(lab, tmp_path, capsys):
    model, out = lab.model("model-A"), tmp_path / "exports"
    assert lab.export(model, "fp8,gguf-q8_0", out) == 0
    assert leftovers(out) == []
    assert lab.export(model, "gguf-q8_0", out, "--keep-work") == 0
    kept = {p.name: p for p in leftovers(out)}
    assert kept["base-bf16.gguf"].read_text() == "BF16[model-A]"
    assert str(kept["base-bf16.gguf"].parent) in capsys.readouterr().out


def test_a_full_disk_points_to_files_of_kept_or_killed_runs(lab, tmp_path, monkeypatch, capsys):
    model, out = lab.model("model-A"), tmp_path / "exports"
    monkeypatch.setattr(shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
    command = [str(model), "--format", "gguf-q8_0", "--out", str(out), "--calibration", str(lab.cal),
               "--heldout", str(lab.held), "--llama-cpp", str(lab.llama)]
    assert cli.main(command) == 2
    assert ".work" not in capsys.readouterr().err
    (out / ".work" / "run-killed").mkdir(parents=True)
    assert cli.main(command) == 2
    assert f"delete what earlier runs left in {out / '.work'}" in capsys.readouterr().err


# --- Q10-2: a model from the Hub keeps its chat templates


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """org/repo on the Hub, served from `hub.repo` at the revision `hub.sha` through the real file filter."""
    import huggingface_hub
    from huggingface_hub.utils import filter_repo_objects
    served = SimpleNamespace(repo=tmp_path / "repo", sha="abc")

    def download(model, *, revision, **patterns):
        snapshot = tmp_path / "snapshots" / revision
        files = [p.relative_to(served.repo).as_posix() for p in served.repo.rglob("*") if p.is_file()]
        for name in filter_repo_objects(files, **patterns):
            (snapshot / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(served.repo / name, snapshot / name)
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(
        model_info=lambda *args, **kwargs: SimpleNamespace(sha=served.sha)))
    return served


def test_a_hub_model_keeps_its_chat_templates(lab, hub, tmp_path):
    repo, snapshot, out = lab.model("repo"), tmp_path / "snapshots" / "abc", tmp_path / "exports"
    templates = {"default": "{% for m in messages %}<u>{{ m['content'] }}{% endfor %}", "tool_use": "{{ tools }}"}
    tokenizer = transformers.AutoTokenizer.from_pretrained(repo)
    tokenizer.chat_template = templates
    tokenizer.save_pretrained(repo)
    unread = ("pytorch_model.bin", "model-Q4_K_M.gguf", "onnx/model.onnx", "original/consolidated.00.pth")
    for name in ("README.md", *unread):
        (repo / name).parent.mkdir(exist_ok=True)
        (repo / name).write_text(name)
    assert lab.export("org/repo", "fp8,gguf-q8_0", out) == 0
    assert transformers.AutoTokenizer.from_pretrained(out / "fp8").chat_template == templates
    assert "with chat template" in (out / "gguf-q8_0" / "repo-Q8_0.gguf").read_text()
    assert (snapshot / "README.md").exists()
    assert not any((snapshot / name).exists() for name in unread)


# --- Q10-4: an export that is not gated says so


@pytest.mark.parametrize("fmt, extra, reason", [
    ("fp8", ("--no-gate",), "--no-gate"),
    ("gguf-q8_0", ("--no-gate",), "--no-gate"),
    ("w8a8-int8", (), "SM100"),
])
def test_an_export_without_a_gate_gets_the_verdict_ungated(lab, tmp_path, monkeypatch, fmt, extra, reason):
    monkeypatch.setattr(receipt, "gpu", lambda: dict(name="RTX PRO 6000 Blackwell", capability=[12, 0]))
    assert lab.export(lab.model("model-A"), fmt, tmp_path, *extra) == 0
    made = record(tmp_path, fmt)
    assert made["verdict"]["verdict"] == "UNGATED"
    assert reason in made["verdict"]["reasons"][0] and reason in made["gate"]["skipped"]
    assert lab.scored() == []


# --- Q10-3, L5-1, L7-4: a finished export keeps its receipt


def contents(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_the_same_command_again_makes_only_what_is_missing(lab, tmp_path, monkeypatch, capsys):
    model, out = lab.model("model-A"), tmp_path / "exports"

    def no_cmake(root=None):
        raise RuntimeError("Building llama.cpp needs cmake")

    with monkeypatch.context() as patch:
        patch.setattr(gguf, "ensure_llama_cpp", no_cmake)
        assert lab.export(model, "fp8,gguf-q8_0", out) == 1
    (out / "fp8" / "notes.txt").write_text("a file the export did not write")
    before = contents(out / "fp8")
    lab.scored()
    capsys.readouterr()
    status = lab.export(model, "fp8,gguf-q8_0", out)
    assert contents(out / "fp8") == before
    assert status == 0 and lab.scored() == []
    assert "fp8: already exported, verdict PASS" in capsys.readouterr().out
    assert record(out, "gguf-q8_0")["verdict"]["verdict"] == "PASS"


@pytest.mark.parametrize("change, reason", [
    ("settings", "differs in ignore."),
    ("checkpoint", "differs in source_files."),
    ("held-out text", "differs in data."),
    ("gate", "differs in data, gate_windows, gate_length."),
    ("exported file", "files are not the ones its receipt lists"),
    ("older receipt", "receipt is from an earlier version"),
    ("no receipt", "has no receipt"),
])
def test_a_finished_export_of_something_else_is_refused_and_left_alone(lab, tmp_path, capsys, change, reason):
    model, out, extra = lab.model("model-A"), tmp_path / "exports", ()
    assert lab.export(model, "fp8", out, *(("--no-gate",) if change == "gate" else ())) == 0
    if change == "settings":
        extra = ("--ignore", "re:.*mlp.*")
    elif change == "checkpoint":
        lab.model("model-A", norm=2.0)
    elif change == "held-out text":
        lab.text("held", rows=21)
    elif change == "exported file":
        (out / "fp8" / "config.json").write_text("{}")
    elif change == "older receipt":
        older = {k: v for k, v in record(out, "fp8").items() if k != "receipt_version"}
        (out / "fp8" / "myron-export.json").write_text(json.dumps(older))
    elif change == "no receipt":
        (out / "fp8" / "myron-export.json").unlink()
    before = contents(out)
    lab.scored()
    status = lab.export(model, "nvfp4,fp8", out, *extra)
    assert contents(out) == before
    assert status == 2 and lab.scored() == []
    said = capsys.readouterr().err
    assert str(out / "fp8") in said and reason in said


def test_a_checkpoint_whose_gate_failed_is_refused_as_such(lab, tmp_path, capsys):
    model, works = lab.model("model-A"), lab.vllm_python
    lab.vllm_python = _executable(tmp_path / "python", "#!/bin/sh\necho out of memory; exit 1\n")
    assert lab.export(model, "fp8", tmp_path) == 1
    lab.vllm_python = works
    assert lab.export(model, "fp8", tmp_path) == 2
    assert "last attempt failed: RuntimeError: vLLM scoring failed" in capsys.readouterr().err


def test_a_text_an_export_never_reads_is_not_part_of_its_request(lab, tmp_path):
    model = lab.model("model-A")
    assert lab.export(model, "fp8", tmp_path / "gated") == 0
    assert list(record(tmp_path / "gated", "fp8")["data"]) == ["heldout"]
    lab.scored()
    assert lab.export(model, "fp8,nvfp4", tmp_path / "gated", cal=lab.cal2) == 0
    assert str(tmp_path / "gated" / "fp8") not in lab.scored()
    assert record(tmp_path / "gated", "nvfp4")["data"]["calibration"]["path"] == str(lab.cal2)

    assert lab.export(model, "nvfp4", tmp_path / "ungated", "--no-gate") == 0
    assert list(record(tmp_path / "ungated", "nvfp4")["data"]) == ["calibration"]
    assert lab.export(model, "nvfp4", tmp_path / "ungated", "--no-gate", held=lab.held2) == 0


def test_a_finished_export_of_a_hub_model_is_known_by_its_revision(lab, hub, tmp_path):
    lab.model("repo")
    assert lab.export("org/repo", "fp8", tmp_path / "exports") == 0
    lab.scored()
    assert lab.export("org/repo", "fp8", tmp_path / "exports") == 0
    hub.sha = "def"
    assert lab.export("org/repo", "fp8", tmp_path / "exports") == 2
    assert lab.scored() == [] and record(tmp_path / "exports", "fp8")["source_revision"] == "abc"


def test_a_failed_format_can_be_tried_again_in_place(lab, tmp_path):
    model, out = lab.model("model-A"), tmp_path / "exports"
    config = (model / "config.json").read_text()
    (model / "config.json").unlink()
    assert lab.export(model, "fp8", out) == 1
    first = record(out, "fp8")["failed"]
    assert lab.export(model, "fp8", out) == 1
    assert record(out, "fp8")["failed"] == first and "Unrecognized model" in first
    (model / "config.json").write_text(config)
    (out / "fp8" / "myron-export.json").write_text('{"tool": ')  # as a full disk leaves it
    assert lab.export(model, "fp8", out) == 0
    assert record(out, "fp8")["verdict"]["verdict"] == "PASS"


def test_a_save_that_fails_leaves_no_part_of_a_checkpoint(lab, tmp_path, monkeypatch):
    model, out = lab.model("model-A"), tmp_path / "exports"

    def full_disk(self, *args, **kwargs):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(transformers.PreTrainedTokenizerBase, "save_pretrained", full_disk)
        assert lab.export(model, "fp8", out) == 1
    assert [p.name for p in (out / "fp8").iterdir()] == ["myron-export.json"]
    assert "No space left" in record(out, "fp8")["failed"]
    assert lab.export(model, "fp8", out) == 0


def test_an_export_that_appears_meanwhile_is_not_written_over(lab, tmp_path, monkeypatch):
    other = json.dumps(dict(source="another run", verdict=dict(verdict="PASS"), files={}))

    def slow_oneshot(model, recipe, **kwargs):
        (tmp_path / "fp8").mkdir()
        (tmp_path / "fp8" / "model.safetensors").write_text("another run")
        (tmp_path / "fp8" / "myron-export.json").write_text(other)

    monkeypatch.setattr(sys.modules["llmcompressor"], "oneshot", slow_oneshot)
    assert lab.export(lab.model("model-A"), "fp8", tmp_path) == 1
    left = contents(tmp_path / "fp8")
    assert "not empty" in json.loads(left.pop("myron-export.failed.json"))["failed"]
    assert left == {"model.safetensors": b"another run", "myron-export.json": other.encode()}


def test_a_format_named_twice_is_exported_once(lab, tmp_path):
    assert lab.export(lab.model("model-A"), "fp8,fp8", tmp_path) == 0
    assert record(tmp_path, "fp8")["verdict"]["verdict"] == "PASS"


@pytest.mark.parametrize("tool", ["llama-quantize", "llama-perplexity"])
def test_a_failed_gguf_attempt_leaves_the_finished_export_alone(lab, tmp_path, tool):
    model, folder = lab.model("model-A"), tmp_path / "gguf-q8_0"
    assert lab.export(model, "gguf-q8_0", tmp_path) == 0
    before = contents(folder)
    (model / "weights.txt").write_text("step-2000")
    (lab.llama / f"fail-{tool}").touch()
    assert lab.export(model, "gguf-q8_0", tmp_path) == 1
    after = contents(folder)
    failure = json.loads(after.pop("myron-export.failed.json", "{}"))
    assert after == before
    assert "disk full" in failure["failed"] and failure["files"] == {}
    assert lab.export(model, "gguf-q8_0", tmp_path) == 0
    assert "step-2000" in (folder / "model-A-Q8_0.gguf").read_text()
    assert not (folder / "myron-export.failed.json").exists()


def test_a_first_gguf_stays_beside_the_record_of_its_failed_gate(lab, tmp_path):
    (lab.llama / "fail-llama-perplexity").touch()
    assert lab.export(lab.model("model-A"), "gguf-q8_0", tmp_path) == 1
    assert "disk full" in record(tmp_path, "gguf-q8_0")["failed"]
    assert list(record(tmp_path, "gguf-q8_0")["files"]) == ["model-A-Q8_0.gguf"]


def test_ggufs_of_two_models_in_one_folder_keep_a_receipt_each(lab, tmp_path):
    first, second, folder = lab.model("model-A"), lab.model("model-B"), tmp_path / "gguf-q8_0"
    for model in (first, second):
        assert lab.export(model, "gguf-q8_0", tmp_path) == 0
    latest, older = record(tmp_path, "gguf-q8_0"), folder / "model-A-Q8_0.gguf.myron-export.json"
    assert latest["source"] == str(second) and list(latest["files"]) == ["model-B-Q8_0.gguf"]
    assert json.loads(older.read_text())["source"] == str(first)
    assert list(json.loads(older.read_text())["files"]) == ["model-A-Q8_0.gguf"]
    # The first model again: its new receipt is the folder's latest, and the old one is gone.
    assert lab.export(first, "gguf-q8_0", tmp_path) == 0
    assert record(tmp_path, "gguf-q8_0")["source"] == str(first) and not older.exists()
    assert json.loads((folder / "model-B-Q8_0.gguf.myron-export.json").read_text()) == latest


@pytest.mark.parametrize("since", ["the second one was deleted", "the second one failed", "the second one was stopped"])
def test_a_failed_attempt_leaves_an_older_export_alone(lab, tmp_path, monkeypatch, since):
    first, second, folder = lab.model("model-A"), lab.model("model-B"), tmp_path / "gguf-q8_0"
    assert lab.export(first, "gguf-q8_0", tmp_path) == 0
    if since == "the second one was stopped":
        with monkeypatch.context() as patch:
            _stop_while_hashing(patch, "model-B-Q8_0.gguf")
            with pytest.raises(KeyboardInterrupt):
                lab.export(second, "gguf-q8_0", tmp_path)
    else:
        assert lab.export(second, "gguf-q8_0", tmp_path) == 0
        (folder / "model-B-Q8_0.gguf").unlink()
        (folder / "myron-export.json").unlink()
    if since == "the second one failed":
        (lab.llama / "fail-llama-perplexity").touch()
        assert lab.export(second, "gguf-q8_0", tmp_path) == 1
        assert "disk full" in record(tmp_path, "gguf-q8_0")["failed"]
    before = contents(folder)
    assert before["model-A-Q8_0.gguf"] == b"Q8_0[BF16[model-A]]"

    (first / "weights.txt").write_text("step-2000")
    (lab.llama / "fail-llama-perplexity").touch()
    assert lab.export(first, "gguf-q8_0", tmp_path) == 1
    after = contents(folder)
    failure = json.loads(after.pop("myron-export.failed.json", "{}"))
    assert after == before
    assert failure["source"] == str(first) and "disk full" in failure["failed"] and failure["files"] == {}

    assert lab.export(first, "gguf-q8_0", tmp_path) == 0
    assert (folder / "model-A-Q8_0.gguf").read_text() == "Q8_0[BF16[step-2000]]"
    assert record(tmp_path, "gguf-q8_0")["files"] == receipt.files(folder, ["model-A-Q8_0.gguf"])
    assert not (folder / "model-A-Q8_0.gguf.myron-export.json").exists()


def _stop_while_hashing(patch, name):
    real = receipt.sha256

    def sha256(path):
        if Path(path).name == name:
            raise KeyboardInterrupt
        return real(path)

    patch.setattr(receipt, "sha256", sha256)


@pytest.mark.parametrize("trouble", ["stopped while the new file is hashed", "no space for the receipt"])
def test_a_gguf_takes_its_place_only_with_its_receipt(lab, tmp_path, monkeypatch, trouble):
    model, folder = lab.model("model-A"), tmp_path / "gguf-q8_0"
    assert lab.export(model, "gguf-q8_0", tmp_path) == 0
    before = contents(folder)
    (model / "weights.txt").write_text("step-2000")
    with monkeypatch.context() as patch:
        if trouble.startswith("stopped"):
            _stop_while_hashing(patch, "model-A-Q8_0.gguf")
            with pytest.raises(KeyboardInterrupt):
                lab.export(model, "gguf-q8_0", tmp_path)
        else:
            real, full = Path.write_text, [True]

            def write_text(path, *args, **kwargs):
                if path.suffix == ".part" and full:
                    full.clear()
                    raise OSError(28, "No space left on device")
                return real(path, *args, **kwargs)

            patch.setattr(Path, "write_text", write_text)
            assert lab.export(model, "gguf-q8_0", tmp_path) == 1
    after = contents(folder)
    after.pop("myron-export.failed.json", None)
    assert after == before


def test_a_gguf_that_fails_its_gate_is_kept_with_its_repair_attempts(lab, tmp_path):
    (lab.llama / "mean-kl").write_text("0.5")
    assert lab.export(lab.model("model-A"), "gguf-q8_0", tmp_path) == 0
    made = record(tmp_path, "gguf-q8_0")
    assert made["verdict"]["verdict"] == "FAIL" and len(made["repair"]) == 2
    assert sorted(contents(tmp_path / "gguf-q8_0")) == ["model-A-Q8_0.gguf", "myron-export.json"]
    assert lab.llama_calls().count("base logits") == 1


# --- L4-5: text that may not be trained on is no calibration text either


@pytest.mark.parametrize("mark", [dict(held_out=True), dict(never_train=True), dict(split="test"), "a.jsonl", "a.txt"],
                         ids=["held_out", "never_train", "test split", "marked folder", "marked folder, plain text"])
def test_protected_text_is_refused_as_calibration(lab, tmp_path, capsys, mark):
    folder, out = tmp_path / "evals" / "mine", tmp_path / "exports"
    path = folder / "v1" / (mark if isinstance(mark, str) else "a.jsonl")
    path.parent.mkdir(parents=True)
    rows = [json.loads(line) for line in lab.cal.read_text().splitlines()]
    if isinstance(mark, str):
        (folder / "NEVER-TRAIN.txt").touch()
    else:
        rows[-1].update(mark)
    path.write_text("\n\n".join(r["text"] for r in rows) if path.suffix == ".txt"
                    else "".join(json.dumps(r) + "\n" for r in rows))
    assert lab.export(lab.model("model-A"), "gguf-q4_k_m", out, cal=path) == 2
    assert str(path) in capsys.readouterr().err
    assert lab.llama_calls() == [] and not out.exists()


def test_calibration_rows_and_protected_heldout_text_are_accepted(lab, tmp_path):
    def marked(path, **mark):
        return "".join(json.dumps({**json.loads(line), **mark}) + "\n" for line in path.read_text().splitlines())

    folder = tmp_path / "eval"
    folder.mkdir()
    (folder / "NEVER-TRAIN.txt").touch()
    (folder / "held.jsonl").write_text(marked(lab.held, held_out=True))
    (tmp_path / "rows.jsonl").write_text(marked(lab.cal, split="calibration"))
    assert lab.export(lab.model("model-A"), "gguf-q4_k_m", tmp_path / "exports", cal=tmp_path / "rows.jsonl",
                      held=folder / "held.jsonl") == 0


# L4-5 also covers training commands that read a path and never asked the guard.


@pytest.fixture(params=["marked folder", "held-out row"])
def protected(request, tmp_path):
    """Writes one training row that the guard must refuse, because of its folder or because of a flag."""
    def write(row):
        folder = tmp_path / "evals" / "v1"
        folder.mkdir(parents=True)
        if request.param == "marked folder":
            (folder.parent / "NEVER-TRAIN.txt").touch()
        else:
            row = {**row, "held_out": True}
        path = folder / "shard_00000.jsonl"
        path.write_text(json.dumps(row) + "\n")
        return path
    return write


def test_coserve_training_refuses_protected_text(protected, tmp_path, monkeypatch):
    from myron.coserve import train

    def load_base(*args, **kwargs):
        pytest.fail("the trainer went on to load the model")

    _stub(monkeypatch, "myron.coserve.base", load_base=load_base, inject=None)
    path = protected(dict(text="a held-out task"))
    with pytest.raises(PermissionError, match="shard_00000"):
        train.train(SimpleNamespace(train=str(path), heldout=str(path), out=str(tmp_path / "out"), base="base", seed=0))


def test_dflash2_training_refuses_protected_rows(protected):
    from myron.dflash2.train import load_rows
    path = protected(dict(prompt_ids=[1] * 8, response_ids=[2] * 32, thinking=False, finish="stop"))
    with pytest.raises(PermissionError, match="shard_00000"):
        load_rows(str(path.with_name("shard_*.jsonl")), 512)


def test_tether_training_refuses_protected_rows(protected, monkeypatch):
    from myron.tether import train
    _stub(monkeypatch, "vllm", LLM=None)
    monkeypatch.setattr(train.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: None)
    monkeypatch.setattr(train, "tok_cache_key",
                        lambda tok, rows, length: pytest.fail(f"the trainer went on with {len(rows)} rows"))
    path = protected(dict(id="a", domain="code"))
    monkeypatch.setattr(sys, "argv", ["tether", "--harvest-glob", str(path.with_name("shard_*.jsonl"))])
    with pytest.raises(PermissionError, match="shard_00000"):
        train.main()


# --- Q10-6: the calibration sizes reach the importance matrix, and are asked only of formats that use them


def test_a_gguf_export_needs_only_the_text_its_importance_matrix_reads(lab, tmp_path):
    # 80,000 words: the importance matrix reads 65,536 by default, the compressed formats 524,288.
    assert lab.export(lab.model("model-A"), "gguf-q4_k_m", tmp_path, cal=lab.text("cal", rows=2000), calib=None) == 0
    assert "imatrix -c 512 --chunks 128" in lab.llama_calls()
    assert record(tmp_path, "gguf-q4_k_m")["export"]["imatrix"] == {"ctx": 512, "chunks": 128}


def test_the_receipt_counts_the_chunks_a_short_text_gave(lab, tmp_path):
    assert lab.export(lab.model("model-A"), "gguf-q4_k_m", tmp_path, calib=None) == 0  # 800 words
    assert record(tmp_path, "gguf-q4_k_m")["export"]["imatrix"] == {"ctx": 512, "chunks": 1}


def test_calibration_sizes_apply_to_every_calibrated_format(lab, tmp_path):
    assert lab.export(lab.model("model-A"), "nvfp4,gguf-q4_k_m,gguf-q8_0", tmp_path, calib=("5", "32")) == 0
    assert "imatrix -c 32 --chunks 5" in lab.llama_calls()
    assert record(tmp_path, "gguf-q4_k_m")["export"]["imatrix"] == {"ctx": 32, "chunks": 5}
    assert record(tmp_path, "gguf-q8_0")["export"]["imatrix"] is False
    made = record(tmp_path, "nvfp4")["export"]
    assert (made["calibration_windows"], made["calibration_length"]) == (5, 32)


def test_an_export_without_a_gate_needs_no_heldout_windows(lab, tmp_path):
    short = lab.text("held", rows=1)
    assert lab.export(lab.model("model-A"), "gguf-q8_0", tmp_path, "--no-gate", held=short) == 0


def test_a_default_gguf_export_reads_what_it_always_read(lab, tmp_path, monkeypatch):
    limits = {}

    def hub_texts(name, config, split, limit, revision=None):
        limits[name] = limit
        path = lab.cal if name == calib.DEFAULT_CALIBRATION[0] else lab.held
        return calib.read_texts(path), f"revision of {name}"

    monkeypatch.setattr(calib, "hub_texts", hub_texts)
    assert cli.main([str(lab.model("model-A")), "--format", "gguf-q4_k_m", "--out", str(tmp_path), "--llama-cpp",
                     str(lab.llama), "--gate-windows", "4", "--gate-length", "16", "--skip-disk-check"]) == 0
    assert list(limits.values()) == [1024, 100000]
    assert "imatrix -c 512 --chunks 128" in lab.llama_calls()
    data = record(tmp_path, "gguf-q4_k_m")["data"]
    assert data["calibration"] == dict(dataset="HuggingFaceH4/ultrachat_200k", split="train_sft",
                                       revision="revision of HuggingFaceH4/ultrachat_200k")


# --- Q10-7: the receipt names the engine that made the numbers


def test_the_receipt_names_the_vllm_that_scored(lab, tmp_path):
    assert lab.export(lab.model("model-A"), "fp8", tmp_path) == 0
    assert record(tmp_path, "fp8")["versions"]["vllm"] == "0.35.0+standin"


def test_the_vllm_version_is_found_behind_an_unfinished_line(lab, tmp_path):
    engine = lab.vllm_log.with_name("__init__.py")
    engine.write_text(engine.read_text().replace('"INFO 12-29 loading", model)',
                                                 '"INFO {loading}", model, end="" if model.endswith("fp8") else "\\n")'))
    assert lab.export(lab.model("model-A"), "fp8", tmp_path) == 0
    assert record(tmp_path, "fp8")["versions"]["vllm"] == "0.35.0+standin"


def test_scores_from_two_vllm_versions_are_not_compared():
    scores = dict(actual=np.zeros(2, np.float32), top_ids=np.zeros((2, 2), np.int64),
                  top_lp=np.zeros((2, 2), np.float32), sample=np.array(""))
    gate.compare(dict(scores, vllm="0.35.0"), dict(scores, vllm="0.35.0"))
    with pytest.raises(ValueError, match="0.35.0 and 0.36.0"):
        gate.compare(dict(scores, vllm="0.35.0"), dict(scores, vllm="0.36.0"))


@pytest.mark.parametrize("commit, built, label, stated", [
    (gguf.LLAMA_CPP_COMMIT, None, gguf.LLAMA_CPP_TAG, gguf.LLAMA_CPP_COMMIT),
    ("1" * 40, None, "unpinned", "1" * 40),
    (gguf.LLAMA_CPP_COMMIT, "2" * 40, "unpinned", f"{'2' * 9} (tools), {gguf.LLAMA_CPP_COMMIT} (checkout)"),
], ids=["at the pin", "another commit", "tools from another commit"])
def test_the_receipt_states_what_a_named_llama_cpp_checkout_is(lab, tmp_path, commit, built, label, stated):
    lab.llama = lab.checkout(tmp_path / "mine", commit, built)
    assert lab.export(lab.model("model-A"), "gguf-q8_0", tmp_path) == 0
    versions = record(tmp_path, "gguf-q8_0")["versions"]
    assert (versions["llama_cpp"], versions["llama_cpp_commit"]) == (label, stated)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_own_llama_cpp_checkout_follows_the_pin(tmp_path, monkeypatch):
    # A home and git settings of its own, and a stand-in for cmake first on the path.
    env = dict(HOME=tmp_path / "home", PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_CONFIG_NOSYSTEM=1, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@example.com", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@example.com")
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    monkeypatch.delenv("MYRON_LLAMA_CPP", raising=False)
    upstream, checkout = tmp_path / "upstream", tmp_path / "home/.cache/myron/llama.cpp"

    def release(text):
        (upstream / "source.txt").write_text(text)
        for args in (("add", "."), ("commit", "--quiet", "-m", text)):
            subprocess.run(["git", "-C", upstream, *args], check=True)
        head = subprocess.run(["git", "-C", upstream, "rev-parse", "HEAD"], check=True, capture_output=True, text=True)
        monkeypatch.setattr(gguf, "LLAMA_CPP_COMMIT", head.stdout.strip())

    def tools():
        return {(checkout / "build" / "bin" / name).read_text() for name in gguf.TOOLS}

    # cmake --build ROOT/build ... TOOLS: every "tool" is the source it was built from. It can fail half way.
    _executable(tmp_path / "bin" / "cmake", f'''#!/bin/sh
[ "$1" = --build ] || exit 0
echo build >> "{tmp_path}/builds"
mkdir -p "$2/bin"
for tool in {' '.join(gguf.TOOLS)}; do
  cp "$2/../source.txt" "$2/bin/$tool"
  [ -e "{tmp_path}/broken" ] && rm "{tmp_path}/broken" && exit 1
done
exit 0
''')
    upstream.mkdir()
    subprocess.run(["git", "init", "--quiet", upstream], check=True)
    monkeypatch.setattr(gguf, "LLAMA_CPP_REPO", str(upstream))
    release("first")
    for _ in range(2):  # the second call finds everything in place
        assert gguf.ensure_llama_cpp() == (checkout, checkout / "build" / "bin", gguf.LLAMA_CPP_COMMIT)
    assert tools() == {"first"} and (tmp_path / "builds").read_text().split() == ["build"]
    (checkout / ".venv-convert").mkdir()

    release("second")  # Myron moves its pin, and the first build from it breaks off
    (tmp_path / "broken").touch()
    with pytest.raises(RuntimeError, match="cmake failed"):
        gguf.ensure_llama_cpp()
    assert gguf.ensure_llama_cpp()[2] == gguf.LLAMA_CPP_COMMIT
    assert tools() == {"second"} and not (checkout / ".venv-convert").exists()


@pytest.mark.parametrize("with_uv", [True, False], ids=["uv", "pip"])
def test_a_converter_environment_that_was_not_completed_is_made_again(tmp_path, monkeypatch, with_uv):
    root, py, made = tmp_path / "llama.cpp", tmp_path / "llama.cpp" / ".venv-convert" / "bin" / "python", []
    (root / "requirements").mkdir(parents=True)
    monkeypatch.setattr(shutil, "which", lambda name: "/bin/uv" if with_uv and name == "uv" else None)

    def run(argv, **kwargs):
        if "install" in argv:
            made.append("install")
            if len(made) == 1:
                raise KeyboardInterrupt
        else:
            assert not py.parent.parent.exists()
            _executable(py, "")
        return ""

    monkeypatch.setattr(gguf, "_run", run)
    with pytest.raises(KeyboardInterrupt):
        gguf.converter_python(root)
    for _ in range(2):  # made again once, then kept
        assert gguf.converter_python(root) == py and py.exists()
    assert made == ["install", "install"]


# --- Q10-8: a paragraph without words is no reason to refuse a file


@pytest.mark.parametrize("separator", ["* * *", "---", "}"])
def test_paragraphs_without_words_are_left_out_of_the_audit(tmp_path, separator):
    held, words = tmp_path / "held.txt", " ".join(f"w{i}" for i in range(60))
    held.write_text(f"A real paragraph of prose.\n\n{separator}\n\nAnother one.\n")
    assert calib.check_disjoint([words, separator], calib.read_texts(held)).passed
    with pytest.raises(ValueError, match="overlap"):
        calib.check_disjoint([words, separator], ["prefix " + words, separator])


def test_text_without_any_word_is_refused_by_name():
    with pytest.raises(ValueError, match="held-out text"):
        calib.check_disjoint(["some words"], ["---", "}"])
