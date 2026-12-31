"""The web page shows code of Myron. Each call must be one the function accepts, and each outline must show what exists."""
import ast
import builtins
import dataclasses
import importlib
import inspect
import re
from pathlib import Path

import pytest

pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "web/app.js"
SAMPLES = re.findall(r"\bcode: `(.*?)`", PAGE.read_text(encoding="utf-8"), re.DOTALL) if PAGE.is_file() else []
pytestmark = pytest.mark.skipif(not SAMPLES, reason="the web page is not part of this install")


@pytest.fixture(scope="module")
def defined():
    """The top-level functions and classes of Myron: name -> (module, node)."""
    found = {}
    for path in sorted((ROOT / "myron").rglob("*.py")):
        module = ".".join(path.relative_to(ROOT).with_suffix("").parts)
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                found.setdefault(node.name, (module, node))
    return found


def parsed(sample):
    """The sample as code. An outline has comments for a body, and `...` among the parameters stands for others."""
    indent = re.match(r" *", sample.splitlines()[-1])[0]
    return ast.parse(re.sub(r", \.\.\.(?=\))", "", sample) + f"\n{indent}...")


def calls():
    return [node for sample in SAMPLES for node in ast.walk(parsed(sample)) if isinstance(node, ast.Call)]


def test_every_shown_call_is_one_that_myron_accepts(defined):
    methods = {n.name for _, node in defined.values() if isinstance(node, ast.ClassDef)
               for n in node.body if isinstance(n, ast.FunctionDef)}
    checked, wrong = set(), []
    for call in calls():
        if isinstance(call.func, ast.Attribute):
            if call.func.attr not in methods:
                wrong.append(f"{ast.unparse(call)}: Myron has no such method")
            continue
        name = call.func.id
        if name in vars(builtins) or name == "dataclass":
            continue
        if name not in defined:
            wrong.append(f"{ast.unparse(call)}: Myron has no such function")
            continue
        try:
            inspect.signature(getattr(importlib.import_module(defined[name][0]), name)).bind(
                *call.args, **{k.arg: k.value for k in call.keywords})
        except TypeError as error:
            wrong.append(f"{ast.unparse(call)}: {error}")
        checked.add(name)
    assert not wrong, "\n".join(wrong)
    assert {"asr_transducer_loss", "TransducerJoint", "asr_transducer_beam_search", "load_hf_signature_classifier",
            "wrap_hf_causal_lm", "seal_asset", "load_offline_topk_batches", "train_causal_lm"} <= checked


def test_every_outline_shows_names_that_exist(defined):
    def members(node):
        if isinstance(node, ast.ClassDef):
            return {n.target.id if isinstance(n, ast.AnnAssign) else n.name: n for n in node.body
                    if isinstance(n, (ast.AnnAssign, ast.FunctionDef))}
        return {a.arg: None for a in (*node.args.args, *node.args.kwonlyargs)} if isinstance(node, ast.FunctionDef) else {}

    def compare(shown, real, where):
        for name, node in members(shown).items():
            if name not in members(real):
                yield f"{where} has no {name}"
            elif node is not None:
                yield from compare(node, members(real)[name], f"{where}.{name}")

    outlines = [node for sample in SAMPLES for node in parsed(sample).body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    wrong = [f"Myron has no {node.name}" for node in outlines if node.name not in defined]
    for node in outlines:
        if node.name in defined:
            wrong += compare(node, defined[node.name][1], node.name)
    assert outlines and not wrong, "\n".join(wrong)


def test_the_shard_sample_lists_the_fields_of_a_shard():
    from myron.contracts.shard_format import TopKShard

    (sample,) = [s for s in SAMPLES if "Teacher Logit Shard" in s]
    assert re.findall(r"^#   (\w+):", sample, re.MULTILINE) == [f.name for f in dataclasses.fields(TopKShard)]


def test_the_transducer_sample_passes_the_joint_first():
    (call,) = [c for c in calls() if getattr(c.func, "id", "") == "asr_transducer_loss"]
    assert [ast.unparse(a) for a in call.args[:3]] == ["joiner", "enc", "pred"]
