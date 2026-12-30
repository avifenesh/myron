"""The web page shows calls of Myron functions. Each must be a call the function accepts."""
import ast
import inspect
import re
from pathlib import Path

import pytest

pytest.importorskip("torch")

PAGE = Path(__file__).resolve().parents[2] / "web/app.js"
SAMPLES = re.findall(r"\bcode: `(.*?)`", PAGE.read_text(encoding="utf-8"), re.S) if PAGE.is_file() else []


def functions():
    from myron.adapters import moe_qlora
    from myron.recipes import asr_transducer, orthogonal_signature, signature_varlen
    from myron import asr_transducer_joint, asr_transducer_search, asr_transducer_state, hf

    modules = (hf, moe_qlora, asr_transducer, asr_transducer_joint, asr_transducer_search, asr_transducer_state,
               orthogonal_signature, signature_varlen)
    return {name: value for module in modules for name, value in vars(module).items()
            if callable(value) and getattr(value, "__module__", "").startswith("myron.")}


def calls():
    for sample in SAMPLES:
        try:
            tree = ast.parse(sample)
        except SyntaxError:
            continue  # an outline of a class or a loop, not a call to copy
        yield from (node for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name))


@pytest.mark.skipif(not SAMPLES, reason="the web page is not part of this install")
def test_every_shown_call_of_a_myron_function_binds():
    known, checked, wrong = functions(), [], []
    for call in calls():
        if call.func.id not in known or any(isinstance(a, ast.Constant) and a.value is ... for a in call.args):
            continue
        checked.append(call.func.id)
        try:
            inspect.signature(known[call.func.id]).bind(
                *map(ast.unparse, call.args), **{k.arg: ast.unparse(k.value) for k in call.keywords})
        except TypeError as error:
            wrong.append(f"{ast.unparse(call)}: {error}")
    assert not wrong, "\n".join(wrong)
    assert {"asr_transducer_loss", "TransducerJoint", "asr_transducer_beam_search", "load_hf_signature_classifier",
            "wrap_hf_causal_lm"} <= set(checked)


@pytest.mark.skipif(not SAMPLES, reason="the web page is not part of this install")
def test_the_transducer_sample_passes_the_joint_first():
    (call,) = [c for c in calls() if c.func.id == "asr_transducer_loss"]
    assert [ast.unparse(a) for a in call.args[:3]] == ["joiner", "enc", "pred"]
