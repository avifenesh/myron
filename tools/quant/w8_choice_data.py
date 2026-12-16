"""Frozen zero-shot, single-letter task inputs. No model inference."""

import hashlib
import json
from pathlib import Path

from report_w8 import require, sha

SPLITS = {
    "arc": ("62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9", 1172),
    "commonsense": ("bdbd9bf9cc4d2349b24901038b2ab2f58e10e4e507ad2fd425dca55cd3cb6660", 1221),
}
INPUTS = {
    "arc": "e39d88c660626d43fdce9f0aaa6ae56cea94eac0deb0abcac105f60be5e0b68d",
    "commonsense": "4fac1cc1c179fdc3f1241ad08e1a56cb1626009415a148d1fcfa6f698eca1ee4",
}
TEMPLATE = "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101"
TOKENIZER = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
ARMS = ("dense", "stock64", "oqfit", "refit", "conditional")
COLS = ["full_kl", "gold_nll", "full_argmax", "option_logits"]
LETTERS = "ABCDE"


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def prompts(source: Path, dataset: Path, split: str):
    import pyarrow.parquet as pq
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    config = source / "tokenizer_config.json"
    vocab = source / "tokenizer.json"
    require(sha(config) == TEMPLATE and sha(vocab) == TOKENIZER, "wrong Qwen3 template or tokenizer")
    template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=["jinja2.ext.loopcontrols"]).from_string(
        json.loads(config.read_bytes())["chat_template"])
    tok = Tokenizer.from_file(str(vocab))
    file = dataset / f"{split}.parquet"
    require(sha(file) == SPLITS[split][0], "wrong choice split")
    data = pq.read_table(file).to_pylist()
    require(len(data) == len({q["id"] for q in data}) == SPLITS[split][1], "missing question")
    rows = []
    for q in data:
        labels, options = q["choices"]["label"], q["choices"]["text"]
        require(3 <= len(set(labels)) == len(labels) == len(options) <= 5, "invalid options")
        # Relabel numeric ARC choices by index. Never permute the source order.
        gold = labels.index(q["answerKey"])
        lines = [f"{LETTERS[i]}. {v}" for i, v in enumerate(options)]
        content = "Choose the best answer. Reply with just the letter.\n\n" + "\n".join([q["question"], *lines])
        text = template.render(messages=[{"role": "user", "content": content}],
                               add_generation_prompt=True, enable_thinking=False)
        ids = tok.encode(text, add_special_tokens=False).ids
        require(text.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n") and len(ids) <= 2048
                and all(tok.encode(text + c, add_special_tokens=False).ids == ids + [32 + i]
                        for i, c in enumerate(LETTERS[:len(options)])), "ambiguous answer boundary")
        rows.append(([q["id"], fingerprint(ids), len(ids), len(options), gold], ids))
    require(fingerprint([meta for meta, _ in rows]) == INPUTS[split], "changed prompt IDs or reference labels")
    return rows
