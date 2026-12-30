#!/usr/bin/env python3
"""Register Qwen4MoeForConditionalGeneration / qwen4_moe in vLLM 0.35.0. vLLM 0.36.0 and later have it themselves."""

import os
import shutil
from pathlib import Path

SUPPORTED = "0.35.0"
CONFIG = "transformers_utils/config.py"
REGISTRY = "model_executor/models/registry.py"

BRANCH = '''        elif model_type == "qwen4_moe":
            from transformers import Qwen4ExpConfig

            for section in ("text", "vision"):
                if f"{section}_config" in config_dict:
                    config_dict[f"{section}_config"]["model_type"] = f"qwen4_exp_{section}"
            config_dict["model_type"] = "qwen4_exp"
            kwargs.setdefault("name_or_path", str(model))
            config = Qwen4ExpConfig.from_dict(config_dict, **kwargs)
'''
THINKER = '        elif model_type in _THINKER_MODEL_TYPES and "thinker_config" in config_dict:'
ENTRY = '''    "Qwen4ExpForConditionalGeneration": (
        "vllm.models.qwen4_exp",
        "Qwen4ExpForConditionalGeneration",
    ),'''

# (file, its text in SUPPORTED, the text with qwen4_moe). CONFIG comes first, see main().
EDITS = (
    (CONFIG, THINKER, BRANCH + THINKER),
    (
        REGISTRY,
        ENTRY,
        ENTRY + '''
    "Qwen4MoeForConditionalGeneration": (
        "vllm.models.qwen4_exp",
        "Qwen4ExpForConditionalGeneration",
    ),''',
    ),
    (
        "model_executor/models/config.py",
        '    "Qwen4ExpForConditionalGeneration": Qwen4ExpForConditionalGenerationConfig,',
        '    "Qwen4ExpForConditionalGeneration": Qwen4ExpForConditionalGenerationConfig,\n    "Qwen4MoeForConditionalGeneration": Qwen4ExpForConditionalGenerationConfig,',
    ),
    (
        "config/engram.py",
        '    "Qwen4ExpForConditionalGeneration": "ple_layer_ids",',
        '    "Qwen4ExpForConditionalGeneration": "ple_layer_ids",\n    "Qwen4MoeForConditionalGeneration": "ple_layer_ids",',
    ),
    (
        "config/vllm.py",
        '"Qwen4ExpForConditionalGeneration",',
        '"Qwen4ExpForConditionalGeneration",\n        "Qwen4MoeForConditionalGeneration",',
    ),
    (
        "distributed/parallel_state.py",
        'in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration")',
        'in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration")',
    ),
)


def main() -> None:
    import vllm

    root = Path(vllm.__file__).parent
    before = {rel: (root / rel).read_text(encoding="utf-8") if (root / rel).is_file() else "" for rel, _, _ in EDITS}

    # Myron writes CONFIG first. A registry entry without Myron's branch there, or next to another branch, is vLLM's own.
    if '"Qwen4MoeForConditionalGeneration"' in before[REGISTRY] and (
        BRANCH not in before[CONFIG] or '"qwen4_moe"' in before[CONFIG].replace(BRANCH, "")
    ):
        print(f"vLLM {vllm.__version__} already registers qwen4_moe, nothing to do")
        return

    missing = [rel for rel, old, new in EDITS if old not in before[rel] and new not in before[rel]]
    if missing:
        raise RuntimeError(
            f"cannot patch vLLM {vllm.__version__}: the patch is written for {SUPPORTED}, and the text it edits is "
            f"not in {', '.join(missing)}. No file was changed."
        )

    staged = {rel: root / f"{rel}.myron-tmp" for rel, _, new in EDITS if new not in before[rel]}
    try:
        for rel, old, new in EDITS:
            if rel in staged:
                staged[rel].write_text(before[rel].replace(old, new), encoding="utf-8")
                shutil.copymode(root / rel, staged[rel])
        for rel in before:
            if rel in staged:
                # A new file, not an edit in place: uv may have linked this one from its cache into other environments.
                os.replace(staged[rel], root / rel)
            print("PATCHED:" if rel in staged else "ALREADY:", rel)
    finally:
        for tmp in staged.values():
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
