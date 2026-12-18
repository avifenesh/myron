#!/usr/bin/env python3
"""Register Qwen4MoeForConditionalGeneration / qwen4_moe in vLLM 0.35.0."""

import os
import vllm

vdir = os.path.dirname(vllm.__file__)


def patch_file(rel: str, old: str, new: str) -> None:
    p = os.path.join(vdir, rel)
    with open(p) as f:
        s = f.read()
    if new in s:
        print("ALREADY:", rel)
        return
    assert old in s, f"Missing target in {rel}"
    s = s.replace(old, new, 1)
    with open(p, "w") as f:
        f.write(s)
    print("PATCHED:", rel)


def main() -> None:
    patch_file(
        "transformers_utils/config.py",
        '        elif model_type in _THINKER_MODEL_TYPES and "thinker_config" in config_dict:',
        '''        elif model_type == "qwen4_moe":
            from transformers import Qwen4ExpConfig

            for section in ("text", "vision"):
                if f"{section}_config" in config_dict:
                    config_dict[f"{section}_config"]["model_type"] = f"qwen4_exp_{section}"
            config_dict["model_type"] = "qwen4_exp"
            kwargs.setdefault("name_or_path", str(model))
            config = Qwen4ExpConfig.from_dict(config_dict, **kwargs)
        elif model_type in _THINKER_MODEL_TYPES and "thinker_config" in config_dict:''',
    )

    patch_file(
        "model_executor/models/registry.py",
        '''    "Qwen4ExpForConditionalGeneration": (
        "vllm.models.qwen4_exp",
        "Qwen4ExpForConditionalGeneration",
    ),''',
        '''    "Qwen4ExpForConditionalGeneration": (
        "vllm.models.qwen4_exp",
        "Qwen4ExpForConditionalGeneration",
    ),
    "Qwen4MoeForConditionalGeneration": (
        "vllm.models.qwen4_exp",
        "Qwen4ExpForConditionalGeneration",
    ),''',
    )

    patch_file(
        "model_executor/models/config.py",
        '    "Qwen4ExpForConditionalGeneration": Qwen4ExpForConditionalGenerationConfig,',
        '    "Qwen4ExpForConditionalGeneration": Qwen4ExpForConditionalGenerationConfig,\n    "Qwen4MoeForConditionalGeneration": Qwen4ExpForConditionalGenerationConfig,',
    )

    patch_file(
        "config/engram.py",
        '    "Qwen4ExpForConditionalGeneration": "ple_layer_ids",',
        '    "Qwen4ExpForConditionalGeneration": "ple_layer_ids",\n    "Qwen4MoeForConditionalGeneration": "ple_layer_ids",',
    )

    p_vllm = os.path.join(vdir, "config/vllm.py")
    with open(p_vllm) as f:
        sv = f.read()
    if '"Qwen4MoeForConditionalGeneration"' not in sv:
        sv = sv.replace(
            '"Qwen4ExpForConditionalGeneration",',
            '"Qwen4ExpForConditionalGeneration",\n        "Qwen4MoeForConditionalGeneration",',
        )
        with open(p_vllm, "w") as f:
            f.write(sv)
        print("PATCHED: config/vllm.py")
    else:
        print("ALREADY: config/vllm.py")

    patch_file(
        "distributed/parallel_state.py",
        'in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration")',
        'in ("Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration")',
    )


if __name__ == "__main__":
    main()
