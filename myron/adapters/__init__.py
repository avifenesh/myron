"""Parameter-efficient adapters and zero-initialized stateful/recurrent sidecars."""

from myron.adapters.lora import (
    LoRALinear,
    disable_adapters,
    extract_trainable_state_dict,
    inject_lora,
    merged_lora,
)
from myron.adapters.moe_qlora import (
    MoeExpertsLoRA,
    QuantizedLinear4bit,
    load_hf_signature_classifier,
    load_signature_pretrained,
    save_signature_pretrained,
    wrap_hf_signature_backbone,
)
from myron.adapters.sidecars import DeltaSidecar

__all__ = [
    "DeltaSidecar",
    "LoRALinear",
    "MoeExpertsLoRA",
    "QuantizedLinear4bit",
    "disable_adapters",
    "extract_trainable_state_dict",
    "inject_lora",
    "load_hf_signature_classifier",
    "load_signature_pretrained",
    "merged_lora",
    "save_signature_pretrained",
    "wrap_hf_signature_backbone",
]
