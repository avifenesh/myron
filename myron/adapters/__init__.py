"""Parameter-efficient adapters and zero-initialized stateful/recurrent sidecars."""

from myron.adapters.lora import (
    LoRALinear,
    disable_adapters,
    extract_trainable_state_dict,
    inject_lora,
    merged_lora,
)
from myron.adapters.sidecars import DeltaSidecar

__all__ = [
    "DeltaSidecar",
    "LoRALinear",
    "disable_adapters",
    "extract_trainable_state_dict",
    "inject_lora",
    "merged_lora",
]
