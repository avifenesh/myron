"""Parameter-efficient adapters and zero-initialized stateful/recurrent sidecars."""

from kiln.adapters.lora import LoRALinear, disable_adapters, inject_lora
from kiln.adapters.sidecars import DeltaSidecar

__all__ = ["DeltaSidecar", "LoRALinear", "disable_adapters", "inject_lora"]
