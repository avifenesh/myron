"""myron: Serving-coupled dual-backend (PyTorch CUDA + Apple MLX) post-training engine."""

from myron.harvester import (
    ChatCompletionResult,
    HarvestedTrace,
    HarvestItemSpec,
    HarvestPolicyConfig,
    HarvestRuntimeControl,
    HarvestTelemetryReceipt,
    OpenAICompatibleHarvestClient,
    QwenSubscriptionTokenProvider,
    TokenBucketGovernor,
    VerifiedDistillHarvester,
)

__version__ = "0.1.0"

__all__ = [
    "ChatCompletionResult",
    "HarvestItemSpec",
    "HarvestPolicyConfig",
    "HarvestRuntimeControl",
    "HarvestTelemetryReceipt",
    "HarvestedTrace",
    "OpenAICompatibleHarvestClient",
    "QwenSubscriptionTokenProvider",
    "TokenBucketGovernor",
    "VerifiedDistillHarvester",
    "__version__",
]

try:
    from myron.adapters import (
        DeltaSidecar,
        LoRALinear,
        disable_adapters,
        extract_trainable_state_dict,
        inject_lora,
        merged_lora,
    )

    __all__.extend(
        [
            "DeltaSidecar",
            "LoRALinear",
            "disable_adapters",
            "extract_trainable_state_dict",
            "inject_lora",
            "merged_lora",
        ]
    )
except ModuleNotFoundError:
    pass
