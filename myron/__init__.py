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
        MoeExpertsLoRA,
        QuantizedLinear4bit,
        disable_adapters,
        extract_trainable_state_dict,
        inject_lora,
        load_hf_signature_classifier,
        load_signature_pretrained,
        merged_lora,
        save_signature_pretrained,
        wrap_hf_signature_backbone,
    )
    from myron.data import (
        EncodedChatExample,
        TopKCaptureReceipt,
        build_eval_slices,
        build_preference_batches,
        build_sft_batches,
        capture_topk_shards,
        harvest_on_policy_replay,
        load_jsonl_rows,
        load_offline_topk_batches,
        tokenize_chat_dataset,
    )
    from myron.hf import (
        WrappedCausalLM,
        discover_hf_trunk_and_head,
        load_peft_pretrained,
        merge_and_save_pretrained,
        merge_peft_wise_ft,
        save_peft_pretrained,
        wrap_hf_causal_lm,
    )

    __all__.extend(
        [
            "DeltaSidecar",
            "EncodedChatExample",
            "LoRALinear",
            "MoeExpertsLoRA",
            "QuantizedLinear4bit",
            "TopKCaptureReceipt",
            "WrappedCausalLM",
            "build_eval_slices",
            "build_preference_batches",
            "build_sft_batches",
            "capture_topk_shards",
            "disable_adapters",
            "discover_hf_trunk_and_head",
            "extract_trainable_state_dict",
            "harvest_on_policy_replay",
            "inject_lora",
            "load_hf_signature_classifier",
            "load_jsonl_rows",
            "load_offline_topk_batches",
            "load_peft_pretrained",
            "load_signature_pretrained",
            "merge_and_save_pretrained",
            "merge_peft_wise_ft",
            "merged_lora",
            "run_leak_audit",
            "save_peft_pretrained",
            "save_signature_pretrained",
            "tokenize_chat_dataset",
            "train_causal_lm",
            "wrap_hf_causal_lm",
            "wrap_hf_signature_backbone",
        ]
    )
except ModuleNotFoundError:
    pass


def __getattr__(name: str):
    # Lazy import prevents `<frozen runpy>: RuntimeWarning: 'myron.cli' found in sys.modules`
    # when launching `python -m myron.cli` or `torchrun -m myron.cli`.
    if name in ("run_leak_audit", "train_causal_lm"):
        from myron import cli

        return getattr(cli, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
