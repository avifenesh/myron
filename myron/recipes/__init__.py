"""Composable post-training recipes implementing TaskRecipe."""

from myron.recipes.audio_mm import (
    AudioRnntBatch,
    StreamingFastConformerRNNT,
    StreamingRnntRecipe,
    build_multichunk_streaming_mask,
    compute_verifiable_asr_reward,
    word_error_rate_tokens,
)
from myron.recipes.distill_nudge import (
    NudgeHarvestSummary,
    NudgePromptItem,
    RepairedTrace,
    SurgicalNudgeHarvester,
    encode_repaired_traces_to_batches,
)
from myron.recipes.distill_offline import (
    OfflineTopKBatch,
    OfflineTopKDistillRecipe,
    shard_to_offline_batch,
)
from myron.recipes.distill_online import OnPolicyDistillBatch, OnlineOnPolicyDistillRecipe
from myron.recipes.drafter_tether import (
    DrafterAnchorBatch,
    TrilinearCandidateSelector,
    ZeroKvDrafterRecipe,
    ZeroKvTetherDrafter,
    compute_dpace_drafter_loss,
)
from myron.recipes.rl_grpo import (
    GrpoGroupPromptBatch,
    OnlineGrpoRecipe,
    apply_dapo_overlong_penalty,
    compute_group_advantages,
    compute_rl_policy_loss,
    make_hf_kv_rollout_generator,
    mask_post_eos_labels,
)
from myron.recipes.sft_pref import PreferenceBatch, SftBatch, SftPreferenceRecipe, compute_smpo_loss

__all__ = [
    "AudioRnntBatch",
    "DrafterAnchorBatch",
    "GrpoGroupPromptBatch",
    "NudgeHarvestSummary",
    "NudgePromptItem",
    "OfflineTopKBatch",
    "OfflineTopKDistillRecipe",
    "OnPolicyDistillBatch",
    "OnlineGrpoRecipe",
    "OnlineOnPolicyDistillRecipe",
    "PreferenceBatch",
    "RepairedTrace",
    "SftBatch",
    "SftPreferenceRecipe",
    "StreamingFastConformerRNNT",
    "StreamingRnntRecipe",
    "SurgicalNudgeHarvester",
    "TrilinearCandidateSelector",
    "ZeroKvDrafterRecipe",
    "ZeroKvTetherDrafter",
    "apply_dapo_overlong_penalty",
    "build_multichunk_streaming_mask",
    "compute_dpace_drafter_loss",
    "compute_group_advantages",
    "compute_rl_policy_loss",
    "compute_smpo_loss",
    "compute_verifiable_asr_reward",
    "encode_repaired_traces_to_batches",
    "make_hf_kv_rollout_generator",
    "mask_post_eos_labels",
    "shard_to_offline_batch",
    "word_error_rate_tokens",
]
