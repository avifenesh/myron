"""Composable post-training recipes implementing TaskRecipe."""

from myron.recipes.asr_nbest import (
    AsrNBestRecipe,
    NBestBatch,
    NBestHypothesis,
    NBestInputs,
    NBestRescorer,
    expected_word_edit_loss,
    prepare_nbest_batch,
    prepare_nbest_inputs,
)
from myron.recipes.audio_mm import (
    AudioRnntBatch,
    StreamingFastConformerRNNT,
    StreamingRnntRecipe,
    build_multichunk_streaming_mask,
    compute_verifiable_asr_reward,
    word_edit_count,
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
from myron.recipes.orthogonal_signature import (
    MultiDepthSpanReadout,
    OrthogonalSignatureClassifier,
    OrthogonalSignatureHead,
    OrthogonalSignatureRecipe,
    SignatureBatch,
    compute_orthogonal_signature_loss,
    damped_sinkhorn_logprobs,
    macro_balanced_accuracy,
    trained_prompt_repulsion_logprobs,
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
from myron.recipes.routed_likelihood import (
    RoutedAuthorCausalLM,
    RoutedLikelihoodBatch,
    RoutedLikelihoodRecipe,
    RoutedLoRALinear,
    compute_routed_likelihood_loss,
)
from myron.recipes.sft_pref import PreferenceBatch, SftBatch, SftPreferenceRecipe, compute_smpo_loss

__all__ = [
    "AsrNBestRecipe",
    "AudioRnntBatch",
    "DrafterAnchorBatch",
    "GrpoGroupPromptBatch",
    "NBestBatch",
    "NBestHypothesis",
    "NBestInputs",
    "NBestRescorer",
    "NudgeHarvestSummary",
    "NudgePromptItem",
    "OfflineTopKBatch",
    "OfflineTopKDistillRecipe",
    "OnPolicyDistillBatch",
    "OnlineGrpoRecipe",
    "OnlineOnPolicyDistillRecipe",
    "PreferenceBatch",
    "RepairedTrace",
    "compute_routed_likelihood_loss",
    "RoutedLoRALinear",
    "RoutedLikelihoodRecipe",
    "RoutedLikelihoodBatch",
    "RoutedAuthorCausalLM",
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
    "expected_word_edit_loss",
    "make_hf_kv_rollout_generator",
    "mask_post_eos_labels",
    "prepare_nbest_batch",
    "prepare_nbest_inputs",
    "shard_to_offline_batch",
    "word_edit_count",
    "word_error_rate_tokens",
]
