"""Composable post-training recipes implementing TaskRecipe."""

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
from myron.recipes.sft_pref import PreferenceBatch, SftBatch, SftPreferenceRecipe, compute_smpo_loss

__all__ = [
    "NudgeHarvestSummary",
    "NudgePromptItem",
    "OfflineTopKBatch",
    "OfflineTopKDistillRecipe",
    "OnPolicyDistillBatch",
    "OnlineOnPolicyDistillRecipe",
    "PreferenceBatch",
    "RepairedTrace",
    "SftBatch",
    "SftPreferenceRecipe",
    "SurgicalNudgeHarvester",
    "compute_smpo_loss",
    "encode_repaired_traces_to_batches",
    "shard_to_offline_batch",
]
