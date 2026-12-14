"""Composable post-training recipes implementing TaskRecipe."""

from kiln.recipes.sft_pref import PreferenceBatch, SftBatch, SftPreferenceRecipe, compute_smpo_loss

__all__ = ["PreferenceBatch", "SftBatch", "SftPreferenceRecipe", "compute_smpo_loss"]
