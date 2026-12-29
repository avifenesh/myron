"""Rank-16 PEFT and a single supervised readout, without language-model logits."""

import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


TARGETS = ("q_proj", "v_proj", "out_proj")


def configure_attention(name):
    """Select an upstream FLA tile before Transformers imports the CUDA kernels."""
    if name == "q4" and torch.cuda.get_device_capability() == (8, 0):
        # Cold autotuning includes large spilling candidates that can exhaust a
        # 40 GB A100 with the whole model loaded, even at 512 tokens.
        if "FLA_CACHE_MODE" not in os.environ and "FLA_CONFIG_DIR" not in os.environ:
            os.environ["FLA_CONFIG_DIR"] = str(Path(__file__).with_name("sm80"))
            os.environ["FLA_CACHE_MODE"] = "default"


class Classifier(nn.Module):
    def __init__(self, base, *, rank=16, labels=18, checkpoint=True, last_layers=None, pool_layers=None):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        n = len(base.layers)
        depth = n if last_layers is None else last_layers
        if not 0 < depth <= n or rank < 1 or labels < 2:
            raise ValueError("Invalid layer count, LoRA rank or label count")
        # None keeps the original readout: the masked mean of the final hidden state.
        # Otherwise pool these hidden-state indices (0 is the embedding output, n the
        # last block) and concatenate them, each scaled to unit RMS so no layer's
        # magnitude dominates. The readout adds no trainable parameters.
        if pool_layers is not None:
            pool_layers = tuple(int(i) for i in pool_layers)
            if not pool_layers or len(set(pool_layers)) != len(pool_layers) or not all(
                    0 <= i <= n for i in pool_layers):
                raise ValueError(f"Pool layers must be distinct hidden-state indices from 0 to {n}")
        self.pool_layers = pool_layers
        lora = LoraConfig(
            r=rank, lora_alpha=2 * rank, lora_dropout=0., bias="none",
            target_modules=list(TARGETS), layers_to_transform=list(range(n - depth, n)),
            layers_pattern="layers",
        )
        self.backbone = get_peft_model(base, lora)
        if checkpoint:
            # Enabling also makes the embedding output require grad, which only reentrant checkpointing needs.
            # Left on, it back-propagates every block below the first adapter. PEFT adds the same hook again
            # to a model that already checkpoints, so wrap first: the one call below then removes it.
            base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
            base.disable_input_require_grads()
        self.manifest_sha256 = getattr(base, "drinkme_manifest_sha256", None)
        # Qwen4 carries hc_count residual streams side by side and mixes them into one after the last
        # block, so each of its earlier hidden states is hc_count times wider than the final one.
        streams = getattr(base.config, "hc_count", 1)
        width = base.config.hidden_size * (
            1 if pool_layers is None else sum(1 if i == n else streams for i in pool_layers))
        self.head = nn.Linear(width, labels, device=next(base.parameters()).device, dtype=torch.float32)

    def forward(self, input_ids, attention_mask, labels=None):
        mask = attention_mask.unsqueeze(-1)
        if self.pool_layers is None:
            with torch.autocast(input_ids.device.type, dtype=torch.bfloat16, enabled=input_ids.is_cuda):
                hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                                       use_cache=False).last_hidden_state
            pooled = (hidden.float() * mask).sum(1) / mask.sum(1).clamp_min(1)
        else:
            with torch.autocast(input_ids.device.type, dtype=torch.bfloat16, enabled=input_ids.is_cuda):
                states = self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False,
                                       output_hidden_states=True).hidden_states
            parts = []
            for i in self.pool_layers:
                part = (states[i].float() * mask).sum(1) / mask.sum(1).clamp_min(1)
                parts.append(part * torch.rsqrt(part.pow(2).mean(-1, keepdim=True) + 1e-6))
            pooled = torch.cat(parts, -1)
        logits = self.head(pooled)
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return {"loss": loss, "logits": logits}
