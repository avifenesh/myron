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
    def __init__(self, base, *, rank=16, labels=18, checkpoint=True, last_layers=None):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        n = len(base.layers)
        depth = n if last_layers is None else last_layers
        if not 0 < depth <= n or rank < 1 or labels < 2:
            raise ValueError("Invalid layer count, LoRA rank or label count")
        if checkpoint:
            base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        lora = LoraConfig(
            r=rank, lora_alpha=2 * rank, lora_dropout=0., bias="none",
            target_modules=list(TARGETS), layers_to_transform=list(range(n - depth, n)),
            layers_pattern="layers",
        )
        self.backbone = get_peft_model(base, lora)
        self.manifest_sha256 = getattr(base, "drinkme_manifest_sha256", None)
        self.head = nn.Linear(base.config.hidden_size, labels, device=next(base.parameters()).device,
                              dtype=torch.float32)

    def forward(self, input_ids, attention_mask, labels=None):
        with torch.autocast(input_ids.device.type, dtype=torch.bfloat16, enabled=input_ids.is_cuda):
            hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask,
                                   use_cache=False).last_hidden_state
        mask = attention_mask.unsqueeze(-1)
        pooled = (hidden.float() * mask).sum(1) / mask.sum(1).clamp_min(1)
        logits = self.head(pooled)
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return {"loss": loss, "logits": logits}
