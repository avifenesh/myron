"""Reproducible multi-architecture onboarding verification benchmark.

Runs `onboard_model` across 6 distinct architectures (dense Qwen3 GQA, dense Llama,
3D Sparse-MoE Qwen3Moe, split-expert Mixtral MoE, a custom non-allowlisted causal LM,
and a sharded hybrid VLM with linear-recurrent + MLA + MoE + MTP layers) plus 2
negative safety controls (cross-row conv leak and non-unit residual fusion trap),
writing sanitized results to `benchmarks/receipts/general_model_onboarding.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from safetensors.torch import save_file
from torch import nn
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    MixtralConfig,
    MixtralForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    Qwen3MoeConfig,
    Qwen3MoeForCausalLM,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from myron.backends.torch_cuda.kernels.fused_decoder import fuse_decoder_layers
from myron.hf import wrap_hf_causal_lm
from myron.onboard import onboard_model
from myron.recipes.signature_varlen import probe_packed_varlen


class _CustomRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.variance_epsilon) * self.weight.float()).to(
            x.dtype
        )


class _CustomRotary(nn.Module):
    def __init__(self, head_dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inv = 1.0 / (
            self.theta ** (torch.arange(0, self.head_dim, 2, device=x.device, dtype=torch.float32) / self.head_dim)
        )
        ang = position_ids.float().unsqueeze(-1) * inv.view(1, 1, -1)
        emb = torch.cat((ang, ang), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


def _apply_neox_rope(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = t.shape[-1] // 2
    a, b = t[..., :half].float(), t[..., half:].float()
    c, s = cos.unsqueeze(1)[..., :half].float(), sin.unsqueeze(1)[..., :half].float()
    return torch.cat((a * c - b * s, b * c + a * s), dim=-1).to(t.dtype)


class _CustomSelfAttn(nn.Module):
    def __init__(self, cfg: Any, *, leak_conv: bool = False) -> None:
        super().__init__()
        self.config = cfg
        self.is_causal = True
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_kv_heads
        self.head_dim = cfg.head_dim
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = 0.0
        h = cfg.hidden_size
        self.q_proj = nn.Linear(h, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(h, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(h, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, h, bias=False)
        self.leak_conv = nn.Conv1d(h, h, kernel_size=2, bias=False) if leak_conv else None
        if self.leak_conv is not None:
            nn.init.constant_(self.leak_conv.weight, 0.25)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Any = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if self.leak_conv is not None and hidden_states.shape[1] > 1:
            padded = torch.nn.functional.pad(hidden_states.transpose(1, 2), (1, 0))
            hidden_states = hidden_states + self.leak_conv(padded).transpose(1, 2)
        b, t, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        if position_embeddings is not None:
            cos, sin = position_embeddings
            q = _apply_neox_rope(q, cos, sin)
            k = _apply_neox_rope(k, cos, sin)
        impl = getattr(self.config, "_attn_implementation", "sdpa")
        if impl in ALL_ATTENTION_FUNCTIONS:
            out, _ = ALL_ATTENTION_FUNCTIONS[impl](
                self, q, k, v, attention_mask, scaling=self.scaling, dropout=0.0, **kwargs
            )
        else:
            rep = self.num_heads // self.num_kv_heads
            ke = k.repeat_interleave(rep, dim=1) if rep > 1 else k
            ve = v.repeat_interleave(rep, dim=1) if rep > 1 else v
            out = torch.nn.functional.scaled_dot_product_attention(
                q, ke, ve, is_causal=True, scale=self.scaling
            ).transpose(1, 2)
        return self.o_proj(out.reshape(b, t, self.num_heads * self.head_dim))


class _CustomSwiGLU(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _CustomDecoderLayer(nn.Module):
    def __init__(self, cfg: Any, *, leak_conv: bool = False, residual_scale: float = 1.0) -> None:
        super().__init__()
        self.input_layernorm = _CustomRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = _CustomSelfAttn(cfg, leak_conv=leak_conv)
        self.post_attention_layernorm = _CustomRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = _CustomSwiGLU(cfg.hidden_size, cfg.intermediate_size)
        self.residual_scale = residual_scale
        self.gradient_checkpointing = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Any = None,
        position_ids: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        h = self.residual_scale * hidden_states + self.self_attn(
            self.input_layernorm(hidden_states),
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            **kwargs,
        )
        return self.residual_scale * h + self.mlp(self.post_attention_layernorm(h))


class CustomStandaloneTrunk(nn.Module):
    def __init__(self, cfg: Any, *, leak_conv: bool = False, residual_scale: float = 1.0) -> None:
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.rotary_emb = _CustomRotary(cfg.head_dim, cfg.rope_theta)
        self.layers = nn.ModuleList(
            [
                _CustomDecoderLayer(cfg, leak_conv=leak_conv, residual_scale=residual_scale)
                for _ in range(cfg.num_hidden_layers)
            ]
        )
        self.norm = _CustomRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        attention_mask: Any = None,
        output_hidden_states: bool = False,
        **kwargs: Any,
    ) -> Any:
        h = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if position_ids is None:
            position_ids = torch.arange(h.shape[1], device=h.device).unsqueeze(0)
        pe = self.rotary_emb(h, position_ids)
        states = [h] if output_hidden_states else []
        for layer in self.layers:
            h = layer(h, attention_mask=attention_mask, position_ids=position_ids, position_embeddings=pe, **kwargs)
            if output_hidden_states:
                states.append(h)
        h = self.norm(h)
        return SimpleNamespace(last_hidden_state=h, hidden_states=tuple(states) if output_hidden_states else None)


class CustomStandaloneCausalLM(nn.Module):
    def __init__(self, *, leak_conv: bool = False, residual_scale: float = 1.0) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            _name_or_path="synthetic://custom_standalone_causal_lm",
            model_type="custom_standalone",
            architectures=["CustomStandaloneCausalLM"],
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=256,
            rope_theta=10000.0,
            rms_norm_eps=1e-6,
            tie_word_embeddings=False,
            is_causal=True,
            attention_dropout=0.0,
            sliding_window=None,
            output_attentions=False,
            _attn_implementation="sdpa",
        )
        self.model = CustomStandaloneTrunk(self.config, leak_conv=leak_conv, residual_scale=residual_scale)
        self.lm_head = nn.Linear(64, 256, bias=False)

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Linear:
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
        out = self.model(input_ids=input_ids, **kwargs)
        return SimpleNamespace(logits=self.lm_head(out.last_hidden_state))


def _write_hybrid_vlm_checkpoint(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    hidden, moe_inter, experts, vocab = 256, 256, 8, 512
    cfg = {
        "architectures": ["SyntheticHybridVLForConditionalGeneration"],
        "model_type": "synthetic_hybrid_vl",
        "vision_config": {"hidden_size": 128, "num_hidden_layers": 2},
        "text_config": {
            "model_type": "synthetic_hybrid_text",
            "hidden_size": hidden,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "kv_lora_rank": 64,
            "qk_rope_head_dim": 32,
            "vocab_size": vocab,
            "num_local_experts": experts,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": moe_inter,
            "layer_types": [
                "linear_attention",
                "full_attention",
                "linear_attention",
                "mla_attention",
                "linear_attention",
                "full_attention",
            ],
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tensors: dict[str, torch.Tensor] = {
        "visual.patch_embed.proj.weight": torch.zeros((128, 64), dtype=torch.bfloat16),
        "multi_modal_projector.linear.weight": torch.zeros((hidden, 128), dtype=torch.bfloat16),
        "language_model.model.embed_tokens.weight": torch.zeros((vocab, hidden), dtype=torch.bfloat16),
        "language_model.model.norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
        "language_model.lm_head.weight": torch.zeros((vocab, hidden), dtype=torch.bfloat16),
        "mtp.layers.0.self_attn.q_proj.weight": torch.zeros((256, hidden), dtype=torch.bfloat16),
    }
    for i, ltype in enumerate(cfg["text_config"]["layer_types"]):
        p = f"language_model.model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)
        if ltype == "linear_attention":
            tensors[f"{p}.linear_attn.in_proj_qkvz.weight"] = torch.zeros((512, hidden), dtype=torch.bfloat16)
            tensors[f"{p}.linear_attn.in_proj_ba.weight"] = torch.zeros((8, hidden), dtype=torch.float32)
            tensors[f"{p}.linear_attn.out_proj.weight"] = torch.zeros((hidden, 128), dtype=torch.bfloat16)
        elif ltype == "mla_attention":
            tensors[f"{p}.self_attn.q_a_proj.weight"] = torch.zeros((128, hidden), dtype=torch.bfloat16)
            tensors[f"{p}.self_attn.q_b_proj.weight"] = torch.zeros((256, 128), dtype=torch.bfloat16)
            tensors[f"{p}.self_attn.kv_a_proj_with_mqa.weight"] = torch.zeros((96, hidden), dtype=torch.bfloat16)
            tensors[f"{p}.self_attn.kv_b_proj.weight"] = torch.zeros((256, 64), dtype=torch.bfloat16)
            tensors[f"{p}.self_attn.o_proj.weight"] = torch.zeros((hidden, 256), dtype=torch.bfloat16)
        else:
            tensors[f"{p}.self_attn.q_proj.weight"] = torch.zeros((256, hidden), dtype=torch.bfloat16)
            tensors[f"{p}.self_attn.k_proj.weight"] = torch.zeros((128, hidden), dtype=torch.bfloat16)
            tensors[f"{p}.self_attn.v_proj.weight"] = torch.zeros((128, hidden), dtype=torch.bfloat16)
            tensors[f"{p}.self_attn.o_proj.weight"] = torch.zeros((hidden, 256), dtype=torch.bfloat16)
        tensors[f"{p}.mlp.gate.weight"] = torch.zeros((experts, hidden), dtype=torch.bfloat16)
        tensors[f"{p}.mlp.experts.gate_up_proj"] = torch.zeros((experts, 2 * moe_inter, hidden), dtype=torch.bfloat16)
        tensors[f"{p}.mlp.experts.down_proj"] = torch.zeros((experts, hidden, moe_inter), dtype=torch.bfloat16)
    save_file(tensors, str(root / "model.safetensors"))
    return root


def _sanitize_receipt(rec: dict[str, Any], canonical_id: str) -> dict[str, Any]:
    out = json.loads(json.dumps(rec))
    out["model_id"] = canonical_id
    out["topology"]["model_id"] = canonical_id
    out["topology"]["source"] = f"synthetic://{canonical_id}"
    return out


def run_benchmark() -> dict[str, Any]:
    t0 = time.monotonic()
    torch.manual_seed(20270102)
    results: dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        # 1. Dense GQA Qwen3
        q3_dir = root / "qwen3_dense_gqa"
        Qwen3ForCausalLM(
            Qwen3Config(
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=32,
                vocab_size=512,
                tie_word_embeddings=False,
            )
        ).to(torch.bfloat16).save_pretrained(q3_dir)
        results["qwen3_dense_gqa"] = _sanitize_receipt(
            onboard_model(q3_dir, policy="balanced-mxfp8", door="rtx4090-24g"),
            "qwen3_dense_gqa",
        )

        # 2. Dense Llama
        llama_dir = root / "llama_dense"
        LlamaForCausalLM(
            LlamaConfig(
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                vocab_size=512,
            )
        ).to(torch.bfloat16).save_pretrained(llama_dir)
        results["llama_dense"] = _sanitize_receipt(
            onboard_model(llama_dir, policy="mlx-q4", door="rtx5090-32g"),
            "llama_dense",
        )

        # 3. 3D Sparse-MoE Qwen3Moe
        q3moe_dir = root / "qwen3_moe_3d"
        Qwen3MoeForCausalLM(
            Qwen3MoeConfig(
                hidden_size=128,
                intermediate_size=256,
                moe_intermediate_size=128,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=32,
                num_experts=4,
                num_experts_per_tok=2,
                vocab_size=512,
            )
        ).to(torch.bfloat16).save_pretrained(q3moe_dir)
        results["qwen3_moe_3d"] = _sanitize_receipt(
            onboard_model(q3moe_dir, policy="nvfp4-blackwell", door="rtx5090-32g"),
            "qwen3_moe_3d",
        )

        # 4. Split-expert Sparse-MoE Mixtral
        mix_dir = root / "mixtral_moe_split"
        MixtralForCausalLM(
            MixtralConfig(
                hidden_size=128,
                intermediate_size=128,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_local_experts=4,
                num_experts_per_tok=2,
                vocab_size=512,
            )
        ).to(torch.bfloat16).save_pretrained(mix_dir)
        results["mixtral_moe_split"] = _sanitize_receipt(
            onboard_model(mix_dir, policy="balanced-mxfp8", door="2x-spark-1m"),
            "mixtral_moe_split",
        )

        # 5. Custom non-allowlisted causal LM (live nn.Module outside PACKED_VARLEN_TRUNKS & FUSED_LAYERS)
        custom_lm = CustomStandaloneCausalLM().eval()
        results["custom_standalone_causal_lm"] = _sanitize_receipt(
            onboard_model(custom_lm, policy="w8-lossless-head", door="rtx4090-24g"),
            "custom_standalone_causal_lm",
        )

        # 6. Hybrid VLM + Linear Recurrent + MLA + MoE + MTP checkpoint (header-only preflight)
        hyb_dir = _write_hybrid_vlm_checkpoint(root / "hybrid_vlm_recurrent_mla_moe")
        results["hybrid_vlm_recurrent_mla_moe"] = _sanitize_receipt(
            onboard_model(
                hyb_dir,
                policy="balanced-mxfp8",
                door="2x-spark-1m",
                run_training_gates=False,
                run_quant_kl=False,
            ),
            "hybrid_vlm_recurrent_mla_moe",
        )

    # Negative Control A: planted cross-row causal conv must fail packed_varlen probe
    leaky_lm = CustomStandaloneCausalLM(leak_conv=True).eval()
    leak_probe = probe_packed_varlen(leaky_lm.model, force=True)

    # Negative Control B: planted non-unit residual scale must fail layer fusion parity gate
    scaled_lm = CustomStandaloneCausalLM(residual_scale=0.5)
    wrapped_scaled = wrap_hf_causal_lm(
        scaled_lm, lora_r=4, lora_alpha=8.0, dtype=torch.float32, device="cpu", load_tokenizer=False
    )
    scaled_fused_count = fuse_decoder_layers(wrapped_scaled.trunk)

    controls = {
        "conv_cross_row_leak_control": {
            "expected_rejected": True,
            "passed_varlen": leak_probe.passed,
            "leak_across": leak_probe.leak_across,
            "unpacked_max_err": leak_probe.unpacked_max_err,
            "reason": leak_probe.reason,
        },
        "scaled_residual_fusion_control": {
            "expected_rejected": True,
            "fused_layers": scaled_fused_count,
            "total_layers": len(wrapped_scaled.trunk.layers),
        },
    }

    all_passed = (
        all(r["ready"] for r in results.values())
        and results["qwen3_dense_gqa"]["training_gates"]["fusion"]["fused_layers"] == 4
        and results["qwen3_moe_3d"]["training_gates"]["fusion"]["fused_layers"] == 4
        and results["mixtral_moe_split"]["training_gates"]["fusion"]["fused_layers"] == 4
        and results["custom_standalone_causal_lm"]["training_gates"]["fusion"]["fused_layers"] == 3
        and results["custom_standalone_causal_lm"]["capabilities"]["packed_varlen"] is True
        and results["hybrid_vlm_recurrent_mla_moe"]["drafter_plan"]["selected_kv_taps"] == [1, 3, 5]
        and leak_probe.passed is False
        and scaled_fused_count == 0
    )

    payload = {
        "benchmark": "general_model_onboarding",
        "environment": {
            "device": "cpu",
            "torch_version": torch.__version__,
            "deterministic_seed": 20270102,
        },
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "all_gates_passed": all_passed,
        "models": results,
        "negative_controls": controls,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    payload["payload_sha256"] = digest
    if not all_passed:
        raise RuntimeError("One or more general model onboarding verification gates failed")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "-o",
        "--out",
        default="benchmarks/receipts/general_model_onboarding.json",
        help="Output receipt JSON path",
    )
    args = ap.parse_args()
    payload = run_benchmark()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote verified onboarding receipt ({len(payload['models'])} models + 2 controls) to {out_path}")
    print(f"payload_sha256: {payload['payload_sha256']}")


if __name__ == "__main__":
    main()
