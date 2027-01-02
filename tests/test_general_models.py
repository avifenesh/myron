"""Tests for general multi-architecture model support across Myron."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from myron.quant.cli import main as quant_main
from myron.quant.doors import DOORS
from myron.quant.ledger import evaluate_recipe
from myron.quant.solver import RecursiveQuantSolver


def _write_dense_gqa_ckpt(root: Path, *, hidden: int = 256, inter: int = 512, layers: int = 4, vocab: int = 1024) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": hidden // 4,
        "vocab_size": vocab,
        "tie_word_embeddings": False,
        "rms_norm_eps": 1e-6,
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.zeros((vocab, hidden), dtype=torch.bfloat16),
        "model.norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros((vocab, hidden), dtype=torch.bfloat16),
    }
    hd = hidden // 4
    for i in range(layers):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.q_proj.weight"] = torch.zeros((4 * hd, hidden), dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.k_proj.weight"] = torch.zeros((2 * hd, hidden), dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.v_proj.weight"] = torch.zeros((2 * hd, hidden), dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.o_proj.weight"] = torch.zeros((hidden, 4 * hd), dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.q_norm.weight"] = torch.ones((hd,), dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.k_norm.weight"] = torch.ones((hd,), dtype=torch.bfloat16)
        tensors[f"{p}.mlp.gate_proj.weight"] = torch.zeros((inter, hidden), dtype=torch.bfloat16)
        tensors[f"{p}.mlp.up_proj.weight"] = torch.zeros((inter, hidden), dtype=torch.bfloat16)
        tensors[f"{p}.mlp.down_proj.weight"] = torch.zeros((hidden, inter), dtype=torch.bfloat16)
    save_file(tensors, str(root / "model.safetensors"))
    return root


def _write_hybrid_moe_vlm_ckpt(root: Path) -> Path:
    """Synthetic sharded VLM + hybrid (linear recurrent + MLA/full attention) + fused-3D MoE + MTP checkpoint."""
    root.mkdir(parents=True, exist_ok=True)
    hidden = 256
    moe_inter = 256
    experts = 8
    vocab = 1024
    cfg = {
        "architectures": ["SyntheticHybridVLForConditionalGeneration"],
        "model_type": "synthetic_hybrid_vl",
        "vision_config": {"hidden_size": 128, "num_hidden_layers": 2},
        "text_config": {
            "model_type": "synthetic_hybrid_text",
            "hidden_size": hidden,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "kv_lora_rank": 64,
            "qk_rope_head_dim": 32,
            "vocab_size": vocab,
            "num_local_experts": experts,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": moe_inter,
            "layer_types": ["linear_attention", "full_attention", "linear_attention", "mla_attention"],
            "linear_num_key_heads": 4,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
        },
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    shard1: dict[str, torch.Tensor] = {
        "visual.patch_embed.proj.weight": torch.zeros((128, 64), dtype=torch.bfloat16),
        "multi_modal_projector.linear.weight": torch.zeros((hidden, 128), dtype=torch.bfloat16),
        "language_model.model.embed_tokens.weight": torch.zeros((vocab, hidden), dtype=torch.bfloat16),
        "language_model.model.norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
        "language_model.lm_head.weight": torch.zeros((vocab, hidden), dtype=torch.bfloat16),
    }
    shard2: dict[str, torch.Tensor] = {}
    for i, ltype in enumerate(cfg["text_config"]["layer_types"]):
        p = f"language_model.model.layers.{i}"
        shard2[f"{p}.input_layernorm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)
        shard2[f"{p}.post_attention_layernorm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)
        if ltype == "linear_attention":
            shard2[f"{p}.linear_attn.in_proj_qkvz.weight"] = torch.zeros((512, hidden), dtype=torch.bfloat16)
            shard2[f"{p}.linear_attn.in_proj_ba.weight"] = torch.zeros((8, hidden), dtype=torch.float32)
            shard2[f"{p}.linear_attn.out_proj.weight"] = torch.zeros((hidden, 128), dtype=torch.bfloat16)
        elif ltype == "mla_attention":
            shard2[f"{p}.self_attn.q_a_proj.weight"] = torch.zeros((128, hidden), dtype=torch.bfloat16)
            shard2[f"{p}.self_attn.q_b_proj.weight"] = torch.zeros((256, 128), dtype=torch.bfloat16)
            shard2[f"{p}.self_attn.kv_a_proj_with_mqa.weight"] = torch.zeros((96, hidden), dtype=torch.bfloat16)
            shard2[f"{p}.self_attn.kv_b_proj.weight"] = torch.zeros((256, 64), dtype=torch.bfloat16)
            shard2[f"{p}.self_attn.o_proj.weight"] = torch.zeros((hidden, 256), dtype=torch.bfloat16)
        else:
            shard2[f"{p}.self_attn.q_proj.weight"] = torch.zeros((256, hidden), dtype=torch.bfloat16)
            shard2[f"{p}.self_attn.k_proj.weight"] = torch.zeros((128, hidden), dtype=torch.bfloat16)
            shard2[f"{p}.self_attn.v_proj.weight"] = torch.zeros((128, hidden), dtype=torch.bfloat16)
            shard2[f"{p}.self_attn.o_proj.weight"] = torch.zeros((hidden, 256), dtype=torch.bfloat16)
        shard2[f"{p}.mlp.gate.weight"] = torch.zeros((experts, hidden), dtype=torch.bfloat16)
        shard2[f"{p}.mlp.experts.gate_up_proj"] = torch.zeros((experts, 2 * moe_inter, hidden), dtype=torch.bfloat16)
        shard2[f"{p}.mlp.experts.down_proj"] = torch.zeros((experts, hidden, moe_inter), dtype=torch.bfloat16)
        shard2[f"{p}.mlp.shared_expert.gate_proj.weight"] = torch.zeros((moe_inter, hidden), dtype=torch.bfloat16)
        shard2[f"{p}.mlp.shared_expert.up_proj.weight"] = torch.zeros((moe_inter, hidden), dtype=torch.bfloat16)
        shard2[f"{p}.mlp.shared_expert.down_proj.weight"] = torch.zeros((hidden, moe_inter), dtype=torch.bfloat16)

    shard2["mtp.layers.0.self_attn.q_proj.weight"] = torch.zeros((256, hidden), dtype=torch.bfloat16)
    shard2["mtp.layers.0.mlp.gate_proj.weight"] = torch.zeros((512, hidden), dtype=torch.bfloat16)

    save_file(shard1, str(root / "model-00001-of-00002.safetensors"))
    save_file(shard2, str(root / "model-00002-of-00002.safetensors"))
    weight_map = {
        **{k: "model-00001-of-00002.safetensors" for k in shard1},
        **{k: "model-00002-of-00002.safetensors" for k in shard2},
    }
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2),
        encoding="utf-8",
    )
    return root


def test_topology_header_only_dense_and_solver(tmp_path: Path) -> None:
    from myron.quant.topology import inspect_model_topology, plan_role_quantization

    ckpt = _write_dense_gqa_ckpt(tmp_path / "dense_qwen3")
    topo = inspect_model_topology(ckpt)

    assert topo.is_moe is False
    assert topo.num_layers == 4
    assert topo.hidden_size == 256
    assert topo.vocab_size == 1024
    assert topo.expert_layout == "none"
    assert topo.layer_types == ("full_attn", "full_attn", "full_attn", "full_attn")
    assert topo.kv_bytes_per_token_fp8 == 4 * 2 * 2 * 64
    assert topo.role_bytes["embedding"] == 1024 * 256 * 2
    assert topo.role_bytes["lm_head"] == 1024 * 256 * 2
    assert topo.role_bytes["full_attn"] > 0
    assert topo.role_bytes["dense_ffn"] > 0
    assert topo.role_bytes.get("routed_expert", 0) == 0

    spec = topo.to_model_spec()
    assert spec.is_moe is False
    assert spec.total_routed_params == 0

    door = DOORS["rtx4090-24g"]
    solver = RecursiveQuantSolver(door=door, model=spec)
    res = solver.solve(max_rounds=2)
    assert res.recommended is not None
    rec, led = res.recommended
    assert led.feasible
    assert led.routed_gib_per_rank == 0.0
    assert led.dense_gib_per_rank > 0.0
    assert evaluate_recipe(rec, door, spec).est_kl_proxy == pytest.approx(led.est_kl_proxy)

    plan = plan_role_quantization(topo, policy="mlx-q4", door=DOORS["m5pro-64g-256k"])
    assert plan["door_fit"]["fits"] is True
    assert plan["planned_weight_bytes"] < topo.total_bytes


def test_topology_hybrid_moe_vlm_and_cli(tmp_path: Path) -> None:
    from myron.quant.topology import inspect_model_topology

    ckpt = _write_hybrid_moe_vlm_ckpt(tmp_path / "hybrid_moe")
    topo = inspect_model_topology(ckpt)

    assert topo.is_moe is True
    assert topo.expert_layout == "fused_3d"
    assert topo.num_routed_experts == 8
    assert topo.top_k_experts == 2
    assert topo.moe_interm_size == 256
    assert topo.routed_proj_count == 3
    assert topo.has_vision is True
    assert topo.has_mtp is True
    assert topo.layer_types == ("linear_recurrent", "full_attn", "linear_recurrent", "mla_attn")
    # Layer 1 full_attn: 2 * 2 * 64 = 256 B; Layer 3 mla_attn: kv_lora_rank(64) + qk_rope_head_dim(32) = 96 B -> 352 B/tok FP8
    assert topo.kv_bytes_per_token_fp8 == 256 + 96
    assert topo.recurrent_state_bytes_fp32 == 2 * (4 * 32 * 32 * 4)
    assert topo.role_bytes["vision_tower"] > 0
    assert topo.role_bytes["linear_recurrent"] > 0
    assert topo.role_bytes["mla_or_dsa_attn"] > 0
    assert topo.role_bytes["routed_expert"] > 0
    assert topo.role_bytes["shared_expert"] > 0
    assert topo.role_bytes["moe_router"] > 0
    assert topo.role_bytes["mtp"] > 0

    inspect_out = tmp_path / "inspect.json"
    rc = quant_main(["inspect", str(ckpt), "--policy", "balanced-mxfp8", "--door", "rtx5090-32g", "-o", str(inspect_out)])
    assert rc == 0
    payload = json.loads(inspect_out.read_text(encoding="utf-8"))
    assert payload["topology"]["expert_layout"] == "fused_3d"
    assert payload["role_plan"]["door_fit"]["fits"] is True

    solve_out = tmp_path / "solve_plan.json"
    rc_solve = quant_main(["solve", "--ckpt", str(ckpt), "--door", "rtx5090-32g", "--rounds", "2", "-o", str(solve_out)])
    assert rc_solve == 0
    solved = json.loads(solve_out.read_text(encoding="utf-8"))
    assert solved["ledger"]["feasible"] is True
    assert len(solved["layers"]) == 4


def test_streaming_kl_evaluator_live_and_checkpoint(tmp_path: Path) -> None:
    from transformers import (
        Qwen3Config,
        Qwen3ForCausalLM,
        Qwen3MoeConfig,
        Qwen3MoeForCausalLM,
    )

    from myron.quant.stream_eval import evaluate_streaming_kl, extract_special_token_map
    from myron.quant.topology import RoleQuantPolicy

    torch.manual_seed(7)
    cfg = Qwen3Config(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(cfg).to(torch.bfloat16).eval()
    ckpt_dir = tmp_path / "qwen3_tiny"
    model.save_pretrained(ckpt_dir)
    # Write synthetic tokenizer files to verify dynamic special-token discovery without hardcoded IDs.
    (ckpt_dir / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token": "<|bos|>",
                "eos_token": "<|im_end|>",
                "pad_token": "<|pad|>",
                "added_tokens_decoder": {
                    "250": {"content": "<|bos|>", "special": True},
                    "251": {"content": "<|im_end|>", "special": True},
                    "252": {"content": "<|pad|>", "special": True},
                    "253": {"content": "<think>", "special": True},
                    "254": {"content": "</think>", "special": True},
                    "255": {"content": "<tool_call>", "special": True},
                },
            }
        ),
        encoding="utf-8",
    )
    tok_map = extract_special_token_map(ckpt_dir)
    assert tok_map.eos_ids == (251,)
    assert tok_map.think_start_id == 253
    assert tok_map.think_end_id == 254
    assert 255 in tok_map.tool_call_ids
    assert set(tok_map.all_special_ids) >= {250, 251, 252, 253, 254, 255}

    rows = [[4, 19, 33, 71, 12, 88, 251], [9, 42, 17, 65, 104]]
    aggressive_4bit = RoleQuantPolicy(
        name="all-4bit",
        embedding="int4_g64",
        lm_head="int4_g64",
        full_attn="mxfp4",
        dense_ffn="mxfp4",
    )
    report_ckpt = evaluate_streaming_kl(
        ckpt_dir,
        rows,
        policies=["lossless-bf16", "balanced-mxfp8", aggressive_4bit],
        device="cpu",
        token_chunk_size=4,
    )
    assert report_ckpt["streaming_mode"] == "checkpoint_layer_stream"
    # Peak single-layer materialized bytes must stay strictly below total checkpoint bytes.
    assert 0 < report_ckpt["peak_stage_weight_bytes"] < report_ckpt["total_checkpoint_bytes"]

    lossless = report_ckpt["arms"]["lossless-bf16"]
    mxfp8 = report_ckpt["arms"]["balanced-mxfp8"]
    q4 = report_ckpt["arms"]["all-4bit"]

    assert lossless["mean_kl"] < 1e-6
    assert lossless["top1_agreement"] == 1.0
    assert 0.0 <= mxfp8["mean_kl"] < q4["mean_kl"]
    assert q4["evaluated_tokens"] == (len(rows[0]) - 1) + (len(rows[1]) - 1)

    # Verify live Sparse-MoE trunk also streams layer-by-layer cleanly.
    moe_cfg = Qwen3MoeConfig(
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        vocab_size=256,
    )
    moe_model = Qwen3MoeForCausalLM(moe_cfg).to(torch.bfloat16).eval()
    report_moe = evaluate_streaming_kl(
        moe_model,
        rows,
        policies=["lossless-bf16", "nvfp4-blackwell"],
        device="cpu",
    )
    assert report_moe["arms"]["lossless-bf16"]["mean_kl"] < 1e-6
    assert report_moe["arms"]["nvfp4-blackwell"]["mean_kl"] >= 0.0


def test_probe_packed_varlen_admits_custom_causal_and_rejects_leaks() -> None:
    from types import SimpleNamespace

    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    from myron.adapters import moe_qlora as mq
    from myron.recipes import signature_varlen as sv

    class _CustomAttn(nn.Module):
        def __init__(self, cfg: Any, *, leak_conv: bool = False) -> None:
            super().__init__()
            self.config = cfg
            self.is_causal = True
            self.head_dim = cfg.hidden_size // cfg.num_attention_heads
            self.num_heads = cfg.num_attention_heads
            self.scaling = self.head_dim ** -0.5
            self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.k_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.v_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.leak_conv = nn.Conv1d(cfg.hidden_size, cfg.hidden_size, kernel_size=2, padding=0, bias=False) if leak_conv else None
            if self.leak_conv is not None:
                nn.init.constant_(self.leak_conv.weight, 0.25)

        def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None, attention_mask: Any = None, **kwargs: Any) -> torch.Tensor:
            if self.leak_conv is not None and hidden_states.shape[1] > 1:
                padded = torch.nn.functional.pad(hidden_states.transpose(1, 2), (1, 0))
                hidden_states = hidden_states + self.leak_conv(padded).transpose(1, 2)
            b, t, d = hidden_states.shape
            q = self.q_proj(hidden_states).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(hidden_states).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(hidden_states).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
            impl = getattr(self.config, "_attn_implementation", "sdpa")
            if impl in ALL_ATTENTION_FUNCTIONS:
                attn_out, _ = ALL_ATTENTION_FUNCTIONS[impl](
                    self, q, k, v, attention_mask, scaling=self.scaling, dropout=0.0, **kwargs
                )
            else:
                attn_out = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scaling).transpose(1, 2)
            return self.o_proj(attn_out.reshape(b, t, d))

    class _CustomLayer(nn.Module):
        def __init__(self, cfg: Any, *, leak_conv: bool = False) -> None:
            super().__init__()
            self.self_attn = _CustomAttn(cfg, leak_conv=leak_conv)
            self.mlp = nn.Sequential(nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False))

        def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            h = hidden_states + self.self_attn(hidden_states, **kwargs)
            return h + self.mlp(h)

    class CustomCausalTrunk(nn.Module):
        def __init__(self, *, leak_conv: bool = False) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                hidden_size=32,
                num_hidden_layers=2,
                num_attention_heads=4,
                vocab_size=128,
                is_causal=True,
                attention_dropout=0.0,
                sliding_window=None,
                output_attentions=False,
                _attn_implementation="sdpa",
            )
            self.embed_tokens = nn.Embedding(128, 32)
            self.layers = nn.ModuleList([_CustomLayer(self.config, leak_conv=leak_conv) for _ in range(2)])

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
            states = [h] if output_hidden_states else []
            for layer in self.layers:
                h = layer(h, position_ids=position_ids, attention_mask=attention_mask, **kwargs)
                if output_hidden_states:
                    states.append(h)
            return SimpleNamespace(last_hidden_state=h, hidden_states=tuple(states) if output_hidden_states else None)

    torch.manual_seed(11)
    clean_trunk = CustomCausalTrunk(leak_conv=False).eval()
    assert type(clean_trunk).__name__ not in sv.PACKED_VARLEN_TRUNKS

    res_clean = sv.probe_packed_varlen(clean_trunk)
    assert res_clean.passed is True
    assert res_clean.leak_across == 0.0
    assert res_clean.leak_from_future == 0.0
    assert mq._supports_packed_varlen(clean_trunk) is True

    ids = torch.tensor([[5, 8, 13, 21, 0, 0], [3, 9, 0, 0, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 0, 0, 0, 0]])
    packed_out = sv.packed_varlen_states(clean_trunk, ids, mask, (0, 2), 0.0)
    assert packed_out is not None
    ref_row0 = clean_trunk(input_ids=ids[0:1, :4], output_hidden_states=True).hidden_states[-1][0]
    torch.testing.assert_close(packed_out[-1][0, :4], ref_row0, atol=1e-5, rtol=1e-5)

    leaky_trunk = CustomCausalTrunk(leak_conv=True).eval()
    res_leaky = sv.probe_packed_varlen(leaky_trunk)
    assert res_leaky.passed is False
    assert res_leaky.leak_across > 0.0 or res_leaky.unpacked_max_err > 1e-4
    assert mq._supports_packed_varlen(leaky_trunk) is False
    with pytest.raises(ValueError, match="CustomCausalTrunk"):
        sv.packed_varlen_states(leaky_trunk, ids, mask, (2,), 0.0)


def test_subblock_attention_fusion_on_sparse_moe_and_rejects_bad_residual() -> None:
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    from myron.backends.torch_cuda.kernels.fused_decoder import (
        fuse_decoder_layers,
        inspect_layer_fusion,
        unfuse_decoder_layers,
    )
    from myron.hf import wrap_hf_causal_lm

    torch.manual_seed(19)
    moe_cfg = Qwen3MoeConfig(
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        vocab_size=128,
        attn_implementation="sdpa",
    )
    moe_lm = Qwen3MoeForCausalLM(moe_cfg).to(torch.float32)
    wrapped = wrap_hf_causal_lm(
        moe_lm,
        lora_r=4,
        lora_alpha=8.0,
        lora_targets=("q_proj", "k_proj", "v_proj", "o_proj"),
        dtype=torch.float32,
        device="cpu",
        load_tokenizer=False,
    )
    with torch.no_grad():
        for name, p in wrapped.model.named_parameters():
            if name.endswith("lora_b"):
                p.normal_(0.0, 0.05)

    ids = torch.tensor([[3, 14, 29, 7, 41], [11, 22, 5, 18, 9]])
    wrapped.model.zero_grad(set_to_none=True)
    ref_out = wrapped.trunk(input_ids=ids).last_hidden_state
    ref_loss = ref_out.square().mean()
    ref_loss.backward()
    ref_grads = {n: p.grad.detach().clone() for n, p in wrapped.model.named_parameters() if p.grad is not None}

    info = inspect_layer_fusion(wrapped.trunk)
    assert info["attention_fusible"] == 2

    fused_n = fuse_decoder_layers(wrapped.trunk)
    assert fused_n == 2
    assert wrapped.trunk.layers[0]._myron_fused.mode == "attention"

    wrapped.model.zero_grad(set_to_none=True)
    got_out = wrapped.trunk(input_ids=ids).last_hidden_state
    got_loss = got_out.square().mean()
    got_loss.backward()
    torch.testing.assert_close(got_out, ref_out, atol=1e-5, rtol=1e-5)
    for name, g_ref in ref_grads.items():
        torch.testing.assert_close(dict(wrapped.model.named_parameters())[name].grad, g_ref, atol=1e-5, rtol=1e-5)

    unfuse_decoder_layers(wrapped.trunk)
    assert not hasattr(wrapped.trunk.layers[0], "_myron_fused")

    # Mutate layer 0 forward to use non-unit residual scaling; empirical parity gate must reject fusion.
    orig_fwd = wrapped.trunk.layers[0].forward

    def _scaled_residual_fwd(hidden_states: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        return 0.5 * hidden_states + orig_fwd(hidden_states, *args, **kwargs)

    wrapped.trunk.layers[0].forward = _scaled_residual_fwd
    assert fuse_decoder_layers(wrapped.trunk) == 1  # layer 0 rejected, layer 1 fused
    assert not hasattr(wrapped.trunk.layers[0], "_myron_fused")
    assert hasattr(wrapped.trunk.layers[1], "_myron_fused")
    unfuse_decoder_layers(wrapped.trunk)
    del wrapped.trunk.layers[0].forward


def test_drafter_target_taps_and_compact_vocab_across_models(tmp_path: Path) -> None:
    from myron.dflash2.model import D2Config, DFlash2
    from myron.drafter_targets import CompactDraftVocab, TargetTapAdapter
    from myron.quant.topology import inspect_model_topology
    from myron.tether.model import (
        TetherConfig,
        TetherModel,
        compact_head_rows,
        global_draft_topk,
    )

    hybrid_ckpt = _write_hybrid_moe_vlm_ckpt(tmp_path / "hybrid_target")
    hybrid_topo = inspect_model_topology(hybrid_ckpt)
    adapter = TargetTapAdapter.from_topology(hybrid_topo, num_taps=5)
    # Only layers 1 (full_attn) and 3 (mla_attn) carry attention KV caches; linear_recurrent layers 0 and 2 must be skipped.
    assert adapter.full_kv_layer_ids == (1, 3)
    assert adapter.recurrent_layer_ids == (0, 2)
    assert adapter.selected_kv_taps == (1, 3)

    dense_ckpt = _write_dense_gqa_ckpt(tmp_path / "dense_12l", hidden=128, inter=256, layers=12, vocab=4096)
    (dense_ckpt / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "eos_token": "<|eot|>",
                "added_tokens_decoder": {
                    "4090": {"content": "<|bos|>", "special": True},
                    "4091": {"content": "<|eot|>", "special": True},
                    "4092": {"content": "<|mask|>", "special": True},
                    "4095": {"content": "<tool_call>", "special": True},
                },
            }
        ),
        encoding="utf-8",
    )
    dense_adapter = TargetTapAdapter.from_target(dense_ckpt, num_taps=4)
    assert len(dense_adapter.selected_kv_taps) == 4
    assert dense_adapter.selected_kv_taps == tuple(sorted(set(dense_adapter.selected_kv_taps)))
    assert dense_adapter.selected_kv_taps[-1] == 11
    assert dense_adapter.eos_token_id == 4091
    assert dense_adapter.mask_token_id == 4092

    # CompactDraftVocab for arbitrary non-248320 vocab preserves high-rank tokens and all special tokens.
    counts = torch.zeros(4096, dtype=torch.long)
    counts[100:164] = torch.arange(64, 0, -1)
    cv = CompactDraftVocab.from_tokenizer(dense_ckpt, vocab_size=4096, limit=64, token_counts_or_ranks=counts)
    assert cv.draft_vocab_size == 64 + 4
    for sp_id in (4090, 4091, 4092, 4095):
        assert int(cv.target_to_draft[sp_id].item()) >= 0
    full_head = torch.randn(4096, 128)
    sub_head = compact_head_rows(full_head, vocab_map=cv)
    assert sub_head.shape == (cv.draft_vocab_size, 128)
    h_vec = torch.randn(2, 128)
    sub_logits = h_vec @ sub_head.T
    vals, global_ids = global_draft_topk(sub_logits, 5, vocab_map=cv)
    expected_logits = (h_vec @ full_head.T).gather(-1, global_ids)
    torch.testing.assert_close(vals, expected_logits, atol=1e-5, rtol=1e-5)

    # Verify legacy Qwen4 248,320-vocab behavior remains bit-identical when vocab_map is omitted.
    qwen4_head = torch.arange(248320, dtype=torch.float32).unsqueeze(1)
    legacy_sub = compact_head_rows(qwen4_head)
    assert legacy_sub.shape == (98304 + 320, 1)
    _, legacy_top_ids = global_draft_topk(legacy_sub.T, 3)
    assert legacy_top_ids[0, 0].item() == 248319

    # Instantiate and run both DFlash2 and TetherModel directly from dense_adapter (non-Qwen4 target!).
    d2_cfg = D2Config.from_target_topology(dense_adapter, block=4)
    d2_model = DFlash2(d2_cfg).eval()
    ctx = d2_model.context(torch.randn(10, len(d2_cfg.taps) * d2_cfg.hidden))
    blk_emb = torch.randn(2, d2_cfg.block, d2_cfg.hidden)
    d2_out = d2_model(ctx, blk_emb, torch.tensor([3, 6]))
    assert d2_out.shape == (2, 4, 128)

    t_cfg = TetherConfig.from_target_topology(dense_adapter, d_draft=64, max_block_size=4)
    assert t_cfg.hc_count == 1
    assert t_cfg.vocab_size == 4096
    assert t_cfg.target_kv_layer_ids == dense_adapter.selected_kv_taps
    t_model = TetherModel(t_cfg).eval()
    kv_pairs = [
        (
            torch.randn(1, t_cfg.target_num_kv_heads, 12, t_cfg.target_head_dim),
            torch.randn(1, t_cfg.target_num_kv_heads, 12, t_cfg.target_head_dim),
        )
        for _ in t_cfg.target_kv_layer_ids
    ]
    u_slots, base_h = t_model.forward_features(
        bonus_embedding=torch.randn(1, 2, t_cfg.hidden_size),
        anchor_hidden=torch.randn(1, 2, t_cfg.hidden_size),
        kv_pairs=kv_pairs,
        anchor_positions=torch.tensor([[4, 8]]),
        block_size=4,
    )
    assert u_slots.shape == (1, 2, 4, 64)
    assert base_h.shape == (1, 2, 4, 128)


def test_myron_onboard_cli_across_architectures(tmp_path: Path) -> None:
    from transformers import (
        LlamaConfig,
        LlamaForCausalLM,
        Qwen3MoeConfig,
        Qwen3MoeForCausalLM,
    )

    from myron.cli import main as myron_main

    torch.manual_seed(23)
    llama_dir = tmp_path / "llama_tiny"
    LlamaForCausalLM(
        LlamaConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=256,
        )
    ).to(torch.bfloat16).save_pretrained(llama_dir)

    moe_dir = tmp_path / "qwen3_moe_tiny"
    Qwen3MoeForCausalLM(
        Qwen3MoeConfig(
            hidden_size=64,
            intermediate_size=128,
            moe_intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            num_experts=4,
            num_experts_per_tok=2,
            vocab_size=256,
        )
    ).to(torch.bfloat16).save_pretrained(moe_dir)

    hybrid_dir = _write_hybrid_moe_vlm_ckpt(tmp_path / "hybrid_vlm_header_only")

    # 1. Full live + disk onboarding on dense Llama checkpoint
    llama_receipt_path = tmp_path / "llama_onboard.json"
    rc1 = myron_main(["onboard", str(llama_dir), "--door", "rtx4090-24g", "--policy", "balanced-mxfp8", "-o", str(llama_receipt_path)])
    assert rc1 == 0
    r_llama = json.loads(llama_receipt_path.read_text(encoding="utf-8"))
    assert r_llama["ready"] is True
    assert r_llama["capabilities"]["quant_solver"] is True
    assert r_llama["capabilities"]["streaming_kl"] is True
    assert r_llama["capabilities"]["packed_varlen"] is True
    assert r_llama["capabilities"]["layer_fusion"] is True
    assert r_llama["training_gates"]["fusion"]["fused_layers"] == 2
    assert r_llama["streaming_kl_gate"]["lossless_mean_kl"] < 1e-5

    # 2. Full live + disk onboarding on Sparse-MoE Qwen3Moe checkpoint (sub-block attention fusion!)
    moe_receipt_path = tmp_path / "moe_onboard.json"
    rc2 = myron_main(["onboard", str(moe_dir), "--door", "rtx5090-32g", "--policy", "nvfp4-blackwell", "-o", str(moe_receipt_path)])
    assert rc2 == 0
    r_moe = json.loads(moe_receipt_path.read_text(encoding="utf-8"))
    assert r_moe["ready"] is True
    assert r_moe["capabilities"]["packed_varlen"] is True
    assert r_moe["capabilities"]["layer_fusion"] is True
    assert r_moe["training_gates"]["fusion"]["attention_fusible"] == 2
    assert r_moe["streaming_kl_gate"]["lossless_mean_kl"] < 1e-5

    # 3. Header-only preflight on custom hybrid recurrent+MLA VLM checkpoint (no HF modeling class required)
    hybrid_receipt_path = tmp_path / "hybrid_onboard.json"
    rc3 = myron_main(
        [
            "onboard",
            str(hybrid_dir),
            "--door",
            "rtx5090-32g",
            "--no-training-gates",
            "--no-quant-kl",
            "-o",
            str(hybrid_receipt_path),
        ]
    )
    assert rc3 == 0
    r_hyb = json.loads(hybrid_receipt_path.read_text(encoding="utf-8"))
    assert r_hyb["ready"] is True
    assert r_hyb["drafter_plan"]["selected_kv_taps"] == [1, 3]

    # 4. CLI `myron quant eval-kl` round-trip
    kl_out = tmp_path / "eval_kl.json"
    rc4 = quant_main(["eval-kl", str(llama_dir), "--policies", "lossless-bf16,balanced-mxfp8", "-o", str(kl_out)])
    assert rc4 == 0
    kl_payload = json.loads(kl_out.read_text(encoding="utf-8"))
    assert kl_payload["arms"]["lossless-bf16"]["mean_kl"] < 1e-5


def test_review_regressions_dense_cli_fp32_plan_kv_budget_and_interleaved_moe(tmp_path: Path) -> None:
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

    from myron.quant.topology import inspect_model_topology, plan_role_quantization

    # Finding 1: `myron quant solve --ckpt` on a dense checkpoint must not crash with TypeError on None routed_code_bpw.
    dense_ckpt = _write_dense_gqa_ckpt(tmp_path / "dense_cli_ckpt", hidden=128, inter=256, layers=4, vocab=512)
    dense_plan_out = tmp_path / "dense_plan.json"
    assert quant_main(["solve", "--ckpt", str(dense_ckpt), "--door", "rtx4090-24g", "--rounds", "1", "-o", str(dense_plan_out)]) == 0
    dense_plan = json.loads(dense_plan_out.read_text(encoding="utf-8"))
    assert dense_plan["ledger"]["feasible"] is True
    assert dense_plan["exl3_moe_plan"] == {}

    # Finding 2 & Finding 11: FP32 live module (GPT-NeoX with `embed_in` and non-persistent buffers) compresses < 16 bpw
    # without misclassifying `embed_in` into `control_or_norm` or charging non-persistent buffers.
    neox = GPTNeoXForCausalLM(
        GPTNeoXConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            vocab_size=256,
        )
    ).to(torch.float32).eval()
    neox_topo = inspect_model_topology(neox)
    assert neox_topo.role_params["embedding"] == 256 * 64
    neox_plan = plan_role_quantization(neox_topo, policy="balanced-mxfp8", door="rtx4090-24g")
    assert neox_plan["compression_ratio"] > 2.0
    assert neox_plan["roles"]["full_attn"]["effective_bpw"] < 14.0

    # Finding 5: Model-specific large KV cache must not be masked by Qwen4/DSV4.1 hardcoded door.kv_pool_gib_per_rank,
    # and `--context-tokens` / `--sequences` must rescale KV budget on `--ckpt`.
    big_kv_dir = tmp_path / "big_kv_cfg"
    big_kv_dir.mkdir()
    (big_kv_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "hidden_size": 4096,
                "intermediate_size": 11008,
                "num_hidden_layers": 64,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 32000,
            }
        ),
        encoding="utf-8",
    )
    big_topo = inspect_model_topology(big_kv_dir)
    # 64 * 2 * 8 * 128 = 131,072 B/tok FP8 -> at 131,072 ctx * 2 seqs = 32.0 GiB KV (> 28.0 GiB ceiling on rtx5090-32g)
    r5090_fit = plan_role_quantization(big_topo, policy="nvfp4-blackwell", door="rtx5090-32g")["door_fit"]
    assert r5090_fit["kv_and_state_gib_per_rank"] == pytest.approx(32.0, rel=1e-3)
    assert r5090_fit["fits"] is False
    assert quant_main(["solve", "--ckpt", str(big_kv_dir), "--door", "rtx5090-32g", "--rounds", "1"]) == 1
    assert (
        quant_main(
            [
                "solve",
                "--ckpt",
                str(big_kv_dir),
                "--door",
                "rtx5090-32g",
                "--context-tokens",
                "8192",
                "--sequences",
                "1",
                "--rounds",
                "1",
            ]
        )
        == 0
    )

    # Finding 7: Interleaved dense + MoE checkpoint (layer 0 dense, layers 1..3 MoE) counts only actual MoE layers.
    inter_dir = tmp_path / "interleaved_moe"
    inter_dir.mkdir()
    hidden, inter, moe_inter, experts, vocab = 128, 256, 128, 4, 256
    (inter_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v3",
                "hidden_size": hidden,
                "intermediate_size": inter,
                "moe_intermediate_size": moe_inter,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "n_routed_experts": experts,
                "num_experts_per_tok": 2,
                "first_k_dense_replace": 1,
                "vocab_size": vocab,
                "tie_word_embeddings": True,
            }
        ),
        encoding="utf-8",
    )
    tensors = {
        "model.embed_tokens.weight": torch.zeros((vocab, hidden), dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros((vocab, hidden), dtype=torch.bfloat16),  # duplicate tied tensor on disk
        "model.norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
    }
    for i in range(4):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.q_proj.weight"] = torch.zeros((128, hidden), dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.k_proj.weight"] = torch.zeros((64, hidden), dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.v_proj.weight"] = torch.zeros((64, hidden), dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.o_proj.weight"] = torch.zeros((hidden, 128), dtype=torch.bfloat16)
        if i == 0:
            tensors[f"{p}.mlp.gate_proj.weight"] = torch.zeros((inter, hidden), dtype=torch.bfloat16)
            tensors[f"{p}.mlp.up_proj.weight"] = torch.zeros((inter, hidden), dtype=torch.bfloat16)
            tensors[f"{p}.mlp.down_proj.weight"] = torch.zeros((hidden, inter), dtype=torch.bfloat16)
        else:
            tensors[f"{p}.mlp.gate.weight"] = torch.zeros((experts, hidden), dtype=torch.bfloat16)
            tensors[f"{p}.mlp.experts.gate_up_proj"] = torch.zeros((experts, 2 * moe_inter, hidden), dtype=torch.bfloat16)
            tensors[f"{p}.mlp.experts.down_proj"] = torch.zeros((experts, hidden, moe_inter), dtype=torch.bfloat16)
    save_file(tensors, str(inter_dir / "model.safetensors"))

    inter_topo = inspect_model_topology(inter_dir)
    assert inter_topo.moe_layer_ids == (1, 2, 3)
    inter_spec = inter_topo.to_model_spec()
    assert inter_spec.head_params == 0  # tie_word_embeddings=True prevents double-charging duplicate lm_head
    assert inter_spec.total_routed_experts == 3 * experts
    inter_out = tmp_path / "inter_plan.json"
    assert quant_main(["solve", "--ckpt", str(inter_dir), "--door", "rtx5090-32g", "--rounds", "1", "-o", str(inter_out)]) == 0
    inter_solved = json.loads(inter_out.read_text(encoding="utf-8"))
    assert sorted(inter_solved["layers"].keys()) == ["1", "2", "3"]


def test_review_regressions_layernorm_rejection_vlm_onboard_and_drafter_guards(tmp_path: Path) -> None:
    from transformers import (
        CohereConfig,
        CohereForCausalLM,
        Qwen3Config,
        Qwen3ForCausalLM,
        Qwen3VLConfig,
        Qwen3VLForConditionalGeneration,
    )

    from myron.backends.torch_cuda.kernels.fused_decoder import (
        fuse_decoder_layers,
        why_not_fused,
    )
    from myron.drafter_targets import (
        CompactDraftVocab,
        TargetTapAdapter,
        select_strided_kv_taps,
    )
    from myron.hf import wrap_hf_causal_lm
    from myron.onboard import onboard_model
    from myron.quant.stream_eval import evaluate_streaming_kl
    from myron.tether.model import global_draft_topk

    # Finding 3 & Finding 6: Mean-subtracting LayerNorm must never be fused as RMSNorm, and partial fp32_sums failure rolls back.
    q3 = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=128,
            attn_implementation="sdpa",
        )
    ).to(torch.float32)
    q3.model.layers[0].input_layernorm = nn.LayerNorm(64, elementwise_affine=True)
    w_ln = wrap_hf_causal_lm(q3, lora_r=4, lora_alpha=8.0, dtype=torch.float32, device="cpu", load_tokenizer=False)
    assert "LayerNorm" in why_not_fused(w_ln.trunk.layers[0]) or "bias" in why_not_fused(w_ln.trunk.layers[0])
    assert fuse_decoder_layers(w_ln.trunk) == 1  # layer 0 rejected, layer 1 fused

    q3_partial = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=128,
            attn_implementation="sdpa",
        )
    ).to(torch.float32)
    w_part = wrap_hf_causal_lm(q3_partial, lora_r=4, lora_alpha=8.0, dtype=torch.float32, device="cpu", load_tokenizer=False)
    orig_l1 = w_part.trunk.layers[1].forward
    w_part.trunk.layers[1].forward = lambda h, *a, **kw: 0.5 * h + orig_l1(h, *a, **kw)
    with pytest.raises(ValueError, match="parity"):
        fuse_decoder_layers(w_part.trunk, fp32_sums=True)
    # Atomic rollback: layer 0 must not be left half-fused after layer 1 fails fp32_sums parity.
    assert "_myron_fused" not in w_part.trunk.layers[0].__dict__

    # Finding 4: Multimodal VLM checkpoint (`Qwen3VLForConditionalGeneration`) passes full onboarding (varlen + fusion + streaming KL).
    vlm_cfg = Qwen3VLConfig(
        vision_config={"hidden_size": 32, "depth": 1, "num_heads": 2, "intermediate_size": 64, "out_hidden_size": 64},
        text_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 128,
        },
    )
    vlm_dir = tmp_path / "qwen3_vl_tiny"
    Qwen3VLForConditionalGeneration(vlm_cfg).to(torch.bfloat16).save_pretrained(vlm_dir)
    vlm_rec = onboard_model(vlm_dir, door="rtx4090-24g", policy="balanced-mxfp8")
    assert vlm_rec["ready"] is True
    assert vlm_rec["capabilities"]["packed_varlen"] is True
    assert vlm_rec["capabilities"]["layer_fusion"] is True
    assert vlm_rec["capabilities"]["streaming_kl"] is True

    # Finding 9: Post-head `logit_scale` (CohereForCausalLM) matches real `model(ids).logits` teacher PPL.
    cohere = CohereForCausalLM(
        CohereConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=128,
            logit_scale=0.0625,
        )
    ).to(torch.float32).eval()
    rows = [[2, 11, 19, 37, 43]]
    with torch.no_grad():
        ids_t = torch.tensor(rows, dtype=torch.long)
        ref_logits = cohere(ids_t).logits[0, :-1].float()
        ref_nll = float(torch.nn.functional.cross_entropy(ref_logits, ids_t[0, 1:]).item())
    kl_cohere = evaluate_streaming_kl(cohere, rows, policies=["lossless-fp32", "lossless-bf16"])
    assert kl_cohere["arms"]["lossless-fp32"]["teacher_ppl"] == pytest.approx(float(torch.exp(torch.tensor(ref_nll)).item()), rel=1e-4)
    assert kl_cohere["arms"]["lossless-bf16"]["mean_kl"] > 0.0  # FP32 -> BF16 rounding is simulated honestly

    # Finding 10, 13, 14: Drafter guards (non-Qwen4 global_draft_topk without vocab_map, pure recurrent empty taps, float frequencies).
    with pytest.raises(ValueError, match="CompactDraftVocab"):
        global_draft_topk(torch.randn(2, 128), 4)
    assert select_strided_kv_taps(("linear_recurrent", "linear_recurrent"), num_taps=2, allow_empty=True) == ()
    pure_rec_dir = tmp_path / "pure_recurrent"
    pure_rec_dir.mkdir()
    (pure_rec_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "mamba2",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "vocab_size": 128,
                "layer_types": ["linear_attention", "linear_attention"],
            }
        ),
        encoding="utf-8",
    )
    pure_adapter = TargetTapAdapter.from_target(pure_rec_dir)
    assert pure_adapter.selected_kv_taps == ()
    assert pure_adapter.mask_token_id != pure_adapter.eos_token_id

    float_freqs = torch.zeros(128, dtype=torch.float32)
    float_freqs[50] = 0.45
    float_freqs[75] = 0.30
    cv_float = CompactDraftVocab.from_ranks_or_prefix(128, limit=2, token_counts_or_ranks=float_freqs, special_token_ids=(127,))
    assert set(cv_float.draft_to_target.tolist()) == {50, 75, 127}


def test_round2_review_regressions(tmp_path: Path) -> None:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from myron.backends.torch_cuda.kernels.fused_decoder import fuse_decoder_layers
    from myron.dflash2.model import D2Config
    from myron.drafter_targets import TargetTapAdapter
    from myron.hf import wrap_hf_causal_lm
    from myron.quant.topology import inspect_model_topology, plan_role_quantization
    from myron.tether.model import TetherConfig

    # R2-1: `--stats-dir` on interleaved dense+MoE checkpoint loads only `routed_layer_ids` (1, 2, 3),
    # and `--stats-dir` on a dense checkpoint exits cleanly with rc == 2.
    inter_dir = tmp_path / "inter_stats_ckpt"
    inter_dir.mkdir()
    hidden, inter, moe_inter, experts, vocab = 128, 256, 128, 4, 256
    (inter_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "deepseek_v3",
                "hidden_size": hidden,
                "intermediate_size": inter,
                "moe_intermediate_size": moe_inter,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "n_routed_experts": experts,
                "num_experts_per_tok": 2,
                "first_k_dense_replace": 1,
                "vocab_size": vocab,
                "tie_word_embeddings": True,
            }
        ),
        encoding="utf-8",
    )
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.zeros((vocab, hidden), dtype=torch.bfloat16),
        "lm_head.weight": torch.zeros((vocab, hidden), dtype=torch.bfloat16),
        "model.norm.weight": torch.ones((hidden,), dtype=torch.bfloat16),
    }
    for i in range(4):
        p = f"model.layers.{i}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)
        tensors[f"{p}.post_attention_layernorm.weight"] = torch.ones((hidden,), dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.q_proj.weight"] = torch.zeros((128, hidden), dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.k_proj.weight"] = torch.zeros((64, hidden), dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.v_proj.weight"] = torch.zeros((64, hidden), dtype=torch.bfloat16)
        tensors[f"{p}.self_attn.o_proj.weight"] = torch.zeros((hidden, 128), dtype=torch.bfloat16)
        if i == 0:
            tensors[f"{p}.mlp.gate_proj.weight"] = torch.zeros((inter, hidden), dtype=torch.bfloat16)
            tensors[f"{p}.mlp.up_proj.weight"] = torch.zeros((inter, hidden), dtype=torch.bfloat16)
            tensors[f"{p}.mlp.down_proj.weight"] = torch.zeros((hidden, inter), dtype=torch.bfloat16)
        else:
            tensors[f"{p}.mlp.gate.weight"] = torch.zeros((experts, hidden), dtype=torch.bfloat16)
            tensors[f"{p}.mlp.experts.gate_up_proj"] = torch.zeros((experts, 2 * moe_inter, hidden), dtype=torch.bfloat16)
            tensors[f"{p}.mlp.experts.down_proj"] = torch.zeros((experts, hidden, moe_inter), dtype=torch.bfloat16)
    save_file(tensors, str(inter_dir / "model.safetensors"))

    stats_dir = tmp_path / "pass0_stats"
    stats_dir.mkdir()
    for l_id in (1, 2, 3):
        (stats_dir / f"layer_{l_id:02d}.json").write_text(
            json.dumps(
                {
                    "layer": l_id,
                    "input_digest": "deadbeef01",
                    "tokens": 100,
                    "count": [70, 60, 40, 30],
                    "out_energy": [0.35, 0.30, 0.20, 0.15],
                    "tshare": [0.35, 0.30, 0.20, 0.15],
                }
            ),
            encoding="utf-8",
        )
    assert (
        quant_main(
            [
                "solve",
                "--ckpt",
                str(inter_dir),
                "--stats-dir",
                str(stats_dir),
                "--door",
                "rtx5090-32g",
                "--rounds",
                "1",
            ]
        )
        == 0
    )
    dense_ckpt = _write_dense_gqa_ckpt(tmp_path / "dense_reject_stats", hidden=64, inter=128, layers=2, vocab=128)
    assert (
        quant_main(
            [
                "solve",
                "--ckpt",
                str(dense_ckpt),
                "--stats-dir",
                str(stats_dir),
                "--door",
                "rtx4090-24g",
                "--rounds",
                "1",
            ]
        )
        == 2
    )

    # R2-2: `lossless-fp32` on a BF16 checkpoint sizes 2D weights at 32 bpw, and duplicate tied `lm_head`
    # is deduplicated in `plan_role_quantization` totals so `planned_weight_gib` matches `door_fit`.
    inter_topo = inspect_model_topology(inter_dir)
    fp32_plan = plan_role_quantization(inter_topo, policy="lossless-fp32", door="rtx5090-32g")
    assert fp32_plan["roles"]["full_attn"]["effective_bpw"] == pytest.approx(32.0, abs=1e-3)
    assert fp32_plan["roles"]["lm_head"]["planned_bytes"] == 0
    assert fp32_plan["roles"]["lm_head"]["tied_to_embedding"] is True
    assert fp32_plan["planned_weight_gib"] == pytest.approx(fp32_plan["door_fit"]["weight_gib_per_rank"], abs=1e-4)
    bf16_plan = plan_role_quantization(inter_topo, policy="lossless-bf16", door="rtx5090-32g")
    assert bf16_plan["effective_bpw"] == pytest.approx(16.0, abs=1e-3)

    # R2-3: `TetherConfig.from_target_topology` and `D2Config.from_target_topology` reject 0-KV-tap pure-recurrent targets.
    pure_rec_dir = tmp_path / "pure_rec_r2"
    pure_rec_dir.mkdir()
    (pure_rec_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "mamba2",
                "hidden_size": 64,
                "num_hidden_layers": 2,
                "vocab_size": 128,
                "layer_types": ["linear_attention", "linear_attention"],
            }
        ),
        encoding="utf-8",
    )
    pure_adapter = TargetTapAdapter.from_target(pure_rec_dir)
    with pytest.raises(ValueError, match="zero attention KV layers"):
        TetherConfig.from_target_topology(pure_adapter)
    with pytest.raises(ValueError, match="zero attention KV layers"):
        D2Config.from_target_topology(pure_adapter)

    # R2-4: Custom bias-free mean-subtracting norm on an allowlisted Qwen3 layer triggers parity probe and is rejected,
    # and `fp32_sums=True` rollback restores `m.base.weight` parameter identity on previously staged layers.
    class _BiasFreeCenteredNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.variance_epsilon = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xc = x.float() - x.float().mean(-1, keepdim=True)
            return (xc * torch.rsqrt(xc.square().mean(-1, keepdim=True) + self.variance_epsilon) * self.weight.float()).to(
                x.dtype
            )

    q3_custom_norm = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=128,
            attn_implementation="sdpa",
        )
    ).to(torch.float32)
    q3_custom_norm.model.layers[1].input_layernorm = _BiasFreeCenteredNorm(64)
    w_cn = wrap_hf_causal_lm(q3_custom_norm, lora_r=4, lora_alpha=8.0, dtype=torch.float32, device="cpu", load_tokenizer=False)
    orig_l0_q = w_cn.trunk.layers[0].self_attn.q_proj.base.weight
    with pytest.raises(ValueError, match="parity"):
        fuse_decoder_layers(w_cn.trunk, fp32_sums=True)
    assert w_cn.trunk.layers[0].self_attn.q_proj.base.weight is orig_l0_q
    assert fuse_decoder_layers(w_cn.trunk) == 1  # layer 0 fused, layer 1 rejected by parity probe






