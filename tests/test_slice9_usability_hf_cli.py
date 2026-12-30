"""Deterministic unit, PEFT parity, CLI, and 2-rank distributed tests for Slice 9 external usability."""

from __future__ import annotations

import json
import os
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from myron.adapters.lora import LoRALinear
from myron.backends.torch_cuda.runner import CudaEngineRunner
from myron.cli import main as cli_main
from myron.cli import run_leak_audit, train_causal_lm
from myron.contracts.val_delta import ValDeltaGate
from myron.data import (
    build_eval_slices,
    build_preference_batches,
    build_sft_batches,
    capture_topk_shards,
    load_offline_topk_batches,
    normalize_chat_messages,
    tokenize_chat_dataset,
)
from myron.hf import (
    discover_hf_trunk_and_head,
    load_peft_pretrained,
    merge_peft_wise_ft,
    save_peft_pretrained,
    wrap_hf_causal_lm,
)
from myron.protocol import RunConfig
from myron.recipes.sft_pref import SftBatch, SftPreferenceRecipe


@dataclass
class _FakeTrunkOut:
    last_hidden_state: torch.Tensor


class _TinyAttention(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(F.silu(self.q_proj(x)) + self.v_proj(x))


class _TinyMoeMlp(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d, 4, bias=False)  # MoE router gate — MUST NOT be LoRA-adapted by "all-linear"
        self.up_proj = nn.Linear(d, d * 2, bias=False)
        self.down_proj = nn.Linear(d * 2, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scores = torch.softmax(self.gate(x), dim=-1)[..., :1]
        return self.down_proj(F.silu(self.up_proj(x))) * scores


class _TinyDecoderTrunk(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 32) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.attn = _TinyAttention(d)
        self.mlp = _TinyMoeMlp(d)
        self.norm = nn.LayerNorm(d)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> _FakeTrunkOut:
        _ = (attention_mask, use_cache)
        h = self.embed(input_ids)
        h = h + self.attn(h)
        h = h + self.mlp(h)
        return _FakeTrunkOut(last_hidden_state=self.norm(h))


class _QwenStyleCausalLM(nn.Module):
    def __init__(self, vocab: int = 128, d: int = 32) -> None:
        super().__init__()
        self.model = _TinyDecoderTrunk(vocab=vocab, d=d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> Any:
        h = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return type("Out", (), {"logits": self.lm_head(h)})()


class _Gpt2StyleCausalLM(nn.Module):
    def __init__(self, vocab: int = 96, d: int = 24) -> None:
        super().__init__()
        self.transformer = _TinyDecoderTrunk(vocab=vocab, d=d)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.transformer(input_ids).last_hidden_state)


class _NeoxStyleCausalLM(nn.Module):
    def __init__(self, vocab: int = 96, d: int = 24) -> None:
        super().__init__()
        self.gpt_neox = _TinyDecoderTrunk(vocab=vocab, d=d)
        self.embed_out = nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_out(self.gpt_neox(input_ids).last_hidden_state)


class _DeterministicWordTokenizer:
    """Self-contained byte/token test tokenizer supporting `<think>` / `</think>` as single token IDs."""

    pad_token_id = 0
    eos_token_id = 1
    THINK_START = 2
    THINK_END = 3

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        ids: list[int] = []
        i = 0
        while i < len(text):
            if text.startswith("<think>", i):
                ids.append(self.THINK_START)
                i += len("<think>")
            elif text.startswith("</think>", i):
                ids.append(self.THINK_END)
                i += len("</think>")
            elif text.startswith("<|im_end|>", i):
                ids.append(self.eos_token_id)
                i += len("<|im_end|>")
            else:
                ids.append(4 + (ord(text[i]) % 120))
                i += 1
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        special = {} if skip_special_tokens else {1: "<|im_end|>", 2: "<think>", 3: "</think>"}
        return "".join(chr(i - 4) if i >= 4 else special.get(i, "") for i in ids)


def test_discover_and_wrap_hf_architectures_and_moe_gate_exclusion() -> None:
    torch.manual_seed(7)
    for cls in (_QwenStyleCausalLM, _Gpt2StyleCausalLM, _NeoxStyleCausalLM):
        m = cls()
        trunk, head = discover_hf_trunk_and_head(m)
        assert isinstance(head, nn.Linear)
        wrapped = wrap_hf_causal_lm(
            m,
            lora_r=4,
            lora_alpha=8.0,
            lora_targets="all-linear",
            dtype=torch.float32,
            device="cpu",
            gradient_checkpointing=False,
            load_tokenizer=False,
        )
        assert wrapped.split_parity_max_err < 1e-5
        assert wrapped.trainable_params > 0
        # MoE router `mlp.gate` and classifier head MUST remain plain frozen nn.Linear!
        assert isinstance(trunk.mlp.gate, nn.Linear) and not isinstance(trunk.mlp.gate, LoRALinear)
        assert not isinstance(head, LoRALinear)
        assert isinstance(trunk.attn.q_proj, LoRALinear)
        assert isinstance(trunk.mlp.down_proj, LoRALinear)

    # Verify rogue post-trunk scaling trips split parity check before Step 1
    class _BrokenPostScaleLM(_QwenStyleCausalLM):
        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> Any:
            out = super().forward(input_ids, attention_mask)
            return type("Out", (), {"logits": out.logits * 3.5 + 1.0})()

    with pytest.raises(RuntimeError, match="split parity check failed"):
        wrap_hf_causal_lm(_BrokenPostScaleLM(), dtype=torch.float32, device="cpu", load_tokenizer=False)


def test_peft_roundtrip_and_vanilla_hf_peft_parity_lora_and_dora(tmp_path: Path) -> None:
    torch.manual_seed(19)
    probe_ids = torch.randint(1, 60, (2, 9), dtype=torch.long)

    for use_dora in (False, True):
        base = _QwenStyleCausalLM(vocab=64, d=24)
        base_sd = {k: v.clone() for k, v in base.state_dict().items()}

        wrapped = wrap_hf_causal_lm(
            base,
            lora_r=4,
            lora_alpha=8.0,
            use_rslora=True,
            use_dora=use_dora,
            dtype=torch.float32,
            device="cpu",
            gradient_checkpointing=False,
            load_tokenizer=False,
        )
        with torch.no_grad():
            for mod in wrapped.model.modules():
                if isinstance(mod, LoRALinear):
                    mod.lora_b.normal_(0.0, 0.25)
                    if mod.use_dora and mod.dora_m is not None:
                        mod.dora_m.mul_(1.15)

        wrapped.model.eval()
        with torch.no_grad():
            expected_logits = F.linear(wrapped.backbone_fn(probe_ids), wrapped.lm_head_weight)

        peft_dir = tmp_path / f"peft_dora_{int(use_dora)}"
        wrapped.save_peft_pretrained(peft_dir, base_model_name_or_path="unit/tiny-qwen")
        cfg_json = json.loads((peft_dir / "adapter_config.json").read_text(encoding="utf-8"))
        assert cfg_json["use_dora"] is use_dora
        assert cfg_json["use_rslora"] is True
        assert "myron_version" not in cfg_json

        # Reload into fresh un-adapted model
        fresh = _QwenStyleCausalLM(vocab=64, d=24)
        fresh.load_state_dict(base_sd)
        n_loaded = load_peft_pretrained(fresh, peft_dir)
        assert n_loaded == (15 if use_dora else 10)
        fresh.eval()
        with torch.no_grad():
            reloaded_logits = fresh(probe_ids).logits
        assert torch.allclose(expected_logits, reloaded_logits, atol=1e-5)

    # Also verify exact bit-level forward parity against real HuggingFace `transformers` + `peft.PeftModel` if installed
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")

    lcfg = transformers.LlamaConfig(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    hf_probe = torch.randint(1, 80, (2, 10), dtype=torch.long)
    for use_dora in (False, True):
        hf_base = transformers.LlamaForCausalLM(lcfg).eval()
        hf_init_sd = {k: v.clone() for k, v in hf_base.state_dict().items()}

        w_hf = wrap_hf_causal_lm(
            hf_base,
            lora_r=4,
            lora_alpha=8.0,
            lora_targets=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
            use_rslora=True,
            use_dora=use_dora,
            dtype=torch.float32,
            device="cpu",
            gradient_checkpointing=False,
            load_tokenizer=False,
        )
        with torch.no_grad():
            for mod in w_hf.model.modules():
                if isinstance(mod, LoRALinear):
                    mod.lora_b.normal_(0.0, 0.2)
                    if mod.use_dora and mod.dora_m is not None:
                        mod.dora_m.mul_(1.12)

        w_hf.model.eval()
        with torch.no_grad():
            myron_logits = F.linear(w_hf.backbone_fn(hf_probe), w_hf.lm_head_weight)

        out_p = tmp_path / f"real_hf_peft_dora_{int(use_dora)}"
        w_hf.save_peft_pretrained(out_p, base_model_name_or_path="tiny-llama")

        clean_base = transformers.LlamaForCausalLM(lcfg).eval()
        clean_base.load_state_dict(hf_init_sd)
        peft_loaded = peft.PeftModel.from_pretrained(clean_base, str(out_p)).eval()
        with torch.no_grad():
            vanilla_peft_logits = peft_loaded(hf_probe).logits

        max_err = float(torch.max(torch.abs(myron_logits - vanilla_peft_logits)).item())
        assert max_err < 1e-5, f"use_dora={use_dora} Myron vs vanilla peft.PeftModel max_err={max_err}"


def test_merge_peft_wise_ft_exact_linear_interpolation(tmp_path: Path) -> None:
    torch.manual_seed(23)
    base = _QwenStyleCausalLM(vocab=64, d=24)
    base_sd = {k: v.clone() for k, v in base.state_dict().items()}
    x = torch.randint(1, 50, (2, 6), dtype=torch.long)
    base.eval()
    with torch.no_grad():
        z_base = base(x).logits

    dirs: list[Path] = []
    for i, scale in enumerate((0.2, 0.4)):
        m = _QwenStyleCausalLM(vocab=64, d=24)
        m.load_state_dict(base_sd)
        w = wrap_hf_causal_lm(
            m,
            lora_r=4,
            lora_alpha=8.0,
            lora_targets=("q_proj", "down_proj"),
            dtype=torch.float32,
            device="cpu",
            gradient_checkpointing=False,
            load_tokenizer=False,
        )
        with torch.no_grad():
            for name, mod in w.model.named_modules():
                if isinstance(mod, LoRALinear):
                    mod.lora_a.fill_(0.5)
                    mod.lora_b.fill_(scale if "q_proj" in name else scale * 0.5)
        d = tmp_path / f"ckpt_{i}"
        save_peft_pretrained(w.model, d)
        dirs.append(d)

    wise_dir = merge_peft_wise_ft(dirs, tmp_path / "wise_merged", attn_alpha=0.75, mlp_alpha=0.50)
    m_wise = _QwenStyleCausalLM(vocab=64, d=24)
    m_wise.load_state_dict(base_sd)
    load_peft_pretrained(m_wise, wise_dir)
    m_wise.eval()
    with torch.no_grad():
        z_wise = m_wise(x).logits
    assert not torch.allclose(z_base, z_wise)

    sd_wise = torch.load if False else None
    from safetensors.torch import load_file

    tensors = load_file(str(wise_dir / "adapter_model.safetensors"))
    q_b = next(v for k, v in tensors.items() if "q_proj.lora_B.weight" in k)
    d_b = next(v for k, v in tensors.items() if "down_proj.lora_B.weight" in k)
    # Soup mean for q_proj B = (0.2 + 0.4)/2 = 0.30; * attn_alpha(0.75) = 0.225
    assert torch.allclose(q_b, torch.full_like(q_b, 0.225), atol=1e-6)
    # Soup mean for down_proj B = (0.1 + 0.2)/2 = 0.15; * mlp_alpha(0.50) = 0.075
    assert torch.allclose(d_b, torch.full_like(d_b, 0.075), atol=1e-6)


def test_data_tokenization_multiturn_masking_think_truncation_and_topk_shards(tmp_path: Path) -> None:
    tok = _DeterministicWordTokenizer()

    # 1. Normalization across 3 schema styles
    assert len(normalize_chat_messages({"prompt": "hi", "response": "ok"}, default_system="sys")) == 3
    assert len(normalize_chat_messages({"instruction": "add", "input": "2+2", "output": "4"})) == 2
    mt = normalize_chat_messages(
        {
            "messages": [
                {"role": "user", "content": "turn1_q"},
                {"role": "assistant", "content": "turn1_a"},
                {"role": "user", "content": "turn2_q"},
                {"role": "assistant", "content": "<think>long reasoning</think>FINAL"},
            ]
        }
    )
    assert len(mt) == 4

    # 2. Multi-turn masking & </think>-preserving truncation
    long_think = "<think>" + ("reasoning_step " * 40) + "</think>4801F8C3"
    rows = [
        {"id": "mt_1", "messages": mt, "slice": "mc"},
        {"id": "long_1", "prompt": "emit hex", "response": long_think, "slice": "mc"},
        {"id": "rep_1", "prompt": "general q", "response": "<think>short</think>42", "slice": "replay_math", "is_replay": True},
    ]
    enc = tokenize_chat_dataset(tok, rows, max_length=140)
    assert len(enc) == 3
    # Long trace must preserve THINK_END (token 3) even after clipping to max_length=140!
    assert enc[1].was_truncated is True
    assert tok.THINK_END in enc[1].input_ids
    # Multi-turn example must mask user prompts with -100 while keeping both assistant turns active
    assert enc[0].labels[0] == -100
    assert enc[0].active_tokens > 10

    # 3. Payload token weights scope strictly to non-replay post-</think> tokens
    sft_batches = build_sft_batches(tok, rows, batch_size=3, max_length=140, payload_weight=4.5)
    assert len(sft_batches) == 1
    b0 = sft_batches[0]
    assert b0.token_weights is not None
    assert float(b0.token_weights.max().item()) == pytest.approx(4.5)

    # 4. Multi-slice eval grouping
    slices = build_eval_slices(tok, rows, batch_size=2, max_length=140)
    assert set(slices.keys()) == {"mc", "replay_math"}

    # 5. Offline Top-K shard capture -> load with selective token_alpha_kl
    teacher = _QwenStyleCausalLM(vocab=128, d=24)
    sdir = tmp_path / "topk_shards"
    cap_rec = capture_topk_shards(
        teacher,
        tok,
        rows,
        sdir,
        top_k=16,
        batch_size=2,
        max_length=140,
        dtype=torch.float32,
        device="cpu",
    )
    assert cap_rec.num_examples == 3
    assert cap_rec.num_batches == 2
    assert (sdir / "shard_manifest.json").exists()

    kd_batches = load_offline_topk_batches(
        sdir,
        tokenizer=tok,
        payload_weight=4.0,
        target_think_alpha=0.05,
        target_payload_alpha=0.25,
        replay_alpha=0.45,
    )
    assert len(kd_batches) == 2
    assert kd_batches[0].token_alpha_kl is not None
    unique_alphas = {round(float(v), 2) for v in torch.unique(kd_batches[0].token_alpha_kl).tolist()}
    assert unique_alphas.issubset({0.05, 0.25, 0.45})


def test_cli_leak_audit_and_end_to_end_train_modes(tmp_path: Path) -> None:
    tok = _DeterministicWordTokenizer()
    train_p = tmp_path / "train.jsonl"
    eval_clean_p = tmp_path / "eval_clean.jsonl"
    eval_leaked_p = tmp_path / "eval_leaked.jsonl"
    pref_p = tmp_path / "pref.jsonl"

    train_rows = [
        {"id": f"tr_{i}", "prompt": f"write machine code function variant {i} with distinct specification alpha beta", "response": "<think>plan</think>89F8C3"}
        for i in range(6)
    ]
    eval_clean = [
        {"id": "ev_1", "prompt": "completely unrelated heldout benchmark prompt about matrix determinant delta", "response": "42", "slice": "dev_math"},
        {"id": "ev_2", "prompt": "translate hexadecimal bytes into assembly instructions cleanly omega", "response": "add eax, edi", "slice": "dev_mc"},
    ]
    eval_leaked = [
        {"id": "ev_leak", "prompt": train_rows[0]["prompt"], "response": "89F8C3", "slice": "dev_mc"},
    ]
    pref_rows = [
        {"prompt": f"pref prompt {i}", "chosen": "<think>ok</think>4801F8C3", "rejected": "bad"}
        for i in range(4)
    ]

    for path, items in (
        (train_p, train_rows),
        (eval_clean_p, eval_clean),
        (eval_leaked_p, eval_leaked),
        (pref_p, pref_rows),
    ):
        path.write_text("\n".join(json.dumps(r) for r in items) + "\n", encoding="utf-8")

    # CLI audit-leak exit codes
    assert cli_main(["audit-leak", "--train-jsonl", str(train_p), "--eval-jsonl", str(eval_clean_p)]) == 0
    assert cli_main(["audit-leak", "--train-jsonl", str(train_p), "--eval-jsonl", str(eval_leaked_p)]) == 2
    assert run_leak_audit([train_p], [eval_clean_p]).passed is True

    # Pre-flight LeakageGuard must block train_causal_lm when eval overlaps train
    with pytest.raises(RuntimeError, match="Pre-flight LeakageGuard blocked training"):
        train_causal_lm(
            _QwenStyleCausalLM(vocab=128, d=24),
            out_dir=tmp_path / "blocked_run",
            mode="sft",
            train_jsonl=train_p,
            eval_jsonl=eval_leaked_p,
            tokenizer=tok,
            total_steps=2,
            dtype=torch.float32,
            gradient_checkpointing=False,
        )

    # 1. SFT + ValDeltaGate + inline WiSE-FT export
    rec_sft, peft_sft = train_causal_lm(
        _QwenStyleCausalLM(vocab=128, d=24),
        out_dir=tmp_path / "run_sft",
        mode="sft",
        train_jsonl=train_p,
        eval_jsonl=eval_clean_p,
        tokenizer=tok,
        lora_r=4,
        lora_alpha=8.0,
        total_steps=4,
        batch_size=2,
        grad_accum=1,
        payload_weight=3.0,
        wise_ft_attn_alpha=0.94,
        wise_ft_mlp_alpha=0.88,
        dtype=torch.float32,
        gradient_checkpointing=False,
    )
    assert rec_sft.completed_steps == 4
    assert peft_sft is not None and (peft_sft / "adapter_model.safetensors").exists()
    assert (tmp_path / "run_sft" / "stage_receipt.json").exists()

    # 2. SMPO preference mode
    assert len(build_preference_batches(tok, pref_p, batch_size=2)) == 2
    rec_smpo, peft_smpo = train_causal_lm(
        _QwenStyleCausalLM(vocab=128, d=24),
        out_dir=tmp_path / "run_smpo",
        mode="smpo",
        train_jsonl=pref_p,
        tokenizer=tok,
        lora_r=4,
        total_steps=3,
        batch_size=4,
        grad_accum=1,
        dtype=torch.float32,
        gradient_checkpointing=False,
    )
    assert rec_smpo.completed_steps == 3
    assert peft_smpo is not None and (peft_smpo / "adapter_config.json").exists()

    # 3. Offline Top-K KD mode + CLI `wise-ft` subcommand
    shard_dir = tmp_path / "cli_shards"
    capture_topk_shards(
        _QwenStyleCausalLM(vocab=128, d=24),
        tok,
        train_p,
        shard_dir,
        top_k=16,
        batch_size=2,
        dtype=torch.float32,
        device="cpu",
    )
    rec_kd, peft_kd = train_causal_lm(
        _QwenStyleCausalLM(vocab=128, d=24),
        out_dir=tmp_path / "run_kd",
        mode="topk_kd",
        shard_dir=shard_dir,
        eval_jsonl=eval_clean_p,
        tokenizer=tok,
        lora_r=4,
        total_steps=4,
        grad_accum=1,
        target_think_alpha=0.05,
        target_payload_alpha=0.25,
        replay_alpha=0.45,
        dtype=torch.float32,
        gradient_checkpointing=False,
    )
    assert rec_kd.completed_steps == 4
    merged_cli_dir = tmp_path / "cli_wise_soup"
    assert (
        cli_main(
            [
                "wise-ft",
                "--adapters",
                str(peft_sft),
                str(peft_kd),
                "--out-dir",
                str(merged_cli_dir),
                "--attn-alpha",
                "0.92",
                "--mlp-alpha",
                "0.85",
            ]
        )
        == 0
    )
    assert (merged_cli_dir / "adapter_model.safetensors").exists()


def _ddp_worker(rank: int, world_size: int, port: int, tmp_dir: str, base_sd_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["MYRON_DIST_BACKEND"] = "gloo"

    base = _QwenStyleCausalLM(vocab=64, d=24)
    base.load_state_dict(torch.load(base_sd_path, map_location="cpu", weights_only=True))
    # Perturb initial LoRA seed per rank BEFORE runner.run() to prove step-0 broadcast_trainable_params syncs them!
    torch.manual_seed(100 + rank * 77)
    wrapped = wrap_hf_causal_lm(
        base,
        lora_r=4,
        lora_alpha=8.0,
        dtype=torch.float32,
        device="cpu",
        gradient_checkpointing=False,
        load_tokenizer=False,
    )

    torch.manual_seed(55)
    batches = [
        SftBatch(
            input_ids=torch.randint(1, 60, (2, 12), dtype=torch.long),
            labels=torch.randint(1, 60, (2, 12), dtype=torch.long),
        )
        for _ in range(8)
    ]
    eval_slices = {"val": batches[:2]}
    recipe = SftPreferenceRecipe(
        model_builder=wrapped.as_builder(),
        train_batches=batches,
        eval_slices=eval_slices,
        chunk_size=32,
    )
    cfg = RunConfig(
        run_dir=Path(tmp_dir) / "ddp_run",
        total_steps=6,
        lr=5e-3,
        warmup_steps=1,
        grad_accum=2,
        eval_every=3,
        ckpt_every=6,
        ema_decay=0.9,
        seed=42,
    )
    runner = CudaEngineRunner(cfg, gate=ValDeltaGate(higher_is_better=True))
    rec = runner.run(recipe)

    trainable_sd = {k: v.detach().cpu() for k, v in wrapped.model.named_parameters() if v.requires_grad}
    torch.save(
        {
            "weights": trainable_sd,
            "final_loss": rec.final_loss,
            "best_primary": rec.best_primary,
            "best_step": rec.best_step,
        },
        Path(tmp_dir) / f"rank_{rank}.pt",
    )


def test_two_rank_gloo_ddp_bit_exact_weight_and_gate_sync(tmp_path: Path) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])

    torch.manual_seed(9)
    init_model = _QwenStyleCausalLM(vocab=64, d=24)
    base_sd_path = tmp_path / "base_init.pt"
    torch.save(init_model.state_dict(), base_sd_path)

    mp.spawn(
        _ddp_worker,
        args=(2, port, str(tmp_path), str(base_sd_path)),
        nprocs=2,
        join=True,
    )

    r0 = torch.load(tmp_path / "rank_0.pt", map_location="cpu", weights_only=False)
    r1 = torch.load(tmp_path / "rank_1.pt", map_location="cpu", weights_only=False)
    assert r0["final_loss"] == pytest.approx(r1["final_loss"], rel=1e-6, abs=1e-6)
    assert r0["best_primary"] == pytest.approx(r1["best_primary"], rel=1e-6, abs=1e-6)
    assert r0["best_step"] == r1["best_step"]

    max_param_diff = max(
        float(torch.max(torch.abs(r0["weights"][k] - r1["weights"][k])).item())
        for k in r0["weights"]
    )
    assert max_param_diff == 0.0, f"Rank 0 vs Rank 1 trained parameter drift: {max_param_diff}"


def test_cross_family_vlm_exclude_modules_multitoken_think_and_dapo_rl_helpers(tmp_path: Path) -> None:
    """Verify VLM `.language_model` scoping + `exclude_modules`, multi-token `</think>`, system folding, and RL post-EOS / DAPO helpers."""
    from myron.data import _render_chat_text, compute_payload_token_weights, compute_selective_token_alpha_kl
    from myron.recipes import apply_dapo_overlong_penalty, mask_post_eos_labels

    # 1. Multimodal VLM wrapper with sibling `vision_tower` sharing `q_proj`/`v_proj` leaf names
    class _VlmContainer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_tower = _TinyAttention(16)
            self.language_model = _TinyDecoderTrunk(vocab=64, d=24)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False) -> _FakeTrunkOut:
            return self.language_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache)

    class _Gemma3StyleVLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _VlmContainer()
            self.lm_head = nn.Linear(24, 64, bias=False)

        def forward(self, input_ids: torch.Tensor) -> Any:
            h = self.model(input_ids=input_ids).last_hidden_state
            return type("Out", (), {"logits": self.lm_head(h)})()

    vlm = _Gemma3StyleVLM()
    w_vlm = wrap_hf_causal_lm(
        vlm,
        lora_r=4,
        lora_alpha=8.0,
        lora_targets="all-linear",
        dtype=torch.float32,
        device="cpu",
        gradient_checkpointing=False,
        load_tokenizer=False,
    )
    assert w_vlm.split_parity_max_err < 1e-5
    # `vision_tower.q_proj` MUST NOT be LoRA-wrapped; `language_model.attn.q_proj` MUST be LoRALinear
    assert not isinstance(vlm.model.vision_tower.q_proj, LoRALinear)
    assert isinstance(vlm.model.language_model.attn.q_proj, LoRALinear)

    vlm_peft = tmp_path / "vlm_peft"
    w_vlm.save_peft_pretrained(vlm_peft)
    acfg = json.loads((vlm_peft / "adapter_config.json").read_text(encoding="utf-8"))
    assert "exclude_modules" in acfg
    assert any("vision_tower" in p for p in acfg["exclude_modules"])

    # 2. Multi-token `</think>` sequence (e.g. Gemma-3 [954, 36345, 236813] / Mistral [1885, 74045, 1062])
    ids = torch.tensor([[10, 11, 95, 36, 23, 44, 45, 106]])
    lbl = torch.tensor([[-100, -100, 95, 36, 23, 44, 45, 106]])
    tw = compute_payload_token_weights(ids, lbl, think_end_id=(95, 36, 23), payload_weight=4.5)
    assert tw is not None
    assert tw[0].tolist() == [0.0, 0.0, 1.0, 1.0, 1.0, 4.5, 4.5, 4.5]
    ta = compute_selective_token_alpha_kl(
        ids, lbl, think_end_id=(95, 36, 23), target_think_alpha=0.05, target_payload_alpha=0.25, replay_alpha=0.45
    )
    assert ta is not None
    assert [round(x, 2) for x in ta[0].tolist()] == [0.05, 0.05, 0.05, 0.05, 0.05, 0.25, 0.25, 0.25]

    # 3. Silent `system`-role dropping chat template fallback (Mistral/Gemma-2 style)
    class _SysDroppingTokenizer:
        def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = False) -> str:
            _ = (tokenize, add_generation_prompt)
            return "".join(f"[{m['role']}]{m['content']}" for m in messages if m["role"] != "system")

    rendered = _render_chat_text(
        _SysDroppingTokenizer(),
        [{"role": "system", "content": "CRITICAL_ABI_SYSTEM_RULE"}, {"role": "user", "content": "Write ret."}],
        add_generation_prompt=True,
    )
    assert "CRITICAL_ABI_SYSTEM_RULE" in rendered

    # 4. RL post-EOS right-padding mask & DAPO soft overlong penalty
    comp = torch.tensor([[12, 13, 106, 0, 0], [21, 22, 23, 24, 25]])
    masked, hit_eos, act_lens = mask_post_eos_labels(comp, [1, 106])
    assert masked[0].tolist() == [12, 13, 106, -100, -100]
    assert masked[1].tolist() == [21, 22, 23, 24, 25]
    assert hit_eos == [True, False] and act_lens == [3, 5]
    assert apply_dapo_overlong_penalty(1.0, 4, True, 10, overlong_buffer=4, max_penalty=0.5) == pytest.approx(1.0)
    assert apply_dapo_overlong_penalty(1.0, 8, True, 10, overlong_buffer=4, max_penalty=0.5) == pytest.approx(0.75)
    assert apply_dapo_overlong_penalty(1.0, 10, False, 10, overlong_buffer=4, max_penalty=0.5) == pytest.approx(0.5)

    # 5. Template-wrapped benchmark LeakageGuard (`spec_text` + `raw_hex` + ubiquitous boilerplate df filter)
    from myron.cli import run_leak_audit

    abi_prefix = (
        "Synthesize raw 64-bit x86-64 Linux System V ABI machine code implementing C signature "
        "int64_t f(const int32_t *arr, int64_t n). Specification: "
    )
    fmt_suffix = " Put the exact final integer answer inside \\boxed{...} with no units or prose."
    eval_tmpl_p = tmp_path / "eval_tmpl.jsonl"
    train_clean_p = tmp_path / "train_tmpl_clean.jsonl"
    train_leak_p = tmp_path / "train_tmpl_leak.jsonl"

    eval_rows = [
        {
            "task_id": "ev_syn_1",
            "prompt": abi_prefix + "Count strictly decreasing adjacent pairs across all signed 32-bit array elements.",
            "spec_text": "Count strictly decreasing adjacent pairs across all signed 32-bit array elements.",
        }
    ] + [
        {
            "task_id": f"ev_math_{k}",
            "prompt": f"Compute distinct lattice paths on grid {k}x{k+3} avoiding diagonal {k*7 + 11}." + fmt_suffix,
        }
        for k in range(1, 10)
    ]
    eval_tmpl_p.write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8")

    clean_train = [
        {
            "task_id": "tr_syn_1",
            "prompt": abi_prefix + "Count non-zero even elements inside the signed 32-bit input buffer.",
            "spec_text": "Count non-zero even elements inside the signed 32-bit input buffer.",
        },
        {
            "task_id": "tr_math_1",
            "prompt": "Find modular inverse of 37 modulo 1009 using extended Euclidean reduction." + fmt_suffix,
        },
    ]
    train_clean_p.write_text("\n".join(json.dumps(r) for r in clean_train) + "\n", encoding="utf-8")
    rec_clean = run_leak_audit([train_clean_p], [eval_tmpl_p])
    assert rec_clean.passed and rec_clean.shingle_hits == 0 and rec_clean.exact_text_hits == 0

    leaked_train = clean_train + [
        {
            "task_id": "tr_leaked",
            "prompt": abi_prefix + "Count strictly decreasing adjacent pairs across all signed 32-bit array elements.",
            "spec_text": "Count strictly decreasing adjacent pairs across all signed 32-bit array elements.",
        }
    ]
    train_leak_p.write_text("\n".join(json.dumps(r) for r in leaked_train) + "\n", encoding="utf-8")
    rec_leak = run_leak_audit([train_leak_p], [eval_tmpl_p])
    assert not rec_leak.passed and (rec_leak.shingle_hits >= 1 or rec_leak.exact_text_hits >= 1)

    # 6. `eval_cot_stub=True` masks `<think>\n</think>\n` prefix on answer-only CoT validation rows
    from myron.data import tokenize_chat_dataset

    tok_stub = _DeterministicWordTokenizer()
    bare_eval = [
        {
            "id": "ev_bare",
            "system": "Reason inside <think>...</think> and after closing </think> output ONLY <hex>...</hex>.",
            "prompt": "Emit ret.",
            "response": "<hex>c3</hex>",
        }
    ]
    ex_plain = tokenize_chat_dataset(tok_stub, bare_eval, eval_cot_stub=False)[0]
    ex_stub = tokenize_chat_dataset(tok_stub, bare_eval, eval_cot_stub=True)[0]
    assert len(ex_stub.input_ids) > len(ex_plain.input_ids)
    assert ex_stub.active_tokens == ex_plain.active_tokens
