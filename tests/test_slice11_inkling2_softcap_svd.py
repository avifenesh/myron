"""Slice 11 deterministic unit & autograd-parity tests: Inkling-2 softcapping, Thin-QR SVD WiSE-FT, nested `.linear` LoRA, structured `<|content_thinking|>`, and DAPO dynamic resampling."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from myron.adapters.lora import LoRALinear
from myron.backends.torch_cuda.kernels.chunked_head import (
    chunked_linear_cross_entropy,
    chunked_token_logprobs,
)
from myron.backends.torch_cuda.kernels.shortlist_kl import fused_shortlist_topk_kl
from myron.data import (
    build_eval_slices,
    build_preference_batches,
    build_sft_batches,
    capture_topk_shards,
    load_offline_topk_batches,
    tokenize_chat_dataset,
)
from myron.hf import (
    extract_model_logit_softcap,
    load_peft_pretrained,
    merge_peft_wise_ft,
    save_peft_pretrained,
    wrap_hf_causal_lm,
)
from myron.protocol import RunConfig
from myron.recipes.distill_offline import OfflineTopKDistillRecipe
from myron.recipes.rl_grpo import GrpoGroupPromptBatch, OnlineGrpoRecipe
from myron.recipes.sft_pref import SftPreferenceRecipe


def test_chunked_linear_ce_and_token_logprobs_softcap_fp32_autograd_parity() -> None:
    torch.manual_seed(1101)
    bsz, seq, dim, vocab = 3, 7, 16, 97
    softcap = 30.0

    h1 = (torch.randn(bsz, seq, dim, dtype=torch.float32) * 3.5).requires_grad_(True)
    w1 = (torch.randn(vocab, dim, dtype=torch.float32) * 2.5).requires_grad_(True)
    b1 = (torch.randn(vocab, dtype=torch.float32) * 1.5).requires_grad_(True)
    targets = torch.randint(0, vocab, (bsz, seq), dtype=torch.long)
    targets[0, 2] = -100
    targets[2, 5] = -100
    tok_w = torch.rand(bsz, seq, dtype=torch.float32) + 0.25

    h2 = h1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    b2 = b1.detach().clone().requires_grad_(True)

    loss_tiled = chunked_linear_cross_entropy(
        h1, w1, targets, bias=b1, ignore_index=-100, chunk_size=5, token_weights=tok_w, logit_softcap=softcap
    )
    loss_tiled.backward()

    z_ref = softcap * torch.tanh((F.linear(h2, w2, b2)) / softcap)
    nll_per_tok = F.cross_entropy(z_ref.view(-1, vocab), targets.view(-1), ignore_index=-100, reduction="none")
    valid_f = (targets.view(-1) != -100).float() * tok_w.view(-1)
    loss_ref = (nll_per_tok * valid_f).sum() / valid_f.sum()
    loss_ref.backward()

    assert torch.allclose(loss_tiled, loss_ref, atol=1e-6, rtol=1e-6)
    assert h1.grad is not None and h2.grad is not None
    assert w1.grad is not None and w2.grad is not None
    assert b1.grad is not None and b2.grad is not None
    assert float((h1.grad - h2.grad).abs().max().item()) < 1e-5
    assert float((w1.grad - w2.grad).abs().max().item()) < 1e-5
    assert float((b1.grad - b2.grad).abs().max().item()) < 1e-5

    # Also verify chunked_token_logprobs forward + backward with softcapping
    h3 = h1.detach().clone().requires_grad_(True)
    w3 = w1.detach().clone().requires_grad_(True)
    h4 = h1.detach().clone().requires_grad_(True)
    w4 = w1.detach().clone().requires_grad_(True)
    up_grad = torch.randn(bsz, seq, dtype=torch.float32)

    lp_tiled = chunked_token_logprobs(h3, w3, targets, ignore_index=-100, chunk_size=4, logit_softcap=softcap)
    (lp_tiled * up_grad).sum().backward()

    z4 = softcap * torch.tanh(F.linear(h4, w4) / softcap)
    lp_all = F.log_softmax(z4, dim=-1)
    safe_t = targets.clamp(min=0)
    lp_ref = torch.where(targets != -100, lp_all.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1), torch.zeros_like(up_grad))
    (lp_ref * up_grad).sum().backward()

    assert float((lp_tiled - lp_ref).abs().max().item()) < 1e-5
    assert h3.grad is not None and h4.grad is not None
    assert w3.grad is not None and w4.grad is not None
    assert float((h3.grad - h4.grad).abs().max().item()) < 1e-5
    assert float((w3.grad - w4.grad).abs().max().item()) < 1e-5


@pytest.mark.parametrize("temperature", [1.0, 2.0])
def test_fused_shortlist_topk_kl_softcap_fp32_autograd_parity(temperature: float) -> None:
    torch.manual_seed(1102)
    n_tok, dim, vocab, top_k = 11, 16, 83, 12
    softcap = 30.0

    h1 = (torch.randn(n_tok, dim, dtype=torch.float32) * 3.2).requires_grad_(True)
    w1 = (torch.randn(vocab, dim, dtype=torch.float32) * 2.4).requires_grad_(True)
    h2 = h1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)

    targets = torch.randint(0, vocab, (n_tok,), dtype=torch.long)
    targets[3] = -100
    tok_w = torch.rand(n_tok, dtype=torch.float32) + 0.4
    tok_alpha = torch.linspace(0.10, 0.75, steps=n_tok, dtype=torch.float32)

    t_logits = softcap * torch.tanh((torch.randn(n_tok, vocab, dtype=torch.float32) * 3.0) / softcap)
    t_lp_full = F.log_softmax(t_logits / temperature, dim=-1)
    tk_lp, tk_ids = torch.topk(t_lp_full, k=top_k, dim=-1)
    tail_p = (1.0 - tk_lp.exp().sum(dim=-1)).clamp(min=0.0, max=1.0)

    out_tiled = fused_shortlist_topk_kl(
        hidden=h1,
        weight=w1,
        targets=targets,
        topk_ids=tk_ids,
        topk_logprobs=tk_lp,
        tail_prob=tail_p,
        alpha_kl=0.5,
        temperature=temperature,
        chunk_size=4,
        token_weights=tok_w,
        token_alpha_kl=tok_alpha,
        logit_softcap=softcap,
    )
    out_tiled.total_loss.backward()

    z_ref = softcap * torch.tanh(F.linear(h2, w2) / softcap)
    valid_f = (targets != -100).float() * tok_w
    safe_t = targets.clamp(min=0)
    lse_1 = torch.logsumexp(z_ref, dim=-1)
    ce_rows = lse_1 - z_ref.gather(1, safe_t.unsqueeze(1)).squeeze(1)

    u_ref = z_ref / temperature
    lse_t = torch.logsumexp(u_ref, dim=-1, keepdim=True)
    logq_tk = u_ref.gather(1, tk_ids) - lse_t
    q_tk = logq_tk.exp()
    p_tk = tk_lp.exp()
    q_tail = (1.0 - q_tk.sum(dim=-1)).clamp(min=1e-7, max=1.0)
    kl_tk = (p_tk * (tk_lp - logq_tk)).sum(dim=-1)
    tail_kl = torch.where(
        tail_p > 1e-8,
        tail_p * (torch.log(tail_p.clamp(min=1e-12)) - torch.log(q_tail)),
        torch.zeros_like(q_tail),
    )
    kl_rows = (kl_tk + tail_kl) * (temperature * temperature)
    tot_ref = (((1.0 - tok_alpha) * ce_rows + tok_alpha * kl_rows) * valid_f).sum() / valid_f.sum()
    tot_ref.backward()

    assert torch.allclose(out_tiled.total_loss, tot_ref, atol=1e-5, rtol=1e-5)
    assert h1.grad is not None and h2.grad is not None
    assert w1.grad is not None and w2.grad is not None
    assert float((h1.grad - h2.grad).abs().max().item()) < 2e-5
    assert float((w1.grad - w2.grad).abs().max().item()) < 2e-5


def test_thin_qr_svd_wise_ft_eliminates_bilinear_cross_terms_and_supports_anchor(tmp_path: Path) -> None:
    torch.manual_seed(1103)
    d_out, d_in, rank = 32, 28, 8
    alpha_lora = 16.0
    scaling = alpha_lora / float(rank)

    def _write_adapter(path: Path, a: torch.Tensor, b: torch.Tensor) -> Path:
        path.mkdir(parents=True, exist_ok=True)
        from safetensors.torch import save_file

        save_file(
            {
                "base_model.model.layers.0.self_attn.q_proj.linear.lora_A.weight": a.float(),
                "base_model.model.layers.0.self_attn.q_proj.linear.lora_B.weight": b.float(),
            },
            str(path / "adapter_model.safetensors"),
        )
        (path / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "task_type": "CAUSAL_LM",
                    "r": rank,
                    "lora_alpha": alpha_lora,
                    "target_modules": ["q_proj.linear"],
                    "use_rslora": False,
                }
            ),
            encoding="utf-8",
        )
        return path

    # Build two orthogonal rank-3 updates inside rank-8 adapters plus a rank-2 Stage-A anchor (total rank = 8 <= r!)
    u_basis, _ = torch.linalg.qr(torch.randn(d_out, 8))
    v_basis, _ = torch.linalg.qr(torch.randn(d_in, 8))

    b_anc = torch.zeros(d_out, rank)
    a_anc = torch.zeros(rank, d_in)
    b_anc[:, :2] = u_basis[:, :2] * 1.4
    a_anc[:2, :] = v_basis[:, :2].t() * 1.1

    b1 = torch.zeros(d_out, rank)
    a1 = torch.zeros(rank, d_in)
    b1[:, :3] = u_basis[:, 2:5] * 1.8
    a1[:3, :] = v_basis[:, 2:5].t() * 1.3

    b2 = torch.zeros(d_out, rank)
    a2 = torch.zeros(rank, d_in)
    b2[:, :3] = u_basis[:, 5:8] * 1.6
    a2[:3, :] = v_basis[:, 5:8].t() * 1.2

    d_anc = _write_adapter(tmp_path / "stage_a_anchor", a_anc, b_anc)
    d1 = _write_adapter(tmp_path / "rl_ckpt_1", a1, b1)
    d2 = _write_adapter(tmp_path / "rl_ckpt_2", a2, b2)

    attn_alpha = 0.80
    out_dir = merge_peft_wise_ft([d1, d2], tmp_path / "merged_svd", attn_alpha=attn_alpha, mlp_alpha=0.80, anchor_dir=d_anc)
    sd = load_file(str(out_dir / "adapter_model.safetensors"))
    b_m = sd["base_model.model.layers.0.self_attn.q_proj.linear.lora_B.weight"]
    a_m = sd["base_model.model.layers.0.self_attn.q_proj.linear.lora_A.weight"]
    dw_merged = scaling * (b_m @ a_m)

    dw_anc = scaling * (b_anc @ a_anc)
    dw_soup = 0.5 * scaling * (b1 @ a1) + 0.5 * scaling * (b2 @ a2)
    dw_exact = (1.0 - attn_alpha) * dw_anc + attn_alpha * dw_soup

    # Exact rank-8 reconstruction of total-rank-8 anchored soup!
    rel_err = float(torch.linalg.norm(dw_merged - dw_exact) / torch.linalg.norm(dw_exact))
    assert rel_err < 1e-5

    # Contrast against naive bilinear parameter averaging, which corrupts cross terms by >40%
    dw_naive_bilinear = attn_alpha * scaling * ((0.5 * (b1 + b2)) @ (0.5 * (a1 + a2)))
    naive_soup_err = float(torch.linalg.norm(dw_naive_bilinear - attn_alpha * dw_soup) / torch.linalg.norm(attn_alpha * dw_soup))
    assert naive_soup_err > 0.35


class _WrappedLinear(nn.Module):
    def __init__(self, d_in: int, d_out: int) -> None:
        super().__init__()
        self.linear = nn.Linear(d_in, d_out, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _InklingStyleSelfAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = _WrappedLinear(d, d)
        self.k_proj = _WrappedLinear(d, d)
        self.v_proj = _WrappedLinear(d, d)
        self.o_proj = _WrappedLinear(d, d)
        self.o_proj.gate_proj = nn.Linear(d, d, bias=False)  # type: ignore[attr-defined]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        g = torch.sigmoid(self.o_proj.gate_proj(x))  # type: ignore[operator]
        return self.o_proj(q * g + 0.1 * (self.k_proj(x) + self.v_proj(x)))


class _InklingStyleMoELayer(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.self_attn = _InklingStyleSelfAttn(d)
        self.gate = nn.Linear(d, 4, bias=False)  # MoE router gate — must NOT be LoRA-adapted

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _router_scores = torch.sigmoid(self.gate(x))
        return x + 0.2 * self.self_attn(x)


class _InklingStyleLoopVLM(nn.Module):
    """Mimics `Inkling2LoopForConditionalGeneration` (`.model.language_model`, `.model.visual`, looped core, `final_logit_softcapping=30.0`)."""

    def __init__(self, vocab: int = 80, d: int = 24) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            _name_or_path="mock/Inkling-2-Mini",
            use_cache=True,
            text_config=SimpleNamespace(final_logit_softcapping=30.0, use_cache=True),
        )
        self.model = nn.Module()
        self.model.visual = nn.Module()
        self.model.visual.q_proj = _WrappedLinear(d, d)  # Vision tower — must be excluded from text LoRA!

        lm = nn.Module()
        lm.embed_tokens = nn.Embedding(vocab, d)
        lm.layers = nn.ModuleList([_InklingStyleMoELayer(d), _InklingStyleMoELayer(d)])

        def _lm_forward(input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False) -> Any:
            h = lm.embed_tokens(input_ids)
            h = lm.layers[0](h)
            # Loop core layer 1 three times like Inkling-2 loop_config num_passes=3
            for _ in range(3):
                h = lm.layers[1](h)
            return SimpleNamespace(last_hidden_state=h)

        lm.forward = _lm_forward  # type: ignore[method-assign]
        self.model.language_model = lm

        def _outer_trunk_forward(input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False) -> Any:
            return self.model.language_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache)

        self.model.forward = _outer_trunk_forward  # type: ignore[method-assign]
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> Any:
        h = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        sc = float(self.config.text_config.final_logit_softcapping)
        logits = sc * torch.tanh(self.lm_head(h) / sc)
        return SimpleNamespace(logits=logits)


def test_inkling2_loop_wrapper_softcap_peft_export_and_dapo_resampling(tmp_path: Path) -> None:
    torch.manual_seed(1104)
    base = _InklingStyleLoopVLM(vocab=72, d=20)
    assert extract_model_logit_softcap(base) == 30.0

    wrapped = wrap_hf_causal_lm(
        base,
        lora_r=4,
        lora_alpha=8.0,
        lora_targets="all-linear",
        dtype=torch.float32,
        device="cpu",
        gradient_checkpointing=True,
        verify_split=True,
        load_tokenizer=False,
    )
    assert wrapped.logit_softcap == 30.0
    assert wrapped.split_parity_max_err < 1e-5
    assert base.config.use_cache is False
    assert base.config.text_config.use_cache is False

    # Vision tower and MoE router gates must NOT be adapted
    assert not isinstance(base.model.visual.q_proj.linear, LoRALinear)
    for lyr in base.model.language_model.layers:
        assert not isinstance(lyr.gate, LoRALinear)
        assert isinstance(lyr.self_attn.q_proj.linear, LoRALinear)
        assert isinstance(lyr.self_attn.o_proj.gate_proj, LoRALinear)

    peft_dir = wrapped.save_peft_pretrained(tmp_path / "inkling_peft")
    cfg = json.loads((peft_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert "q_proj.linear" in cfg["target_modules"]
    assert "gate_proj" in cfg["target_modules"]
    assert "linear" not in cfg["target_modules"]
    assert any("visual.q_proj.linear" in ex for ex in cfg.get("exclude_modules", []))

    # Round-trip reload into fresh model
    fresh = _InklingStyleLoopVLM(vocab=72, d=20)
    fresh.load_state_dict({k: v for k, v in base.state_dict().items() if "lora_" not in k}, strict=False)
    n_loaded = load_peft_pretrained(fresh, peft_dir)
    assert n_loaded == 20  # 2 layers * 5 projections * (A, B)

    # Verify OnlineGrpoRecipe auto-detects softcap=30.0 and dynamically resamples zero-variance groups
    p_flat = GrpoGroupPromptBatch(prompt_ids=torch.tensor([[2, 3, 4]], dtype=torch.long), prompt_meta=("flat",))
    p_live = GrpoGroupPromptBatch(prompt_ids=torch.tensor([[5, 6, 7]], dtype=torch.long), prompt_meta=("live",))
    call_counter = {"n": 0}

    def _verifier(comp: torch.Tensor, meta: object) -> float:
        if meta == "flat":
            return 0.0  # zero std -> triggers DAPO dynamic resample!
        call_counter["n"] += 1
        return 1.0 if (call_counter["n"] % 2 == 1) else 0.0

    rl_recipe = OnlineGrpoRecipe(
        model_builder=wrapped.as_builder(),
        prompt_batches=[p_live, p_flat],
        eval_slices={},
        reward_verifier=_verifier,
        group_size=4,
        gen_len=5,
        mode="dapo",
        kl_beta=0.02,
        filter_zero_variance_groups=True,
        max_resample_rounds=2,
    )
    st = rl_recipe.build_state(RunConfig(run_dir=tmp_path / "rl_run", total_steps=2))
    assert st.extra is not None and st.extra["logit_softcap"] == 30.0
    loss, met = rl_recipe.forward_and_loss(st, p_flat)
    assert met["resample_rounds_used"] == 1.0
    assert met["active_group_frac"] == 1.0
    loss.backward()


class _MockInklingTokenizer:
    """Deterministic tokenizer mimicking Inkling-2's `<|content_thinking|>` / `<|content_text|>` structured template."""

    chat_template = (
        "{% for m in messages %}"
        "{% if m['role'] == 'assistant' %}"
        "{% if m.get('reasoning_content') %}<|message_model|><|content_thinking|>{{ m['reasoning_content'] }}<|end_message|>{% endif %}"
        "<|message_model|><|content_text|>{{ m['content'] }}<|end_message|><|content_model_end_sampling|>"
        "{% else %}"
        "<|message_{{ m['role'] }}|><|content_text|>{{ m['content'] }}<|end_message|>"
        "{% endif %}"
        "{% endfor %}"
        "{% if add_generation_prompt %}<|message_model|>{% endif %}"
    )
    pad_token_id = 0
    eos_token_id = 5

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {
            "<pad>": 0,
            "<|message_model|>": 1,
            "<|content_thinking|>": 2,
            "<|content_text|>": 3,
            "<|end_message|>": 4,
            "<|content_model_end_sampling|>": 5,
        }

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        reasoning_effort: str = "medium",
        **_kw: Any,
    ) -> str:
        eff_hdr = f"<|message_system|><|content_text|>Thinking effort: {reasoning_effort}<|end_message|>"
        parts = [eff_hdr]
        for m in messages:
            role = m["role"]
            if role == "assistant":
                rc = m.get("reasoning_content")
                if rc:
                    parts.append(f"<|message_model|><|content_thinking|> {rc} <|end_message|>")
                parts.append(f"<|message_model|><|content_text|> {m['content']} <|end_message|><|content_model_end_sampling|>")
            else:
                parts.append(f"<|message_{role}|><|content_text|> {m['content']} <|end_message|>")
        if add_generation_prompt:
            if reasoning_effort != "none":
                parts.append("<|message_model|><|content_thinking|>")
            else:
                parts.append("<|message_model|><|content_text|>")
        out = " ".join(parts)
        assert not tokenize
        return out

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Split special tags cleanly so `<|message_model|><|content_text|>` tokenizes deterministically
        spaced = text
        for sp in (
            "<|message_model|>",
            "<|content_thinking|>",
            "<|content_text|>",
            "<|end_message|>",
            "<|content_model_end_sampling|>",
        ):
            spaced = spaced.replace(sp, f" {sp} ")
        ids: list[int] = []
        for tok in spaced.split():
            if tok not in self._vocab:
                self._vocab[tok] = len(self._vocab)
            ids.append(self._vocab[tok])
        return ids


def test_inkling2_structured_reasoning_tokenization_payload_weights_eval_stub_and_shards(tmp_path: Path) -> None:
    tok = _MockInklingTokenizer()
    rows = [
        {
            "id": "r_think_tag",
            "prompt": "Assemble ret",
            "response": "<think>\ncompute offset 0x00: c3\n</think>\n<hex>c3</hex>",
        },
        {
            "id": "r_native_rc",
            "prompt": "Compute 6*7",
            "reasoning_content": "six times seven is forty two " * 12,
            "response": "<think>\nsix times seven is forty two\n</think>\n\\boxed{42}",
        },
    ]
    enc = tokenize_chat_dataset(tok, rows, max_length=42, chat_template_kwargs={"reasoning_effort": "high"})
    assert len(enc) == 2
    # Smart truncation must preserve `<|content_text|> \boxed{42}` even when reasoning_content was long,
    # and `<think>` tags in `response` must NEVER leak into `<|content_text|>` when `reasoning_content` is also set!
    ct_id = tok._vocab["<|content_text|>"]
    assert ct_id in enc[1].input_ids
    assert tok._vocab["\\boxed{42}"] in enc[1].input_ids
    assert tok._vocab.get("<think>", -999) not in enc[1].input_ids

    sft_batches = build_sft_batches(
        tok, rows, batch_size=2, max_length=64, payload_weight=3.0, chat_template_kwargs={"reasoning_effort": "medium"}
    )
    b0 = sft_batches[0]
    assert b0.token_weights is not None
    # Active thinking tokens get weight 1.0; post-`<|message_model|><|content_text|>` payload tokens get weight 3.0!
    active_w = b0.token_weights[0][b0.labels[0] != -100]
    assert bool((active_w == 1.0).any().item())
    assert bool((active_w == 3.0).any().item())

    # eval_cot_stub=True masks the empty `<|content_thinking|>` stub on answer-only validation rows
    eval_rows = [{"id": "ev1", "slice": "hebrew_reasoning", "prompt": "כמה זה 7*8?", "response": "\\boxed{56}"}]
    ev_slices = build_eval_slices(tok, eval_rows, eval_cot_stub=True)
    ev_b = ev_slices["hebrew_reasoning"][0]
    scored_ids = [int(x) for x in ev_b.labels[0].tolist() if x != -100]
    assert tok._vocab["<|content_thinking|>"] not in scored_ids
    assert tok._vocab["\\boxed{56}"] in scored_ids

    # Preference batches with structured reasoning
    pref_rows = [
        {
            "prompt": "emit ret",
            "chosen_reasoning_content": "c3 is near ret",
            "chosen": "<hex>c3</hex>",
            "rejected_reasoning_content": "wrong opcode",
            "rejected": "<hex>90</hex>",
        }
    ]
    p_batches = build_preference_batches(tok, pref_rows, batch_size=1)
    assert len(p_batches) == 1

    # Softcapped capture_topk_shards -> load_offline_topk_batches -> Sft/OfflineTopKDistillRecipe
    vocab_sz = max(tok._vocab.values()) + 16
    teacher = _InklingStyleLoopVLM(vocab=vocab_sz, d=16)
    shard_dir = tmp_path / "ink_shards"
    cap_rec = capture_topk_shards(teacher, tok, rows, shard_dir, top_k=8, batch_size=2, max_length=64)
    assert cap_rec.num_examples == 2
    manifest = json.loads((shard_dir / "shard_manifest.json").read_text(encoding="utf-8"))
    assert manifest["logit_softcap"] == 30.0

    kd_batches = load_offline_topk_batches(
        shard_dir, tokenizer=tok, payload_weight=2.5, target_think_alpha=0.1, target_payload_alpha=0.4
    )
    student = wrap_hf_causal_lm(
        _InklingStyleLoopVLM(vocab=vocab_sz, d=16),
        lora_r=4,
        lora_alpha=8.0,
        dtype=torch.float32,
        device="cpu",
        gradient_checkpointing=False,
        load_tokenizer=False,
    )
    kd_recipe = OfflineTopKDistillRecipe(model_builder=student.as_builder(), train_batches=kd_batches, eval_slices=ev_slices)
    kd_state = kd_recipe.build_state(RunConfig(run_dir=tmp_path / "kd_run", total_steps=2))
    assert kd_state.extra is not None and kd_state.extra["logit_softcap"] == 30.0
    kd_loss, kd_met = kd_recipe.forward_and_loss(kd_state, kd_batches[0])
    assert kd_met["dpace_overlap"] > 0.0
    kd_loss.backward()

    sft_recipe = SftPreferenceRecipe(model_builder=student.as_builder(), train_batches=sft_batches, eval_slices=ev_slices)
    sft_state = sft_recipe.build_state(RunConfig(run_dir=tmp_path / "sft_run", total_steps=2))
    assert sft_state.extra is not None and sft_state.extra["logit_softcap"] == 30.0
    ev_metric = sft_recipe.evaluate_slice(sft_state, "hebrew_reasoning", ev_slices["hebrew_reasoning"])
    assert ev_metric.score < 0.0


def test_load_hf_causal_or_vlm_pretrained_fallback(monkeypatch) -> None:
    import transformers
    from transformers import AutoModelForCausalLM

    from myron.hf import load_hf_causal_or_vlm_pretrained

    dummy_model = _InklingStyleLoopVLM(vocab=32, d=16)

    def _fail_causal(*_a, **_kw):
        raise ValueError("Unrecognized configuration class Inkling2LoopConfig for AutoModelForCausalLM.")

    class _FakeAutoVLM:
        @staticmethod
        def from_pretrained(model_id: str, **_kw):
            assert model_id == "thinkingmachines/Inkling-2-Mini"
            return dummy_model

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", _fail_causal)
    monkeypatch.setattr(transformers, "AutoModelForImageTextToText", _FakeAutoVLM, raising=False)
    loaded = load_hf_causal_or_vlm_pretrained("thinkingmachines/Inkling-2-Mini", dtype=torch.bfloat16)
    assert loaded is dummy_model

