"""Audit 2026-12-26, area `data`: chat templates, assistant-only masks, truncation, preference pairs, label shift.

Reference: TRL 1.20 SFTTrainer `assistant_only_loss` with `trl/chat_templates/qwen3_training.jinja`
(`{% generation %}` spans every assistant turn: think block + content + `<|im_end|>\\n`; user/system/tool
turns and the `<|im_start|>assistant\\n` header are masked), transformers `apply_chat_template(...,
return_assistant_tokens_mask=True)`.
"""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

QWEN = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="module")
def qtok():
    tr = pytest.importorskip("transformers")
    try:
        return tr.AutoTokenizer.from_pretrained(QWEN)
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"Qwen3 tokenizer unavailable: {exc}")


def _role_segments(tok, ids):
    """Yield (pos, role, is_header) for each position of a ChatML id stream."""
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    role = None
    header_left = 0
    out = []
    for i, t in enumerate(ids):
        if t == im_start:
            role = tok.decode([ids[i + 1]]).strip() if i + 1 < len(ids) else None
            header_left = 3  # <|im_start|>, role, "\n"
        out.append((i, role, header_left > 0))
        header_left = max(0, header_left - 1)
    return out


def _bad_supervised_positions(tok, ids, labels):
    bad = []
    for (i, role, is_header) in _role_segments(tok, ids):
        if labels[i] == -100:
            continue
        if role != "assistant" or is_header:
            bad.append((i, role, tok.decode([ids[i]])))
    return bad


MT_PLAIN = {
    "messages": [
        {"role": "user", "content": "Hi there"},
        {"role": "assistant", "content": "Hello! How can I help?"},
        {"role": "user", "content": "Tell me a joke"},
        {"role": "assistant", "content": "Why did the chicken cross the road?"},
    ]
}
MT_REASONING = {
    "messages": [
        {"role": "user", "content": "Hi there"},
        {"role": "assistant", "content": "<think>\nThe user greets me. I should greet back politely.\n</think>\n\nHello!"},
        {"role": "user", "content": "Tell me a joke"},
        {"role": "assistant", "content": "<think>\nA classic one.\n</think>\n\nWhy did the chicken cross the road?"},
    ]
}
MT_TOOL = {
    "messages": [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "Let me check."},
        {"role": "tool", "content": "sunny"},
        {"role": "assistant", "content": "It is sunny."},
    ]
}


# ---------------------------------------------------------------------------------------------
# D1: multi-turn assistant mask spills into the following user / tool turn on Qwen3-style templates.
# myron/data.py:370-390 renders msgs[:m_i+1] as a *prefix*; Qwen3's template renders the last
# assistant turn with a `<think>...</think>` block that the full conversation strips for historic
# turns, so e_idx (token count of the prefix render) overshoots into the next turn of the jointly
# tokenized ids. Reaches: build_sft_batches, build_eval_slices, build_preference_batches,
# capture_topk_shards (CLI `train --mode sft|dpo|smpo|topk_kd`, `capture-topk`).
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("row", [MT_PLAIN, MT_REASONING, MT_TOOL], ids=["plain", "historic_reasoning", "tool"])
def test_D1_multiturn_mask_only_assistant_tokens(qtok, row):
    from myron.data import tokenize_chat_dataset

    ex = tokenize_chat_dataset(qtok, [row], max_length=4096)[0]
    bad = _bad_supervised_positions(qtok, ex.input_ids, ex.labels)
    assert not bad, f"{len(bad)} non-assistant tokens supervised: {bad}"


def test_D1_build_sft_batches_mask_only_assistant_tokens(qtok):
    from myron.data import build_sft_batches

    b = build_sft_batches(qtok, [MT_REASONING], batch_size=1, max_length=4096)[0]
    ids = b.input_ids[0].tolist()
    lbl = b.labels[0].tolist()
    bad = _bad_supervised_positions(qtok, ids, lbl)
    assert not bad, f"{len(bad)} non-assistant tokens supervised: {bad}"


# coverage: correct -- every assistant turn's <|im_end|> is supervised (TRL supervises it).
def test_D1_cov_every_assistant_im_end_supervised(qtok):
    from myron.data import tokenize_chat_dataset

    im_end = qtok.convert_tokens_to_ids("<|im_end|>")
    for row in (MT_PLAIN, MT_TOOL):
        ex = tokenize_chat_dataset(qtok, [row], max_length=4096)[0]
        for i, role, _ in _role_segments(qtok, ex.input_ids):
            if ex.input_ids[i] == im_end and role == "assistant":
                assert ex.labels[i] == im_end


# coverage: correct -- enable_thinking=False masks the template-injected empty think block (TRL training template does too).
def test_D1_cov_enable_thinking_false_masks_prefilled_think(qtok):
    from myron.data import tokenize_chat_dataset

    ex = tokenize_chat_dataset(
        qtok, [{"prompt": "Hi", "response": "Hello"}], chat_template_kwargs={"enable_thinking": False}
    )[0]
    sup = [qtok.decode([i]) for i, l in zip(ex.input_ids, ex.labels) if l != -100]
    assert sup[0] == "Hello" and "<think>" not in sup and sup[-2] == "<|im_end|>"


# coverage: correct -- pad == eos collision: labels come from the template mask, so eos stays supervised.
def test_D1_cov_pad_eq_eos_keeps_eos_supervised(qtok):
    import copy

    from myron.data import build_sft_batches

    tok = copy.deepcopy(qtok)
    tok.pad_token = tok.eos_token
    rows = [{"prompt": "Hi", "response": "Hello"}, {"prompt": "Hi", "response": "Hello there, a longer answer"}]
    eos = tok.eos_token_id
    for b in build_sft_batches(tok, rows, batch_size=2, max_length=256):
        for r in range(b.input_ids.shape[0]):
            ids = b.input_ids[r].tolist()
            lbl = b.labels[r].tolist()
            # first eos in the row is the assistant <|im_end|>; it must be supervised; pads after must be masked
            first = ids.index(eos, ids.index(tok.convert_tokens_to_ids("<|im_start|>"), 3))
            last_real = max(i for i, l in enumerate(lbl) if l != -100)
            assert lbl[first] == eos
            assert all(l == -100 for l in lbl[last_real + 1 :])


# coverage: correct -- truncation keeps </think> + answer + <|im_end|> (preserve_think_end), right side.
def test_D1_cov_truncation_preserves_answer(qtok):
    from myron.data import tokenize_chat_dataset

    long_think = " ".join(f"step{i}" for i in range(600))
    row = {"prompt": "Q", "response": f"<think>\n{long_think}\n</think>\n\nThe answer is 42."}
    ex = tokenize_chat_dataset(qtok, [row], max_length=128)[0]
    assert ex.was_truncated and len(ex.input_ids) <= 128
    txt = qtok.decode([i for i, l in zip(ex.input_ids, ex.labels) if l != -100])
    assert "</think>" in txt and txt.rstrip().endswith("The answer is 42.<|im_end|>")


# ---------------------------------------------------------------------------------------------
# D2: Tether's incremental multi-turn tokenizer splices renders that disagree on historic turns.
# myron/tether/train.py:91-100 appends p_ids[prev_len:] where prev_len = len(f_ids of the previous
# turn). The previous f_ids rendered the assistant as the last turn (with `<think>\n\n</think>\n\n`),
# p_ids renders it as history (no think block), so the slice drops the next turn's
# `<|im_start|>user\n` header and first content tokens: the training stream is corrupt.
# ---------------------------------------------------------------------------------------------
def test_D2_tether_multiturn_stream_keeps_every_user_header(qtok):
    from myron.tether.train import tokenize_conversation_with_assistant_mask

    rec = {
        "effort": "off",
        "turns": [
            {"user": "Hi there, please introduce yourself in detail.", "assistant_content": "Hello! I am a helpful assistant who answers questions about many topics."},
            {"user": "Tell me a long joke about a chicken.", "assistant_content": "Why did the chicken cross the road? To get to the other side, of course, said the farmer."},
        ],
    }
    ids, mask = tokenize_conversation_with_assistant_mask(qtok, rec, 4096)
    txt = qtok.decode(ids)
    assert txt.count("<|im_start|>user\n") == 2, txt
    assert "Tell me a long joke" in txt, txt
    # And no supervised token may sit in a user turn.
    bad = _bad_supervised_positions(qtok, ids, [t if m else -100 for t, m in zip(ids, mask)])
    assert not bad, bad


# ---------------------------------------------------------------------------------------------
# D3: on-policy replay harvest truncates long prompts on the RIGHT with a hard-coded 1536 cap.
# myron/data.py:984-986: padding_side='left' but truncation_side stays 'right', max_length=1536.
# A prompt over 1536 tokens loses its `<|im_start|>assistant\n` generation prompt (and the end of
# the question). Reference: TRL GRPO/RLOO truncate prompts on the left (keep the tail).
# ---------------------------------------------------------------------------------------------
class _RecordingLM(nn.Module):
    def __init__(self, eos: int):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))
        self.generation_config = None
        self.eos = eos
        self.seen: list[torch.Tensor] = []

    def generate(self, input_ids, attention_mask=None, max_new_tokens=1, **kw):
        self.seen.append(input_ids.detach().cpu())
        tail = torch.full((input_ids.shape[0], 1), self.eos, dtype=input_ids.dtype)
        return torch.cat([input_ids, tail], dim=1)


def test_D3_harvest_keeps_generation_prompt_on_long_prompts(qtok):
    import copy

    from myron.data import harvest_on_policy_replay

    tok = copy.deepcopy(qtok)
    lm = _RecordingLM(tok.eos_token_id)
    long_prompt = " ".join(f"fact{i}." for i in range(1200)) + " QUESTION: what is fact7?"
    harvest_on_policy_replay(lm, tok, [{"prompt": long_prompt}], device="cpu", max_new_tokens=1)
    ids = lm.seen[0][0].tolist()
    gen_hdr = tok("<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
    assert ids[-len(gen_hdr) :] == gen_hdr, f"prompt tail: {tok.decode(ids[-12:])!r}"


# ---------------------------------------------------------------------------------------------
# Preference pairs
# ---------------------------------------------------------------------------------------------
# coverage: correct -- chosen and rejected share identical prompt ids; prompt masked in both.
def test_P_cov_preference_shared_prompt_and_masks(qtok):
    from myron.data import build_preference_batches

    rows = [{"prompt": "What is 2+2? Answer briefly.", "chosen": "4", "rejected": "It is five, I think."}]
    b = build_preference_batches(qtok, rows, batch_size=1, max_length=256)[0]
    c_ids, c_lbl = b.chosen_ids[0].tolist(), b.chosen_labels[0].tolist()
    r_ids, r_lbl = b.rejected_ids[0].tolist(), b.rejected_labels[0].tolist()
    c0 = next(i for i, l in enumerate(c_lbl) if l != -100)
    r0 = next(i for i, l in enumerate(r_lbl) if l != -100)
    assert c0 == r0 and c_ids[:c0] == r_ids[:r0]
    assert not _bad_supervised_positions(qtok, c_ids, c_lbl)
    assert not _bad_supervised_positions(qtok, r_ids, r_lbl)


# ---------------------------------------------------------------------------------------------
# D4: `dpo` mode (CLI `train --mode dpo`, SftPreferenceRecipe(use_ref_dpo=True)) uses length-NORMALIZED
# log-probs (myron/recipes/sft_pref.py:36-63, mean NLL) in the DPO margin. TRL DPOTrainer (loss_type
# 'sigmoid') uses summed completion log-probs: -logsigmoid(beta*((pc-rc)-(pr-rr))) with sum logps.
# ---------------------------------------------------------------------------------------------
def test_D4_ref_dpo_uses_summed_logprobs():
    from myron.adapters.lora import disable_adapters, inject_lora
    from myron.recipes.sft_pref import PreferenceBatch, compute_smpo_loss

    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    V, D = 32, 16
    model = nn.Sequential()
    model.add_module("emb", nn.Embedding(V, D))
    model.add_module("proj", nn.Linear(D, D, bias=False))
    model = model.to(dev)
    inject_lora(model, target_suffixes=("proj",), rank=4, alpha=4.0)
    with torch.no_grad():
        model.proj.lora_a.normal_()
        model.proj.lora_b.normal_()
    head = torch.randn(V, D, device=dev)

    ci = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], device=dev)
    cl = torch.tensor([[-100, -100, -100, 4, 5, 6, 7, 8]], device=dev)
    ri = torch.tensor([[1, 2, 3, 9, 10]], device=dev)
    rl = torch.tensor([[-100, -100, -100, 9, 10]], device=dev)
    batch = PreferenceBatch(ci, cl, ri, rl)
    beta = 0.1

    def sum_logp(ids, lbl):
        h = model(ids[:, :-1]).float()
        lp = F.log_softmax(h @ head.float().T, dim=-1)
        tgt = lbl[:, 1:]
        m = tgt != -100
        g = lp.gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        return (g * m).sum(-1)

    with torch.no_grad():
        pc, pr = sum_logp(ci, cl), sum_logp(ri, rl)
        with disable_adapters(model):
            rc, rr = sum_logp(ci, cl), sum_logp(ri, rl)
        ref = -F.logsigmoid(beta * ((pc - rc) - (pr - rr))).mean()
        nc, nr = (cl[:, 1:] != -100).sum(-1), (rl[:, 1:] != -100).sum(-1)
        mean_form = -F.logsigmoid(beta * ((pc - rc) / nc - (pr - rr) / nr)).mean()
        total, _ = compute_smpo_loss(
            model, head, batch, beta=beta, sft_anchor_weight=0.0, model_for_ref_dpo=model, chunk_size=64
        )
    assert torch.allclose(total.float().cpu(), ref.cpu(), atol=1e-4), (float(total), float(ref), "mean-normalized form:", float(mean_form))


# ---------------------------------------------------------------------------------------------
# coverage: correct -- label shift happens exactly once between SftBatch and the loss.
# SftPreferenceRecipe.forward_and_loss == HF model(input_ids, labels=labels).loss (which shifts internally).
# ---------------------------------------------------------------------------------------------
def test_S_cov_sft_label_shift_once(qtok):
    tr = pytest.importorskip("transformers")
    from myron.backends.torch_cuda.runner import TorchTrainState
    from myron.data import build_sft_batches
    from myron.hf import wrap_hf_causal_lm
    from myron.recipes.sft_pref import SftPreferenceRecipe

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = tr.Qwen3Config(
        vocab_size=len(qtok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    model = tr.Qwen3ForCausalLM(cfg).float()
    w = wrap_hf_causal_lm(model, lora_r=0, dtype=torch.float32, device=dev, gradient_checkpointing=False)
    b = build_sft_batches(qtok, [{"prompt": "Hi", "response": "Hello there friend"}], batch_size=1)[0]
    rec = SftPreferenceRecipe(model_builder=w.as_builder(), train_batches=[b], eval_slices={}, chunk_size=4096)
    st = TorchTrainState(model=w.model, extra={"backbone_fn": w.backbone_fn, "lm_head_weight": w.lm_head_weight, "logit_softcap": None})
    with torch.no_grad():
        loss, _ = rec.forward_and_loss(st, b)
        hf = w.model(input_ids=b.input_ids.to(dev), labels=b.labels.to(dev)).loss
    assert torch.allclose(loss.float(), hf.float(), atol=1e-4), (float(loss), float(hf))
