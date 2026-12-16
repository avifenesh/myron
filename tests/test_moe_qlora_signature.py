"""Tests for 4-bit NF4 QLoRA, 3D sparse-MoE LoRA, streaming safetensors load, and packed varlen + checkpointing."""

from __future__ import annotations

import copy
import itertools
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn

from myron.adapters import (
    LoRALinear,
    MoeExpertsLoRA,
    QuantizedLinear4bit,
    disable_adapters,
    load_hf_signature_classifier,
    load_signature_pretrained,
    save_signature_pretrained,
)
from myron.backends.torch_cuda.partial_resume import PartialResume
from myron.backends.torch_cuda.runner import CudaEngineRunner, TorchTrainState
from myron.protocol import RunConfig
from myron.recipes import signature_varlen
from myron.recipes.orthogonal_signature import (
    OrthogonalSignatureClassifier,
    OrthogonalSignatureRecipe,
    SignatureBatch,
    compute_orthogonal_signature_loss,
)
from myron.recipes.signature_batching import SignatureBatching


def _reference_varlen_kernel(q, k, v, offsets, maximum, scale):
    bounds = offsets.tolist()
    assert max(b - a for a, b in itertools.pairwise(bounds)) == maximum
    outputs = []
    repeats = q.shape[1] // k.shape[1]
    for a, b in itertools.pairwise(bounds):
        qs, ks, vs = (t[a:b].transpose(0, 1).unsqueeze(0) for t in (q, k, v))
        out = F.scaled_dot_product_attention(
            qs,
            ks.repeat_interleave(repeats, dim=1),
            vs.repeat_interleave(repeats, dim=1),
            is_causal=True,
            scale=scale,
        )
        outputs.append(out.squeeze(0).transpose(0, 1))
    return torch.cat(outputs, dim=0)


def test_portable_nf4_linear_autograd_and_qdora() -> None:
    torch.manual_seed(17)
    w = torch.randn(48, 80, dtype=torch.float32) * 0.35
    b = torch.randn(48, dtype=torch.float32) * 0.05
    qlin = QuantizedLinear4bit.from_float(w, b, blocksize=32, compute_dtype=torch.float32)
    w_deq = qlin.dequantize_weight(torch.float32)
    rel_err = float((w - w_deq).norm() / w.norm())
    assert rel_err < 0.14

    x = torch.randn(5, 80, requires_grad=True)
    y = qlin(x)
    torch.testing.assert_close(y, F.linear(x, w_deq, b), atol=1e-6, rtol=1e-6)
    g_out = torch.randn_like(y)
    (y * g_out).sum().backward()
    assert x.grad is not None
    torch.testing.assert_close(x.grad, g_out @ w_deq, atol=1e-6, rtol=1e-6)

    # Verify QDoRA (`use_dora=True` over a 4-bit quantized base linear) runs cleanly with FP32 masters.
    qdora = LoRALinear(qlin, rank=8, alpha=16.0, use_dora=True)  # type: ignore[arg-type]
    assert qdora.lora_a.dtype == torch.float32 and qdora.dora_m is not None
    x2 = torch.randn(3, 4, 80, requires_grad=True)
    out2 = qdora(x2)
    out2.sum().backward()
    assert qdora.lora_a.grad is not None and qdora.dora_m.grad is not None
    assert torch.isfinite(qdora.lora_a.grad).all() and torch.isfinite(qdora.dora_m.grad).all()


@pytest.mark.parametrize("arch", ["Qwen3Moe", "Olmoe"])
def test_moe_experts_lora_matches_hf_experts_and_trains_in_4bit(arch: str) -> None:
    hf = pytest.importorskip("transformers", minversion="5.0.0")
    torch.manual_seed(23)
    if arch == "Qwen3Moe":
        cfg = hf.Qwen3MoeConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            head_dim=8,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=6,
            num_experts_per_tok=2,
            moe_intermediate_size=24,
        )
        raw_experts = hf.Qwen3MoeModel(cfg).layers[0].mlp.experts
    else:
        cfg = hf.OlmoeConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=6,
            num_experts_per_tok=2,
        )
        raw_experts = hf.OlmoeModel(cfg).layers[0].mlp.experts

    with torch.no_grad():
        raw_experts.gate_up_proj.normal_(0.0, 0.25)
        raw_experts.down_proj.normal_(0.0, 0.25)

    coalesced_fp32 = MoeExpertsLoRA.from_hf_experts(
        raw_experts, load_in_4bit=False, compute_dtype=torch.float32, rank=4, alpha=8.0
    )
    x = torch.randn(11, 32)
    # Include an unused expert (5) across valid router indices 0..4.
    top_idx = torch.tensor(
        [[0, 2], [3, 1], [4, 0], [2, 4], [1, 3], [0, 4], [2, 1], [3, 0], [4, 2], [1, 0], [3, 4]],
        dtype=torch.long,
    )
    top_w = torch.softmax(torch.randn(11, 2), dim=-1)
    ref_out = raw_experts(x, top_idx, top_w)
    got_out = coalesced_fp32(x, top_idx, top_w)
    torch.testing.assert_close(got_out, ref_out, atol=1e-6, rtol=1e-5)

    # Out-of-range sentinel indices (>= num_experts) are safely ignored without out-of-bounds reads.
    oob_idx = torch.tensor([[2, 6]], dtype=torch.long)
    oob_w = torch.tensor([[0.6, 0.4]], dtype=torch.float32)
    only_2 = coalesced_fp32(x[:1], torch.tensor([[2, 0]], dtype=torch.long), torch.tensor([[0.6, 0.0]]))
    got_oob = coalesced_fp32(x[:1], oob_idx, oob_w)
    torch.testing.assert_close(got_oob, only_2, atol=1e-6, rtol=1e-6)

    # 4-bit NF4 + rank-4 expert LoRA forward, backward, and disable_adapters() toggle.
    q_exp = MoeExpertsLoRA.from_hf_experts(
        raw_experts, load_in_4bit=True, blocksize=16, compute_dtype=torch.float32, rank=4, alpha=8.0
    )
    with torch.no_grad():
        assert q_exp.gate_up_lora_b is not None and q_exp.down_lora_b is not None
        base_only = q_exp(x, top_idx, top_w)
        q_exp.gate_up_lora_b.normal_(0.0, 0.1)
        q_exp.down_lora_b.normal_(0.0, 0.1)
        adapted = q_exp(x, top_idx, top_w)
        assert not torch.allclose(base_only, adapted)
        with disable_adapters(q_exp):
            toggled = q_exp(x, top_idx, top_w)
        torch.testing.assert_close(toggled, base_only, atol=1e-6, rtol=1e-6)

    xg = x.clone().requires_grad_(True)
    loss = q_exp(xg, top_idx, top_w).pow(2).sum()
    loss.backward()
    assert xg.grad is not None and torch.isfinite(xg.grad).all()
    for p_name in ("gate_up_lora_a", "gate_up_lora_b", "down_lora_a", "down_lora_b"):
        p = getattr(q_exp, p_name)
        assert p.grad is not None and p.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize("arch", ["Qwen3Model", "Qwen3MoeModel", "OlmoeModel"])
def test_packed_varlen_with_checkpointing_and_selective_depths(monkeypatch, arch: str) -> None:
    hf = pytest.importorskip("transformers", minversion="5.0.0")
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    monkeypatch.setattr(signature_varlen, "_kernel", _reference_varlen_kernel)
    torch.manual_seed(41)

    kw: dict[str, object] = {
        "vocab_size": 128,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "attention_dropout": 0.0,
        "use_cache": False,
    }
    if arch != "OlmoeModel":
        kw["head_dim"] = 8
    if arch != "Qwen3Model":
        kw.update(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=24)

    cfg_cls = getattr(hf, arch.replace("Model", "Config"))
    trunk = getattr(hf, arch)(cfg_cls(**kw))

    # Selective depth capture matches `output_hidden_states=True` bit-for-bit across all depths 0..L.
    trunk.eval()
    probe_ids = torch.randint(0, 128, (2, 6))
    probe_mask = torch.ones_like(probe_ids)
    full_hs = trunk(input_ids=probe_ids, attention_mask=probe_mask, output_hidden_states=True).hidden_states
    sel_hs = signature_varlen.selective_trunk_states(trunk, probe_ids, probe_mask, (0, 1, 3))
    for d in (0, 1, 3):
        assert torch.equal(full_hs[d], sel_hs[d])

    # Compare dense uncheckpointed classifier vs packed_varlen + activation checkpointing + selective depths!
    dense_clf = load_hf_signature_classifier(
        copy.deepcopy(trunk),
        n_target_classes=6,
        depths=(1, 3),
        load_in_4bit=False,
        compute_dtype=torch.float32,
        lora_r=4,
        lora_alpha=8.0,
        lora_dropout=0.0,
        head_dropout=0.0,
        gradient_checkpointing=False,
        packed_varlen=False,
        max_chunks=1,
        selective_hidden_states=False,
        device="cpu",
    ).train()

    packed_clf = copy.deepcopy(dense_clf)
    if hasattr(packed_clf.backbone, "activation_checkpointing_enable"):
        packed_clf.backbone.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
    else:
        packed_clf.backbone.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    packed_clf.selective_hidden_states = True
    packed_clf.training_batching = SignatureBatching(packed_varlen=True, min_saved_fraction=0.10)

    # Make B matrices non-zero so both A and B receive non-trivial gradients on step 0.
    with torch.no_grad():
        for (_, p1), (_, p2) in zip(
            dense_clf.named_parameters(), packed_clf.named_parameters(), strict=True
        ):
            if p1.requires_grad and p1.abs().sum().item() == 0.0:
                p1.normal_(0.0, 0.05)
                p2.copy_(p1)

    orig_attn_keys = set(ALL_ATTENTION_FUNCTIONS)
    lengths = [5, 1, 11, 3]
    ids = torch.randint(1, 127, (4, 11))
    mask = (torch.arange(11)[None, :] < torch.tensor(lengths)[:, None]).long()
    batch = SignatureBatch(
        input_ids=ids,
        attention_mask=mask,
        labels=torch.tensor([0, 1, 0, 1]),
        family_ids=torch.tensor([0, 0, 1, 1]),
        prompt_group_ids=torch.tensor([0, 0, 1, 1]),
    )

    loss_dense, _ = compute_orthogonal_signature_loss(dense_clf, batch)
    loss_packed, _ = compute_orthogonal_signature_loss(packed_clf, batch)

    # Dispatch table & configs are restored immediately after forward() even before backward() runs!
    assert set(ALL_ATTENTION_FUNCTIONS) == orig_attn_keys
    assert all(
        ly.self_attn.config is packed_clf.backbone.config for ly in packed_clf.backbone.layers
    )

    # Interleaved eval pass before backward() runs cleanly on dense native attention.
    packed_clf.eval()
    with torch.no_grad():
        _ = packed_clf(ids[:2, :5], torch.ones((2, 5), dtype=torch.long))
    packed_clf.train()

    torch.testing.assert_close(loss_packed, loss_dense, atol=2e-5, rtol=1e-4)
    loss_dense.backward()
    loss_packed.backward()

    assert set(ALL_ATTENTION_FUNCTIONS) == orig_attn_keys
    assert all(
        ly.self_attn.config is packed_clf.backbone.config for ly in packed_clf.backbone.layers
    )

    for (k1, p1), (k2, p2) in zip(
        dense_clf.named_parameters(), packed_clf.named_parameters(), strict=True
    ):
        assert k1 == k2
        if p1.requires_grad:
            assert p1.grad is not None and p2.grad is not None
            torch.testing.assert_close(p2.grad, p1.grad, atol=8e-5, rtol=3e-4)

    # Strict cross-row isolation: mutating row 0 must leave rows 1..3 invariant
    # (exact 0.0 on fixed-M dense trunks; <= 2e-6 BLAS M-tile rounding when MoE expert token counts shift).
    with torch.no_grad():
        c_orig, s_orig, p_orig = packed_clf(ids, mask)
        ids_mod = ids.clone()
        ids_mod[0] = (ids_mod[0] + 19) % 127 + 1
        c_mod, s_mod, p_mod = packed_clf(ids_mod, mask)
        if arch == "Qwen3Model":
            assert torch.equal(c_orig[1:], c_mod[1:])
            assert torch.equal(s_orig[1:], s_mod[1:])
            assert torch.equal(p_orig[1:], p_mod[1:])
        else:
            torch.testing.assert_close(c_orig[1:], c_mod[1:], atol=2e-6, rtol=2e-6)
            torch.testing.assert_close(s_orig[1:], s_mod[1:], atol=2e-6, rtol=2e-6)
            torch.testing.assert_close(p_orig[1:], p_mod[1:], atol=2e-6, rtol=2e-6)
        assert float((c_orig[0] - c_mod[0]).abs().max().item()) > 1e-4


@pytest.mark.parametrize("v4_per_expert_keys", [False, True])
def test_streaming_moe_qlora_load_save_and_strict_partial_resume(
    monkeypatch, tmp_path: Path, v4_per_expert_keys: bool
) -> None:
    hf = pytest.importorskip("transformers", minversion="5.0.0")
    monkeypatch.setattr(signature_varlen, "_kernel", _reference_varlen_kernel)
    torch.manual_seed(88)

    cfg = hf.OlmoeConfig(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        use_cache=False,
    )
    src_model = hf.OlmoeForCausalLM(cfg)
    snap_dir = tmp_path / ("snap_v4" if v4_per_expert_keys else "snap_v5")
    snap_dir.mkdir()
    cfg.save_pretrained(snap_dir)

    raw_sd = src_model.state_dict()
    if v4_per_expert_keys:
        # Convert fused 3D `mlp.experts.{gate_up_proj, down_proj}` into Hub v4 per-expert keys!
        converted: dict[str, torch.Tensor] = {}
        for k, v in raw_sd.items():
            if k.endswith(".mlp.experts.gate_up_proj"):
                stem = k[: -len(".gate_up_proj")]
                for e in range(v.shape[0]):
                    g_w, u_w = v[e].chunk(2, dim=0)
                    converted[f"{stem}.{e}.gate_proj.weight"] = g_w.contiguous()
                    converted[f"{stem}.{e}.up_proj.weight"] = u_w.contiguous()
            elif k.endswith(".mlp.experts.down_proj"):
                stem = k[: -len(".down_proj")]
                for e in range(v.shape[0]):
                    converted[f"{stem}.{e}.down_proj.weight"] = v[e].contiguous()
            else:
                converted[k] = v.contiguous()
        save_file(converted, str(snap_dir / "model.safetensors"))
    else:
        save_file({k: v.contiguous() for k, v in raw_sd.items()}, str(snap_dir / "model.safetensors"))

    def make_clf() -> OrthogonalSignatureClassifier:
        return load_hf_signature_classifier(
            snap_dir,
            n_target_classes=6,
            depths=(1, 2),
            load_in_4bit=True,
            compute_dtype=torch.float32,
            blocksize=16,
            lora_r=4,
            lora_alpha=8.0,
            lora_dropout=0.0,
            sig_dim=16,
            prompt_dim=12,
            sub_centers=2,
            head_dropout=0.0,
            gradient_checkpointing=True,
            packed_varlen=True,
            device="cpu",
        )

    clf = make_clf()
    # Confirm lm_head is stripped, routers stay unadapted & frozen, and all trainable params are FP32.
    param_names = [n for n, _ in clf.named_parameters()]
    assert not any("lm_head" in n for n in param_names)
    assert not any("mlp.gate.lora" in n for n in param_names)
    trainable = [(n, p) for n, p in clf.named_parameters() if p.requires_grad]
    assert trainable and all(p.dtype == torch.float32 for _, p in trainable)
    assert any("gate_up_lora_a" in n for n, _ in trainable)

    # Exercise CudaEngineRunner with save_trainable_only=True AND torch_strict_partial_resume=True!
    fixed_batch = SignatureBatch(
        input_ids=torch.randint(1, 90, (6, 10)),
        attention_mask=(torch.arange(10)[None, :] < torch.tensor([4, 10, 6, 3, 8, 5])[:, None]).long(),
        labels=torch.arange(6, dtype=torch.long),
        family_ids=torch.arange(6, dtype=torch.long) % 3,
        prompt_group_ids=torch.arange(6, dtype=torch.long) // 2,
    )

    class _PlannedStop(RuntimeError):
        pass

    def interrupted_data_builder(_cfg: RunConfig):
        def stream():
            for i in range(10):
                if i == 2:
                    raise _PlannedStop("interrupt after checkpoint at step 2")
                yield fixed_batch

        return stream(), {"val_main": [fixed_batch]}

    def full_data_builder(_cfg: RunConfig):
        def stream():
            while True:
                yield fixed_batch

        return stream(), {"val_main": [fixed_batch]}

    run_dir = tmp_path / "run_strict_qlora"
    shared_cfg = RunConfig(
        run_dir=run_dir,
        total_steps=4,
        warmup_steps=1,
        lr=3e-3,
        eval_every=2,
        ckpt_every=2,
        primary_metric="val_main",
        higher_is_better=True,
        save_trainable_only=True,
        torch_strict_partial_resume=True,
    )
    recipe1 = OrthogonalSignatureRecipe(
        state_builder=lambda _c: TorchTrainState(model=make_clf()),
        data_builder=interrupted_data_builder,
    )
    with pytest.raises(_PlannedStop):
        CudaEngineRunner(shared_cfg).run(recipe1)
    assert (run_dir / "ckpt" / "latest" / "trainer_state.pt").is_file()

    # Tampering with a frozen 4-bit expert scale must fail closed on strict partial resume!
    def tampered_builder(_c: RunConfig) -> TorchTrainState:
        bad = make_clf()
        with torch.no_grad():
            bad.backbone.layers[0].mlp.experts.gate_up_4bit.absmax[0, 0] += 0.5
        return TorchTrainState(model=bad)

    with pytest.raises(ValueError, match="Cannot resume|resume_identity|mismatch"):
        CudaEngineRunner(shared_cfg).run(
            OrthogonalSignatureRecipe(state_builder=tampered_builder, data_builder=full_data_builder)
        )

    # Clean continuation completes from step 2 -> step 4 and exports/reloads adapters + head bit-identically.
    holder: list[OrthogonalSignatureClassifier] = []

    def resume_builder(_c: RunConfig) -> TorchTrainState:
        good = make_clf()
        holder.append(good)
        return TorchTrainState(model=good)

    rec2 = CudaEngineRunner(shared_cfg).run(
        OrthogonalSignatureRecipe(state_builder=resume_builder, data_builder=full_data_builder)
    )
    assert rec2.completed_steps == 4

    trained_clf = holder[-1].eval()
    # Direct standalone evaluate_slice with autograd enabled must not fail on .numpy() or mutate train mode.
    standalone_recipe = OrthogonalSignatureRecipe(
        state_builder=lambda _c: TorchTrainState(model=trained_clf),
        data_builder=full_data_builder,
    )
    trained_clf.train()
    direct_metric = standalone_recipe.evaluate_slice(
        TorchTrainState(model=trained_clf), "val_main", [fixed_batch]
    )
    assert trained_clf.training is True and direct_metric.count == 6
    trained_clf.eval()
    export_dir = save_signature_pretrained(trained_clf, tmp_path / "exported_sig")
    fresh_clf = make_clf().eval()
    n_loaded = load_signature_pretrained(fresh_clf, export_dir)
    assert n_loaded > 10
    with torch.no_grad():
        c1, s1, p1 = trained_clf(fixed_batch.input_ids, fixed_batch.attention_mask)
        c2, s2, p2 = fresh_clf(fixed_batch.input_ids, fixed_batch.attention_mask)
        torch.testing.assert_close(c1, c2, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(s1, s2, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(p1, p2, atol=1e-6, rtol=1e-6)


def test_partial_resume_binds_external_quant_state_metadata() -> None:
    class _FakeQuantModel(nn.Module):
        def __init__(self, scale_val: float, trainable_quant: bool = False) -> None:
            super().__init__()
            q = nn.Parameter(torch.tensor([17, 240, 33, 128], dtype=torch.uint8), requires_grad=trainable_quant)
            q.quant_state = SimpleNamespace(  # type: ignore[attr-defined]
                absmax=torch.tensor([scale_val], dtype=torch.float32),
                code=torch.linspace(-1.0, 1.0, 16, dtype=torch.float32),
                blocksize=64,
                quant_type="nf4",
                shape=(4, 2),
                dtype=torch.bfloat16,
                offset=torch.tensor([0.125], dtype=torch.float32),
                state2=SimpleNamespace(
                    absmax=torch.tensor([1.0], dtype=torch.float32),
                    code=torch.linspace(-1.0, 1.0, 256, dtype=torch.float32),
                    blocksize=256,
                    quant_type="fp8",
                    shape=(1,),
                    dtype=torch.float32,
                    offset=None,
                    state2=None,
                ),
            )
            self.q = q
            self.lora = nn.Parameter(torch.ones(2, 4, dtype=torch.float32))

    cap_a = PartialResume.capture(_FakeQuantModel(0.5), trainable_only=True)
    cap_b = PartialResume.capture(_FakeQuantModel(0.5), trainable_only=True)
    cap_diff_scale = PartialResume.capture(_FakeQuantModel(0.75), trainable_only=True)
    assert cap_a.identity == cap_b.identity
    assert cap_a.identity != cap_diff_scale.identity

    # Saving a quantized parameter directly (trainable_only=False) must fail closed.
    with pytest.raises(ValueError, match="quant_state"):
        PartialResume.capture(_FakeQuantModel(0.5), trainable_only=False)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA bitsandbytes + varlen_attn test")
def test_cuda_bnb_moe_qlora_and_real_varlen_checkpointing(tmp_path: Path) -> None:
    hf = pytest.importorskip("transformers", minversion="5.0.0")
    pytest.importorskip("bitsandbytes")
    pytest.importorskip("torch.nn.attention.varlen")
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 required")

    torch.manual_seed(99)
    cfg = hf.Qwen3MoeConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        head_dim=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        use_cache=False,
    )
    snap = tmp_path / "cuda_qwen3_moe"
    snap.mkdir()
    cfg.save_pretrained(snap)
    sd = {k: v.to(torch.bfloat16).contiguous() for k, v in hf.Qwen3MoeForCausalLM(cfg).state_dict().items()}
    save_file(sd, str(snap / "model.safetensors"))

    clf = load_hf_signature_classifier(
        snap,
        n_target_classes=18,
        depths=(1, 2),
        load_in_4bit=True,
        compute_dtype=torch.bfloat16,
        lora_r=16,
        lora_alpha=32.0,
        lora_dropout=0.0,
        head_dropout=0.0,
        gradient_checkpointing=True,
        packed_varlen=True,
        selective_hidden_states=True,
        device="cuda:0",
    ).train()

    # Verify real bitsandbytes double-quant storage is active on both 2D Linear4bit and 3D MoeExpertsLoRA!
    exp0 = clf.backbone.layers[0].mlp.experts
    assert isinstance(exp0, MoeExpertsLoRA) and exp0.gate_up_4bit is not None
    assert exp0.gate_up_4bit._use_bnb is True
    cap = PartialResume.capture(clf, trainable_only=True)
    assert cap.partial is True

    batch = SignatureBatch(
        input_ids=torch.randint(1, 240, (6, 32), device="cuda:0"),
        attention_mask=(
            torch.arange(32, device="cuda:0")[None, :]
            < torch.tensor([12, 32, 7, 25, 16, 9], device="cuda:0")[:, None]
        ).long(),
        labels=torch.tensor([0, 1, 0, 1, 2, 2], device="cuda:0"),
        family_ids=torch.tensor([0, 0, 0, 0, 1, 1], device="cuda:0"),
        prompt_group_ids=torch.tensor([0, 0, 1, 1, 2, 2], device="cuda:0"),
    )
    loss, _ = compute_orthogonal_signature_loss(clf, batch)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in clf.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)

