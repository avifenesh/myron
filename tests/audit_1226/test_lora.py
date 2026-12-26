"""Audit 2026-12-26, area `lora`: adapters, quantized bases, PEFT export, merging, weight averaging.

Reference: PEFT 0.22 (tuners/lora/layer.py, tuners/lora/dora.py, tuners/lora/variants.py),
bitsandbytes NF4 (functional.quantize_4bit / dequantize_4bit, blocksize 64), WiSE-FT
(Wortsman et al. 2022, theta(alpha) = (1 - alpha) theta_0 + alpha theta_1).

bitsandbytes tests skip when bitsandbytes or CUDA is missing.
"""

from __future__ import annotations

import copy
import json
import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from myron.adapters.lora import LoRALinear, merged_lora  # noqa: E402
from myron.adapters.moe_qlora import (  # noqa: E402
    NF4_CODEBOOK_VALUES,
    MoeExpertsLoRA,
    QuantizedLinear4bit,
    dequantize_nf4_portable,
    quantize_nf4_portable,
)
from myron.hf import (  # noqa: E402
    merge_peft_wise_ft,
    save_peft_pretrained,
    wrap_hf_causal_lm,
)
from myron.weight_ops.ema_swa import CpuEmaTracker, DeviceEmaTracker, uniform_swa_soup  # noqa: E402
from myron.weight_ops.wise_ft import layerwise_wise_ft, lora_wise_ft  # noqa: E402


def _tiny_qwen3(tied: bool = True, seed: int = 0) -> nn.Module:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=64,
        tie_word_embeddings=tied,
        attn_implementation="eager",
    )
    return Qwen3ForCausalLM(cfg).float().eval()


def _tiny_llama(seed: int = 0) -> nn.Module:
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
        attn_implementation="eager",
    )
    return LlamaForCausalLM(cfg).float().eval()


def _tiny_qwen3_moe(seed: int = 0) -> nn.Module:
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3MoeConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        moe_intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        max_position_embeddings=64,
        tie_word_embeddings=False,
        attn_implementation="eager",
    )
    m = Qwen3MoeForCausalLM(cfg).float().eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "experts" in n:
                p.normal_(0, 0.05)
    return m


def _myron_wrap(model: nn.Module, **kw) -> object:
    return wrap_hf_causal_lm(
        model,
        dtype=torch.float32,
        device="cpu",
        attn_implementation=None,
        gradient_checkpointing=False,
        load_tokenizer=False,
        **kw,
    )


def _randomize_adapters(model: nn.Module, seed: int = 1) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.lora_b.copy_(torch.randn(m.lora_b.shape, generator=g) * 0.2)
                if m.dora_m is not None:
                    m.dora_m.mul_(1.0 + 0.3 * torch.randn(m.dora_m.shape, generator=g))


def _ids(seed: int = 3) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 128, (2, 12), generator=g)


# =====================================================================================
# coverage: correct
# Export parity: a Myron-trained adapter loads into peft.PeftModel with exact keys and
# config fields and gives the same logits (fp32).
# =====================================================================================


@pytest.mark.parametrize(
    "builder,variant",
    [
        ("qwen3_tied", "lora"),
        ("qwen3_tied", "rslora"),
        ("qwen3_tied", "dora"),
        ("llama", "lora"),
        ("llama", "dora"),
        ("qwen3_moe", "lora"),
    ],
)
def test_cov_export_loads_in_peft_same_logits(tmp_path, builder, variant):
    from peft import LoraConfig, PeftModel

    base = {"qwen3_tied": _tiny_qwen3, "llama": _tiny_llama, "qwen3_moe": _tiny_qwen3_moe}[builder]()
    ref_base = copy.deepcopy(base)
    w = _myron_wrap(
        base,
        lora_r=4,
        lora_alpha=8.0,
        use_rslora=(variant == "rslora"),
        use_dora=(variant == "dora"),
    )
    _randomize_adapters(w.model)
    out = save_peft_pretrained(w.model, tmp_path / "ad", base_model_name_or_path="tiny")

    cfg = LoraConfig.from_pretrained(str(out))
    assert cfg.r == 4 and cfg.lora_alpha == 8.0
    assert cfg.use_rslora == (variant == "rslora")
    assert cfg.use_dora == (variant == "dora")
    assert cfg.fan_in_fan_out is False and cfg.bias == "none"
    assert not cfg.modules_to_save

    pm = PeftModel.from_pretrained(ref_base, str(out)).eval()
    n_checked = 0
    for name, mod in w.model.named_modules():
        if not isinstance(mod, LoRALinear):
            continue
        pmod = pm.base_model.model.get_submodule(name)
        assert torch.equal(pmod.lora_A["default"].weight, mod.lora_a)
        assert torch.equal(pmod.lora_B["default"].weight, mod.lora_b)
        if variant == "dora":
            assert torch.equal(pmod.lora_magnitude_vector["default"].weight, mod.dora_m)
        n_checked += 1
    assert n_checked > 0
    ids = _ids()
    with torch.no_grad():
        z_m = w.model(ids).logits
        z_p = pm(input_ids=ids).logits
    assert torch.allclose(z_m, z_p, atol=2e-5, rtol=0), (z_m - z_p).abs().max()


def test_cov_step0_equals_base_and_init():
    base = _tiny_qwen3()
    ref = copy.deepcopy(base)
    w = _myron_wrap(base, lora_r=4, lora_alpha=8.0, use_dora=True)
    ids = _ids()
    with torch.no_grad():
        assert torch.allclose(w.model(ids).logits, ref(ids).logits, atol=1e-6, rtol=0)
    for m in w.model.modules():
        if isinstance(m, LoRALinear):
            assert torch.count_nonzero(m.lora_b) == 0
            bound = 1.0 / math.sqrt(m.in_features)  # kaiming_uniform a=sqrt(5) -> U(-1/sqrt(fan_in), +)
            assert float(m.lora_a.abs().max()) <= bound + 1e-7
            assert torch.allclose(m.dora_m, m.base.weight.float().norm(dim=1))
            assert m.scaling == 2.0


def test_cov_dropout_only_on_lora_input():
    torch.manual_seed(0)
    lin = nn.Linear(16, 8, bias=True)
    m = LoRALinear(lin, rank=4, alpha=8.0, dropout=0.5).train()
    with torch.no_grad():
        m.lora_b.normal_()
    x = torch.randn(5, 16)
    torch.manual_seed(7)
    y = m(x)
    torch.manual_seed(7)
    xd = F.dropout(x, 0.5, training=True)
    ref = lin(x) + (xd @ m.lora_a.t() @ m.lora_b.t()) * 2.0
    assert torch.allclose(y, ref, atol=1e-6)


def test_cov_merge_unmerge_fp32_and_dora_match_peft(tmp_path):
    from peft import PeftModel

    for dora in (False, True):
        base = _tiny_qwen3()
        ref_base = copy.deepcopy(base)
        w = _myron_wrap(base, lora_r=4, lora_alpha=8.0, use_dora=dora)
        _randomize_adapters(w.model)
        out = save_peft_pretrained(w.model, tmp_path / f"ad{dora}")
        merged_ref = PeftModel.from_pretrained(ref_base, str(out)).merge_and_unload()
        before = {n: m.base.weight.detach().clone() for n, m in w.model.named_modules() if isinstance(m, LoRALinear)}
        with merged_lora(w.model):
            for n, m in w.model.named_modules():
                if isinstance(m, LoRALinear):
                    ref_w = merged_ref.get_submodule(n).weight
                    assert torch.allclose(m.base.weight, ref_w, atol=1e-6, rtol=0)
                    if not dora:
                        assert torch.allclose(m.base.weight, before[n] + m.scaling * m.lora_b @ m.lora_a, atol=1e-6)
        for n, m in w.model.named_modules():
            if isinstance(m, LoRALinear):
                assert torch.equal(m.base.weight, before[n])


def test_cov_merge_bf16_single_rounding():
    base = _tiny_qwen3().to(torch.bfloat16)
    w = _myron_wrap(base, lora_r=4, lora_alpha=8.0)
    _randomize_adapters(w.model)
    m0 = next(mm for mm in w.model.modules() if isinstance(mm, LoRALinear))
    with merged_lora(w.model):
        got = m0.base.weight.clone()
    # merged = round_bf16(W_bf16 + s B A computed in fp32): one rounding, as PEFT's bf16 += fp32 delta
    exp = (m0.base.weight.float() + m0.scaling * m0.lora_b @ m0.lora_a).to(torch.bfloat16)
    assert torch.equal(got, exp)


# =====================================================================================
# NF4 (portable path vs bitsandbytes)
# =====================================================================================


def _bnb():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for bitsandbytes reference")
    return pytest.importorskip("bitsandbytes.functional")


# coverage: correct
def test_cov_nf4_codebook_matches_bnb():
    bnb_F = _bnb()
    code = bnb_F.get_4bit_type("nf4", device="cuda").float().cpu()
    assert torch.equal(code, torch.tensor(NF4_CODEBOOK_VALUES, dtype=torch.float32))


# coverage: correct
@pytest.mark.parametrize("shape", [(64, 128), (3, 50), (96, 33)])
def test_cov_nf4_quantize_matches_bnb(shape):
    bnb_F = _bnb()
    torch.manual_seed(0)
    w = torch.randn(shape, device="cuda", dtype=torch.float32)
    q_ref, st = bnb_F.quantize_4bit(w, blocksize=64, quant_type="nf4", compress_statistics=False)
    packed, absmax = quantize_nf4_portable(w, blocksize=64)
    n_bytes = (w.numel() + 1) // 2
    assert torch.equal(absmax[: st.absmax.numel()], st.absmax.float())
    mism = int((packed[:n_bytes] != q_ref.view(-1)[:n_bytes]).sum())
    assert mism == 0, f"{mism} packed bytes differ from bitsandbytes"
    d_ref = bnb_F.dequantize_4bit(q_ref, st).float()
    d_my = dequantize_nf4_portable(packed, absmax, shape, blocksize=64)
    assert torch.equal(d_my, d_ref)


# coverage: correct
@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_cov_moe_expert_bank_quantized_per_expert(dev):
    if dev == "cuda":
        _bnb()
    from transformers import Qwen3MoeConfig
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts

    cfg = Qwen3MoeConfig(hidden_size=40, moe_intermediate_size=12, num_experts=3, num_experts_per_tok=2)
    torch.manual_seed(0)
    ex = Qwen3MoeExperts(cfg)
    with torch.no_grad():
        ex.gate_up_proj.normal_()
        ex.down_proj.normal_()
        # one expert with huge magnitude: any cross-expert block would leak its absmax
        ex.gate_up_proj[1].mul_(1000.0)
        ex.down_proj[1].mul_(1000.0)
    wrapped = MoeExpertsLoRA.from_hf_experts(ex, load_in_4bit=True, compute_dtype=torch.float32, rank=4, device=dev)
    for e in range(3):
        for bank, src in ((wrapped.gate_up_4bit, ex.gate_up_proj[e]), (wrapped.down_4bit, ex.down_proj[e])):
            if dev == "cuda":
                bnb_F = _bnb()
                q, st = bnb_F.quantize_4bit(src.detach().cuda(), blocksize=64, quant_type="nf4", compress_statistics=True)
                ref = bnb_F.dequantize_4bit(q, st).float()
            else:
                p, a = quantize_nf4_portable(src.detach(), blocksize=64)
                ref = dequantize_nf4_portable(p, a, tuple(src.shape))
            got = bank.dequantize_expert(e, torch.float32)
            assert torch.equal(got, ref.to(got.device))


# coverage: correct
@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_cov_qlora_forward_equals_dequant_plus_lora(dev):
    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA")
    torch.manual_seed(0)
    w = torch.randn(48, 64)
    q = QuantizedLinear4bit.from_float(w, compute_dtype=torch.float32, device=dev)
    m = LoRALinear(q, rank=4, alpha=8.0)
    with torch.no_grad():
        m.lora_b.normal_()
    x = torch.randn(3, 64, device=dev)
    wd = q.dequantize_weight(torch.float32)
    ref = x @ wd.t() + 2.0 * (x @ m.lora_a.t() @ m.lora_b.t())
    assert torch.allclose(m(x), ref, atol=1e-5)
    # DoRA on a quantized base: magnitude is the row norm of dequant(W)
    md = LoRALinear(QuantizedLinear4bit.from_float(w, compute_dtype=torch.float32, device=dev), rank=4, use_dora=True)
    assert torch.allclose(md.dora_m, wd.norm(dim=1))


# coverage: correct
def test_cov_moe_experts_lora_forward_matches_hf_plus_lora():
    from transformers import Qwen3MoeConfig
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts

    cfg = Qwen3MoeConfig(hidden_size=32, moe_intermediate_size=16, num_experts=4, num_experts_per_tok=2)
    torch.manual_seed(0)
    ex = Qwen3MoeExperts(cfg)
    with torch.no_grad():
        ex.gate_up_proj.normal_(0, 0.1)
        ex.down_proj.normal_(0, 0.1)
    wrapped = MoeExpertsLoRA.from_hf_experts(ex, load_in_4bit=True, compute_dtype=torch.float32, rank=4, device="cpu")
    with torch.no_grad():
        wrapped.gate_up_lora_b.normal_(0, 0.1)
        wrapped.down_lora_b.normal_(0, 0.1)
        for e in range(4):
            ex.gate_up_proj[e].copy_(wrapped.gate_up_4bit.dequantize_expert(e, torch.float32)
                                     + wrapped.scaling * wrapped.gate_up_lora_b[e] @ wrapped.gate_up_lora_a[e])
            ex.down_proj[e].copy_(wrapped.down_4bit.dequantize_expert(e, torch.float32)
                                  + wrapped.scaling * wrapped.down_lora_b[e] @ wrapped.down_lora_a[e])
    h = torch.randn(10, 32)
    idx = torch.stack([torch.randperm(4)[:2] for _ in range(10)])
    wts = torch.rand(10, 2)
    assert torch.allclose(wrapped(h, idx, wts), ex(h, idx, wts), atol=1e-5)


# =====================================================================================
# WiSE-FT / weight averaging
# =====================================================================================


def _write_adapter(d, sd, *, r=4, alpha=8.0, dora=False):
    from safetensors.torch import save_file

    d.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(d / "adapter_model.safetensors"))
    (d / "adapter_config.json").write_text(json.dumps({
        "peft_type": "LORA", "r": r, "lora_alpha": alpha, "use_rslora": False, "use_dora": dora,
        "target_modules": ["q_proj", "down_proj"],
    }))


def _rand_pair(prefix, r, d_out=24, d_in=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        f"{prefix}.lora_A.weight": torch.randn(r, d_in, generator=g),
        f"{prefix}.lora_B.weight": torch.randn(d_out, r, generator=g),
    }


# coverage: correct
def test_cov_merge_peft_wise_ft_endpoints_and_linearity(tmp_path):
    from safetensors.torch import load_file

    pre_q = "base_model.model.model.layers.0.self_attn.q_proj"
    pre_d = "base_model.model.model.layers.0.mlp.down_proj"
    sd = {**_rand_pair(pre_q, 4, seed=1), **_rand_pair(pre_d, 4, seed=2)}
    anc = {**_rand_pair(pre_q, 4, seed=3), **_rand_pair(pre_d, 4, seed=4)}
    _write_adapter(tmp_path / "a", sd)
    _write_adapter(tmp_path / "anc", anc)

    def dw(s, pre):
        return s[f"{pre}.lora_B.weight"].double() @ s[f"{pre}.lora_A.weight"].double()

    for a in (0.0, 0.3, 1.0):
        out = load_file(str(merge_peft_wise_ft([tmp_path / "a"], tmp_path / f"m{a}", attn_alpha=a, mlp_alpha=a)
                            / "adapter_model.safetensors"))
        for pre in (pre_q, pre_d):
            assert torch.allclose(dw(out, pre), a * dw(sd, pre), atol=1e-5)
    # stage-anchored: endpoints exact
    for a, exp_sd in ((1.0, sd), (0.0, anc)):
        out = load_file(str(merge_peft_wise_ft([tmp_path / "a"], tmp_path / f"x{a}", attn_alpha=a, mlp_alpha=a,
                                               anchor_dir=tmp_path / "anc") / "adapter_model.safetensors"))
        for pre in (pre_q, pre_d):
            assert torch.allclose(dw(out, pre), dw(exp_sd, pre), atol=1e-5)
    # interior: equals the Eckart-Young rank-4 truncation of the exact combination
    a = 0.4
    out = load_file(str(merge_peft_wise_ft([tmp_path / "a"], tmp_path / "xi", attn_alpha=a, mlp_alpha=a,
                                           anchor_dir=tmp_path / "anc") / "adapter_model.safetensors"))
    for pre in (pre_q, pre_d):
        exact = (1 - a) * dw(anc, pre) + a * dw(sd, pre)
        u, s, vh = torch.linalg.svd(exact)
        best = (u[:, :4] * s[:4]) @ vh[:4]
        assert torch.allclose(dw(out, pre), best, atol=1e-5)


# coverage: correct
def test_cov_layerwise_wise_ft_endpoints_and_swa():
    torch.manual_seed(0)
    b = {"x": torch.randn(5, 3).bfloat16(), "n": torch.tensor([3])}
    s = {"x": torch.randn(5, 3).bfloat16(), "n": torch.tensor([4])}
    assert torch.equal(layerwise_wise_ft(b, s, {"g": 0.0}, lambda k: "g")["x"], b["x"])
    assert torch.equal(layerwise_wise_ft(b, s, {"g": 1.0}, lambda k: "g")["x"], s["x"])
    soup = uniform_swa_soup([{"x": torch.ones(2)}, {"x": torch.zeros(2)}, {"x": torch.full((2,), 2.0)}])
    assert torch.equal(soup["x"], torch.ones(2))


# coverage: correct
def test_cov_ema_trackers():
    m = nn.Linear(3, 2)
    m.bias.requires_grad_(False)
    dev = DeviceEmaTracker(m, update_floor=0.1)
    cpu = CpuEmaTracker(m, decay=0.9)
    assert set(dev.shadow) == {"weight"} and set(cpu.shadow) == {"weight"}  # only trainable params
    w0 = m.weight.detach().clone()
    with torch.no_grad():
        m.weight.add_(1.0)
    dev.update(m)
    cpu.update(m)
    assert torch.equal(dev.shadow["weight"], m.weight.detach())  # first device update copies
    # CPU: eff_decay = min(0.9, 2/4) = 0.5
    assert torch.allclose(cpu.shadow["weight"], 0.5 * w0 + 0.5 * m.weight.detach())
    with torch.no_grad():
        m.weight.add_(1.0)
    dev.update(m)  # weight = max(0.1, 2/3)
    exp = (w0 + 1.0) + (2.0 / 3.0) * 1.0
    assert torch.allclose(dev.shadow["weight"], exp)
    saved = m.weight.detach().clone()
    with dev.swapped_into(m):
        assert torch.allclose(m.weight, exp)
    assert torch.equal(m.weight, saved)


# =====================================================================================
# Findings
# =====================================================================================


def test_lora01_wise_ft_dora_alpha0_does_not_recover_base(tmp_path):
    """merge_peft_wise_ft on a DoRA adapter: at alpha=0 the merged adapter must equal the base.

    Reached by `myron train --use-dora --wise-ft-attn/--wise-ft-mlp` (cli.train_causal_lm ->
    merge_peft_wise_ft([raw_peft])) and `myron wise-ft` on any DoRA adapter. Only lora_B is
    scaled; lora_magnitude_vector is copied, so W(0) = m * W0 / ||W0|| != W0.
    """
    from peft import PeftModel

    base = _tiny_qwen3()
    ref_base = copy.deepcopy(base)
    w = _myron_wrap(base, lora_r=4, lora_alpha=8.0, use_dora=True)
    _randomize_adapters(w.model)
    raw = save_peft_pretrained(w.model, tmp_path / "raw")
    # The exact DoRA interpolation needs the base weights (fix plumbing: `base=`).
    merged = merge_peft_wise_ft([raw], tmp_path / "wise0", attn_alpha=0.0, mlp_alpha=0.0, base=ref_base)
    pm = PeftModel.from_pretrained(copy.deepcopy(ref_base), str(merged)).eval()
    ids = _ids()
    with torch.no_grad():
        z0 = pm(input_ids=ids).logits
        zb = ref_base(ids).logits
    err = float((z0 - zb).abs().max())
    assert err < 1e-5, f"WiSE-FT alpha=0 on DoRA adapter is not the base model: max|dlogit|={err:.4f}"


def test_lora02_load_peft_ignores_alpha_pattern(tmp_path):
    """load_peft_pretrained ("Load any HuggingFace PEFT ... directory") applies cfg['lora_alpha'] to every
    module and ignores alpha_pattern, so per-module scaling is silently wrong (PEFT LoraModel._create_and_replace
    reads config.alpha_pattern)."""
    from peft import LoraConfig, get_peft_model

    base = _tiny_qwen3()
    pm = get_peft_model(
        copy.deepcopy(base),
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], alpha_pattern={"q_proj": 32},
                   init_lora_weights=False),
    ).eval()
    pm.save_pretrained(str(tmp_path / "ad"))
    w = _myron_wrap(copy.deepcopy(base), lora_r=0)
    w.load_peft_pretrained(tmp_path / "ad")
    ids = _ids()
    with torch.no_grad():
        err = float((w.model(ids).logits - pm(input_ids=ids).logits).abs().max())
    assert err < 1e-5, f"alpha_pattern ignored on load: max|dlogit|={err:.4f}"


def test_lora03_load_peft_ignores_modules_to_save(tmp_path):
    """load_peft_pretrained silently drops `modules_to_save` weights (e.g. a trained lm_head): it counts only
    LoRA tensors and returns success as long as one matched."""
    from peft import LoraConfig, get_peft_model

    base = _tiny_llama()
    pm = get_peft_model(
        copy.deepcopy(base),
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], modules_to_save=["lm_head"], init_lora_weights=False),
    ).eval()
    with torch.no_grad():
        pm.base_model.model.lm_head.modules_to_save["default"].weight.add_(0.5)
    pm.save_pretrained(str(tmp_path / "ad"))
    w = _myron_wrap(copy.deepcopy(base), lora_r=0)
    w.load_peft_pretrained(tmp_path / "ad")
    ids = _ids()
    with torch.no_grad():
        err = float((w.model(ids).logits - pm(input_ids=ids).logits).abs().max())
    assert err < 1e-5, f"modules_to_save dropped on load: max|dlogit|={err:.4f}"


def test_lora04_dora_dropout_train_forward_differs_from_peft():
    """PEFT DoraLinearVariant.forward (training, dropout active): base(x) + (m/n - 1) * W0 drop(x)
    + (m/n) * s * B A drop(x). Myron: (m/n) * (W0 x + s B A drop(x)) + bias. They differ by
    (m/n - 1) * W0 (x - drop(x)) once the magnitude has moved."""
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(0)

    class Box(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(16, 8, bias=True)

        def forward(self, x):
            return self.lin(x)

    box = Box()
    my = LoRALinear(copy.deepcopy(box.lin), rank=4, alpha=8.0, dropout=0.5, use_dora=True)
    with torch.no_grad():
        my.lora_b.normal_(0, 0.3)
        my.dora_m.mul_(1.5)
    pm = get_peft_model(box, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.5, use_dora=True, target_modules=["lin"]))
    pl = pm.base_model.model.lin
    with torch.no_grad():
        pl.lora_A["default"].weight.copy_(my.lora_a)
        pl.lora_B["default"].weight.copy_(my.lora_b)
        pl.lora_magnitude_vector["default"].weight.copy_(my.dora_m)
    x = torch.randn(6, 16)
    pm.eval()
    my.eval()
    with torch.no_grad():
        assert torch.allclose(pm(x), my(x), atol=1e-5)  # eval: equal
    pm.train()
    my.train()
    torch.manual_seed(11)
    y_p = pm(x)
    torch.manual_seed(11)
    y_m = my(x)
    err = float((y_p - y_m).abs().max())
    assert err < 1e-5, f"DoRA train-mode output with dropout differs from PEFT: max|dy|={err:.4f}"


def test_lora05_lora_wise_ft_skips_peft_default_keys():
    """weight_ops.lora_wise_ft scales lora_B only for keys ending in `lora_b`, `.lora_b.` or `lora_B.weight`;
    a PEFT in-memory state_dict key `...lora_B.default.weight` is copied unscaled (alpha ignored)."""
    sd = {
        "m.q_proj.lora_A.default.weight": torch.ones(2, 3),
        "m.q_proj.lora_B.default.weight": torch.ones(4, 2),
    }
    out = lora_wise_ft(sd, {"attn": 0.0}, lambda k: "attn")
    assert torch.count_nonzero(out["m.q_proj.lora_B.default.weight"]) == 0


# =====================================================================================
# Fix coverage (lora group)
# =====================================================================================


def _peft_merged_weights(base_model, adapter_dir):
    from peft import PeftModel

    merged = PeftModel.from_pretrained(copy.deepcopy(base_model), str(adapter_dir)).merge_and_unload()
    return {n: m.weight.detach().double() for n, m in merged.named_modules() if isinstance(m, nn.Linear)}


def test_fix_lora01_dora_wise_ft_exact_interior_and_endpoints(tmp_path):
    base = _tiny_qwen3()
    ref_base = copy.deepcopy(base)
    w = _myron_wrap(base, lora_r=4, lora_alpha=8.0, use_dora=True)
    _randomize_adapters(w.model)
    raw = save_peft_pretrained(w.model, tmp_path / "raw")
    w0 = {n: m.weight.detach().double() for n, m in ref_base.named_modules() if isinstance(m, nn.Linear)}
    w1 = _peft_merged_weights(ref_base, raw)
    for a_at, a_ml, src in ((0.3, 0.7, ref_base), (1.0, 1.0, w.model), (0.5, 0.5, w.model)):
        out = merge_peft_wise_ft([raw], tmp_path / f"m{a_at}{a_ml}", attn_alpha=a_at, mlp_alpha=a_ml, base=src)
        got = _peft_merged_weights(ref_base, out)
        n_chk = 0
        for n in w1:
            if n == "lm_head" or torch.equal(w1[n], w0[n]):
                continue
            a = a_at if any(t in n for t in ("q_proj", "k_proj", "v_proj", "o_proj")) else a_ml
            exp = (1 - a) * w0[n] + a * w1[n]
            assert torch.allclose(got[n], exp, atol=2e-6, rtol=0), (n, (got[n] - exp).abs().max())
            n_chk += 1
        assert n_chk > 0
    with pytest.raises(ValueError, match="base"):
        merge_peft_wise_ft([raw], tmp_path / "nobase", attn_alpha=0.5, mlp_alpha=0.5)


def test_fix_lora01_dora_anchor_endpoints(tmp_path):
    base = _tiny_qwen3()
    ref_base = copy.deepcopy(base)
    dirs = []
    for seed in (1, 2):
        w = _myron_wrap(copy.deepcopy(base), lora_r=4, lora_alpha=8.0, use_dora=True)
        _randomize_adapters(w.model, seed=seed)
        with torch.no_grad():
            for m in w.model.modules():
                if isinstance(m, LoRALinear):
                    m.lora_a.normal_(0, 0.1, generator=torch.Generator().manual_seed(seed + 10))
        dirs.append(save_peft_pretrained(w.model, tmp_path / f"ad{seed}"))
    for a, exp_dir in ((1.0, dirs[0]), (0.0, dirs[1])):
        out = merge_peft_wise_ft([dirs[0]], tmp_path / f"x{a}", attn_alpha=a, mlp_alpha=a, anchor_dir=dirs[1],
                                 base=ref_base)
        got = _peft_merged_weights(ref_base, out)
        exp = _peft_merged_weights(ref_base, exp_dir)
        for n in exp:
            assert torch.allclose(got[n], exp[n], atol=2e-6, rtol=0), (n, (got[n] - exp[n]).abs().max())
    with pytest.raises(ValueError, match="base"):
        merge_peft_wise_ft(dirs, tmp_path / "soup_nobase", attn_alpha=0.5, mlp_alpha=0.5)


def test_fix_lora02_rank_pattern_loads(tmp_path):
    from peft import LoraConfig, get_peft_model

    base = _tiny_qwen3()
    pm = get_peft_model(
        copy.deepcopy(base),
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"],
                   rank_pattern={"v_proj": 2, r"layers\.1\.mlp\.down_proj": 6}, alpha_pattern={"down_proj": 3},
                   init_lora_weights=False),
    ).eval()
    pm.save_pretrained(str(tmp_path / "ad"))
    w = _myron_wrap(copy.deepcopy(base), lora_r=0)
    w.load_peft_pretrained(tmp_path / "ad")
    ids = _ids()
    with torch.no_grad():
        err = float((w.model(ids).logits - pm(input_ids=ids).logits).abs().max())
    assert err < 1e-5, err
    # Myron's export round-trips the per-module ranks and alphas through rank_pattern / alpha_pattern.
    from peft import PeftModel

    out = save_peft_pretrained(w.model, tmp_path / "rt")
    pm2 = PeftModel.from_pretrained(copy.deepcopy(base), str(out)).eval()
    with torch.no_grad():
        err2 = float((pm2(input_ids=ids).logits - pm(input_ids=ids).logits).abs().max())
    assert err2 < 1e-5, err2


def test_fix_lora03_modules_to_save_tied_and_roundtrip(tmp_path):
    from peft import LoraConfig, PeftModel, get_peft_model

    base = _tiny_qwen3(tied=True)
    pm = get_peft_model(
        copy.deepcopy(base),
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], modules_to_save=["lm_head"], init_lora_weights=False),
    ).eval()
    with torch.no_grad():
        pm.base_model.model.lm_head.modules_to_save["default"].weight.add_(0.5)
    pm.save_pretrained(str(tmp_path / "ad"))
    w = _myron_wrap(copy.deepcopy(base), lora_r=0)
    emb_before = w.model.model.embed_tokens.weight.detach().clone()
    w.load_peft_pretrained(tmp_path / "ad")
    assert torch.equal(w.model.model.embed_tokens.weight, emb_before)  # tied embedding untouched, as in PEFT
    assert w.lm_head_weight is w.model.lm_head.weight and w.lm_head_weight.requires_grad
    ids = _ids()
    with torch.no_grad():
        ref = pm(input_ids=ids).logits
        assert float((w.model(ids).logits - ref).abs().max()) < 1e-5
    out = save_peft_pretrained(w.model, tmp_path / "rt")
    pm2 = PeftModel.from_pretrained(copy.deepcopy(base), str(out)).eval()
    with torch.no_grad():
        assert float((pm2(input_ids=ids).logits - ref).abs().max()) < 1e-5


def test_fix_lora03_unconsumed_key_raises(tmp_path):
    from safetensors.torch import load_file, save_file

    base = _tiny_qwen3()
    w = _myron_wrap(copy.deepcopy(base), lora_r=4, lora_alpha=8.0)
    out = save_peft_pretrained(w.model, tmp_path / "ad")
    sd = load_file(str(out / "adapter_model.safetensors"))
    sd["base_model.model.model.layers.0.self_attn.q_proj.lora_B.bias"] = torch.zeros(64)
    save_file(sd, str(out / "adapter_model.safetensors"))
    w2 = _myron_wrap(copy.deepcopy(base), lora_r=0)
    with pytest.raises(KeyError, match="not consumed"):
        w2.load_peft_pretrained(out)


def test_fix_hot_load_gives_exactly_new_adapter(tmp_path):
    from peft import LoraConfig, get_peft_model

    base = _tiny_qwen3()
    pm = get_peft_model(
        copy.deepcopy(base),
        LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], init_lora_weights=False),
    ).eval()
    pm.save_pretrained(str(tmp_path / "lora"))
    # Already injected: DoRA, rank 4, all-linear, randomized. The hot load must leave only the new LoRA.
    w = _myron_wrap(copy.deepcopy(base), lora_r=4, lora_alpha=8.0, use_dora=True)
    _randomize_adapters(w.model)
    w.load_peft_pretrained(tmp_path / "lora")
    mods = {n: m for n, m in w.model.named_modules() if isinstance(m, LoRALinear)}
    assert mods and all(n.endswith(("q_proj", "v_proj")) for n in mods)
    assert all(not m.use_dora and m.dora_m is None and m.rank == 2 for m in mods.values())
    ids = _ids()
    with torch.no_grad():
        err = float((w.model(ids).logits - pm(input_ids=ids).logits).abs().max())
    assert err < 1e-5, err
    # And back to a DoRA adapter on the same model.
    w_d = _myron_wrap(copy.deepcopy(base), lora_r=4, lora_alpha=8.0, use_dora=True)
    _randomize_adapters(w_d.model, seed=5)
    d_dir = save_peft_pretrained(w_d.model, tmp_path / "dora")
    w.load_peft_pretrained(d_dir)
    with torch.no_grad():
        err = float((w.model(ids).logits - w_d.model(ids).logits).abs().max())
    assert err < 1e-5, err


def test_fix_lora05_lora_wise_ft_refuses_dora_and_scales_bias():
    sd = {"m.q_proj.lora_B.default.bias": torch.ones(4), "m.q_proj.lora_A.default.weight": torch.ones(2, 3)}
    out = lora_wise_ft(sd, {"attn": 0.25}, lambda k: "attn")
    assert torch.equal(out["m.q_proj.lora_B.default.bias"], torch.full((4,), 0.25))
    assert torch.equal(out["m.q_proj.lora_A.default.weight"], torch.ones(2, 3))
    with pytest.raises(ValueError, match="DoRA"):
        lora_wise_ft({"m.q_proj.lora_magnitude_vector": torch.ones(4)}, {"attn": 0.5}, lambda k: "attn")


# REVIEW fix: a tied checkpoint stores no lm_head.weight. `myron wise-ft --base <dir>` on an adapter with a
# modules_to_save lm_head must read the head from the tied embedding, and match the merge given the module.
def test_fix_wise_ft_base_dir_tied_modules_to_save_head(tmp_path) -> None:
    peft = pytest.importorskip("peft")
    base = _tiny_qwen3(tied=True)
    base.save_pretrained(tmp_path / "base")
    pm = peft.get_peft_model(
        copy.deepcopy(base),
        peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"], modules_to_save=["lm_head"], init_lora_weights=False),
    ).eval()
    with torch.no_grad():
        pm.base_model.model.lm_head.modules_to_save["default"].weight.add_(0.5)
    pm.save_pretrained(str(tmp_path / "ad"))
    out_mod = merge_peft_wise_ft([tmp_path / "ad"], tmp_path / "m_mod", attn_alpha=0.5, mlp_alpha=0.5, base=copy.deepcopy(base))
    out_dir = merge_peft_wise_ft([tmp_path / "ad"], tmp_path / "m_dir", attn_alpha=0.5, mlp_alpha=0.5, base=str(tmp_path / "base"))
    ids = _ids()
    with torch.no_grad():
        a = peft.PeftModel.from_pretrained(copy.deepcopy(base), str(out_mod)).eval()(input_ids=ids).logits
        b = peft.PeftModel.from_pretrained(copy.deepcopy(base), str(out_dir)).eval()(input_ids=ids).logits
    torch.testing.assert_close(a, b, rtol=0, atol=1e-5)
