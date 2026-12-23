"""Glimmer-native Tether: a drafter made of Muse Glimmer 1.5's own last block.

Glimmer 1.5 keeps its long context in two cheap forms: the global NoPE layers (3, 7, ..., 51) hold
position-free K/V of the whole context, and the sliding RoPE layers hold the last 2048 positions. The
generic Tether learns a reader of the NoPE caches from scratch. This drafter instead reuses the
target's last block, layers 48-51 (sliding, sliding, sliding, global NoPE), with the target's own
weights, its own caches and its own attention semantics:

  * a draft token at position p enters as a predicted layer-47 hidden h47'(p) = adapter(state(p-1),
    embed_norm(E[x_p])), where state(p-1) is the target's real h47 at the last committed position
    (depth 1) or the drafter's own h47' one step earlier (depth > 1);
  * layers 48-50 attend the target's sliding K/V of positions p-2047 .. anchor (RoPE at the true
    positions, the same window as the target) plus the draft tokens' own K/V of this cycle;
  * layer 51 attends the target's NoPE K/V of the whole context plus the draft K/V;
  * the target's final norm and head give the draft distribution.

The four layers start from the target's weights (dequantized from the MLX affine 4-bit quant exactly as
the teacher runs them) and are adapted with LoRA, so at serving the drafter runs on the target's own
quantized weights plus small LoRA matrices; draft-token K/V lives only for the cycle and there is no
extra persistent cache.

Training reads, per record, the target's real h47 at the anchors and draft positions and the real K/V
of layers 48-51 over the positions those queries see (captured by the teacher, fields gn_*). The frozen
base layers recompute, from these, the target's own intermediate states h48..h51 at the draft
positions (teacher forcing), so the loss distills the output distribution and the internal states at
every mirrored layer.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

GROUP = 64


@dataclass
class GlimmerNativeConfig:
    model_type: str = "glimmer_native_tether"
    hidden_size: int = 6656
    intermediate_size: int = 19968
    num_heads: int = 32
    num_kv_heads: int = 2
    head_dim: int = 128
    vocab_size: int = 202048
    mirror_layers: tuple[int, ...] = (48, 49, 50, 51)
    sliding: tuple[bool, ...] = (True, True, True, False)
    state_layer: int = 47
    sliding_window: int = 2048
    rope_theta: float = 500_000.0
    rms_norm_eps: float = 1e-5
    post_norm_eps: float = 1e-8
    qk_scale_factor: float = 3.87
    output_multiplier: float = 0.19611613513818404
    final_logit_softcapping: float = 20.0
    lora_rank: int = 32
    lora_alpha: float = 32.0
    lora_targets: tuple[str, ...] = ("q", "k", "v", "g", "o", "mg", "mu", "md")
    adapter_dim: int = 2048
    adapter_blocks: int = 2
    block_size: int = 8
    train_depth: int = 8
    teacher_top_k: int = 128
    eos_token_id: int = 200001
    hidden_loss_weights: tuple[float, ...] = (1.0, 0.25, 0.25, 0.25, 0.25)  # h47', h48..h51
    kl_weight: float = 1.0
    survival_floor: float = 0.25
    # LK hybrid output loss (Nebius, arXiv 2602.23881): lambda*KL + (1-lambda)*TV on the teacher's
    # top-k support, lambda = exp(-lk_eta * sg[alpha]) per draft position, alpha = sum min(p, q).
    # lk_eta = 0 keeps plain KL.
    lk_eta: float = 0.0
    # Score teacher and drafter with the served logits (output_multiplier, then the tanh softcap), so the
    # distilled distribution is the one the target samples from. False: raw lm_head scores (5x sharper).
    served_logits: bool = True
    # Rows of these domain prefixes are external text: a slot stays valid only while every observed
    # token before it is the teacher's greedy token (the baseline student's --agree-mask external).
    agree_prefixes: tuple[str, ...] = ("x.",)
    # "sequential": one mirror pass per draft step (inputs teacher-forced in training); "block": all K
    # slots in one pass (DFlash-style), slots past the bonus enter with learned mask embeddings.
    draft_mode: str = "sequential"
    # Block mode with a light autoregressive head across slots: the trunk (layers 48-51) runs once over
    # the K slots; a small causal module over the slot sequence reads each slot's trunk state and the
    # embedding of the token drafted before it (teacher-forced in training) and adds a delta to the
    # normalized hidden, so logits = trunk logits + head . delta (scores few candidate rows at serving).
    ar_head: bool = False
    ar_dim: int = 1536
    ar_layers: int = 2
    ar_heads: int = 12
    # AR head layers also cross-attend the block's trunk states and the target's real K/V of the last
    # sliding mirror layer (50), RoPE'd at each slot's position (the cheap version of "each new token passes
    # through layers that attend the caches").
    ar_cross: bool = False
    ar_cross_heads: int = 4
    # Two trunk passes per block: slot 0 alone, then slots 1..K-1 with slot 0's drafted token as a real input.
    two_pass: bool = False
    # Confidence head (DSpark-style): per slot, the probability that the draft equals the target's greedy
    # token, from the AR head's features (detached) and the draft distribution's max-prob and entropy;
    # trained with BCE on the drafter's own outcomes; serving cuts the block where it falls.
    conf_head: bool = False
    conf_weight: float = 0.1
    # Slot weights along the lookahead: "survival" (the drafter's own reach probability, floored) or
    # "decay" (slot_decay ** s, P-EAGLE-style fixed emphasis on near slots).
    slot_weighting: str = "survival"
    slot_decay: float = 0.8

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GlimmerNativeConfig":
        names = set(cls.__dataclass_fields__)
        return cls(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in names})


# ----------------------------------------------------------------------------------------------
# Weights: MLX affine 4-bit, dequantized with MLX's arithmetic (w = bf16(bf16(s*q) + b))
# ----------------------------------------------------------------------------------------------

def dequant_affine(qweight: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """BF16 [N, K] from int32 [N, K/8] codes (low nibble first) and [N, K/64] scales and biases."""
    n, kp = qweight.shape
    k = kp * 8
    out = torch.empty((n, k), dtype=torch.bfloat16, device=qweight.device)
    shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int32)
    for r0 in range(0, n, chunk):
        r1 = min(n, r0 + chunk)
        codes = ((qweight[r0:r1].to(torch.int32).unsqueeze(-1) >> shifts) & 15).reshape(r1 - r0, k).float()
        s = scales[r0:r1].float().repeat_interleave(GROUP, dim=1)
        b = biases[r0:r1].float().repeat_interleave(GROUP, dim=1)
        sq = (s * codes).to(torch.bfloat16).float()
        out[r0:r1] = (sq + b).to(torch.bfloat16)
    return out


class AffineCheckpoint:
    """Reads tensors of a myron affine (or BF16) Glimmer checkpoint by release name."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        idx = self.path / "model.safetensors.index.json"
        if idx.is_file():
            self.map = json.loads(idx.read_text())["weight_map"]
        else:
            from safetensors import safe_open

            self.map = {}
            for f in sorted(self.path.glob("*.safetensors")):
                with safe_open(str(f), "pt") as h:
                    self.map.update({k: f.name for k in h.keys()})
        self._open: dict[str, Any] = {}

    def _get(self, name: str) -> torch.Tensor:
        from safetensors import safe_open

        fn = self.map[name]
        if fn not in self._open:
            self._open[fn] = safe_open(str(self.path / fn), "pt")
        return self._open[fn].get_tensor(name)

    def has(self, name: str) -> bool:
        return name in self.map

    def weight(self, base: str, device: torch.device) -> torch.Tensor:
        w = self._get(base + ".weight")
        if self.has(base + ".scales"):
            return dequant_affine(w.to(device), self._get(base + ".scales").to(device), self._get(base + ".biases").to(device))
        return w.to(device=device, dtype=torch.bfloat16)

    def raw(self, name: str, device: torch.device) -> torch.Tensor:
        return self._get(name).to(device)


def text_prefix(ck: AffineCheckpoint) -> str:
    for p in ("model.language_model.", "language_model.model.", "model."):
        if ck.has(p + "norm.weight"):
            return p
    raise KeyError("no Glimmer text norm in checkpoint")


# ----------------------------------------------------------------------------------------------
# Building blocks (vLLM's MuseGlimmer arithmetic)
# ----------------------------------------------------------------------------------------------

def gemma_rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * (1.0 + w.float())).to(x.dtype)


def plain_rms(x: torch.Tensor, eps: float, w: torch.Tensor | None = None) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if w is not None:
        xf = xf * w.float()
    return xf.to(x.dtype)


def rope_neox(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """x [N, H, D] rotated at integer positions pos [N] (half-split / NEOX layout, as vLLM)."""
    d = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
    ang = pos.float().unsqueeze(-1) * inv
    cos, sin = ang.cos().unsqueeze(1), ang.sin().unsqueeze(1)
    xf = x.float()
    x1, x2 = xf[..., : d // 2], xf[..., d // 2 :]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)


class LoraLinear(nn.Module):
    """Frozen BF16 weight + trainable low-rank update (B starts at zero)."""

    def __init__(self, weight: torch.Tensor, rank: int, alpha: float):
        super().__init__()
        self.register_buffer("weight", weight, persistent=False)
        out_f, in_f = weight.shape
        self.rank = rank
        if rank > 0:
            self.lora_a = nn.Parameter(torch.randn(rank, in_f, device=weight.device) / math.sqrt(in_f))
            self.lora_b = nn.Parameter(torch.zeros(out_f, rank, device=weight.device))
            self.scale = alpha / rank

    def forward(self, x: torch.Tensor, lora: bool = True) -> torch.Tensor:
        y = F.linear(x, self.weight)
        if lora and self.rank > 0:
            y = y + F.linear(F.linear(x, self.lora_a.to(x.dtype)), self.lora_b.to(x.dtype)) * self.scale
        return y


class MirrorLayer(nn.Module):
    """One Glimmer decoder layer on the target's weights; LoRA applies to draft tokens only."""

    def __init__(self, cfg: GlimmerNativeConfig, ck: AffineCheckpoint, layer: int, sliding: bool, device: torch.device):
        super().__init__()
        p = f"{text_prefix(ck)}layers.{layer}."
        r = cfg.lora_rank
        t = set(cfg.lora_targets)

        def lin(name, key):
            return LoraLinear(ck.weight(p + name, device), r if key in t else 0, cfg.lora_alpha)

        self.q = lin("self_attn.q_proj", "q")
        self.k = lin("self_attn.k_proj", "k")
        self.v = lin("self_attn.v_proj", "v")
        self.g = lin("self_attn.gate_proj", "g")
        self.o = lin("self_attn.o_proj", "o")
        self.mg = lin("mlp.gate_proj", "mg")
        self.mu = lin("mlp.up_proj", "mu")
        self.md = lin("mlp.down_proj", "md")
        for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            self.register_buffer(n, ck.raw(p + n + ".weight", device).to(torch.bfloat16), persistent=False)
        self.cfg = cfg
        self.layer = layer
        self.sliding = sliding

    def qkv(self, h: torch.Tensor, pos: torch.Tensor, lora: bool) -> tuple[torch.Tensor, ...]:
        c = self.cfg
        x = gemma_rms(h, self.input_layernorm, c.rms_norm_eps)
        n = x.shape[0]
        q = self.q(x, lora).view(n, c.num_heads, c.head_dim)
        k = self.k(x, lora).view(n, c.num_kv_heads, c.head_dim)
        v = self.v(x, lora).view(n, c.num_kv_heads, c.head_dim)
        q = (plain_rms(q.float(), c.rms_norm_eps) * c.qk_scale_factor).to(v.dtype)
        k = plain_rms(k.float(), c.rms_norm_eps).to(v.dtype)
        if self.sliding:
            q = rope_neox(q, pos, c.rope_theta)
            k = rope_neox(k, pos, c.rope_theta)
        return x, q, k, v

    def finish(self, h: torch.Tensor, x: torch.Tensor, attn: torch.Tensor, lora: bool) -> torch.Tensor:
        c = self.cfg
        a = torch.sigmoid(self.g(x, lora)) * attn.reshape(attn.shape[0], -1)
        a = self.o(a, lora)
        h = h + gemma_rms(a, self.post_attention_layernorm, c.post_norm_eps)
        m = gemma_rms(h, self.pre_feedforward_layernorm, c.rms_norm_eps)
        m = self.md(F.silu(self.mg(m, lora)) * self.mu(m, lora), lora)
        return h + gemma_rms(m, self.post_feedforward_layernorm, c.post_norm_eps)


def masked_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, allow: torch.Tensor) -> torch.Tensor:
    """q [Nq, H, D], k/v [Nk, Hkv, D], allow [Nq, Nk] bool -> [Nq, H, D]. Scale 1/sqrt(D) (q is pre-scaled)."""
    h, hk = q.shape[1], k.shape[1]
    qh = q.transpose(0, 1).unsqueeze(0)
    kh = k.transpose(0, 1).repeat_interleave(h // hk, dim=0).unsqueeze(0)
    vh = v.transpose(0, 1).repeat_interleave(h // hk, dim=0).unsqueeze(0)
    bias = torch.zeros(allow.shape, dtype=q.dtype, device=q.device).masked_fill_(~allow, float("-inf"))
    o = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=bias.view(1, 1, *allow.shape), scale=q.shape[-1] ** -0.5)
    return o.squeeze(0).transpose(0, 1)


class StateAdapter(nn.Module):
    """h47'(p) from the previous state and the draft token's normalized embedding.

    The output is the previous state times a learned per-channel share plus a delta scaled by the
    state's RMS: the residual stream of a deep Glimmer layer carries large, slowly varying channels
    that the next position mostly keeps."""

    def __init__(self, cfg: GlimmerNativeConfig):
        super().__init__()
        d, a = cfg.hidden_size, cfg.adapter_dim
        self.inp = nn.Linear(2 * d, a, bias=False)
        self.blocks = nn.ModuleList()
        for _ in range(cfg.adapter_blocks):
            blk = nn.ModuleDict({
                "norm": nn.RMSNorm(a, eps=1e-6),
                "gate": nn.Linear(a, 2 * a, bias=False),
                "up": nn.Linear(a, 2 * a, bias=False),
                "down": nn.Linear(2 * a, a, bias=False),
            })
            nn.init.zeros_(blk["down"].weight)
            self.blocks.append(blk)
        self.out_norm = nn.RMSNorm(a, eps=1e-6)
        self.out = nn.Linear(a, d, bias=False)
        nn.init.zeros_(self.out.weight)  # starts as a copy of the previous state
        self.keep = nn.Parameter(torch.ones(d))
        self.eps = cfg.rms_norm_eps

    def forward(self, state: torch.Tensor, emb: torch.Tensor, slot_bias: torch.Tensor | None = None) -> torch.Tensor:
        sn = plain_rms(state.float(), self.eps)
        z = self.inp(torch.cat((sn, emb.float()), dim=-1))
        if slot_bias is not None:
            z = z + slot_bias.float()
        for blk in self.blocks:
            y = blk["norm"](z)
            z = z + blk["down"](F.silu(blk["gate"](y)) * blk["up"](y))
        rms = state.float().pow(2).mean(-1, keepdim=True).sqrt()
        delta = self.out(self.out_norm(z)) * rms
        return (self.keep * state.float() + delta).to(torch.bfloat16)


class ArCrossLayer(nn.Module):
    """Pre-norm layer over the slot sequence: causal self-attention, attention to the block's trunk states,
    attention to the target's real layer-50 K/V (RoPE at the slot's position), MLP."""

    def __init__(self, cfg: GlimmerNativeConfig):
        super().__init__()
        a = cfg.ar_dim
        self.n1, self.n2, self.n3, self.n4 = (nn.RMSNorm(a, eps=1e-6) for _ in range(4))
        self.self_attn = nn.MultiheadAttention(a, cfg.ar_heads, batch_first=True)
        self.trunk_attn = nn.MultiheadAttention(a, cfg.ar_heads, batch_first=True)
        self.hc = cfg.ar_cross_heads
        self.cq = nn.Linear(a, self.hc * cfg.head_dim, bias=False)
        self.co = nn.Linear(self.hc * cfg.head_dim, a, bias=False)
        nn.init.zeros_(self.co.weight)
        self.mlp = nn.Sequential(nn.Linear(a, 4 * a), nn.GELU(), nn.Linear(4 * a, a))
        self.cfg = cfg

    def forward(self, x, trunk_kv, mask, cache):
        M, K, _ = x.shape
        y = self.n1(x)
        x = x + self.self_attn(y, y, y, attn_mask=mask, need_weights=False)[0]
        y = self.n2(x)
        x = x + self.trunk_attn(y, trunk_kv, trunk_kv, need_weights=False)[0]
        if cache is not None:
            ck, cv, allow, pos = cache  # ck/cv [N, Hkv, D]; allow [M*K, N]; pos [M*K] (anchor-major)
            q = self.cq(self.n3(x)).reshape(M * K, self.hc, -1)
            q = rope_neox(plain_rms(q.float(), self.cfg.rms_norm_eps).to(ck.dtype), pos, self.cfg.rope_theta)
            o = masked_attention(q, ck, cv, allow).reshape(M, K, -1)  # cached keys are already normed and RoPE'd
            x = x + self.co(o.float())
        return x + self.mlp(self.n4(x))


class ArSlotHead(nn.Module):
    """Causal module over the K slots of a block (width ar_dim), output: a delta in the normalized hidden space."""

    def __init__(self, cfg: GlimmerNativeConfig):
        super().__init__()
        d, a = cfg.hidden_size, cfg.ar_dim
        self.u_in = nn.Linear(d, a, bias=False)
        self.e_in = nn.Linear(d, a, bias=False)
        self.pos = nn.Parameter(torch.zeros(cfg.block_size, a))
        if cfg.ar_cross:
            self.trunk_in = nn.Linear(d, a, bias=False)
            self.layers = nn.ModuleList([ArCrossLayer(cfg) for _ in range(cfg.ar_layers)])
        else:
            self.layers = nn.ModuleList([nn.TransformerEncoderLayer(a, cfg.ar_heads, 4 * a // 1, dropout=0.0, activation="gelu",
                                                                     batch_first=True, norm_first=True) for _ in range(cfg.ar_layers)])
        self.cross = cfg.ar_cross
        self.out_norm = nn.RMSNorm(a, eps=1e-6)
        self.out = nn.Linear(a, d, bias=False)
        nn.init.zeros_(self.out.weight)
        self.eps = cfg.rms_norm_eps

    def forward(self, trunk: torch.Tensor, prev_emb: torch.Tensor, cache=None) -> torch.Tensor:
        """trunk [M, K, C] (pre-norm trunk output), prev_emb [M, K, C] (normalized embedding of the token before each
        slot's target: the bonus for slot 0) -> delta [M, K, C]."""
        k = trunk.shape[1]
        x = self.u_in(plain_rms(trunk.float(), self.eps)) + self.e_in(prev_emb.float()) + self.pos[:k]
        mask = torch.triu(torch.full((k, k), float("-inf"), device=x.device), diagonal=1)
        if self.cross:
            tkv = self.trunk_in(plain_rms(trunk.float(), self.eps))
            for layer in self.layers:
                x = layer(x, tkv, mask, cache)
        else:
            for layer in self.layers:
                x = layer(x, src_mask=mask, is_causal=True)
        self.last_feats = x
        return self.out(self.out_norm(x))


class GlimmerNativeDrafter(nn.Module):
    def __init__(self, cfg: GlimmerNativeConfig, model_path: str | Path, device: torch.device):
        super().__init__()
        self.cfg = cfg
        ck = AffineCheckpoint(model_path)
        self.layers = nn.ModuleList([MirrorLayer(cfg, ck, l, s, device) for l, s in zip(cfg.mirror_layers, cfg.sliding)])
        self.register_buffer("final_norm", ck.raw(text_prefix(ck) + "norm.weight", device).float(), persistent=False)
        self.adapter = StateAdapter(cfg).to(device)
        if cfg.draft_mode == "block":
            k = cfg.block_size
            self.mask_emb = nn.Parameter(torch.randn(k - 1, cfg.hidden_size, device=device) * 0.02)
            self.slot_bias = nn.Parameter(torch.zeros(k, cfg.adapter_dim, device=device))
            if cfg.ar_head:
                self.ar = ArSlotHead(cfg).to(device)
                if cfg.conf_head:
                    self.conf = nn.Sequential(nn.Linear(cfg.ar_dim + 2, 256), nn.SiLU(), nn.Linear(256, 1)).to(device)

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().contiguous() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable(self, sd: dict[str, torch.Tensor]) -> None:
        res = self.load_state_dict(sd, strict=False)
        if res.unexpected_keys:
            raise KeyError(f"unexpected keys {res.unexpected_keys[:4]}")

    def final(self, h: torch.Tensor) -> torch.Tensor:
        return plain_rms(h.float(), self.cfg.rms_norm_eps, self.final_norm).to(torch.bfloat16)


# ----------------------------------------------------------------------------------------------
# Teacher side: what the record carries for this drafter (fields gn_*; older students ignore them)
# ----------------------------------------------------------------------------------------------

NATIVE_KV_LAYERS = (48, 49, 50)
NATIVE_GLOBAL_LAYER = 51
NATIVE_STATE_LAYER = 47


def install_native_hooks(capturer: Any, state_layer: int = NATIVE_STATE_LAYER,
                         kv_layers: tuple[int, ...] = NATIVE_KV_LAYERS) -> None:
    """Adds to a TeacherFeatureCapture: the residual stream after the state layer (47) and the K/V of
    the sliding mirror layers (the global layer 51 is already among the capturer's NoPE layers)."""
    if NATIVE_GLOBAL_LAYER not in capturer.layer_ids:
        raise ValueError("the capturer must hold layer 51's K/V (Glimmer Tether NoPE layers)")
    capturer.captured_native_h = None
    capturer.captured_native_kv = {}
    old_clear = capturer.clear

    def clear() -> None:
        old_clear()
        capturer.captured_native_h = None
        capturer.captured_native_kv = {}

    capturer.clear = clear

    def h_hook(mod: nn.Module, args: Any, output: Any) -> None:
        if not capturer.enabled or capturer.captured_native_h is not None:
            return
        out_t = output[0] if isinstance(output, tuple) else output
        n = capturer.expected_tokens
        if isinstance(out_t, torch.Tensor) and out_t.shape[0] >= n > 0:
            capturer.captured_native_h = out_t[:n].detach().to(torch.bfloat16).clone()

    capturer._hooks.append(capturer.backbone.layers[state_layer].register_forward_hook(h_hook))

    for l_idx in kv_layers:
        attn_mod = capturer.backbone.layers[l_idx].self_attn
        inner = getattr(attn_mod, "attn", None)
        if inner is not None and hasattr(inner, "kv_cache"):
            attn_mod = inner

        def make(idx: int):
            # K/V from the attention call's own inputs (after QK-norm and RoPE), not from the paged
            # cache: vLLM may keep only the window's blocks of a sliding layer.
            def _hook(mod: nn.Module, args: Any, kwargs: Any, output: Any) -> None:
                if not capturer.enabled or idx in capturer.captured_native_kv:
                    return
                k_in = args[1] if len(args) > 1 else kwargs.get("key")
                v_in = args[2] if len(args) > 2 else kwargs.get("value")
                n = capturer.expected_tokens
                if not isinstance(k_in, torch.Tensor) or k_in.shape[0] < n or n <= 0:
                    return
                hd = int(getattr(mod, "head_size", 128))
                k_t = k_in[:n].reshape(n, -1, hd).to(torch.bfloat16)
                v_t = v_in[:n].reshape(n, -1, hd).to(torch.bfloat16)
                capturer.captured_native_kv[idx] = (k_t.detach().clone(), v_t.detach().clone())

            return _hook

        capturer._hooks.append(attn_mod.register_forward_hook(make(l_idx), with_kwargs=True))


def native_positions(anchors, seq_len: int, block_size: int, window: int) -> tuple[np.ndarray, int, np.ndarray]:
    """(query positions Q, global context length G, sliding context positions SW) of one row.

    Q = anchor .. anchor+K (the depth-1 state and every draft position), G = max(Q)+1 (layer 51 reads
    the whole context), SW = the union of [q-window+1, q] over Q (layers 48-50 read their window)."""
    cover_q = np.zeros(seq_len + 1, dtype=np.int32)
    cover_w = np.zeros(seq_len + 1, dtype=np.int32)
    for a in anchors:
        a = int(a)
        if a < 0 or a >= seq_len:
            continue
        hi = min(a + block_size, seq_len - 1)
        cover_q[a] += 1
        cover_q[hi + 1] -= 1
        cover_w[max(0, a - window + 1)] += 1
        cover_w[hi + 1] -= 1
    q = np.nonzero(np.cumsum(cover_q[:seq_len]) > 0)[0].astype(np.int32)
    sw = np.nonzero(np.cumsum(cover_w[:seq_len]) > 0)[0].astype(np.int32)
    g = int(q.max()) + 1 if len(q) else 0
    return q, g, sw


@torch.no_grad()
def native_record_fields(capturer: Any, lengths: list[int], offsets: list[int], anchors: list,
                         block_size: int, window: int = 2048, wire: str = "fp8") -> dict[str, torch.Tensor]:
    """The gn_* tensors of a record (index tensors on the host, features on the capture device)."""
    from myron.tether.stream import quantize_fp8_groups

    assert capturer.captured_native_h is not None, "layer-47 hook did not run"
    dev = capturer.captured_native_h.device
    q_rows, sw_rows, g_lens, q_idx, sw_idx, g_idx = [], [], [], [], [], []
    for b, ln in enumerate(lengths):
        q, g, sw = native_positions(anchors[b], ln, block_size, window)
        q_rows.append(q)
        sw_rows.append(sw)
        g_lens.append(g)
        q_idx.append(q.astype(np.int64) + offsets[b])
        sw_idx.append(sw.astype(np.int64) + offsets[b])
        g_idx.append(np.arange(g, dtype=np.int64) + offsets[b])
    qi = torch.from_numpy(np.concatenate(q_idx)).to(dev)
    si = torch.from_numpy(np.concatenate(sw_idx)).to(dev)
    gi = torch.from_numpy(np.concatenate(g_idx)).to(dev)
    h47 = capturer.captured_native_h.index_select(0, qi)
    sw_kv = torch.stack([torch.stack((capturer.captured_native_kv[l][0].index_select(0, si),
                                      capturer.captured_native_kv[l][1].index_select(0, si)))
                         for l in NATIVE_KV_LAYERS]).to(torch.bfloat16)
    k51, v51 = capturer.captured_kv[NATIVE_GLOBAL_LAYER]
    g_kv = torch.stack((k51.index_select(0, gi), v51.index_select(0, gi))).to(torch.bfloat16)
    host = {
        "gn_q_pos": torch.from_numpy(np.concatenate(q_rows)),
        "gn_q_cnt": torch.tensor([len(x) for x in q_rows], dtype=torch.int32),
        "gn_sw_pos": torch.from_numpy(np.concatenate(sw_rows)),
        "gn_sw_cnt": torch.tensor([len(x) for x in sw_rows], dtype=torch.int32),
        "gn_g_len": torch.tensor(g_lens, dtype=torch.int32),
    }
    dev_t = {}
    for name, x in (("gn_h47", h47), ("gn_sw_kv", sw_kv), ("gn_g_kv", g_kv)):
        if wire == "fp8":
            qq, ss = quantize_fp8_groups(x)
            dev_t[name + "_q8"], dev_t[name + "_s"] = qq, ss
        else:
            dev_t[name] = x
    return host, dev_t


def has_native(t: dict[str, torch.Tensor]) -> bool:
    return "gn_q_cnt" in t


# ----------------------------------------------------------------------------------------------
# Student side: one row of a record -> the drafter's inputs
# ----------------------------------------------------------------------------------------------

@dataclass
class NativeRow:
    tokens: torch.Tensor  # [L] long
    anchors: torch.Tensor  # [M] long
    valid: torch.Tensor  # [M, K] bool
    h47_rows: torch.Tensor  # [Nq, C] real h47 at q_pos
    q_pos: torch.Tensor  # [Nq] long, sorted
    g_k: torch.Tensor  # [G, Hkv, D] layer-51 K of positions 0..G-1
    g_v: torch.Tensor
    sw_k: list  # per sliding mirror layer [Nsw, Hkv, D]
    sw_v: list
    sw_pos: torch.Tensor  # [Nsw] long, sorted
    final_h: torch.Tensor  # [M, K+1, C] target final hidden at anchor .. anchor+K
    domain: str = ""


@torch.no_grad()
def record_rows(t: dict[str, torch.Tensor], meta: dict[str, Any], device: torch.device, block_size: int) -> list[NativeRow]:
    from myron.tether.stream import wire_to_bf16

    lengths = [int(x) for x in t["lengths"].tolist()]
    bsz = len(lengths)
    max_l = max(lengths)

    def offs(name):
        return np.concatenate([[0], np.cumsum(t[name].numpy().astype(np.int64))]).astype(np.int64)

    tok_off = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    q_off, sw_off, h_off, g_off = offs("gn_q_cnt"), offs("gn_sw_cnt"), offs("h_cnt"), offs("gn_g_len")
    h47 = wire_to_bf16(t, "gn_h47", device)
    sw = wire_to_bf16(t, "gn_sw_kv", device)
    gk = wire_to_bf16(t, "gn_g_kv", device)
    hid = wire_to_bf16(t, "hidden", device)
    domains = list(meta.get("domains") or [""] * bsz)
    rows = []
    for b in range(bsz):
        ln = lengths[b]
        anchors = t["anchors"][b].to(device=device, dtype=torch.long)
        hp = t["h_pos"][h_off[b] : h_off[b + 1]].to(device=device, dtype=torch.long)
        lut = torch.full((ln,), 0, dtype=torch.long, device=device)
        lut[hp] = torch.arange(len(hp), device=device)
        pos = (anchors.unsqueeze(-1) + torch.arange(block_size + 1, device=device)).clamp(max=min(max_l, ln) - 1)
        rows.append(NativeRow(
            tokens=t["tokens"][tok_off[b] : tok_off[b + 1]].to(device=device, dtype=torch.long),
            anchors=anchors,
            valid=t["valid"][b].to(device=device, dtype=torch.bool),
            h47_rows=h47[q_off[b] : q_off[b + 1]],
            q_pos=t["gn_q_pos"][q_off[b] : q_off[b + 1]].to(device=device, dtype=torch.long),
            g_k=gk[0, g_off[b] : g_off[b + 1]], g_v=gk[1, g_off[b] : g_off[b + 1]],
            sw_k=[sw[i, 0, sw_off[b] : sw_off[b + 1]] for i in range(sw.shape[0])],
            sw_v=[sw[i, 1, sw_off[b] : sw_off[b + 1]] for i in range(sw.shape[0])],
            sw_pos=t["gn_sw_pos"][sw_off[b] : sw_off[b + 1]].to(device=device, dtype=torch.long),
            final_h=hid[h_off[b] : h_off[b + 1]][lut[pos]],
            domain=domains[b] if b < len(domains) else "",
        ))
    return rows


def take_anchors(row: NativeRow, sel: torch.Tensor) -> NativeRow:
    d = dict(row.__dict__)
    d.update(anchors=row.anchors[sel], valid=row.valid[sel], final_h=row.final_h[sel])
    return NativeRow(**d)


# ----------------------------------------------------------------------------------------------
# Forward: teacher-forced rollout of D draft steps for every anchor of a row
# ----------------------------------------------------------------------------------------------

def _lookup(pos_sorted: torch.Tensor, want: torch.Tensor) -> torch.Tensor:
    idx = torch.searchsorted(pos_sorted, want).clamp(max=pos_sorted.numel() - 1)
    if not bool((pos_sorted[idx] == want).all()):
        raise RuntimeError("record lacks a position the drafter needs")
    return idx


def embed_norm(emb_w: torch.Tensor, ids: torch.Tensor, eps: float) -> torch.Tensor:
    return plain_rms(F.embedding(ids, emb_w).float(), eps).to(torch.bfloat16)


def _ctx(row: NativeRow, li: int, layer: MirrorLayer):
    if layer.sliding:
        return row.sw_k[li], row.sw_v[li], row.sw_pos
    g = row.g_k.shape[0]
    return row.g_k, row.g_v, torch.arange(g, device=row.g_k.device)


def forward_row(model: GlimmerNativeDrafter, row: NativeRow, emb_w: torch.Tensor, depth: int,
                want_teacher_states: bool = True) -> dict[str, Any]:
    """Draft D steps from every anchor of the row, draft tokens teacher-forced (the observed tokens,
    as the baseline Tether trains and validates).

    Depth d (slot d-1) sits at position p = anchor + d; its query sees the target's real K/V at
    positions <= anchor (inside the window on sliding layers) and this anchor's own draft K/V of
    depths 1..d. With want_teacher_states, the frozen base layers recompute the target's own states at
    p from its real h47 (keys <= p), the targets of the state distillation."""
    cfg = model.cfg
    dev = row.tokens.device
    L = row.tokens.shape[0]
    a = row.anchors
    M = a.shape[0]
    W = cfg.sliding_window
    eye = torch.eye(M, dtype=torch.bool, device=dev)
    out: dict[str, Any] = {"draft_final": [], "draft_states": [], "teacher_states": []}
    state = row.h47_rows[_lookup(row.q_pos, a)]
    draft_k: list[list[torch.Tensor]] = [[] for _ in model.layers]
    draft_v: list[list[torch.Tensor]] = [[] for _ in model.layers]
    dpos_list: list[torch.Tensor] = []
    for d in range(1, depth + 1):
        p = (a + d).clamp(max=L - 1)
        h = model.adapter(state, embed_norm(emb_w, row.tokens[p], cfg.rms_norm_eps))
        states = [h]
        dpos_list.append(p)
        dpos = torch.cat(dpos_list)  # depth-major [d*M]
        same = eye.repeat(1, d)
        for li, layer in enumerate(model.layers):
            x, q, k, v = layer.qkv(h, p, lora=True)
            draft_k[li].append(k)
            draft_v[li].append(v)
            ck, cv, cpos = _ctx(row, li, layer)
            allow_real = cpos.unsqueeze(0) <= a.unsqueeze(1)
            allow_draft = same
            if layer.sliding:
                allow_real = allow_real & (p.unsqueeze(1) - cpos.unsqueeze(0) < W)
                allow_draft = same & (p.unsqueeze(1) - dpos.unsqueeze(0) < W)
            attn = masked_attention(q, torch.cat([ck] + draft_k[li]), torch.cat([cv] + draft_v[li]),
                                    torch.cat((allow_real, allow_draft), dim=1))
            h = layer.finish(h, x, attn, lora=True)
            states.append(h)
        out["draft_final"].append(model.final(h))
        out["draft_states"].append(states)
        if want_teacher_states:
            with torch.no_grad():
                th = row.h47_rows[_lookup(row.q_pos, p)]
                ts = [th]
                for li, layer in enumerate(model.layers):
                    x, q, k, v = layer.qkv(th, p, lora=False)
                    ck, cv, cpos = _ctx(row, li, layer)
                    allow = cpos.unsqueeze(0) <= p.unsqueeze(1)
                    if layer.sliding:
                        allow = allow & (p.unsqueeze(1) - cpos.unsqueeze(0) < W)
                    th = layer.finish(th, x, masked_attention(q, ck, cv, allow), lora=False)
                    ts.append(th)
                ts.append(model.final(th))
                out["teacher_states"].append(ts)
        state = states[0]  # the next depth reads this depth's h47'
    return out


def scaled_logits(cfg: GlimmerNativeConfig, logits: torch.Tensor) -> torch.Tensor:
    if not cfg.served_logits:
        return logits
    cap = cfg.final_logit_softcapping
    return torch.tanh(logits * (cfg.output_multiplier / cap)) * cap


def agreement_mask(cfg: GlimmerNativeConfig, row: NativeRow, head_w: torch.Tensor) -> NativeRow:
    """External text: drop slot s once an observed token at anchor+2 .. anchor+1+s left the teacher's
    greedy path (serving never reaches such a slot)."""
    if not any(row.domain.startswith(p) for p in cfg.agree_prefixes):
        return row
    with torch.no_grad():
        K = row.valid.shape[1]
        L = row.tokens.shape[0]
        greedy = torch.stack([F.linear(row.final_h[:, s + 1], head_w).argmax(-1) for s in range(K - 1)], 1)
        obs = row.tokens[(row.anchors.unsqueeze(1) + 2 + torch.arange(K - 1, device=row.tokens.device)).clamp(max=L - 1)]
        ok = torch.ones_like(row.valid)
        ok[:, 1:] = torch.cumprod((obs == greedy).to(torch.int32), dim=1).bool()
    d = dict(row.__dict__)
    d["valid"] = row.valid & ok
    return NativeRow(**d)


def forward_block(model: GlimmerNativeDrafter, row: NativeRow, emb_w: torch.Tensor, depth: int,
                  want_teacher_states: bool = True) -> dict[str, Any]:
    """Block-parallel draft: all K slots of every anchor in ONE pass of the mirror layers.

    Slot s sits at position p = anchor + 1 + s. Slot 0 enters as adapter(h47[anchor], embed(bonus)), as
    depth 1 of the sequential drafter; slots s >= 1 do not know their input token and enter as
    adapter(h47[anchor], mask_emb[s-1]), plus a learned per-slot bias in the adapter. Each slot's query
    sees the target's real K/V at positions <= anchor (the window on sliding layers) and the block's own
    K/V of slots <= s (causal), so the K drafts of a cycle cost one pass. Output slot s predicts the
    token at anchor + 2 + s, as the sequential slot s."""
    cfg = model.cfg
    dev = row.tokens.device
    L = row.tokens.shape[0]
    a = row.anchors
    M = a.shape[0]
    K = depth
    W = cfg.sliding_window
    state = row.h47_rows[_lookup(row.q_pos, a)]  # [M, C]
    bonus = embed_norm(emb_w, row.tokens[(a + 1).clamp(max=L - 1)], cfg.rms_norm_eps)
    p_all = (a.unsqueeze(0) + 1 + torch.arange(K, device=dev).unsqueeze(1)).clamp(max=L - 1)  # [K, M]

    def trunk_pass(h, slots, pre):
        """Mirror layers over the given slots (slot-major [len(slots)*M]); pre: per layer (k, v) of earlier
        draft keys of this cycle laid out slot-major over pre_slots (visible to every later slot of the anchor)."""
        n = len(slots)
        p = p_all[slots].reshape(-1)
        anc = a.repeat(n)
        slot = torch.tensor(slots, device=dev).repeat_interleave(M)
        idx = torch.arange(M, device=dev).repeat(n)
        allow_block = (idx.unsqueeze(1) == idx.unsqueeze(0)) & (slot.unsqueeze(0) <= slot.unsqueeze(1))
        states, kvs = [h], []
        for li, layer in enumerate(model.layers):
            x, q, k, v = layer.qkv(h, p, lora=True)
            ck, cv, cpos = _ctx(row, li, layer)
            allow_real = cpos.unsqueeze(0) <= anc.unsqueeze(1)
            if layer.sliding:
                allow_real = allow_real & (p.unsqueeze(1) - cpos.unsqueeze(0) < W)
            keys, vals, allows = [ck], [cv], [allow_real]
            if pre is not None:
                pk, pv, pidx = pre[li]
                keys.append(pk)
                vals.append(pv)
                allows.append(idx.unsqueeze(1) == pidx.unsqueeze(0))
            keys.append(k)
            vals.append(v)
            allows.append(allow_block)
            attn = masked_attention(q, torch.cat(keys), torch.cat(vals), torch.cat(allows, 1))
            h = layer.finish(h, x, attn, lora=True)
            states.append(h)
            kvs.append((k, v, idx))
        return h, states, kvs

    if cfg.two_pass:
        h0 = model.adapter(state, bonus, slot_bias=model.slot_bias[0].unsqueeze(0).expand(M, -1))
        hA, statesA, kvA = trunk_pass(h0, [0], None)
        st1 = statesA[0]  # h47' of slot 0 (position a+1)
        tok1 = embed_norm(emb_w, row.tokens[(a + 2).clamp(max=L - 1)], cfg.rms_norm_eps)  # slot 0's draft, teacher-forced
        embs = torch.cat([tok1.unsqueeze(0), model.mask_emb[1 : K - 1].to(tok1.dtype).unsqueeze(1).expand(K - 2, M, -1)], 0)
        hB_in = model.adapter(st1.unsqueeze(0).expand(K - 1, M, -1).reshape((K - 1) * M, -1), embs.reshape((K - 1) * M, -1),
                              slot_bias=model.slot_bias[1:K].unsqueeze(1).expand(K - 1, M, -1).reshape((K - 1) * M, -1))
        hB, statesB, _ = trunk_pass(hB_in, list(range(1, K)), kvA)
        h = torch.cat((hA, hB))
        states = [torch.cat((sa, sb)) for sa, sb in zip(statesA, statesB)]
    else:
        embs = torch.cat([bonus.unsqueeze(0), model.mask_emb[: K - 1].to(bonus.dtype).unsqueeze(1).expand(K - 1, M, -1)], 0)
        h_in = model.adapter(state.unsqueeze(0).expand(K, M, -1).reshape(K * M, -1), embs.reshape(K * M, -1),
                             slot_bias=model.slot_bias[:K].unsqueeze(1).expand(K, M, -1).reshape(K * M, -1))
        h, states, _ = trunk_pass(h_in, list(range(K)), None)
    p = p_all.reshape(-1)
    fin = model.final(h)
    if cfg.ar_head:
        # previous token of slot s: the bonus (a+1) for s=0, the observed token at a+1+s after it (teacher-forced)
        prev_ids = row.tokens[(a.unsqueeze(1) + 1 + torch.arange(K, device=dev).unsqueeze(0)).clamp(max=L - 1)]  # [M, K]
        prev = embed_norm(emb_w, prev_ids, cfg.rms_norm_eps)
        trunk = h.view(K, M, -1).transpose(0, 1)
        cache = None
        if cfg.ar_cross:
            li = max(i for i, sl in enumerate(cfg.sliding) if sl)  # the last sliding mirror layer (50)
            ck, cv, cpos = _ctx(row, li, model.layers[li])
            pq = p_all.t().reshape(-1)  # anchor-major
            aq = a.repeat_interleave(K)
            allow = (cpos.unsqueeze(0) <= aq.unsqueeze(1)) & (pq.unsqueeze(1) - cpos.unsqueeze(0) < W)
            cache = (ck, cv, allow, pq)
        delta = model.ar(trunk, prev, cache).transpose(0, 1).reshape(K * M, -1)
        fin = (fin.float() + delta).to(torch.bfloat16)
        ar_feats = model.ar.last_feats.transpose(0, 1).reshape(K * M, -1)
    out: dict[str, Any] = {"draft_final": [fin[s * M : (s + 1) * M] for s in range(K)],
                           "draft_states": [[st_[s * M : (s + 1) * M] for st_ in states] for s in range(K)],
                           "teacher_states": []}
    if cfg.ar_head:
        out["ar_feats"] = [ar_feats[s * M : (s + 1) * M] for s in range(K)]
    if want_teacher_states:
        with torch.no_grad():
            th = row.h47_rows[_lookup(row.q_pos, p)]
            ts = [th]
            for li, layer in enumerate(model.layers):
                x, q, k, v = layer.qkv(th, p, lora=False)
                ck, cv, cpos = _ctx(row, li, layer)
                allow = cpos.unsqueeze(0) <= p.unsqueeze(1)
                if layer.sliding:
                    allow = allow & (p.unsqueeze(1) - cpos.unsqueeze(0) < W)
                th = layer.finish(th, x, masked_attention(q, ck, cv, allow), lora=False)
                ts.append(th)
            out["teacher_states"] = [[t_[s * M : (s + 1) * M] for t_ in ts] for s in range(K)]
    return out


def draft_forward(model: GlimmerNativeDrafter, row: NativeRow, emb_w: torch.Tensor, depth: int,
                  want_teacher_states: bool = True) -> dict[str, Any]:
    if model.cfg.draft_mode == "block":
        return forward_block(model, row, emb_w, depth, want_teacher_states)
    return forward_row(model, row, emb_w, depth, want_teacher_states)


def conf_logit(model: GlimmerNativeDrafter, feats: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Confidence head input: the AR head features (detached: it does not move the drafts) and the draft
    distribution's max-prob and entropy."""
    with torch.no_grad():
        lp = torch.log_softmax(logits.float(), -1)
        pmax = lp.max(-1).values.exp()
        ent = -(lp.exp() * lp).sum(-1)
    x = torch.cat((feats.detach().float(), pmax.unsqueeze(1), ent.unsqueeze(1)), 1)
    return model.conf(x).squeeze(1)


def native_loss(model: GlimmerNativeDrafter, row: NativeRow, out: dict[str, Any], head_w: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    """KL to the teacher's top-k (raw head scale, as the baseline Tether's loss) plus relative MSE of
    the mirrored states (h47', h48..h51), slots weighted by the drafter's own survival (with a floor),
    on valid slots."""
    cfg = model.cfg
    depth = len(out["draft_final"])
    dev = row.tokens.device
    kl_tot = torch.zeros((), device=dev)
    hid_tot = torch.zeros((), device=dev)
    wsum = torch.zeros((), device=dev)
    surv = torch.ones(row.anchors.shape[0], device=dev)
    hits = []
    conf_tot = torch.zeros((), device=dev)
    conf_n = torch.zeros((), device=dev) if getattr(model, "conf", None) is not None else None
    for s in range(depth):
        vm = row.valid[:, s].float()
        with torch.no_grad():
            tv, ti = torch.topk(scaled_logits(cfg, F.linear(row.final_h[:, s + 1], head_w).float()), cfg.teacher_top_k, dim=-1)
            tlp = torch.log_softmax(tv, dim=-1)
            greedy = ti[:, 0]
        logits = scaled_logits(cfg, F.linear(out["draft_final"][s], head_w).float())
        slp = logits.gather(1, ti) - torch.logsumexp(logits, dim=-1, keepdim=True)
        kl = (tlp.exp() * (tlp - slp)).sum(-1)
        if cfg.lk_eta > 0:
            alpha = torch.minimum(tlp.exp(), slp.exp()).sum(-1)
            lam = torch.exp(-cfg.lk_eta * alpha.detach())
            kl = lam * kl + (1.0 - lam) * (1.0 - alpha)
        if cfg.slot_weighting == "decay":
            w = vm * (cfg.slot_decay ** s)
        else:
            w = vm * surv.clamp_min(cfg.survival_floor)
        if out["teacher_states"]:
            hid = torch.zeros_like(kl)
            for j, wj in enumerate(cfg.hidden_loss_weights):
                if wj > 0 and j < len(out["draft_states"][s]):
                    ds = out["draft_states"][s][j].float()
                    ts = out["teacher_states"][s][j].float()
                    hid = hid + wj * (ds - ts).pow(2).mean(-1) / ts.pow(2).mean(-1).clamp_min(1e-6)
            hid_tot = hid_tot + (w * hid).sum()
        kl_tot = kl_tot + (w * kl).sum()
        wsum = wsum + w.sum()
        with torch.no_grad():
            probs = torch.softmax(logits, -1)
            surv = surv * probs.gather(1, greedy.unsqueeze(1)).squeeze(1)
            hit = (logits.argmax(-1) == greedy)
            hits.append(hit & row.valid[:, s])
        if getattr(model, "conf", None) is not None and "ar_feats" in out:
            c = conf_logit(model, out["ar_feats"][s], logits)
            bce = F.binary_cross_entropy_with_logits(c, hit.float(), reduction="none")
            conf_tot = conf_tot + (vm * bce).sum()
            conf_n = conf_n + vm.sum()
    denom = wsum.clamp_min(1.0)
    loss = (cfg.kl_weight * kl_tot + hid_tot) / denom
    if conf_n is not None and float(conf_n) > 0:
        loss = loss + cfg.conf_weight * conf_tot / conf_n
    with torch.no_grad():
        m = torch.stack(hits, dim=1).float()
        va = row.valid[:, 0]
        al = float((1.0 + torch.cumprod(m, dim=1)[va].sum(1)).mean()) if bool(va.any()) else 1.0
        acc = [float(m[:, s].sum() / row.valid[:, s].float().sum().clamp_min(1)) for s in range(depth)]
    return loss, {"loss": float(loss.detach()), "kl": float((kl_tot / denom).detach()),
                  "hid": float((hid_tot / denom).detach()), "exp_tok": al, "s0": acc[0],
                  "s1": acc[1] if depth > 1 else 0.0}


@torch.no_grad()
def parity_row(model: GlimmerNativeDrafter, row: NativeRow, head_w: torch.Tensor, depth: int = 4) -> dict[str, float]:
    """The frozen layers 48-51 run from the target's real h47 and real K/V must give back the target's
    own final hidden (the record's, captured from vLLM): cosine and greedy agreement per slot."""
    cos, agree, n = 0.0, 0.0, 0
    L = row.tokens.shape[0]
    W = model.cfg.sliding_window
    for d in range(1, depth + 1):
        p = (row.anchors + d).clamp(max=L - 1)
        th = row.h47_rows[_lookup(row.q_pos, p)]
        for li, layer in enumerate(model.layers):
            x, q, k, v = layer.qkv(th, p, lora=False)
            ck, cv, cpos = _ctx(row, li, layer)
            allow = cpos.unsqueeze(0) <= p.unsqueeze(1)
            if layer.sliding:
                allow = allow & (p.unsqueeze(1) - cpos.unsqueeze(0) < W)
            th = layer.finish(th, x, masked_attention(q, ck, cv, allow), lora=False)
        mine = model.final(th).float()
        ref = row.final_h[:, d].float()
        ok = row.valid[:, d - 1]
        cos += float(F.cosine_similarity(mine, ref, dim=-1)[ok].sum())
        agree += float((F.linear(mine.to(head_w.dtype), head_w).argmax(-1) == F.linear(ref.to(head_w.dtype), head_w).argmax(-1))[ok].sum())
        n += int(ok.sum())
    return {"cos": cos / max(1, n), "greedy_agree": agree / max(1, n), "n": n}


@torch.no_grad()
def eval_row(model: GlimmerNativeDrafter, row: NativeRow, emb_w: torch.Tensor, head_w: torch.Tensor, depth: int,
             chunk: int = 64) -> dict[str, Any]:
    """Expected tokens per cycle as the baseline student reports it: 1 + mean, over anchors whose
    slot 0 is valid, of the matched prefix length; slot s's draft is compared with the teacher's
    greedy token, draft inputs teacher-forced."""
    hits = []
    conf_acc: dict[int, list] = {}
    for c0 in range(0, row.anchors.shape[0], chunk):
        sub = take_anchors(row, torch.arange(c0, min(row.anchors.shape[0], c0 + chunk), device=row.anchors.device))
        out = draft_forward(model, sub, emb_w, depth, want_teacher_states=False)
        hs = []
        for s in range(depth):
            greedy = F.linear(sub.final_h[:, s + 1], head_w).argmax(-1)
            lg = F.linear(out["draft_final"][s], head_w)
            pred = lg.argmax(-1)
            hs.append((pred == greedy) & sub.valid[:, s])
            if getattr(model, "conf", None) is not None and "ar_feats" in out:
                cp = torch.sigmoid(conf_logit(model, out["ar_feats"][s], scaled_logits(model.cfg, lg.float())))
                vs_ = sub.valid[:, s]
                conf_acc.setdefault(s, [0.0, 0.0, 0])
                conf_acc[s][0] += float(cp[vs_].sum())
                conf_acc[s][1] += float(((pred == greedy) & vs_).float().sum())
                conf_acc[s][2] += int(vs_.sum())
        hits.append(torch.stack(hs, 1))
    m = torch.cat(hits).float()
    va = row.valid[:, 0]
    cum = torch.cumprod(m, 1)
    res = {"exp_tok": float((1.0 + cum[va].sum(1)).mean()) if bool(va.any()) else 1.0,
           "slot_acc": [float(m[:, s].sum() / row.valid[:, s].float().sum().clamp_min(1)) for s in range(depth)]}
    if conf_acc:
        res["conf"] = {s_: v for s_, v in conf_acc.items()}
    for k in (2, 3, 4, 6):
        if k <= depth:
            res[f"exp_tok_k{k}"] = float((1.0 + cum[va][:, :k].sum(1)).mean()) if bool(va.any()) else 1.0
    return res


@torch.no_grad()
def native_tether_record(t: dict[str, torch.Tensor], layers: tuple[int, ...], window: int = 0, sink: int = 0) -> dict[str, torch.Tensor]:
    """A record with gn_* fields rewritten as a Tether record whose kv field holds the target's stored K/V of
    the given layers (sliding 48-50 from gn_sw_kv, global 51 from gn_g_kv) at every position 0 .. last
    anchor of each row (the per-layer masks pick the window each layer reads; sliding layers are zero
    outside the captured 2048 window, where their masks never look). Other fields are kept."""
    from myron.tether.stream import wire_to_bf16

    cpu = torch.device("cpu")
    lengths = [int(x) for x in t["lengths"].tolist()]
    sw = wire_to_bf16(t, "gn_sw_kv", cpu)  # [3, 2, Nsw, H, D] layers 48, 49, 50
    gk = wire_to_bf16(t, "gn_g_kv", cpu)  # [2, Ng, H, D] layer 51
    sw_off = np.concatenate([[0], np.cumsum(t["gn_sw_cnt"].numpy().astype(np.int64))])
    g_off = np.concatenate([[0], np.cumsum(t["gn_g_len"].numpy().astype(np.int64))])
    src = {48: 0, 49: 1, 50: 2}
    rows_kv, pos_rows = [], []
    for b, ln in enumerate(lengths):
        a_max = int(t["anchors"][b].max())
        n = a_max + 1
        swp = torch.from_numpy(t["gn_sw_pos"][sw_off[b] : sw_off[b + 1]].numpy().astype(np.int64))
        keep = swp < n
        per_layer = []
        for l in layers:
            if l in src:
                dst = torch.zeros((2, n) + tuple(sw.shape[-2:]), dtype=sw.dtype)
                dst[:, swp[keep]] = sw[src[l], :, sw_off[b] : sw_off[b + 1]][:, keep]
                per_layer.append(dst)
            elif l == NATIVE_GLOBAL_LAYER:
                if n > g_off[b + 1] - g_off[b]:
                    raise ValueError("record lacks layer-51 K/V up to the last anchor")
                per_layer.append(gk[:, g_off[b] : g_off[b] + n])
            else:
                raise ValueError(f"layer {l} is not in a Glimmer-native record (48-51 only)")
        rows_kv.append(torch.stack(per_layer))
        pos_rows.append(np.arange(n, dtype=np.int32))
    out = {k: v for k, v in t.items() if not k.startswith("gn_") and not k.startswith("kv")}
    out["kv"] = torch.cat(rows_kv, dim=2).contiguous()
    if torch.cuda.is_available():
        out["kv"] = out["kv"].pin_memory()
    out["kv_pos"] = torch.from_numpy(np.concatenate(pos_rows))
    out["kv_cnt"] = torch.tensor([len(p) for p in pos_rows], dtype=torch.int32)
    return out



# ----------------------------------------------------------------------------------------------
# Tether read-set study: K/V of any Glimmer layers through the depth (fields ek_*)
# ----------------------------------------------------------------------------------------------

def install_kv_hooks(capturer: Any, layers: tuple[int, ...]) -> None:
    """K/V of the given attention layers from the attention call's inputs (after QK-norm; RoPE'd on local
    layers, as the cache stores them), all positions of the forward."""
    capturer.captured_ext_kv = {}
    old_clear = capturer.clear

    def clear() -> None:
        old_clear()
        capturer.captured_ext_kv = {}

    capturer.clear = clear
    for l_idx in layers:
        attn_mod = capturer.backbone.layers[l_idx].self_attn
        inner = getattr(attn_mod, "attn", None)
        if inner is not None and hasattr(inner, "kv_cache"):
            attn_mod = inner

        def make(idx: int):
            def _hook(mod, args, kwargs, output):
                if not capturer.enabled or idx in capturer.captured_ext_kv:
                    return
                k_in = args[1] if len(args) > 1 else kwargs.get("key")
                v_in = args[2] if len(args) > 2 else kwargs.get("value")
                n = capturer.expected_tokens
                if not isinstance(k_in, torch.Tensor) or k_in.shape[0] < n or n <= 0:
                    return
                hd = int(getattr(mod, "head_size", 128))
                capturer.captured_ext_kv[idx] = (k_in[:n].reshape(n, -1, hd).to(torch.bfloat16).clone(),
                                                 v_in[:n].reshape(n, -1, hd).to(torch.bfloat16).clone())

            return _hook

        capturer._hooks.append(attn_mod.register_forward_hook(make(l_idx), with_kwargs=True))


@torch.no_grad()
def ext_record_fields(capturer: Any, lengths: list[int], offsets: list[int], anchors: list, block_size: int,
                      local_layers: tuple[int, ...], global_layers: tuple[int, ...], window: int = 2048,
                      wire: str = "fp8") -> tuple[dict, dict]:
    """ek_* fields: local layers at the union of each anchor's window (as gn_sw), global layers at every
    position 0 .. last query of the row."""
    from myron.tether.stream import quantize_fp8_groups

    dev = next(iter(capturer.captured_ext_kv.values()))[0].device
    sw_rows, g_lens, sw_idx, g_idx = [], [], [], []
    for b, ln in enumerate(lengths):
        q, g, sw = native_positions(anchors[b], ln, block_size, window)
        sw_rows.append(sw)
        g_lens.append(g)
        sw_idx.append(sw.astype(np.int64) + offsets[b])
        g_idx.append(np.arange(g, dtype=np.int64) + offsets[b])
    si = torch.from_numpy(np.concatenate(sw_idx)).to(dev)
    gi = torch.from_numpy(np.concatenate(g_idx)).to(dev)
    host = {"ek_local_layers": torch.tensor(local_layers, dtype=torch.int32),
            "ek_global_layers": torch.tensor(global_layers, dtype=torch.int32),
            "ek_sw_pos": torch.from_numpy(np.concatenate(sw_rows)),
            "ek_sw_cnt": torch.tensor([len(x) for x in sw_rows], dtype=torch.int32),
            "ek_g_len": torch.tensor(g_lens, dtype=torch.int32)}
    dev_t = {}
    parts = {}
    if local_layers:
        parts["ek_sw_kv"] = torch.stack([torch.stack((capturer.captured_ext_kv[l][0].index_select(0, si),
                                                      capturer.captured_ext_kv[l][1].index_select(0, si))) for l in local_layers])
    if global_layers:
        parts["ek_g_kv"] = torch.stack([torch.stack((capturer.captured_ext_kv[l][0].index_select(0, gi),
                                                     capturer.captured_ext_kv[l][1].index_select(0, gi))) for l in global_layers])
    for name, x in parts.items():
        if wire == "fp8":
            qq, ss = quantize_fp8_groups(x)
            dev_t[name + "_q8"], dev_t[name + "_s"] = qq, ss
        else:
            dev_t[name] = x
    return host, dev_t


@torch.no_grad()
def ext_tether_record(t: dict[str, torch.Tensor], layers: tuple[int, ...]) -> dict[str, torch.Tensor]:
    """Tether record whose kv field holds the requested layers (any captured in ek_* or gn_*) at every position
    0 .. last anchor of each row (local layers zero outside the captured window, where their masks never look)."""
    from myron.tether.stream import wire_to_bf16

    cpu = torch.device("cpu")
    lengths = [int(x) for x in t["lengths"].tolist()]
    loc = [int(x) for x in t["ek_local_layers"].tolist()]
    glo = [int(x) for x in t["ek_global_layers"].tolist()]
    sw = wire_to_bf16(t, "ek_sw_kv", cpu) if loc else None
    gk = wire_to_bf16(t, "ek_g_kv", cpu) if glo else None
    sw_off = np.concatenate([[0], np.cumsum(t["ek_sw_cnt"].numpy().astype(np.int64))])
    g_off = np.concatenate([[0], np.cumsum(t["ek_g_len"].numpy().astype(np.int64))])
    rows_kv, pos_rows = [], []
    hd = (sw if sw is not None else gk).shape[-2:]
    for b, ln in enumerate(lengths):
        n = int(t["anchors"][b].max()) + 1
        swp = torch.from_numpy(t["ek_sw_pos"][sw_off[b] : sw_off[b + 1]].numpy().astype(np.int64))
        keep = swp < n
        per = []
        for l in layers:
            if l in loc:
                dst = torch.zeros((2, n) + tuple(hd), dtype=torch.bfloat16)
                dst[:, swp[keep]] = sw[loc.index(l), :, sw_off[b] : sw_off[b + 1]][:, keep]
                per.append(dst)
            elif l in glo:
                per.append(gk[glo.index(l), :, g_off[b] : g_off[b] + n])
            else:
                raise ValueError(f"layer {l} not captured in this record (local {loc}, global {glo})")
        rows_kv.append(torch.stack(per))
        pos_rows.append(np.arange(n, dtype=np.int32))
    out = {k: v for k, v in t.items() if not k.startswith(("gn_", "ek_", "kv"))}
    out["kv"] = torch.cat(rows_kv, dim=2).contiguous()
    if torch.cuda.is_available():
        out["kv"] = out["kv"].pin_memory()
    out["kv_pos"] = torch.from_numpy(np.concatenate(pos_rows))
    out["kv_cnt"] = torch.tensor([len(p) for p in pos_rows], dtype=torch.int32)
    return out
