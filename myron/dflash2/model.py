"""DFlash2 drafter in PyTorch for causal Qwen4 and noncausal Glimmer blocks.

Tensor names, shapes and math follow the published checkpoint (RadixArk/Qwen4-35B-A3B-Dflash2)
and memra's drafter forward (crates/memra-engine/src/dflash.rs):

- context: fc([5 target taps]) -> hidden_norm. A tap k is the input of target layer k+1's
  attention (the hyper-connection read), for every position before the anchor.
- block: [anchor, MASK x 7] embedded with the target's frozen embedding.
- per layer: input_layernorm -> conv.prepare -> attention -> conv.finish -> residual,
  post_attention_layernorm -> conv.prepare -> SwiGLU -> conv.finish -> residual.
  Attention: q from block rows, k/v from [context ; block rows], per-head q/k RMSNorm,
  NeoX RoPE at absolute positions, causal, sliding window 2048.
- final norm -> frozen target lm_head gives the unary logits; the candidate selector rescores
  the unary top-16 with <pred_codebook[prev] * hidden_projection(h), succ_codebook[cand]>.

For Glimmer the taps are layer outputs. Each block reads the full block of
anchor and MASK embeddings plus the window ending just before the anchor.
Its dynamic convolutions remain causal. Mask embeddings never contain labels.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class D2Config:
    hidden: int = 2048
    layers: int = 5
    heads: int = 16
    kv_heads: int = 2
    head_dim: int = 128
    inter: int = 6144
    eps: float = 1e-6
    rope_theta: float = 1e7
    window: int = 2048
    block: int = 8
    taps: tuple[int, ...] = (19, 23, 27, 31, 35)
    mask_token: int = 248077
    conv_k: int = 2
    conv_group: int = 16
    rank: int = 256
    top_k: int = 16
    vocab: int = 248320
    causal: bool = True

    @classmethod
    def from_json(cls, path: str | Path) -> "D2Config":
        c = json.loads(Path(path).read_text())
        d = c["dflash_config"]
        if c["layer_types"] != ["sliding_attention"] * c["num_hidden_layers"]:
            raise ValueError("only sliding layers supported")
        if not isinstance(c.get("is_causal"), bool):
            raise ValueError("is_causal must be explicit")
        taps, depth = d["target_layer_ids"], c.get("num_target_layers")  # null in the Qwen4 drafter
        if (not taps or taps != sorted(set(taps)) or min(taps) < 0
                or (depth is not None and max(taps) >= depth)):
            raise ValueError("target layer indices must be unique, increasing and in range")
        rope = c.get("rope_parameters") or {}
        theta = rope.get("rope_theta", c.get("rope_theta"))
        if (theta is None or rope.get("rope_type", "default") != "default"
                or not math.isfinite(float(theta)) or float(theta) <= 0):
            raise ValueError("expected default rope with explicit positive rope_theta")
        return cls(
            hidden=c["hidden_size"], layers=c["num_hidden_layers"], heads=c["num_attention_heads"],
            kv_heads=c["num_key_value_heads"], head_dim=c["head_dim"], inter=c["intermediate_size"],
            eps=c["rms_norm_eps"], rope_theta=float(theta), window=c["sliding_window"],
            causal=c["is_causal"],
            block=d["block_size"], taps=tuple(d["target_layer_ids"]), mask_token=d["mask_token_id"],
            conv_k=d["conv_kernel_size"], conv_group=d["conv_group_size"], rank=d["selector_rank"],
            top_k=d["selector_top_k"], vocab=c["vocab_size"],
        )

    @classmethod
    def from_target_topology(
        cls,
        target: object,
        *,
        block: int = 8,
        num_taps: int = 5,
        window: int = 2048,
        causal: bool = True,
        selector_rank: int | None = None,
        tokenizer_or_dir: object = None,
    ) -> D2Config:
        """Build a `D2Config` matched to any target `ModelTopology`, `TargetTapAdapter`, or checkpoint."""
        from myron.drafter_targets import TargetTapAdapter

        adapter = (
            target
            if isinstance(target, TargetTapAdapter)
            else TargetTapAdapter.from_target(target, num_taps=num_taps, tokenizer_or_dir=tokenizer_or_dir)
        )
        taps = adapter.selected_kv_taps
        if not taps:
            raise ValueError(
                f"Target {adapter.model_id!r} has zero attention KV layers; DFlash2 requires at least one KV tap layer"
            )
        conv_group = min(16, adapter.hidden_size)
        while conv_group > 1 and adapter.hidden_size % conv_group != 0:
            conv_group -= 1
        rank = selector_rank or min(256, max(16, adapter.vocab_size // 4), adapter.hidden_size)
        return cls(
            hidden=adapter.hidden_size,
            layers=len(taps),
            heads=adapter.num_attention_heads,
            kv_heads=adapter.num_kv_heads,
            head_dim=adapter.head_dim,
            inter=max(adapter.hidden_size * 2, min(adapter.intermediate_size, adapter.hidden_size * 3)),
            eps=adapter.rms_norm_eps,
            rope_theta=adapter.rope_theta,
            window=window,
            block=block,
            taps=taps,
            mask_token=adapter.mask_token_id,
            conv_k=2,
            conv_group=conv_group,
            rank=rank,
            top_k=min(16, adapter.vocab_size),
            vocab=adapter.vocab_size,
            causal=causal,
        )


class RMSNorm(nn.Module):
    def __init__(self, n: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class Conv(nn.Module):
    """Block-local dynamic causal conv (attention_conv / mlp_conv)."""

    def __init__(self, cfg: D2Config):
        super().__init__()
        self.k, self.g = cfg.conv_k, cfg.hidden // cfg.conv_group
        self.gs = cfg.conv_group
        self.causal_block = cfg.causal
        base = torch.zeros(2, cfg.conv_k, cfg.hidden)
        base[:, 0] = 1.0
        self.base_kernel = nn.Parameter(base)
        self.kernel_projection = nn.Linear(cfg.hidden, 2 * cfg.conv_k * self.g, bias=False)
        nn.init.zeros_(self.kernel_projection.weight)

    def _conv(self, x: torch.Tensor, dyn: torch.Tensor, side: int) -> torch.Tensor:
        # x [N, B, H], dyn [N, B, k, G]
        n, b, h = x.shape
        blocks = x.reshape(n, b, self.g, self.gs)
        base = self.base_kernel[side]
        if not self.causal_block:
            # The Glimmer export uses the activation dtype here, including
            # when training keeps an FP32 master for the convolution.
            base = base.to(x.dtype)
        coef = base.reshape(1, 1, self.k, self.g, self.gs) + dyn.unsqueeze(-1)
        out = coef[:, :, 0] * blocks
        for tap in range(1, self.k):
            shifted = F.pad(blocks[:, : b - tap], (0, 0, 0, 0, tap, 0))
            out = out + coef[:, :, tap] * shifted
        return out.reshape(n, b, h)

    def prepare(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n, b, _ = x.shape
        c = self.kernel_projection(x).reshape(n, b, 2, self.k, self.g)
        return self._conv(x, c[:, :, 0], 0), c[:, :, 1]

    def finish(self, y: torch.Tensor, dyn: torch.Tensor) -> torch.Tensor:
        return self._conv(y, dyn, 1)


def rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """NeoX rotary over the last dim. x [..., T, D], pos [T]."""
    d = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
    ang = pos.float()[:, None] * inv[None, :]
    cos, sin = ang.cos(), ang.sin()
    xf = x.float()
    x1, x2 = xf[..., : d // 2], xf[..., d // 2 :]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), -1).to(x.dtype)


class SelfAttn(nn.Module):
    def __init__(self, cfg: D2Config):
        super().__init__()
        self.cfg = cfg
        h, nh, nkv, hd = cfg.hidden, cfg.heads, cfg.kv_heads, cfg.head_dim
        self.q_proj = nn.Linear(h, nh * hd, bias=False)
        self.k_proj = nn.Linear(h, nkv * hd, bias=False)
        self.v_proj = nn.Linear(h, nkv * hd, bias=False)
        self.o_proj = nn.Linear(nh * hd, h, bias=False)
        self.q_norm = RMSNorm(hd, cfg.eps)
        self.k_norm = RMSNorm(hd, cfg.eps)

    def ctx_kv(self, ctx: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ctx [L, H] -> roped k, v as [nkv, L, hd]."""
        c = self.cfg
        k = self.k_norm(self.k_proj(ctx).view(-1, c.kv_heads, c.head_dim)).transpose(0, 1)
        v = self.v_proj(ctx).view(-1, c.kv_heads, c.head_dim).transpose(0, 1)
        return rope(k, pos, c.rope_theta), v

    def forward(self, x, anchors, ctx_k, ctx_v, ctx_mask):
        """x [M, B, H] block rows of M anchors; anchors [M] anchor positions.
        ctx_k/ctx_v [nkv, L, hd]; ctx_mask [M*B, L] bool (key allowed)."""
        c = self.cfg
        m, b, _ = x.shape
        pos = (anchors[:, None] + torch.arange(b, device=x.device)[None, :]).reshape(-1)
        q = self.q_norm(self.q_proj(x).view(m * b, c.heads, c.head_dim)).transpose(0, 1)
        kb = self.k_norm(self.k_proj(x).view(m * b, c.kv_heads, c.head_dim)).transpose(0, 1)
        vb = self.v_proj(x).view(m * b, c.kv_heads, c.head_dim).transpose(0, 1)
        q, kb = rope(q, pos, c.rope_theta), rope(kb, pos, c.rope_theta)
        # Keys: [ctx (L) ; all block rows (M*B)]. Never mix anchors.
        k = torch.cat((ctx_k, kb), 1)
        v = torch.cat((ctx_v, vb), 1)
        blk = torch.arange(m * b, device=x.device)
        same = (blk[:, None] // b) == (blk[None, :] // b)
        if c.causal:
            same &= blk[None, :] <= blk[:, None]
        mask = torch.cat((ctx_mask, same), 1)
        rep = c.heads // c.kv_heads
        k = k.repeat_interleave(rep, 0)
        v = v.repeat_interleave(rep, 0)
        o = F.scaled_dot_product_attention(q[None], k[None], v[None], attn_mask=mask[None, None])[0]
        return self.o_proj(o.transpose(0, 1).reshape(m, b, c.heads * c.head_dim))


class MLP(nn.Module):
    def __init__(self, cfg: D2Config):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden, cfg.inter, bias=False)
        self.up_proj = nn.Linear(cfg.hidden, cfg.inter, bias=False)
        self.down_proj = nn.Linear(cfg.inter, cfg.hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, cfg: D2Config):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden, cfg.eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden, cfg.eps)
        self.self_attn = SelfAttn(cfg)
        self.mlp = MLP(cfg)
        self.attention_conv = Conv(cfg)
        self.mlp_conv = Conv(cfg)

    def forward(self, x, anchors, ctx, ctx_pos, ctx_mask):
        u, d = self.attention_conv.prepare(self.input_layernorm(x))
        ck, cv = self.self_attn.ctx_kv(ctx, ctx_pos)
        x = x + self.attention_conv.finish(self.self_attn(u, anchors, ck, cv, ctx_mask), d)
        u, d = self.mlp_conv.prepare(self.post_attention_layernorm(x))
        return x + self.mlp_conv.finish(self.mlp(u), d)


class Selector(nn.Module):
    def __init__(self, cfg: D2Config):
        super().__init__()
        self.hidden_projection = nn.Linear(cfg.hidden, cfg.rank, bias=False)
        self.predecessor_codebook = nn.Parameter(torch.zeros(cfg.vocab, cfg.rank))
        self.successor_codebook = nn.Parameter(torch.zeros(cfg.vocab, cfg.rank))

    def scores(self, h, prev, cand, unary):
        """h [N, H], prev [N], cand [N, K], unary [N, K] -> [N, K] selector scores."""
        gate = self.predecessor_codebook[prev] * self.hidden_projection(h)
        succ = self.successor_codebook[cand]
        return unary + torch.einsum("nr,nkr->nk", gate.float(), succ.float())


class DFlash2(nn.Module):
    def __init__(self, cfg: D2Config):
        super().__init__()
        self.cfg = cfg
        self.fc = nn.Linear(len(cfg.taps) * cfg.hidden, cfg.hidden, bias=False)
        self.hidden_norm = RMSNorm(cfg.hidden, cfg.eps)
        self.layers = nn.ModuleList(Layer(cfg) for _ in range(cfg.layers))
        self.norm = RMSNorm(cfg.hidden, cfg.eps)
        self.candidate_selector = Selector(cfg)

    def context(self, taps: torch.Tensor) -> torch.Tensor:
        return self.hidden_norm(self.fc(taps))

    def forward(self, ctx, block_emb, anchors, ctx_start: int = 0):
        """ctx [L, H] fused context rows for positions ctx_start..ctx_start+L-1 of one sequence;
        block_emb [M, B, H]; anchors [M] absolute positions. Returns normed block rows [M, B, H]."""
        c = self.cfg
        m, b, _ = block_emb.shape
        L = ctx.shape[0]
        ctx_pos = torch.arange(L, device=ctx.device) + ctx_start
        qa = anchors.repeat_interleave(b)
        # Glimmer shares a ring of window - 1 keys across the whole block.
        end = qa + torch.arange(b, device=ctx.device).repeat(m) if c.causal else qa
        ctx_mask = (ctx_pos[None, :] < qa[:, None]) & ((end[:, None] - ctx_pos[None, :]) < c.window)
        x = block_emb
        for layer in self.layers:
            x = layer(x, anchors, ctx, ctx_pos, ctx_mask)
        return self.norm(x)


# SGLang export names (memra loads these). The checkpoint stores the codebooks without a
# ".weight" suffix.
def export_state_dict(model: DFlash2) -> dict[str, torch.Tensor]:
    out = {}
    for k, v in model.state_dict().items():
        out[k] = v.detach().to(torch.bfloat16).contiguous().cpu()
    return out


def load_export(model: DFlash2, sd: dict[str, torch.Tensor]) -> None:
    own = model.state_dict()
    missing = sorted(set(own) - set(sd))
    extra = sorted(set(sd) - set(own))
    if missing or extra:
        raise ValueError(f"DFlash2 checkpoint mismatch: missing {missing[:6]} extra {extra[:6]}")
    for k, v in sd.items():
        if tuple(v.shape) != tuple(own[k].shape):
            raise ValueError(f"{k}: shape {tuple(v.shape)} != {tuple(own[k].shape)}")
    model.load_state_dict({k: v.to(own[k].dtype) for k, v in sd.items()})


def param_count(model: DFlash2) -> int:
    return sum(p.numel() for p in model.parameters())


def _selfcheck() -> None:
    cfg = D2Config(hidden=64, layers=2, heads=4, kv_heads=2, head_dim=16, inter=96, vocab=50,
                   rank=8, top_k=4, conv_group=16, window=6)
    m = DFlash2(cfg)
    ctx = torch.randn(20, 64)
    emb = torch.randn(3, cfg.block, 64)
    out = m(m.context(torch.randn(20, 5 * 64)), emb, torch.tensor([4, 10, 15]))
    assert out.shape == (3, cfg.block, 64) and torch.isfinite(out).all()
    assert math.isfinite(float(out.sum()))


if __name__ == "__main__":
    _selfcheck()
    print("ok")
