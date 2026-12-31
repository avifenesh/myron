"""Decoder layers fused for LoRA training on frozen weights.

A Hugging Face pre-norm layer (RMSNorm, rotary attention, gated SiLU MLP) with adapters on every projection runs seven
base GEMMs, seven adapter epilogues and about a dozen elementwise passes, and autograd keeps most of what they produce.
`fuse_decoder_layers` replaces the forward of such layers with three autograd functions that do the same arithmetic:

- Projections that read the same input (q/k/v, gate/up) share one GEMM. Its weight has the adapters' B as extra columns
  and its input has x A^T as extra columns, so the adapters add no pass over the outputs, forward or backward.
- RMSNorm, the SwiGLU product, q/k norm with rotation, and their derivatives are single Triton kernels.
- Backward recomputes what an elementwise kernel can rebuild (normalized inputs, the SwiGLU product), so a layer keeps
  about half the activations and fewer layers, often none, need activation checkpointing.
- Optionally the frozen matrices carry gradients back in FP8. Only the gradient is then approximate, not the loss.
- Optionally all sums of the forward pass stay in fp32 between bf16 GEMMs, for losses that are small differences between
  sequences.

The modules keep their names, parameters and adapters: base weights become views of the fused matrices, so exports,
checkpoints and the original forward keep working.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from myron.adapters.lora import LoRALinear

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

# Layers whose forward is: x += attn(norm(x)); x += down(silu(gate(norm(x))) * up(norm(x))), with rotary q and k.
FUSED_LAYERS = frozenset({"LlamaDecoderLayer", "MistralDecoderLayer", "Qwen2DecoderLayer", "Qwen3DecoderLayer"})

if triton is not None:

    @triton.jit
    def _rmsnorm_kernel(x, w, y, y_stride, eps, D: tl.constexpr, B: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        total = 0.0
        for c in range(0, D, B):
            cols = c + tl.arange(0, B)
            v = tl.load(x + row * D + cols, mask=cols < D, other=0.0).to(tl.float32)
            total += tl.sum(v * v, 0)
        s = 1.0 / tl.sqrt(total / D + eps)
        for c in range(0, D, B):
            cols = c + tl.arange(0, B)
            m = cols < D
            v = tl.load(x + row * D + cols, mask=m, other=0.0).to(tl.float32)
            tl.store(y + row * y_stride + cols, v * s * tl.load(w + cols, mask=m, other=0.0).to(tl.float32), mask=m)

    @triton.jit
    def _rmsnorm_backward_kernel(
        x, w, g, g_stride, scale, residual, out, eps, D: tl.constexpr, B: tl.constexpr, SCALED: tl.constexpr
    ):
        """out = residual + d(norm)/dx^T g, where row i of the gradient is g[i] * scale[i]"""
        row = tl.program_id(0).to(tl.int64)
        k = tl.load(scale + row) if SCALED else 1.0
        total = 0.0
        dot = 0.0
        for c in range(0, D, B):
            cols = c + tl.arange(0, B)
            m = cols < D
            v = tl.load(x + row * D + cols, mask=m, other=0.0).to(tl.float32)
            gw = tl.load(g + row * g_stride + cols, mask=m, other=0.0).to(tl.float32)
            gw *= tl.load(w + cols, mask=m, other=0.0).to(tl.float32)
            total += tl.sum(v * v, 0)
            dot += tl.sum(v * gw, 0)
        s2 = 1.0 / (total / D + eps)
        s = tl.sqrt(s2)
        for c in range(0, D, B):
            cols = c + tl.arange(0, B)
            m = cols < D
            v = tl.load(x + row * D + cols, mask=m, other=0.0).to(tl.float32)
            gw = tl.load(g + row * g_stride + cols, mask=m, other=0.0).to(tl.float32)
            gw *= tl.load(w + cols, mask=m, other=0.0).to(tl.float32)
            r = tl.load(residual + row * D + cols, mask=m, other=0.0).to(tl.float32)
            tl.store(out + row * D + cols, r + k * s * (gw - v * (s2 * dot / D)), mask=m)

    @triton.jit
    def _swiglu_kernel(gu, p, p_stride, H: tl.constexpr, B: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * B + tl.arange(0, B)
        m = cols < H
        gate = tl.load(gu + row * 2 * H + cols, mask=m, other=0.0).to(tl.float32)
        up = tl.load(gu + row * 2 * H + H + cols, mask=m, other=0.0).to(tl.float32)
        tl.store(p + row * p_stride + cols, gate * up / (1.0 + tl.exp(-gate)), mask=m)

    @triton.jit
    def _swiglu_backward_kernel(
        gu, gp, gp_stride, scale, out8, out_scale, H: tl.constexpr, B: tl.constexpr, FP8: tl.constexpr
    ):
        """Overwrite gp with silu(gate) * up, and gate and up with their gradients, for a product gradient of
        gp[i] * scale[i]. With FP8 also write those gradients as out8[i] * out_scale[i], while they are in cache."""
        row = tl.program_id(0).to(tl.int64)
        k = tl.load(scale + row) if FP8 else 1.0
        top = 0.0
        for c in range(0, H, B):
            cols = c + tl.arange(0, B)
            m = cols < H
            gate_ptr = gu + row * 2 * H + cols
            gp_ptr = gp + row * gp_stride + cols
            gate = tl.load(gate_ptr, mask=m, other=0.0).to(tl.float32)
            up = tl.load(gate_ptr + H, mask=m, other=0.0).to(tl.float32)
            g = tl.load(gp_ptr, mask=m, other=0.0).to(tl.float32) * k
            sig = 1.0 / (1.0 + tl.exp(-gate))
            act = gate * sig
            dgate = g * up * (sig + act * (1.0 - sig))
            dup = g * act
            tl.store(gp_ptr, act * up, mask=m)
            tl.store(gate_ptr, dgate, mask=m)
            tl.store(gate_ptr + H, dup, mask=m)
            if FP8:
                top = tl.maximum(top, tl.maximum(tl.max(tl.abs(dgate), 0), tl.max(tl.abs(dup), 0)))
        if FP8:
            s = tl.maximum(top / 448.0, 1e-36)
            tl.store(out_scale + row, s)
            for c in range(0, 2 * H, B):
                cols = c + tl.arange(0, B)
                m = cols < 2 * H
                v = tl.load(gu + row * 2 * H + cols, mask=m, other=0.0).to(tl.float32)
                tl.store(out8 + row * 2 * H + cols, (v / s).to(tl.float8e4nv), mask=m)

    @triton.jit
    def _quantize_rows_kernel(x, x_stride, out8, out_scale, D: tl.constexpr, B: tl.constexpr):
        """x[i] ~ out8[i] * out_scale[i]"""
        row = tl.program_id(0).to(tl.int64)
        top = 0.0
        for c in range(0, D, B):
            cols = c + tl.arange(0, B)
            v = tl.load(x + row * x_stride + cols, mask=cols < D, other=0.0).to(tl.float32)
            top = tl.maximum(top, tl.max(tl.abs(v), 0))
        s = tl.maximum(top / 448.0, 1e-36)
        tl.store(out_scale + row, s)
        for c in range(0, D, B):
            cols = c + tl.arange(0, B)
            m = cols < D
            v = tl.load(x + row * x_stride + cols, mask=m, other=0.0).to(tl.float32)
            tl.store(out8 + row * D + cols, (v / s).to(tl.float8e4nv), mask=m)

    @triton.jit
    def _rotate_kernel(
        raw, stride, out, cos, sin, w, eps, heads: tl.constexpr, half: tl.constexpr, NORM: tl.constexpr
    ):
        """out[token, head] = rotate(norm(raw[token, head]))"""
        row = tl.program_id(0).to(tl.int64)
        j = tl.arange(0, half)
        c = tl.load(cos + row * 2 * half + j).to(tl.float32)
        sn = tl.load(sin + row * 2 * half + j).to(tl.float32)
        for h in range(heads):
            p = raw + row * stride + h * 2 * half + j
            a = tl.load(p).to(tl.float32)
            b = tl.load(p + half).to(tl.float32)
            if NORM:
                s = 1.0 / tl.sqrt((tl.sum(a * a, 0) + tl.sum(b * b, 0)) / (2 * half) + eps)
                a = a * s * tl.load(w + j).to(tl.float32)
                b = b * s * tl.load(w + half + j).to(tl.float32)
            o = out + (row * heads + h) * 2 * half + j
            tl.store(o, a * c - b * sn)
            tl.store(o + half, b * c + a * sn)

    @triton.jit
    def _rotate_backward_kernel(
        raw, stride, g, out, out_stride, cos, sin, w, eps, heads: tl.constexpr, half: tl.constexpr, NORM: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        j = tl.arange(0, half)
        c = tl.load(cos + row * 2 * half + j).to(tl.float32)
        sn = tl.load(sin + row * 2 * half + j).to(tl.float32)
        for h in range(heads):
            gp = g + (row * heads + h) * 2 * half + j
            ga = tl.load(gp).to(tl.float32)
            gb = tl.load(gp + half).to(tl.float32)
            da = ga * c + gb * sn
            db = gb * c - ga * sn
            if NORM:
                p = raw + row * stride + h * 2 * half + j
                a = tl.load(p).to(tl.float32)
                b = tl.load(p + half).to(tl.float32)
                s2 = 1.0 / ((tl.sum(a * a, 0) + tl.sum(b * b, 0)) / (2 * half) + eps)
                s = tl.sqrt(s2)
                da *= tl.load(w + j).to(tl.float32)
                db *= tl.load(w + half + j).to(tl.float32)
                dot = (tl.sum(a * da, 0) + tl.sum(b * db, 0)) * s2 / (2 * half)
                da = s * (da - a * dot)
                db = s * (db - b * dot)
            o = out + row * out_stride + h * 2 * half + j
            tl.store(o, da)
            tl.store(o + half, db)


def _on_triton(t: Tensor) -> bool:
    return triton is not None and t.is_cuda


def rmsnorm_into(x: Tensor, w: Tensor, eps: float, y: Tensor) -> None:
    if _on_triton(x):
        d = x.shape[1]
        _rmsnorm_kernel[(len(x),)](x, w, y, y.stride(0), eps, d, min(1024, triton.next_power_of_2(d)), num_warps=4)
        return
    f = x.float()
    y.copy_(f * torch.rsqrt(f.square().mean(1, keepdim=True) + eps) * w.float())


def rmsnorm_backward(
    x: Tensor, w: Tensor, eps: float, g: Tensor, residual: Tensor, scale: Tensor | None = None
) -> Tensor:
    if _on_triton(x):
        d, out = x.shape[1], torch.empty_like(x)
        _rmsnorm_backward_kernel[(len(x),)](
            x, w, g, g.stride(0), g if scale is None else scale, residual, out, eps, d,
            min(1024, triton.next_power_of_2(d)), scale is not None, num_warps=4,
        )
        return out
    f, gw = x.float(), g.float() * w.float() * (1.0 if scale is None else scale)
    s2 = 1.0 / (f.square().mean(1, keepdim=True) + eps)
    return (residual.float() + s2.sqrt() * (gw - f * (s2 * (f * gw).mean(1, keepdim=True)))).to(x.dtype)


def swiglu_into(gu: Tensor, p: Tensor) -> None:
    h = gu.shape[1] // 2
    if _on_triton(gu):
        _swiglu_kernel[(len(gu), triton.cdiv(h, 2048))](gu, p, p.stride(0), h, 2048, num_warps=8)
        return
    p.copy_(F.silu(gu[:, :h].float()) * gu[:, h:].float())


def swiglu_backward_(gu: Tensor, gp: Tensor, scale: Tensor | None = None) -> tuple[Tensor, Tensor] | None:
    """Overwrite gp with the SwiGLU product, and gu with the gradients of its gate and up halves.

    With `scale` the incoming gradient is gp * scale, and the outgoing ones are also returned as `quantize_rows` would.
    """
    h = gu.shape[1] // 2
    if _on_triton(gu):
        out = None if scale is None else (torch.empty_like(gu, dtype=torch.float8_e4m3fn), torch.empty_like(scale))
        g8, s8 = out or (gp, gp)
        _swiglu_backward_kernel[(len(gu),)](
            gu, gp, gp.stride(0), gp if scale is None else scale, g8, s8, h, 2048, scale is not None, num_warps=8
        )
        return out
    gate, up, g = gu[:, :h].float(), gu[:, h:].float(), gp.float() * (1.0 if scale is None else scale)
    sig = torch.sigmoid(gate)
    act = gate * sig
    # In fp32 gate, up and g are views of the tensors written here, so compute everything first.
    product, dgate, dup = act * up, g * up * (sig + act * (1 - sig)), g * act
    gp.copy_(product)
    gu[:, :h].copy_(dgate)
    gu[:, h:].copy_(dup)
    return None if scale is None else quantize_rows(gu)


def quantize_rows(x: Tensor) -> tuple[Tensor, Tensor]:
    """FP8 (e4m3) x8 and an fp32 scale [rows, 1], x ~ x8 * scale. The largest value of a row becomes 448."""
    scale = torch.empty((len(x), 1), dtype=torch.float32, device=x.device)
    if _on_triton(x):
        out, d = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device), x.shape[1]
        _quantize_rows_kernel[(len(x),)](x, x.stride(0), out, scale, d, min(2048, triton.next_power_of_2(d)), num_warps=8)
        return out, scale
    torch.amax(x.float().abs(), 1, keepdim=True, out=scale)
    scale.div_(448.0).clamp_min_(1e-36)
    return (x.float() / scale).to(torch.float8_e4m3fn), scale


def _norm_scale(raw: Tensor, eps: float) -> Tensor:
    return 1.0 / (raw.square().mean(-1, keepdim=True) + eps)


def rotate(raw: Tensor, heads: int, cos: Tensor, sin: Tensor, w: Tensor | None, eps: float) -> Tensor:
    """[tokens, heads, dim]: the rows of `raw` split into heads, RMS-normalized when `w` is given, then rotated."""
    dim = raw.shape[1] // heads
    if _on_triton(raw):
        out = torch.empty((len(raw), heads, dim), dtype=raw.dtype, device=raw.device)
        _rotate_kernel[(len(raw),)](
            raw, raw.stride(0), out, cos, sin, cos if w is None else w, eps, heads, dim // 2, w is not None, num_warps=2
        )
        return out
    x = raw.view(len(raw), heads, dim).float()
    if w is not None:
        x = x * _norm_scale(x, eps).sqrt() * w.float()
    a, b = x.chunk(2, -1)
    c, s = (t[:, None, : dim // 2].float() for t in (cos, sin))
    return torch.cat((a * c - b * s, b * c + a * s), -1).to(raw.dtype)


def rotate_backward(
    raw: Tensor, g: Tensor, cos: Tensor, sin: Tensor, w: Tensor | None, eps: float, out: Tensor
) -> None:
    n, heads, dim = g.shape
    if _on_triton(raw):
        _rotate_backward_kernel[(n,)](
            raw, raw.stride(0), g, out, out.stride(0), cos, sin, cos if w is None else w, eps, heads, dim // 2,
            w is not None, num_warps=2,
        )
        return
    a, b = g.float().chunk(2, -1)
    c, s = (t[:, None, : dim // 2].float() for t in (cos, sin))
    d = torch.cat((a * c + b * s, b * c - a * s), -1)
    if w is not None:
        x = raw.reshape(n, heads, dim).float()
        s2 = _norm_scale(x, eps)
        d = d * w.float()
        d = s2.sqrt() * (d - x * (s2 * (x * d).mean(-1, keepdim=True)))
    out.copy_(d.reshape(n, heads * dim))


def _mm(a: Tensor, b: Tensor) -> Tensor:
    """a @ b in fp32, the dtype of the adapter gradients, without rounding the sums first on CUDA."""
    if a.dtype != torch.float32 and a.is_cuda:
        return torch.mm(a, b, torch.float32)
    return a.float() @ b.float()


class LinearGroup:
    """Adapted linears that read the same input, as one GEMM.

    `weight` is [sum(out), in + sum(rank) + bias]: the base weights, then each linear's scaled B in columns of its own.
    """

    def __init__(self, linears: Sequence[LoRALinear]) -> None:
        first = linears[0].base.weight
        self.linears = tuple(linears)
        self.width = linears[0].in_features
        self.outs = [m.out_features for m in linears]
        self.ranks = [m.rank for m in linears]
        self.has_bias = any(m.base.bias is not None for m in linears)
        self.rank = sum(self.ranks)
        columns = self.width + self.rank + int(self.has_bias)
        self.weight = torch.zeros((sum(self.outs), columns), dtype=first.dtype, device=first.device)
        self.slabs: list[Tensor] = []
        self.weight8: Tensor | None = None
        self.fp32_sums = False
        row, col = 0, self.width
        for m in linears:
            part = self.weight[row : row + m.out_features]
            part[:, : self.width].copy_(m.base.weight)
            m.base.weight = nn.Parameter(part[:, : self.width], requires_grad=False)
            if m.base.bias is not None:
                part[:, -1].copy_(m.base.bias)
            self.slabs.append(part[:, col : col + m.rank])
            row, col = row + m.out_features, col + m.rank

    def fp8_backward(self) -> None:
        """Compute the base matrix's part of the input gradient in FP8 from now on. The adapters' part stays exact."""
        base = self.weight[:, : self.width]
        self.scale8 = base.abs().max().float().clamp_min(1e-30) / 448.0
        self.weight8 = (base / self.scale8).to(torch.float8_e4m3fn)
        self.one = torch.ones(1, device=base.device)

    @property
    def params(self) -> list[nn.Parameter]:
        return [p for m in self.linears for p in (m.lora_a, m.lora_b)]

    def buffer(self, rows: int) -> Tensor:
        """An input of `rows` tokens with room for the adapters' columns. The caller fills the first `width`."""
        x = self.weight.new_empty((rows, self.weight.shape[1]))
        if self.has_bias:
            x[:, -1] = 1.0
        return x

    def a(self) -> Tensor:
        return torch.cat([m.lora_a.detach() for m in self.linears]).to(self.weight.dtype)

    def hidden(self, x: Tensor) -> Tensor:
        """The adapters' hidden columns that `forward` put into `x`, without keeping `x`."""
        return x[:, self.width : self.width + self.rank].clone()

    def forward(self, x: Tensor, onto: Tensor | None = None) -> Tensor:
        """x W^T, plus `onto` when given. Fills the adapter columns of `x`."""
        for m, slab in zip(self.linears, self.slabs):
            slab.copy_(m.lora_b.detach() * m.scaling)
        if self.fp32_sums:
            return self._forward_fp32(x, onto)
        x[:, self.width : self.width + self.rank] = x[:, : self.width] @ self.a().t()
        return x @ self.weight.t() if onto is None else torch.addmm(onto, x, self.weight.t())

    def _forward_fp32(self, x: Tensor, onto: Tensor | None) -> Tensor:
        """As `forward`, but nothing is rounded before the last sum. fp32 when `onto` is."""
        inputs = x[:, : self.width]
        h = inputs.float() @ torch.cat([m.lora_a.detach() for m in self.linears]).float().t()
        x[:, self.width : self.width + self.rank] = h
        y = _mm(inputs, self.weight[:, : self.width].t())
        row = col = 0
        for m in self.linears:
            y[:, row : row + m.out_features].addmm_(
                h[:, col : col + m.rank], m.lora_b.detach().float().t(), alpha=m.scaling
            )
            row, col = row + m.out_features, col + m.rank
        if self.has_bias:
            y.add_(self.weight[:, -1])
        if onto is not None:
            y.add_(onto)
        return y.to(x.dtype if onto is None else onto.dtype)

    def backward(
        self, g: Tensor, quantized: tuple[Tensor, Tensor] | None = None
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        """The gradient of the input, that of the adapters' hidden columns, and a factor for each row of the first.

        `quantized` is `quantize_rows(g)` when the caller has it already.
        """
        adapters = slice(self.width, self.width + self.rank)
        if self.weight8 is None:
            full = g @ self.weight
            gx, gh, scale = full[:, : self.width], full[:, adapters].clone(), None
            return gx.addmm_(gh, self.a()), gh, scale
        g8, scale = quantized or quantize_rows(g)
        gx = torch._scaled_mm(g8, self.weight8, scale_a=self.one, scale_b=self.one, out_dtype=g.dtype)
        gh = g @ self.weight[:, adapters]
        scale = scale * self.scale8
        return gx.addmm_((gh / scale).to(g.dtype), self.a()), gh, scale

    def param_grads(self, g: Tensor, gh: Tensor, x: Tensor, h: Tensor) -> list[Tensor]:
        """Gradients in the order of `params`, from those of output and hidden columns and the inputs of both."""
        grads_a = _mm(gh.t(), x).split(self.ranks)
        grads: list[Tensor] = []
        row = col = 0
        for m, ga in zip(self.linears, grads_a):
            out = g[:, row : row + m.out_features]
            grads += [ga.contiguous(), _mm(out.t(), h[:, col : col + m.rank]).mul_(m.scaling)]
            row, col = row + m.out_features, col + m.rank
        return grads


class _Qkv(torch.autograd.Function):
    """q, k and v, and the residual again, so that its two gradients meet in the kernel that writes their sum."""

    @staticmethod
    def forward(ctx, r: Tensor, layer: FusedLayer, cos: Tensor, sin: Tensor, *params: Tensor):
        group = layer.qkv
        x = group.buffer(len(r))
        rmsnorm_into(r, layer.norm1.weight, layer.eps, x[:, : group.width])
        raw = group.forward(x)
        nq, nk, _ = group.outs
        dim = layer.head_dim
        q = rotate(raw[:, :nq], nq // dim, cos, sin, layer.q_norm, layer.eps)
        k = rotate(raw[:, nq : nq + nk], nk // dim, cos, sin, layer.k_norm, layer.eps)
        v = raw[:, nq + nk :].reshape(len(r), -1, dim)
        ctx.save_for_backward(r, group.hidden(x), raw if layer.q_norm is not None else None, cos, sin)
        ctx.layer = layer
        return q, k, v, r.view_as(r)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gq: Tensor, gk: Tensor, gv: Tensor, gr: Tensor):
        r, h, raw, cos, sin = ctx.saved_tensors
        layer, group = ctx.layer, ctx.layer.qkv
        nq, nk, nv = group.outs
        g = gq.new_empty((len(r), nq + nk + nv))
        like = g if raw is None else raw
        rotate_backward(like[:, :nq], gq.contiguous(), cos, sin, layer.q_norm, layer.eps, g[:, :nq])
        rotate_backward(like[:, nq : nq + nk], gk.contiguous(), cos, sin, layer.k_norm, layer.eps, g[:, nq : nq + nk])
        g[:, nq + nk :] = gv.reshape(len(r), nv)
        gx, gh, scale = group.backward(g)
        x = torch.empty_like(r, dtype=g.dtype)
        rmsnorm_into(r, layer.norm1.weight, layer.eps, x)
        grads = group.param_grads(g, gh, x, h)
        return rmsnorm_backward(r, layer.norm1.weight, layer.eps, gx, gr, scale), None, None, None, *grads


class _Output(torch.autograd.Function):
    """residual + o_proj(attention)"""

    @staticmethod
    def forward(ctx, r: Tensor, a: Tensor, layer: FusedLayer, *params: Tensor) -> Tensor:
        group = layer.out
        x = group.buffer(len(a))
        x[:, : group.width] = a
        y = group.forward(x, onto=r)
        ctx.save_for_backward(a, group.hidden(x))
        ctx.layer = layer
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g: Tensor):
        a, h = ctx.saved_tensors
        group = ctx.layer.out
        g_half = g.to(a.dtype)
        gx, gh, scale = group.backward(g_half)
        grads = group.param_grads(g_half, gh, a, h)
        return g, gx.contiguous() if scale is None else gx.mul_(scale), None, *grads


class _Mlp(torch.autograd.Function):
    """x + down(silu(gate(norm(x))) * up(norm(x)))"""

    @staticmethod
    def forward(ctx, r: Tensor, layer: FusedLayer, *params: Tensor) -> Tensor:
        inner, down = layer.gate_up, layer.down
        x = inner.buffer(len(r))
        rmsnorm_into(r, layer.norm2.weight, layer.eps, x[:, : inner.width])
        gu = inner.forward(x)
        p = down.buffer(len(r))
        swiglu_into(gu, p[:, : down.width])
        y = down.forward(p, onto=r)
        ctx.save_for_backward(r, inner.hidden(x), gu, down.hidden(p))
        ctx.layer = layer
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g: Tensor):
        r, h_inner, gu, h_down = ctx.saved_tensors
        layer, inner, down = ctx.layer, ctx.layer.gate_up, ctx.layer.down
        if getattr(ctx, "spent", False):
            raise RuntimeError("a fused decoder layer frees its activations in backward and cannot run it twice")
        ctx.spent = True
        g_half = g.to(gu.dtype)
        gp, gh, scale = down.backward(g_half)
        quantized = swiglu_backward_(gu, gp, scale)
        down_grads = down.param_grads(g_half, gh, gp, h_down)
        gx, gh, scale = inner.backward(gu, quantized)
        x = torch.empty_like(r, dtype=gu.dtype)
        rmsnorm_into(r, layer.norm2.weight, layer.eps, x)
        grads = inner.param_grads(gu, gh, x, h_inner)
        return rmsnorm_backward(r, layer.norm2.weight, layer.eps, gx, g, scale), None, *grads, *down_grads


class FusedLayer:
    """The forward that replaces a decoder layer's own."""

    def __init__(self, layer: nn.Module) -> None:
        attn, mlp = layer.self_attn, layer.mlp
        self.layer, self.attn = layer, attn
        self.head_dim = int(attn.head_dim)
        self.norm1, self.norm2 = layer.input_layernorm, layer.post_attention_layernorm
        self.eps = float(self.norm1.variance_epsilon)
        self.q_norm = attn.q_norm.weight if hasattr(attn, "q_norm") else None
        self.k_norm = attn.k_norm.weight if hasattr(attn, "k_norm") else None
        self.qkv = LinearGroup([attn.q_proj, attn.k_proj, attn.v_proj])
        self.out = LinearGroup([attn.o_proj])
        self.gate_up = LinearGroup([mlp.gate_proj, mlp.up_proj])
        self.down = LinearGroup([mlp.down_proj])
        self.last = False

    def __call__(self, hidden_states: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        # transformers checkpoints a layer in the forward of its class, which this one replaces.
        layer = self.layer
        if layer.gradient_checkpointing and layer.training and torch.is_grad_enabled():
            return layer._gradient_checkpointing_func(partial(self.run, **kwargs), hidden_states, *args)
        return self.run(hidden_states, *args, **kwargs)

    def run(
        self,
        hidden_states: Tensor,
        attention_mask: Any = None,
        position_ids: Tensor | None = None,
        cache: Any = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[Tensor, Tensor] | None = None,
        **kwargs: Any,
    ) -> Tensor:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        if cache is not None or kwargs.pop("past_key_values", None) is not None:
            raise ValueError("Fused decoder layers train and score. They take no KV cache")
        batch, length, width = hidden_states.shape
        r = hidden_states.reshape(-1, width)
        cos, sin = (t.expand(batch, -1, -1).reshape(-1, self.head_dim) for t in position_embeddings)
        q, k, v, r = _Qkv.apply(r, self, cos, sin, *self.qkv.params)
        rows = kwargs.get("myron_varlen_rows", attention_mask)
        tail = getattr(rows, "tail", None) if self.last else None
        if tail is not None:  # Nobody reads the other tokens after this layer, except as keys and values.
            q, r = q.index_select(0, tail[0]), r.index_select(0, tail[0])
            kwargs["myron_varlen_tail"], length = True, len(r)
        q, k, v = (t.view(batch, -1, t.shape[1], self.head_dim).transpose(1, 2) for t in (q, k, v))
        attend = ALL_ATTENTION_FUNCTIONS[self.attn.config._attn_implementation]
        a, _ = attend(self.attn, q, k, v, attention_mask, dropout=0.0, scaling=self.attn.scaling,
                      sliding_window=getattr(self.attn, "sliding_window", None), **kwargs)
        y = _Output.apply(r, a.reshape(len(r), -1), self, *self.out.params)
        return _Mlp.apply(y, self, *self.gate_up.params, *self.down.params).view(batch, length, width)


def why_not_fused(layer: nn.Module) -> str:
    """Empty when `fuse_decoder_layers` can fuse this layer."""
    if type(layer).__name__ not in FUSED_LAYERS or not type(layer).__module__.startswith("transformers.models."):
        return f"{type(layer).__name__} is not one of {sorted(FUSED_LAYERS)}"
    attn, mlp = layer.self_attn, layer.mlp
    if getattr(attn, "attention_dropout", 0.0):
        return "attention dropout"
    if type(mlp.act_fn).__name__ not in ("SiLU", "SiLUActivation", "Silu"):
        return f"activation {type(mlp.act_fn).__name__}"
    linears = {n: m for part in (attn, mlp) for n, m in part.named_children() if n.endswith("_proj")}
    if sorted(linears) != ["down_proj", "gate_proj", "k_proj", "o_proj", "q_proj", "up_proj", "v_proj"]:
        return f"projections {sorted(linears)}"
    dtypes = set()
    for name, m in linears.items():
        if not isinstance(m, LoRALinear):
            return f"{name} has no adapter"
        if m.use_dora or not isinstance(m.drop, nn.Identity) or not m.adapter_enabled:
            return f"{name} uses DoRA, adapter dropout or a disabled adapter"
        if type(m.base) is not nn.Linear or m.base.weight.dtype not in (torch.bfloat16, torch.float32):
            return f"{name} has a {type(m.base).__name__} base in {m.base.weight.dtype}"
        dtypes.add(m.base.weight.dtype)
    if len(dtypes) != 1:
        return "mixed weight dtypes"
    return ""


def fp8_backward_supported(trunk: nn.Module) -> bool:
    """FP8 needs bf16 weights on a card with FP8 tensor cores (compute capability 8.9 or later) and Triton."""
    p = next(trunk.parameters())
    if triton is None or not p.is_cuda or p.dtype != torch.bfloat16:
        return False
    return torch.cuda.get_device_capability(p.device) >= (8, 9)


def unfuse_decoder_layers(trunk: nn.Module) -> None:
    """Give the layers their own forward back. The memory of the joint matrices is free when nothing else holds them."""
    hook = trunk.__dict__.pop("_myron_fp32_embeddings", None)
    if hook is not None:
        hook.remove()
    for layer in trunk.layers:
        if layer.__dict__.pop("_myron_fused", None) is not None:
            del layer.forward


def fuse_decoder_layers(trunk: nn.Module, fp8_backward: bool = False, fp32_sums: bool = False) -> int:
    """Fuse every decoder layer of `trunk` that can be. Returns how many were. Call it after the model is on its device.

    With `fp8_backward` the frozen matrices carry gradients back in FP8, from a copy at half their size. The forward
    pass, and so the loss, stays exact, and so do the adapters' own products.

    With `fp32_sums` the embeddings leave in fp32 and every layer adds to them in fp32, so the trunk returns fp32 states,
    and the adapters' products join the base's before anything is rounded. The base matrices and what they multiply stay
    bf16. This needs every layer fused.
    """
    if fp32_sums and (reasons := {why for layer in trunk.layers if (why := why_not_fused(layer))}):
        raise ValueError(f"fp32 sums need every layer fused: {sorted(reasons)}")
    if fp8_backward and not fp8_backward_supported(trunk):
        raise ValueError("FP8 backward needs bf16 weights on a CUDA card with FP8 tensor cores, and triton")
    count = 0
    with torch.no_grad():
        for layer in trunk.layers:
            if "_myron_fused" in layer.__dict__ or why_not_fused(layer):
                continue
            layer._myron_fused = layer.forward = fused = FusedLayer(layer)
            for group in (fused.qkv, fused.out, fused.gate_up, fused.down):
                group.fp32_sums = fp32_sums
                if fp8_backward:
                    group.fp8_backward()
            fused.last = layer is trunk.layers[-1]
            count += 1
    if fp32_sums:
        trunk._myron_fp32_embeddings = trunk.get_input_embeddings().register_forward_hook(lambda _m, _i, out: out.float())
    return count
