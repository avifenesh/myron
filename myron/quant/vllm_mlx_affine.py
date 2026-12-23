"""MLX affine 4-bit weights in vLLM, computed with MLX's exact dequantization.

MLX stores a 4-bit affine matrix as packed codes (uint32, eight codes per word, low nibble first along
the input dim) plus a BF16 scale and bias per group of 64 inputs, and dequantizes as
w = bf16(bf16(s * q) + b) (checked against mx.dequantize on CPU: 0 mismatches). No vLLM kernel takes a
float bias per group in BF16 (Marlin's float zero points are FP16-only), so this method keeps the codes
in memory and dequantizes each matrix into a scratch BF16 tensor right before its GEMM (Triton, about
0.2 ms for the largest Glimmer matrix), then runs the same cuBLAS GEMM vLLM runs for BF16 weights. The
teacher therefore matches a BF16 dequant export bit for bit while holding about 4.5 bits per weight.
Prefill-sized batches hide the dequant cost; decode-sized batches would pay it in full.

Linear layers, the LM head (chunked over the vocabulary) and the token embedding (rows gathered, then
dequantized) are covered; Glimmer's vLLM model builds its embedding without a quant config, so
register() wraps that class to pass ours. Import and call register() before vllm.LLM(...) in the
process that builds the model (VLLM_ENABLE_V1_MULTIPROCESSING=0, as the Tether trainer runs).
"""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

GROUP = 64
PACK = 8  # 4-bit codes per int32


@triton.jit
def _dequant_kernel(w_ptr, s_ptr, b_ptr, o_ptr, N, K, KP, KG,
                    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask = (rn[:, None] < N) & (rk[None, :] < K)
    rn64 = rn.to(tl.int64)
    word = tl.load(w_ptr + rn64[:, None] * KP + (rk // 8)[None, :], mask=mask, other=0)
    q = ((word >> ((rk % 8) * 4)[None, :]) & 15).to(tl.float32)
    s = tl.load(s_ptr + rn64[:, None] * KG + (rk // 64)[None, :], mask=mask, other=0).to(tl.float32)
    b = tl.load(b_ptr + rn64[:, None] * KG + (rk // 64)[None, :], mask=mask, other=0).to(tl.float32)
    # MLX rounds s*q to BF16 before adding b. Triton folds a bf16 round trip away, so round by hand (RNE).
    u = (s * q).to(tl.uint32, bitcast=True)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    t = u.to(tl.float32, bitcast=True)
    w = (t + b).to(o_ptr.dtype.element_ty)
    tl.store(o_ptr + rn64[:, None] * K + rk[None, :], w, mask=mask)


@triton.jit
def _affine_matmul_kernel(x_ptr, w_ptr, s_ptr, b_ptr, o_ptr, M, N, K, KP, KG, sxm, som,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """out[M, N] = x[M, K] @ W[N, K]^T with W dequantized in registers, exactly as _dequant_kernel does
    (bf16(bf16(s*q) + b)), so the weights match the BF16 export bit for bit; fp32 accumulation."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rn64 = rn.to(tl.int64)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        xm = (rm[:, None] < M) & (rk[None, :] < K)
        x = tl.load(x_ptr + rm[:, None].to(tl.int64) * sxm + rk[None, :], mask=xm, other=0.0)
        wm = (rn[:, None] < N) & (rk[None, :] < K)
        word = tl.load(w_ptr + rn64[:, None] * KP + (rk // 8)[None, :], mask=wm, other=0)
        qv = ((word >> ((rk % 8) * 4)[None, :]) & 15).to(tl.float32)
        s = tl.load(s_ptr + rn64[:, None] * KG + (rk // 64)[None, :], mask=wm, other=0).to(tl.float32)
        b = tl.load(b_ptr + rn64[:, None] * KG + (rk // 64)[None, :], mask=wm, other=0).to(tl.float32)
        u = (s * qv).to(tl.uint32, bitcast=True)
        u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
        w = (u.to(tl.float32, bitcast=True) + b).to(tl.bfloat16)
        acc += tl.dot(x.to(tl.bfloat16), tl.trans(w))
    om = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(o_ptr + rm[:, None].to(tl.int64) * som + rn[None, :], acc.to(o_ptr.dtype.element_ty), mask=om)


# Rows up to this many take the fused kernel (decode steps); bigger batches dequantize once and use cuBLAS.
# RTX 5090, N=39936 K=6656: fused 0.43 / 0.61 ms at 64 / 128 rows vs dequant+GEMM 0.89 / 0.95; even at 256.
FUSED_MAX_ROWS = int(os.environ.get("MYRON_MLX_AFFINE_FUSED_ROWS", "160"))


def affine_matmul(x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor) -> torch.Tensor:
    """x [..., K] @ W^T for an MLX affine 4-bit W, without materializing W (decode-sized x)."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    m, k = x2.shape
    n, kp = qweight.shape
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    # Tiles from a sweep on an RTX 5090 (Glimmer shapes).
    if m <= 16:
        bm, bn, nw = 16, 64, 4
    elif m <= 64:
        bm, bn, nw = 64, 64, 4
    else:
        bm, bn, nw = 128, 128, 8
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    _affine_matmul_kernel[grid](x2, qweight, scales, biases, out, m, n, k, kp, scales.shape[1], x2.stride(0),
                                out.stride(0), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=64, num_warps=nw, num_stages=2)
    return out.reshape(*shape[:-1], n)


def dequantize(qweight: torch.Tensor, scales: torch.Tensor, biases: torch.Tensor,
               out: torch.Tensor | None = None) -> torch.Tensor:
    """BF16 [N, K] from packed int32 [N, K/8] codes and [N, K/64] scales and biases, as mx.dequantize."""
    n, kp = qweight.shape
    k = kp * PACK
    if out is None:
        out = torch.empty((n, k), dtype=scales.dtype, device=qweight.device)
    grid = (triton.cdiv(n, 32), triton.cdiv(k, 256))
    _dequant_kernel[grid](qweight, scales, biases, out, n, k, kp, scales.shape[1], BLOCK_N=32, BLOCK_K=256)
    return out


def dequantize_module(layer: torch.nn.Module) -> torch.Tensor:
    """The full BF16 weight of a layer this method quantized (embedding, LM head or linear)."""
    return dequantize(layer.weight, layer.scales, layer.biases)


@torch.no_grad()
def to_bf16_module(layer: torch.nn.Module) -> torch.Tensor:
    """Switch an embedding or LM head of this method to its exact BF16 dequant (unquantized method) and return
    the weight. A capture that needs the BF16 table anyway then shares it with the model instead of a second
    copy: +1.9 GB per table instead of +2.7 GB."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    if not isinstance(getattr(layer, "quant_method", None), MlxAffineEmbeddingMethod):
        return layer.weight.detach()
    w = dequantize_module(layer)
    del layer.weight, layer.scales, layer.biases
    layer.weight = torch.nn.Parameter(w, requires_grad=False)
    layer.quant_method = UnquantizedEmbeddingMethod()
    torch.cuda.empty_cache()
    return layer.weight.detach()


def is_mlx_affine(layer: torch.nn.Module) -> bool:
    return isinstance(getattr(layer, "quant_method", None), (MlxAffineLinearMethod, MlxAffineEmbeddingMethod))


def _make_params(layer, rows: int, cols: int, params_dtype, extra: dict[str, Any]):
    from vllm.model_executor.utils import set_weight_attrs

    if cols % GROUP:
        raise ValueError(f"mlx_affine: input dim {cols} is not a multiple of {GROUP}")
    weight = torch.nn.Parameter(torch.empty(rows, cols // PACK, dtype=torch.int32), requires_grad=False)
    set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0, "packed_dim": 1, "pack_factor": PACK})
    layer.register_parameter("weight", weight)
    set_weight_attrs(weight, extra)
    for name in ("scales", "biases"):
        p = torch.nn.Parameter(torch.empty(rows, cols // GROUP, dtype=params_dtype), requires_grad=False)
        set_weight_attrs(p, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter(name, p)
        set_weight_attrs(p, extra)


def _linear_method_base():
    from vllm.model_executor.layers.linear import LinearMethodBase
    return LinearMethodBase


def _embedding_method_base():
    from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
    return QuantizeMethodBase


class MlxAffineLinearMethod(_linear_method_base()):
    def create_weights(self, layer, input_size_per_partition, output_partition_sizes, input_size,
                       output_size, params_dtype, **extra_weight_attrs):
        _make_params(layer, sum(output_partition_sizes), input_size_per_partition, params_dtype, extra_weight_attrs)

    def apply(self, layer, x, bias=None):
        if x.numel() // x.shape[-1] <= FUSED_MAX_ROWS:
            out = affine_matmul(x, layer.weight, layer.scales, layer.biases)
            return out if bias is None else out + bias
        w = dequantize(layer.weight, layer.scales, layer.biases)
        return F.linear(x, w, bias)


class MlxAffineEmbeddingMethod(_embedding_method_base()):
    """Token embedding (row gather, then dequant) and LM head (dequant in vocabulary chunks)."""

    head_chunk = int(os.environ.get("MYRON_MLX_AFFINE_HEAD_CHUNK", "50512"))

    def create_weights(self, layer, input_size_per_partition, output_partition_sizes, input_size,
                       output_size, params_dtype, **extra_weight_attrs):
        _make_params(layer, sum(output_partition_sizes), input_size_per_partition, params_dtype, extra_weight_attrs)

    def apply(self, layer, x, bias=None):
        rows = layer.weight.shape[0]
        chunk = self.head_chunk if self.head_chunk > 0 else rows
        if chunk >= rows:
            return F.linear(x, dequantize(layer.weight, layer.scales, layer.biases), bias)
        out = torch.empty((*x.shape[:-1], rows), dtype=x.dtype, device=x.device)
        for s in range(0, rows, chunk):
            e = min(rows, s + chunk)
            w = dequantize(layer.weight[s:e], layer.scales[s:e], layer.biases[s:e])
            out[..., s:e] = F.linear(x, w, None if bias is None else bias[s:e])
        return out

    def embedding(self, layer, input_):
        flat = input_.reshape(-1)
        rows = dequantize(layer.weight[flat], layer.scales[flat], layer.biases[flat])
        return rows.view(*input_.shape, rows.shape[-1])


def _config_cls():
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    class MlxAffineConfig(QuantizationConfig):
        def __init__(self, bits: int = 4, group_size: int = GROUP):
            super().__init__()
            if bits != 4 or group_size != GROUP:
                raise ValueError(f"mlx_affine handles 4-bit group-{GROUP} weights, got {bits}/{group_size}")
            self.bits, self.group_size = bits, group_size

        def get_name(self):
            return "mlx_affine"

        def get_supported_act_dtypes(self):
            return [torch.bfloat16]

        @classmethod
        def get_min_capability(cls):
            return 80

        @staticmethod
        def get_config_filenames():
            return []

        @classmethod
        def from_config(cls, config):
            return cls(int(config.get("bits", 4)), int(config.get("group_size", GROUP)))

        def get_quant_method(self, layer, prefix):
            from vllm.model_executor.layers.linear import LinearBase
            from vllm.model_executor.layers.vocab_parallel_embedding import (
                VocabParallelEmbedding,
            )

            if "vision" in prefix:
                return None
            if isinstance(layer, LinearBase):
                return MlxAffineLinearMethod()
            if isinstance(layer, VocabParallelEmbedding):
                return MlxAffineEmbeddingMethod()
            return None

    return MlxAffineConfig


_REGISTERED = False


def register() -> None:
    """Register quant_method "mlx_affine" and give Glimmer's token embedding the model's quant config."""
    global _REGISTERED
    if _REGISTERED:
        return
    from vllm.model_executor.layers.quantization import register_quantization_config

    cls = register_quantization_config("mlx_affine")(_config_cls())

    import vllm.model_executor.models.muse_glimmer as mg

    base = mg.VocabParallelEmbedding

    class _QuantEmbedding(base):
        def __init__(self, *args, **kwargs):
            if kwargs.get("quant_config") is None:
                from vllm.config import get_current_vllm_config
                qc = get_current_vllm_config().quant_config
                if isinstance(qc, cls):
                    kwargs["quant_config"] = qc
                    kwargs.setdefault("prefix", "model.embed_tokens")
            super().__init__(*args, **kwargs)

    mg.VocabParallelEmbedding = _QuantEmbedding
    _REGISTERED = True
