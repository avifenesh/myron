"""Fused tiled giant-vocabulary PyTorch/CUDA loss and shortlist kernels."""

from myron.backends.torch_cuda.kernels.chunked_head import chunked_linear_cross_entropy
from myron.backends.torch_cuda.kernels.shortlist_kl import (
    ShortlistKLOutput,
    fused_shortlist_topk_kl,
)

__all__ = ["ShortlistKLOutput", "chunked_linear_cross_entropy", "fused_shortlist_topk_kl"]
