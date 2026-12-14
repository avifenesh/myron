"""Fused tiled giant-vocabulary PyTorch/CUDA loss, shortlist, and cross-tokenizer ULD kernels."""

from myron.backends.torch_cuda.kernels.chunked_head import chunked_linear_cross_entropy
from myron.backends.torch_cuda.kernels.shortlist_kl import (
    ShortlistKLOutput,
    fused_shortlist_topk_kl,
)
from myron.backends.torch_cuda.kernels.uld_loss import (
    AlignedSpan,
    ULDLossOutput,
    align_token_byte_spans,
    build_vocab_overlap_table,
    hybrid_cross_tokenizer_uld_loss,
)

__all__ = [
    "AlignedSpan",
    "ShortlistKLOutput",
    "ULDLossOutput",
    "align_token_byte_spans",
    "build_vocab_overlap_table",
    "chunked_linear_cross_entropy",
    "fused_shortlist_topk_kl",
    "hybrid_cross_tokenizer_uld_loss",
]
