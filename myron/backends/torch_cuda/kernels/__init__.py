"""Fused tiled giant-vocabulary PyTorch/CUDA loss, shortlist, ULD, and INT32-safe RNN-T kernels."""

from myron.backends.torch_cuda.kernels.chunked_head import (
    chunked_frozen_head_logprobs,
    chunked_linear_cross_entropy,
    chunked_token_logprobs,
)
from myron.backends.torch_cuda.kernels.rnnt_loss import (
    closed_form_nonspeech_blank_loss,
    int32_safe_rnnt_loss,
)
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
    "chunked_frozen_head_logprobs",
    "chunked_linear_cross_entropy",
    "chunked_token_logprobs",
    "closed_form_nonspeech_blank_loss",
    "fused_shortlist_topk_kl",
    "hybrid_cross_tokenizer_uld_loss",
    "int32_safe_rnnt_loss",
]
