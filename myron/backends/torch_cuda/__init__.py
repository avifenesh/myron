"""PyTorch / CUDA execution backend."""

from myron.backends.torch_cuda.dist import DistContext
from myron.backends.torch_cuda.rollout_sync import (
    AdapterDeltaPayload,
    AdapterDeltaSyncManager,
    InProcessRolloutTransport,
    SglangWeightSyncTransport,
    SyncReceipt,
    VllmRuntimeLoraTransport,
)
from myron.backends.torch_cuda.runner import CudaEngineRunner
from myron.backends.torch_cuda.samplers import LengthMatchedGroupSampler, PaddingReport

__all__ = [
    "AdapterDeltaPayload",
    "AdapterDeltaSyncManager",
    "CudaEngineRunner",
    "DistContext",
    "InProcessRolloutTransport",
    "LengthMatchedGroupSampler",
    "PaddingReport",
    "SglangWeightSyncTransport",
    "SyncReceipt",
    "VllmRuntimeLoraTransport",
]
