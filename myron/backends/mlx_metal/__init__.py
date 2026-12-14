"""Apple Silicon MLX / Metal execution backend."""

from myron.backends.mlx_metal.omlx_bridge import (
    compute_unassisted_block_acceptance_numpy,
    export_omlx_drafter_bundle,
    guard_float_activation_dtype,
)
from myron.backends.mlx_metal.runner import MlxEngineRunner, mlx_available

__all__ = [
    "MlxEngineRunner",
    "compute_unassisted_block_acceptance_numpy",
    "export_omlx_drafter_bundle",
    "guard_float_activation_dtype",
    "mlx_available",
]
