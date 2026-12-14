"""Apple Silicon MLX / Metal execution backend."""

from kiln.backends.mlx_metal.runner import MlxEngineRunner, mlx_available

__all__ = ["MlxEngineRunner", "mlx_available"]
