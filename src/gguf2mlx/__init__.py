"""
GGUF to MLX Converter — Convert GGUF models to MLX safetensors format
for optimized inference on Apple Silicon devices.
"""

__version__ = "2.3.0.dev0"

from .adapters import (
    DEFAULT_REGISTRY,
    HybridAttentionContract,
    ModelAdapter,
    MoEContract,
    PreservePolicy,
    get_adapter,
    register_adapter,
)
from .gguf2mlx import (
    build_config,
    convert,
    detect_architecture,
    extract_tokenizer,
    main,
    package_mlx_directory,
    verify_mlx_bundle,
)

__all__ = [
    "DEFAULT_REGISTRY",
    "HybridAttentionContract",
    "MoEContract",
    "ModelAdapter",
    "PreservePolicy",
    "build_config",
    "convert",
    "detect_architecture",
    "extract_tokenizer",
    "get_adapter",
    "main",
    "package_mlx_directory",
    "register_adapter",
    "verify_mlx_bundle",
]
