"""Built-in GGUF-to-MLX architecture adapter registry.

Every supported model family lives in its own module under
``gguf2mlx.adapters`` and registers a :class:`ModelAdapter` instance in
:data:`DEFAULT_REGISTRY`.
"""

from __future__ import annotations

from .base import (
    ExpertStack,
    HybridAttentionContract,
    ModelAdapter,
    MoEContract,
    PreservePolicy,
    TransformState,
)
from .cohere2 import Cohere2Adapter
from .gemma import Gemma1Adapter, Gemma4Adapter, Gemma23Adapter
from .gpt_oss import GptOssAdapter
from .granite import GraniteAdapter
from .lfm2 import LFM2Adapter
from .llama import LlamaAdapter, MistralAdapter, MixtralAdapter, StableLMAdapter
from .mla import DeepSeekAdapter, GLM4MoEAdapter, GLMDSAAdapter
from .olmo2 import OLMo2Adapter
from .phi import PhiAdapter
from .qwen import (
    Qwen2Adapter,
    Qwen2MoEAdapter,
    Qwen3Adapter,
    Qwen3MoEAdapter,
    Qwen35Adapter,
    Qwen35MoEAdapter,
    QwenVLTextAdapter,
)
from .registry import AdapterRegistry
from .smollm3 import SmolLM3Adapter


def build_default_registry() -> AdapterRegistry:
    """Create and populate the default registry of built-in model adapters."""
    registry = AdapterRegistry()
    for adapter in (
        LlamaAdapter(),
        MistralAdapter(),
        MixtralAdapter(),
        StableLMAdapter(),
        Qwen2Adapter(),
        Qwen3Adapter(),
        Qwen35Adapter(),
        Qwen35MoEAdapter(),
        Qwen2MoEAdapter(),
        Qwen3MoEAdapter(),
        QwenVLTextAdapter(),
        Gemma1Adapter(),
        Gemma23Adapter(),
        Gemma4Adapter(),
        PhiAdapter(),
        OLMo2Adapter(),
        GraniteAdapter(),
        SmolLM3Adapter(),
        Cohere2Adapter(),
        LFM2Adapter(),
        GptOssAdapter(),
        DeepSeekAdapter(),
        GLM4MoEAdapter(),
        GLMDSAAdapter(),
    ):
        registry.register(adapter)
    return registry


DEFAULT_REGISTRY = build_default_registry()


def get_adapter(arch: str) -> ModelAdapter | None:
    """Look up a registered adapter for *arch* in :data:`DEFAULT_REGISTRY`."""
    return DEFAULT_REGISTRY.get(arch)


def register_adapter(adapter: ModelAdapter, *, replace: bool = False) -> ModelAdapter:
    """Register a custom :class:`ModelAdapter` into :data:`DEFAULT_REGISTRY`."""
    return DEFAULT_REGISTRY.register(adapter, replace=replace)


__all__ = [
    "DEFAULT_REGISTRY",
    "AdapterRegistry",
    "Cohere2Adapter",
    "DeepSeekAdapter",
    "ExpertStack",
    "GLM4MoEAdapter",
    "GLMDSAAdapter",
    "Gemma1Adapter",
    "Gemma4Adapter",
    "Gemma23Adapter",
    "GptOssAdapter",
    "GraniteAdapter",
    "HybridAttentionContract",
    "LFM2Adapter",
    "LlamaAdapter",
    "MistralAdapter",
    "MixtralAdapter",
    "MoEContract",
    "ModelAdapter",
    "OLMo2Adapter",
    "PhiAdapter",
    "PreservePolicy",
    "Qwen2Adapter",
    "Qwen2MoEAdapter",
    "Qwen3Adapter",
    "Qwen3MoEAdapter",
    "Qwen35Adapter",
    "Qwen35MoEAdapter",
    "QwenVLTextAdapter",
    "SmolLM3Adapter",
    "StableLMAdapter",
    "TransformState",
    "build_default_registry",
    "get_adapter",
    "register_adapter",
]
