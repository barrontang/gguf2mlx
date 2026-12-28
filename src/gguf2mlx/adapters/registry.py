"""Registry mapping GGUF architecture IDs to :class:`ModelAdapter` instances.

All capability sets (convertible architectures, strict adapters, MoE layouts,
direct-quant, preserve-quant, rotary-interleave, and RoPE scaling) are derived
directly from the registered adapters so adding a new model family requires
updating only one place.
"""

from __future__ import annotations

from collections.abc import Iterator

from .base import ModelAdapter


class AdapterRegistry:
    """Central lookup table for GGUF-to-MLX architecture adapters."""

    def __init__(self) -> None:
        self._by_arch: dict[str, ModelAdapter] = {}
        self._adapters: list[ModelAdapter] = []

    def register(self, adapter: ModelAdapter, *, replace: bool = False) -> ModelAdapter:
        """Register *adapter* for all of its declared ``arch_ids``."""
        if not adapter.arch_ids:
            raise ValueError(f"Adapter {adapter.name!r} must declare at least one arch_id")
        if not replace:
            duplicates = [aid for aid in adapter.arch_ids if aid in self._by_arch]
            if duplicates:
                raise ValueError(
                    f"Architecture ID(s) already registered: {', '.join(duplicates)}"
                )
        for aid in adapter.arch_ids:
            self._by_arch[aid] = adapter
        if adapter not in self._adapters:
            self._adapters.append(adapter)
        return adapter

    def unregister(self, *arch_ids: str) -> None:
        """Remove *arch_ids* from the registry (mainly for testing)."""
        for aid in arch_ids:
            self._by_arch.pop(aid, None)
        active = set(self._by_arch.values())
        self._adapters = [a for a in self._adapters if a in active]

    def get(self, arch: str) -> ModelAdapter | None:
        """Return the registered adapter for *arch*, or ``None``."""
        return self._by_arch.get(arch)

    def require(self, arch: str) -> ModelAdapter:
        """Return the registered adapter for *arch*, raising ``ValueError`` if missing."""
        adapter = self._by_arch.get(arch)
        if adapter is None:
            raise ValueError(f"No conversion adapter registered for architecture: {arch!r}")
        return adapter

    def __contains__(self, arch: str) -> bool:
        return arch in self._by_arch

    def __iter__(self) -> Iterator[ModelAdapter]:
        return iter(self._adapters)

    @property
    def convertible_arches(self) -> set[str]:
        return set(self._by_arch.keys())

    @property
    def strict_arches(self) -> set[str]:
        return {
            aid for aid, adapter in self._by_arch.items() if adapter.strict_tensors
        }

    @property
    def moe_arches(self) -> set[str]:
        return {
            aid for aid, adapter in self._by_arch.items() if adapter.is_moe_arch()
        }

    @property
    def direct_quant_arches(self) -> set[str]:
        return {
            aid
            for aid, adapter in self._by_arch.items()
            if adapter.direct_quant_supported
        }

    @property
    def preserve_arches(self) -> frozenset[str]:
        return frozenset(
            aid for aid, adapter in self._by_arch.items() if adapter.preserve.supported
        )

    @property
    def llama_attention_arches(self) -> set[str]:
        return {
            aid
            for aid, adapter in self._by_arch.items()
            if adapter.preserve.rotary_interleave_qk
        }

    @property
    def rope_scaling_arches(self) -> set[str]:
        return {
            aid
            for aid, adapter in self._by_arch.items()
            if adapter.rope_scaling_supported
        }

    @property
    def hf_model_types(self) -> dict[str, str]:
        return {
            aid: adapter.hf_model_type(aid)
            for aid, adapter in self._by_arch.items()
        }
