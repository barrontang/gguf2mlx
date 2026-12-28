"""Core contracts and base class for architecture conversion adapters.

An adapter owns everything specific to a model family:

* which GGUF architecture IDs it handles and what HF ``model_type`` they emit;
* declarative contracts for MoE routing/experts (:class:`MoEContract`),
  hybrid attention / SSM layers (:class:`HybridAttentionContract`), and
  block-level quantization preservation (:class:`PreservePolicy`);
* metadata/config overrides, variant validation, tensor name mapping,
  export-transform restoration, and multi-tensor emit planning.

New MoE or hybrid-attention architectures can be added as self-contained
subclasses of :class:`ModelAdapter` and registered in
:data:`gguf2mlx.adapters.DEFAULT_REGISTRY` without modifying the core
conversion loop.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
from gguf import GGUFReader


@dataclass(frozen=True)
class MoEContract:
    """Declarative specification of an architecture's Mixture-of-Experts layout."""

    router_source: str = "ffn_gate_inp.weight"
    router_target: str = "mlp.gate.weight"
    experts_target_prefix: str = "mlp.switch_mlp"
    shared_expert_prefix: str | None = None
    shared_expert_gate: str | None = None
    stacked_experts: bool = True
    supports_per_expert_stacking: bool = False
    split_stacked_to_per_expert: bool = False
    metadata_namespace: str | None = None
    optional: bool = False


@dataclass(frozen=True)
class HybridAttentionContract:
    """Declarative specification of hybrid-attention / SSM / sliding-window layers."""

    attention_types: tuple[str, ...] = ()
    float_only_patterns: tuple[str, ...] = ()


@dataclass(frozen=True)
class PreservePolicy:
    """Whether and how ``--quant-source preserve`` applies to an architecture."""

    supported: bool = False
    rotary_interleave_qk: bool = False


class ExpertStack:
    """Reassemble a legacy per-expert export into the stacked MoE weights MLX needs.

    Before llama.cpp's MoE refactor, an 8-expert Mixtral block was written as 24
    separate tensors -- ``blk.0.ffn_gate.3.weight`` and friends. MLX's ``SwitchGLU``
    takes one ``[n_experts, out, in]`` tensor per projection, so the per-expert
    form has to be stacked.

    Stacking is only safe in expert order and only once every expert is present:
    a stack assembled from ``{0, 2, 5, 7}`` still has shape ``[4, out, in]`` and
    still loads, but expert *k* now returns expert *k* of the subset, which is a
    silently wrong model. So :meth:`add` returns the stacked array only when the
    count matches the metadata, and :meth:`leftovers` refuses a run that ended
    with an incomplete group.
    """

    def __init__(self, expert_count: int) -> None:
        if expert_count <= 0:
            raise ValueError("Expert stacking requires a positive expert count")
        self.expert_count = expert_count
        self._pending: dict[tuple[str, str], dict[int, np.ndarray]] = {}

    def add(
        self, layer: str, projection: str, expert: int, array: np.ndarray,
    ) -> np.ndarray | None:
        """Record one expert's projection; return the stack once it is complete."""
        if not 0 <= expert < self.expert_count:
            raise ValueError(
                f"Expert index {expert} is outside the declared expert count "
                f"({self.expert_count})"
            )
        group = self._pending.setdefault((layer, projection), {})
        if expert in group:
            raise ValueError(
                f"Duplicate tensor for expert {expert} of {projection} in layer {layer}"
            )
        group[expert] = array
        if len(group) < self.expert_count:
            return None
        if sorted(group) != list(range(self.expert_count)):
            return None
        stacked = np.stack([group[index] for index in range(self.expert_count)], axis=0)
        del self._pending[(layer, projection)]
        return stacked

    def leftovers(self) -> list[str]:
        """Groups that never completed, for a fail-closed end-of-run check."""
        return [
            f"layer {layer} {projection}: {len(group)} of {self.expert_count} experts"
            for (layer, projection), group in sorted(self._pending.items())
        ]


@dataclass
class TransformState:
    """Mutable per-conversion buffers for multi-tensor adapter transforms."""

    dims: dict[str, int] = field(default_factory=dict)
    pending_kv_b: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    pending_qkv: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    expert_stack: ExpertStack | None = None


def unpermute_llama_rotary_qk(
    gguf_name: str, arr: np.ndarray, dims: dict[str, int]
) -> np.ndarray:
    """Undo llama.cpp's rotary row-interleaving on Q/K projections."""
    if not re.fullmatch(r"blk\.\d+\.attn_[qk]\.weight", gguf_name):
        return arr
    heads = (
        dims["num_key_value_heads"] if ".attn_k." in gguf_name
        else dims["num_heads"]
    )
    rows = arr.shape[0] if arr.ndim == 2 else 0
    if rows and heads <= 0:
        raise ValueError(f"Invalid Llama head count for {gguf_name}: {heads}")
    if rows and rows >= heads:
        if rows % (2 * heads):
            raise ValueError(
                f"Invalid Llama rotary projection shape: {gguf_name}: {arr.shape} "
                f"cannot be split into {heads} heads with an even head_dim"
            )
        arr = arr.reshape(heads, rows // (2 * heads), 2, arr.shape[1])
        return arr.swapaxes(1, 2).reshape(rows, -1)
    if arr.ndim != 2:
        raise ValueError(f"Invalid Llama rotary projection shape: {gguf_name}: {arr.shape}")
    return arr


class ModelAdapter:
    """Base contract for GGUF-to-MLX architecture adapters."""

    name: str = "base"
    arch_ids: tuple[str, ...] = ()
    hf_model_types: ClassVar[dict[str, str]] = {}
    strict_tensors: bool = False
    direct_quant_supported: bool = False
    rope_scaling_supported: bool = False
    moe: MoEContract | None = None
    hybrid: HybridAttentionContract | None = None
    preserve: PreservePolicy = PreservePolicy()

    def hf_model_type(self, arch: str) -> str:
        """Return the HuggingFace ``model_type`` string for *arch*."""
        return self.hf_model_types.get(arch, arch)

    def is_moe_arch(self) -> bool:
        """Whether this architecture is unconditionally an MoE model."""
        return self.moe is not None and not self.moe.optional

    def is_hybrid_float_only(self, gguf_name: str) -> bool:
        """Whether *gguf_name* is a hybrid-attention/SSM state tensor that must stay float."""
        if self.hybrid is None or not self.hybrid.float_only_patterns:
            return False
        parts = set(gguf_name.split("."))
        return any(
            pattern in parts or gguf_name == pattern
            for pattern in self.hybrid.float_only_patterns
        )

    def validate_variant(self, reader: GGUFReader, arch: str) -> str | None:
        """Return an actionable error message if a variant is unsupported."""
        return None

    def prepare_config_reader(
        self, reader: GGUFReader, arch: str
    ) -> tuple[GGUFReader, str]:
        """Return ``(reader, metadata_arch)`` for reading GGUF metadata keys."""
        return reader, arch

    def build_full_config(
        self, reader: GGUFReader, arch: str, dtype: str = "float16", *, strict: bool = False
    ) -> dict[str, Any] | None:
        """Optionally bypass generic config assembly (e.g. text-encoder contracts)."""
        return None

    def override_config(
        self,
        reader: GGUFReader,
        arch: str,
        config: dict[str, Any],
        *,
        ffn_size: int,
        shared_ffn_size: int,
        strict: bool = False,
    ) -> dict[str, Any]:
        """Apply architecture-specific overrides to the base HF config dict."""
        return config

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        """Map one GGUF tensor name to its HuggingFace / MLX parameter name."""
        raise NotImplementedError

    def restore_tensor(
        self, gguf_name: str, arr: np.ndarray, arch: str
    ) -> np.ndarray:
        """Undo architecture-specific numerical or shape transforms from export."""
        return arr

    def restore_layout(self, gguf_name: str, arch: str) -> str:
        """Return ``'reshaped'`` if :meth:`restore_tensor` only reshapes, else ``'identity'``."""
        return "identity"

    def read_transform_dims(
        self, reader: GGUFReader, arch: str, base_dims: dict[str, int]
    ) -> dict[str, int]:
        """Add any architecture-specific dimension keys needed by :meth:`plan_tensor_emit`."""
        return base_dims

    def plan_tensor_emit(
        self,
        gguf_name: str,
        arr: np.ndarray,
        arch: str,
        state: TransformState,
    ) -> list[tuple[str, np.ndarray]]:
        """Return output ``(hf_name, array)`` pairs (or ``[]`` when buffered)."""
        arr = self.restore_tensor(gguf_name, arr, arch)
        if self.preserve.rotary_interleave_qk:
            arr = unpermute_llama_rotary_qk(gguf_name, arr, state.dims)
        return [(self.map_tensor_name_checked(gguf_name, arch), arr)]

    def map_tensor_name_checked(self, gguf_name: str, arch: str) -> str:
        """Map *gguf_name* and enforce ``strict_tensors`` fail-closed policy."""
        mapped = self.map_tensor_name(gguf_name, arch)
        if self.strict_tensors and mapped == gguf_name:
            raise ValueError(f"Unsupported {arch} tensor: {gguf_name}")
        return mapped
