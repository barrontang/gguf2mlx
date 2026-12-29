"""Phi-3 and Phi-4 architecture adapter (LongRoPE factors + split QKV fusion)."""

from __future__ import annotations

import re
from typing import Any, ClassVar

import numpy as np
from gguf import GGUFReader

from .base import ModelAdapter, PreservePolicy, TransformState
from .metadata import (
    alias_metadata_reader,
    get_metadata_float,
    get_metadata_int,
    get_metadata_str,
)


def find_phi3_rope_factor_tensors(reader: GGUFReader) -> dict[str, list[float]]:
    """Read and validate the shared LongRoPE factor tensors from a Phi GGUF."""
    factors: dict[str, list[float]] = {}
    for tensor in reader.tensors:
        match = re.fullmatch(
            r"(?:blk\.\d+\.)?rope_factors_(long|short)(?:\.weight)?",
            tensor.name,
        )
        if match is None:
            continue
        which = match.group(1)
        values = np.asarray(tensor.data, dtype=np.float32).reshape(-1)
        if values.size == 0 or np.any(~np.isfinite(values)) or np.any(values <= 0):
            raise ValueError(f"Invalid Phi LongRoPE {which} factor tensor")
        factor_values = values.tolist()
        if which in factors and factors[which] != factor_values:
            raise ValueError(f"Conflicting Phi LongRoPE {which} factor tensors")
        factors[which] = factor_values
    return factors


def map_phi3_tensor_name(gguf_name: str) -> str:
    """Map Phi-3/Phi-4 GGUF tensors to the layout expected by MLX-LM."""
    if gguf_name == "token_embd.weight":
        return "model.embed_tokens.weight"
    if gguf_name == "output.weight":
        return "lm_head.weight"
    if gguf_name == "output_norm.weight":
        return "model.norm.weight"

    match = re.fullmatch(r"blk\.(\d+)\.(.+)", gguf_name)
    if match is None:
        return gguf_name

    layer_idx, rest = match.groups()
    tensor_map = {
        "attn_qkv.weight": "self_attn.qkv_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "attn_norm.weight": "input_layernorm.weight",
        "ffn_norm.weight": "post_attention_layernorm.weight",
        "ffn_up.weight": "mlp.gate_up_proj.weight",
        "ffn_down.weight": "mlp.down_proj.weight",
    }
    suffix = tensor_map.get(rest)
    if suffix is None:
        return gguf_name
    return f"model.layers.{layer_idx}.{suffix}"


class PhiAdapter(ModelAdapter):
    """Phi-3 (4K/LongRoPE) and Phi-4 adapter."""

    name = "phi"
    arch_ids = ("phi3", "phi4")
    hf_model_types: ClassVar[dict[str, str]] = {"phi3": "phi3", "phi4": "phi3"}
    strict_tensors = True
    preserve = PreservePolicy(supported=True)

    def validate_variant(self, reader: GGUFReader, arch: str) -> str | None:
        factors = find_phi3_rope_factor_tensors(reader)
        if bool(factors.get("long")) != bool(factors.get("short")):
            return (
                "Phi LongRoPE requires both rope_factors_long and "
                "rope_factors_short tensors."
            )
        return None

    def prepare_config_reader(
        self, reader: GGUFReader, arch: str
    ) -> tuple[GGUFReader, str]:
        if arch == "phi4":
            return alias_metadata_reader(reader, "phi4", "phi3"), arch
        return reader, arch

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
        hidden_size = int(config["hidden_size"])
        num_heads = int(config["num_attention_heads"])
        ctx_length = int(config["max_position_embeddings"])
        head_dim = hidden_size // num_heads
        rope_dim = get_metadata_int(reader, f"{arch}.rope.dimension_count") or head_dim
        original_context = (
            get_metadata_int(reader, f"{arch}.rope.scaling.original_context_length")
            or min(ctx_length, 4096)
        )
        config["partial_rotary_factor"] = rope_dim / head_dim
        config["original_max_position_embeddings"] = original_context
        config["attention_bias"] = False
        config["tie_word_embeddings"] = False

        rope_scaling_type = get_metadata_str(reader, f"{arch}.rope.scaling.type")
        rope_scaling_factor = get_metadata_float(reader, f"{arch}.rope.scaling.factor")
        if rope_scaling_type == "linear" and rope_scaling_factor is not None:
            config["rope_scaling"] = {
                "type": "linear",
                "factor": rope_scaling_factor,
            }
        rope_factors = find_phi3_rope_factor_tensors(reader)
        if rope_factors:
            if set(rope_factors) != {"long", "short"}:
                raise ValueError(
                    "Phi LongRoPE requires both rope_factors_long and "
                    "rope_factors_short tensors"
                )
            long_factor = rope_factors["long"]
            short_factor = rope_factors["short"]
            expected_factor_count = rope_dim // 2
            if (
                rope_dim % 2
                or len(long_factor) != expected_factor_count
                or len(short_factor) != expected_factor_count
            ):
                raise ValueError(
                    "Phi LongRoPE factor lengths must equal half the rotary dimension "
                    f"({expected_factor_count})"
                )
            if rope_scaling_type not in (None, "longrope", "su"):
                raise ValueError(
                    f"Phi rope scaling type {rope_scaling_type!r} conflicts with LongRoPE tensors"
                )
            config["rope_scaling"] = {
                "type": "longrope",
                "long_factor": long_factor,
                "short_factor": short_factor,
            }
        elif rope_scaling_type in ("longrope", "su"):
            raise ValueError(
                "Phi LongRoPE config is missing rope_factors_long and "
                "rope_factors_short tensors"
            )
        return config

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        return map_phi3_tensor_name(gguf_name)

    def plan_tensor_emit(
        self,
        gguf_name: str,
        arr: np.ndarray,
        arch: str,
        state: TransformState,
    ) -> list[tuple[str, np.ndarray]]:
        arr = self.restore_tensor(gguf_name, arr, arch)
        match = re.fullmatch(r"blk\.(\d+)\.attn_(q|k|v)\.weight", gguf_name)
        if match is not None:
            layer_idx, projection = match.groups()
            buf = state.pending_qkv.setdefault(layer_idx, {})
            buf[projection] = arr
            if all(name in buf for name in ("q", "k", "v")):
                fused = np.concatenate([buf["q"], buf["k"], buf["v"]], axis=0)
                del state.pending_qkv[layer_idx]
                return [(f"model.layers.{layer_idx}.self_attn.qkv_proj.weight", fused)]
            return []
        return [(self.map_tensor_name_checked(gguf_name, arch), arr)]
