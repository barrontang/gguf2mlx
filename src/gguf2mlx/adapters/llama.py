"""Llama, Mistral, Mixtral, and StableLM architecture adapters."""

from __future__ import annotations

import re
from typing import Any, ClassVar

import numpy as np
from gguf import GGUFReader

from .base import (
    ModelAdapter,
    MoEContract,
    PreservePolicy,
    TransformState,
    unpermute_llama_rotary_qk,
)
from .metadata import get_metadata_float, get_metadata_int


def map_llama_tensor_name(gguf_name: str) -> str:
    """Map a Llama-architecture GGUF tensor name to HuggingFace format."""
    if gguf_name == "token_embd.weight":
        return "model.embed_tokens.weight"
    if gguf_name == "output.weight":
        return "lm_head.weight"
    if gguf_name == "output_norm.weight":
        return "model.norm.weight"

    if gguf_name.startswith("blk."):
        parts = gguf_name.split(".", 2)
        if len(parts) < 3:
            return gguf_name
        layer_idx, rest = parts[1], parts[2]

        mapping = {
            "attn_q.weight": "self_attn.q_proj.weight",
            "attn_k.weight": "self_attn.k_proj.weight",
            "attn_v.weight": "self_attn.v_proj.weight",
            "attn_output.weight": "self_attn.o_proj.weight",
            "attn_q.bias": "self_attn.q_proj.bias",
            "attn_k.bias": "self_attn.k_proj.bias",
            "attn_v.bias": "self_attn.v_proj.bias",
            "attn_output.bias": "self_attn.o_proj.bias",
            "ffn_gate.weight": "mlp.gate_proj.weight",
            "ffn_up.weight": "mlp.up_proj.weight",
            "ffn_down.weight": "mlp.down_proj.weight",
            "ffn_gate_inp.weight": "mlp.gate.weight",
            "ffn_gate_exps.weight": "mlp.switch_mlp.gate_proj.weight",
            "ffn_down_exps.weight": "mlp.switch_mlp.down_proj.weight",
            "ffn_up_exps.weight": "mlp.switch_mlp.up_proj.weight",
            "attn_q_norm.weight": "self_attn.q_norm.weight",
            "attn_k_norm.weight": "self_attn.k_norm.weight",
            "attn_norm.weight": "input_layernorm.weight",
            "ffn_norm.weight": "post_attention_layernorm.weight",
            "attn_norm_2.weight": "input_layernorm.weight",
            "attn_norm.bias": "input_layernorm.bias",
            "ffn_norm.bias": "post_attention_layernorm.bias",
        }
        suffix = mapping.get(rest)
        if suffix is not None:
            return f"model.layers.{layer_idx}.{suffix}"

    return gguf_name


def expert_metadata(reader: GGUFReader, arch: str, key: str) -> int | None:
    """Read an expert KV from *arch*, falling back to the ``llama`` namespace."""
    return get_metadata_int(reader, f"{arch}.{key}") or get_metadata_int(
        reader, f"llama.{key}"
    )


class LlamaAdapter(ModelAdapter):
    """Dense Llama adapter (with llama.cpp Q/K rotary row-interleave)."""

    name = "llama"
    arch_ids = ("llama",)
    hf_model_types: ClassVar[dict[str, str]] = {"llama": "llama"}
    direct_quant_supported = True
    rope_scaling_supported = True
    preserve = PreservePolicy(supported=True, rotary_interleave_qk=True)

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        return map_llama_tensor_name(gguf_name)

    def read_transform_dims(
        self, reader: GGUFReader, arch: str, base_dims: dict[str, int]
    ) -> dict[str, int]:
        kv_heads = (
            get_metadata_int(reader, f"{arch}.attention.head_count_kv")
            or get_metadata_int(reader, "llama.attention.head_count_kv")
            or base_dims["num_heads"]
        )
        base_dims["num_key_value_heads"] = kv_heads
        return base_dims


class MistralAdapter(ModelAdapter):
    """Dense Mistral adapter (Llama tensor layout without Q/K rotary interleave)."""

    name = "mistral"
    arch_ids = ("mistral",)
    hf_model_types: ClassVar[dict[str, str]] = {"mistral": "mistral"}
    direct_quant_supported = True
    rope_scaling_supported = True
    preserve = PreservePolicy(supported=True, rotary_interleave_qk=False)

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        return map_llama_tensor_name(gguf_name)


class MixtralAdapter(LlamaAdapter):
    """Mixtral MoE adapter supporting both stacked and legacy per-expert GGUFs."""

    name = "mixtral"
    arch_ids = ("mixtral",)
    hf_model_types: ClassVar[dict[str, str]] = {"mixtral": "mixtral"}
    direct_quant_supported = True
    rope_scaling_supported = True
    moe = MoEContract(
        router_source="ffn_gate_inp.weight",
        router_target="block_sparse_moe.gate.weight",
        experts_target_prefix="block_sparse_moe.switch_mlp",
        stacked_experts=True,
        supports_per_expert_stacking=True,
        metadata_namespace="llama",
    )
    preserve = PreservePolicy(supported=True, rotary_interleave_qk=True)

    def prepare_config_reader(
        self, reader: GGUFReader, arch: str
    ) -> tuple[GGUFReader, str]:
        # llama.cpp stores Mixtral's KVs under ``llama``.
        return reader, "llama"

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
        experts = expert_metadata(reader, "mixtral", "expert_count")
        if not experts:
            raise ValueError(
                "Mixtral conversion requires llama.expert_count metadata; without "
                "it the expert groups cannot be validated or stacked"
            )
        config.update({
            "model_type": "mixtral",
            "architectures": ["MixtralForCausalLM"],
            "num_local_experts": experts,
            "num_experts_per_tok": (
                expert_metadata(reader, "mixtral", "expert_used_count") or 2
            ),
            "_gguf_architecture": "mixtral",
        })
        expert_width = expert_metadata(reader, "mixtral", "expert_feed_forward_length")
        if expert_width is not None:
            config["intermediate_size"] = expert_width
        return config

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        match = re.fullmatch(
            r"blk\.(\d+)\.(ffn_gate_inp|ffn_(?:gate|up|down)_exps)\.weight", gguf_name
        )
        if match is not None:
            layer_idx, source = match.groups()
            suffix = {
                "ffn_gate_inp": "gate.weight",
                "ffn_gate_exps": "switch_mlp.gate_proj.weight",
                "ffn_up_exps": "switch_mlp.up_proj.weight",
                "ffn_down_exps": "switch_mlp.down_proj.weight",
            }[source]
            return f"model.layers.{layer_idx}.block_sparse_moe.{suffix}"
        return map_llama_tensor_name(gguf_name)

    def plan_tensor_emit(
        self,
        gguf_name: str,
        arr: np.ndarray,
        arch: str,
        state: TransformState,
    ) -> list[tuple[str, np.ndarray]]:
        arr = self.restore_tensor(gguf_name, arr, arch)
        arr = unpermute_llama_rotary_qk(gguf_name, arr, state.dims)
        match = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)\.(\d+)\.weight", gguf_name)
        if match is not None:
            layer_idx, projection, expert = (
                match.group(1),
                match.group(2),
                int(match.group(3)),
            )
            if state.expert_stack is None:
                raise RuntimeError(
                    "Per-expert Mixtral tensors need an expert stacker; this is a "
                    "converter wiring error, not a property of the GGUF"
                )
            stacked = state.expert_stack.add(layer_idx, projection, expert, arr)
            if stacked is None:
                return []
            return [(
                f"model.layers.{layer_idx}.block_sparse_moe.switch_mlp.{projection}_proj.weight",
                stacked,
            )]
        return [(self.map_tensor_name_checked(gguf_name, arch), arr)]


class StableLMAdapter(ModelAdapter):
    """StableLM adapter (LayerNorm, partial rotary, optional qk_layernorm/parallel residual)."""

    name = "stablelm"
    arch_ids = ("stablelm",)
    hf_model_types: ClassVar[dict[str, str]] = {"stablelm": "stablelm"}
    direct_quant_supported = True
    rope_scaling_supported = True
    preserve = PreservePolicy(supported=True)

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
        stablelm_norm_eps = (
            get_metadata_float(reader, "stablelm.attention.layer_norm_epsilon")
            or config.get("rms_norm_eps", 1e-6)
        )
        config.pop("rms_norm_eps", None)
        config["norm_eps"] = stablelm_norm_eps

        num_heads = int(config["num_attention_heads"])
        hidden_size = int(config["hidden_size"])
        stablelm_rope_dim = get_metadata_int(reader, "stablelm.rope.dimension_count")
        if stablelm_rope_dim is not None and num_heads > 0:
            head_dim = hidden_size // num_heads
            config["partial_rotary_factor"] = stablelm_rope_dim / head_dim

        tensor_names = {t.name for t in reader.tensors}
        config["qk_layernorm"] = any(
            "attn_q_norm" in name or "attn_k_norm" in name for name in tensor_names
        )
        config["use_parallel_residual"] = not any(
            "ffn_norm" in name for name in tensor_names
        )
        config["architectures"] = ["StableLmForCausalLM"]
        config["tie_word_embeddings"] = False
        config["attention_bias"] = any(
            "attn_q.bias" in name or "attn_k.bias" in name or "attn_v.bias" in name
            for name in tensor_names
        )
        return config

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        return map_llama_tensor_name(gguf_name)
