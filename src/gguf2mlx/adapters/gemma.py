"""Gemma (1/2/3) and Gemma4 hybrid-attention / optional-MoE adapters."""

from __future__ import annotations

import re
from typing import Any, ClassVar, cast

import numpy as np
from gguf import GGUFReader

from .base import (
    HybridAttentionContract,
    ModelAdapter,
    MoEContract,
    PreservePolicy,
    TransformState,
)
from .llama import map_llama_tensor_name
from .metadata import get_metadata_array_int, get_metadata_float, get_metadata_int

_GEMMA4_BLOCK_SUFFIXES = {
    "attn_post_norm": "post_attention_layernorm.weight",
    "ffn_pre_norm": "pre_feedforward_layernorm.weight",
    "ffn_pre_norm_2": "pre_feedforward_layernorm_2.weight",
    "ffn_post_norm_1": "post_feedforward_layernorm_1.weight",
    "ffn_post_norm_2": "post_feedforward_layernorm_2.weight",
    "ffn_post_norm": "post_feedforward_layernorm.weight",
    "ffn_gate_inp": "router.proj.weight",
    "ffn_gate_inp_s": "router.scale",
    "ffn_gate_exps": "experts.switch_glu.gate_proj.weight",
    "ffn_up_exps": "experts.switch_glu.up_proj.weight",
    "ffn_down_exps": "experts.switch_glu.down_proj.weight",
    "layer_output_scale": "layer_scalar",
    "per_layer_inp_gate": "per_layer_input_gate.weight",
    "per_layer_proj": "per_layer_projection.weight",
    "per_layer_post_norm": "post_per_layer_input_norm.weight",
}

_GEMMA4_ROOT_MAP = {
    "per_layer_token_embd.weight": "model.embed_tokens_per_layer.weight",
    "per_layer_model_proj.weight": "model.per_layer_model_projection.weight",
    "per_layer_proj_norm.weight": "model.per_layer_projection_norm.weight",
}

_GEMMA4_FALLBACK_LAYER_NAMES = {
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "pre_feedforward_layernorm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
}


def map_gemma_tensor_name(gguf_name: str) -> str:
    """Map Gemma 2/3 tensors: four norms per block, not two."""
    match = re.fullmatch(r"blk\.(\d+)\.(.+)", gguf_name)
    if match is not None:
        layer_idx, rest = match.groups()
        suffix = {
            "attn_norm.weight": "input_layernorm.weight",
            "post_attention_norm.weight": "post_attention_layernorm.weight",
            "ffn_norm.weight": "pre_feedforward_layernorm.weight",
            "post_ffw_norm.weight": "post_feedforward_layernorm.weight",
        }.get(rest)
        if suffix is not None:
            return f"model.layers.{layer_idx}.{suffix}"
    return map_llama_tensor_name(gguf_name)


class _GemmaBaseAdapter(ModelAdapter):
    """Shared config and norm-centering restoration for Gemma 1/2/3."""

    strict_tensors = True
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
        hidden_size = int(config["hidden_size"])
        num_heads = int(config["num_attention_heads"])
        config["head_dim"] = (
            get_metadata_int(reader, f"{arch}.attention.key_length")
            or hidden_size // num_heads
        )
        config["hidden_activation"] = "gelu_pytorch_tanh"
        config["attention_bias"] = False
        config["tie_word_embeddings"] = True

        if arch == "gemma2":
            for metadata_key, config_key in (
                ("attn_logit_softcapping", "attn_logit_softcapping"),
                ("final_logit_softcapping", "final_logit_softcapping"),
                ("attention.sliding_window", "sliding_window"),
            ):
                value: int | float | None = (
                    get_metadata_int(reader, f"{arch}.{metadata_key}")
                    if metadata_key == "attention.sliding_window"
                    else get_metadata_float(reader, f"{arch}.{metadata_key}")
                )
                if value is not None:
                    config[config_key] = value
            config["query_pre_attn_scalar"] = (
                get_metadata_int(reader, f"{arch}.attention.query_pre_attn_scalar")
                or config["head_dim"]
            )
        elif arch == "gemma3":
            for metadata_key, config_key in (
                ("attention.sliding_window", "sliding_window"),
                ("attention.sliding_window_pattern", "sliding_window_pattern"),
            ):
                value = get_metadata_int(reader, f"{arch}.{metadata_key}")
                if value is not None:
                    config[config_key] = value
            final_softcap = get_metadata_float(reader, f"{arch}.final_logit_softcapping")
            if final_softcap is not None:
                config["final_logit_softcapping"] = final_softcap
            config["query_pre_attn_scalar"] = (
                get_metadata_int(reader, f"{arch}.attention.query_pre_attn_scalar")
                or config["head_dim"]
            )
            rope_theta = get_metadata_float(reader, f"{arch}.rope.freq_base")
            if rope_theta is not None:
                config["rope_theta"] = rope_theta
        return config

    def restore_tensor(
        self, gguf_name: str, arr: np.ndarray, arch: str
    ) -> np.ndarray:
        if gguf_name == "output_norm.weight" or re.fullmatch(
            r"blk\.\d+\.(attn_norm|ffn_norm|post_attention_norm|post_ffw_norm)\.weight",
            gguf_name,
        ):
            return cast(np.ndarray, arr - np.array(1, dtype=arr.dtype))
        return arr


class Gemma1Adapter(_GemmaBaseAdapter):
    """First-generation Gemma adapter."""

    name = "gemma"
    arch_ids = ("gemma",)
    hf_model_types: ClassVar[dict[str, str]] = {"gemma": "gemma"}
    direct_quant_supported = True

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        return map_llama_tensor_name(gguf_name)


class Gemma23Adapter(_GemmaBaseAdapter):
    """Gemma 2 and Gemma 3 adapters (four-norm blocks, sliding window)."""

    name = "gemma23"
    arch_ids = ("gemma2", "gemma3")
    hf_model_types: ClassVar[dict[str, str]] = {"gemma2": "gemma2", "gemma3": "gemma3"}
    hybrid = HybridAttentionContract(
        attention_types=("sliding_attention", "full_attention"),
    )

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        return map_gemma_tensor_name(gguf_name)


class Gemma4Adapter(ModelAdapter):
    """Gemma 4 text adapter (sliding/global attention, optional MoE, fused QKV split)."""

    name = "gemma4"
    arch_ids = ("gemma4",)
    hf_model_types: ClassVar[dict[str, str]] = {"gemma4": "gemma4_text"}
    strict_tensors = True
    hybrid = HybridAttentionContract(
        attention_types=("sliding_attention", "full_attention"),
    )
    moe = MoEContract(
        router_source="ffn_gate_inp.weight",
        router_target="router.proj.weight",
        experts_target_prefix="experts.switch_glu",
        optional=True,
    )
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
        hidden_size = int(config["hidden_size"])
        num_heads = int(config["num_attention_heads"])
        num_layers = int(config["num_hidden_layers"])
        vocab_size = int(config["vocab_size"])

        gemma4_sliding_dim = get_metadata_int(reader, f"{arch}.attention.key_length_swa")
        gemma4_global_dim = get_metadata_int(reader, f"{arch}.attention.key_length")
        layer_pattern = get_metadata_array_int(
            reader, f"{arch}.attention.sliding_window_pattern"
        )
        sliding_window_pattern = (
            next(
                (index + 1 for index, is_sliding in enumerate(layer_pattern) if not is_sliding),
                len(layer_pattern),
            )
            if layer_pattern
            else get_metadata_int(reader, f"{arch}.attention.sliding_window_pattern") or 5
        )
        config.update({
            "model_type": "gemma4_text",
            "architectures": ["Gemma4TextModel"],
            "head_dim": gemma4_sliding_dim or hidden_size // num_heads,
            "global_head_dim": gemma4_global_dim or hidden_size // num_heads,
            "hidden_size_per_layer_input": (
                get_metadata_int(reader, f"{arch}.embedding_length_per_layer_input") or 0
            ),
            "vocab_size_per_layer_input": vocab_size,
            "num_kv_shared_layers": (
                get_metadata_int(reader, f"{arch}.attention.shared_kv_layers") or 0
            ),
            "sliding_window": (
                get_metadata_int(reader, f"{arch}.attention.sliding_window") or 512
            ),
            "sliding_window_pattern": sliding_window_pattern,
            "use_double_wide_mlp": True,
            "tie_word_embeddings": True,
        })
        global_rope_theta = get_metadata_float(reader, f"{arch}.rope.freq_base")
        sliding_rope_theta = get_metadata_float(reader, f"{arch}.rope.freq_base_swa")
        config["rope_parameters"] = {
            "full_attention": {
                "rope_type": "proportional",
                "rope_theta": global_rope_theta or 1_000_000.0,
                "partial_rotary_factor": 0.25,
            },
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": sliding_rope_theta or 10_000.0,
                "partial_rotary_factor": 1.0,
            },
        }
        if layer_pattern:
            if len(layer_pattern) != num_layers:
                raise ValueError(
                    "Gemma4 sliding-window pattern length does not match block_count"
                )
            config["layer_types"] = [
                "sliding_attention" if is_sliding else "full_attention"
                for is_sliding in layer_pattern
            ]
        elif any(t.name.startswith("blk.") and ".attn_qkv." in t.name for t in reader.tensors):
            raise ValueError("Gemma4 linear-attention layer layout is unsupported")

        head_count_value = get_metadata_int(reader, f"{arch}.attention.head_count_kv")
        if head_count_value is not None:
            config["num_key_value_heads"] = head_count_value
        final_softcap = get_metadata_float(reader, f"{arch}.final_logit_softcapping")
        if final_softcap is not None:
            config["final_logit_softcapping"] = final_softcap

        moe_expert_count = get_metadata_int(reader, f"{arch}.expert_count")
        if moe_expert_count:
            config.update({
                "enable_moe_block": True,
                "num_experts": moe_expert_count,
                "top_k_experts": get_metadata_int(reader, f"{arch}.expert_used_count") or 1,
                "moe_intermediate_size": (
                    get_metadata_int(reader, f"{arch}.expert_feed_forward_length")
                    or config["intermediate_size"]
                ),
            })
        return config

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        match = re.fullmatch(
            r"blk\.(\d+)\.(attn_post_norm|ffn_post_norm|ffn_pre_norm|"
            r"ffn_pre_norm_2|ffn_post_norm_1|ffn_post_norm_2|"
            r"ffn_gate_inp|ffn_gate_inp_s|ffn_gate_exps|ffn_up_exps|"
            r"ffn_down_exps|layer_output_scale|per_layer_inp_gate|"
            r"per_layer_proj|per_layer_post_norm)(?:\.weight|\.scale)?",
            gguf_name,
        )
        if match is not None:
            layer, source = match.groups()
            return f"model.layers.{layer}.{_GEMMA4_BLOCK_SUFFIXES[source]}"
        if gguf_name in _GEMMA4_ROOT_MAP:
            return _GEMMA4_ROOT_MAP[gguf_name]

        mapped = map_llama_tensor_name(gguf_name)
        if mapped == gguf_name and gguf_name.startswith("blk."):
            match = re.fullmatch(r"blk\.(\d+)\.(.+)", gguf_name)
            if match is not None:
                layer, rest = match.groups()
                if rest in _GEMMA4_FALLBACK_LAYER_NAMES:
                    return f"model.layers.{layer}.{_GEMMA4_FALLBACK_LAYER_NAMES[rest]}"
        return mapped

    def read_transform_dims(
        self, reader: GGUFReader, arch: str, base_dims: dict[str, int]
    ) -> dict[str, int]:
        base_dims["num_attention_heads"] = (
            get_metadata_int(reader, "gemma4.attention.head_count") or 8
        )
        base_dims["num_key_value_heads"] = (
            get_metadata_int(reader, "gemma4.attention.head_count_kv") or 1
        )
        base_dims["gemma4_head_dim"] = (
            get_metadata_int(reader, "gemma4.attention.key_length")
            or get_metadata_int(reader, "gemma4.attention.key_length_swa")
            or 256
        )
        return base_dims

    def plan_tensor_emit(
        self,
        gguf_name: str,
        arr: np.ndarray,
        arch: str,
        state: TransformState,
    ) -> list[tuple[str, np.ndarray]]:
        arr = self.restore_tensor(gguf_name, arr, arch)
        match = re.fullmatch(r"blk\.(\d+)\.attn_qkv\.weight", gguf_name)
        if match is not None:
            layer_idx = match.group(1)
            heads = state.dims["num_attention_heads"]
            kv_heads = state.dims["num_key_value_heads"]
            head_dim = state.dims["gemma4_head_dim"]
            q_size = heads * head_dim
            kv_size = kv_heads * head_dim
            if arr.shape[0] == q_size + 2 * kv_size:
                q, k, v = np.split(arr, [q_size, q_size + kv_size], axis=0)
                return [
                    (f"model.layers.{layer_idx}.self_attn.q_proj.weight", q),
                    (f"model.layers.{layer_idx}.self_attn.k_proj.weight", k),
                    (f"model.layers.{layer_idx}.self_attn.v_proj.weight", v),
                ]
            if arr.shape[0] == q_size + kv_size:
                q, k = np.split(arr, [q_size], axis=0)
                return [
                    (f"model.layers.{layer_idx}.self_attn.q_proj.weight", q),
                    (f"model.layers.{layer_idx}.self_attn.k_proj.weight", k),
                ]
            raise ValueError(f"Invalid Gemma4 fused QKV shape: {gguf_name}: {arr.shape}")
        return [(self.map_tensor_name_checked(gguf_name, arch), arr)]
