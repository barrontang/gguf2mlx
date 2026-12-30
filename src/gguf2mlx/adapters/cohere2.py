"""Cohere2 (Command-A / Command-R7B) architecture adapter."""

from __future__ import annotations

import re
from typing import Any, ClassVar

from gguf import GGUFReader

from .base import HybridAttentionContract, ModelAdapter, PreservePolicy
from .metadata import get_metadata_float, get_metadata_int


def map_cohere2_tensor_name(gguf_name: str) -> str:
    """Map Cohere2 GGUF tensors to ``mlx_lm.models.cohere2`` parameters."""
    if gguf_name == "token_embd.weight":
        return "model.embed_tokens.weight"
    if gguf_name == "output_norm.weight":
        return "model.norm.weight"
    if gguf_name == "output.weight":
        return "lm_head.weight"

    match = re.fullmatch(r"blk\.(\d+)\.(.+)", gguf_name)
    if match is None:
        return gguf_name

    layer_idx, rest = match.groups()
    suffix = {
        "attn_norm.weight": "input_layernorm.weight",
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "ffn_gate.weight": "mlp.gate_proj.weight",
        "ffn_up.weight": "mlp.up_proj.weight",
        "ffn_down.weight": "mlp.down_proj.weight",
    }.get(rest)
    if suffix is None:
        return gguf_name
    return f"model.layers.{layer_idx}.{suffix}"


class Cohere2Adapter(ModelAdapter):
    """Cohere2 adapter (parallel residual + sliding window + logit_scale)."""

    name = "cohere2"
    arch_ids = ("cohere2",)
    hf_model_types: ClassVar[dict[str, str]] = {"cohere2": "cohere2"}
    strict_tensors = True
    direct_quant_supported = True
    rope_scaling_supported = True
    hybrid = HybridAttentionContract(
        attention_types=("sliding_attention", "full_attention"),
    )
    # mlx_lm.models.cohere2 uses traditional=True RoPE, matching llama.cpp directly.
    preserve = PreservePolicy(supported=True, rotary_interleave_qk=False)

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
        logit_scale = get_metadata_float(reader, "cohere2.logit_scale")
        norm_eps = (
            get_metadata_float(reader, "cohere2.attention.layer_norm_epsilon")
            or config.get("rms_norm_eps", 1e-5)
        )
        sliding_window = get_metadata_int(reader, "cohere2.attention.sliding_window") or 4096
        sliding_pattern = (
            get_metadata_int(reader, "cohere2.attention.sliding_window_pattern") or 4
        )
        config["architectures"] = ["Cohere2ForCausalLM"]
        config["head_dim"] = (
            get_metadata_int(reader, "cohere2.attention.key_length")
            or hidden_size // num_heads
        )
        config["layer_norm_eps"] = norm_eps
        config["logit_scale"] = 0.0625 if logit_scale is None else logit_scale
        config["attention_bias"] = False
        config["layer_norm_bias"] = False
        config["sliding_window"] = sliding_window
        config["sliding_window_pattern"] = sliding_pattern
        config["tie_word_embeddings"] = True
        return config

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        return map_cohere2_tensor_name(gguf_name)
