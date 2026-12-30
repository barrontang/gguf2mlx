"""OLMo 2 architecture adapter (post-norm blocks + full-width QK RMSNorm)."""

from __future__ import annotations

import re
from typing import Any, ClassVar

from gguf import GGUFReader

from .base import ModelAdapter, PreservePolicy
from .metadata import get_metadata_int


def map_olmo2_tensor_name(gguf_name: str) -> str:
    """Map OLMo 2 GGUF tensor names to ``mlx_lm.models.olmo2`` parameters."""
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
    suffix = {
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "attn_q_norm.weight": "self_attn.q_norm.weight",
        "attn_k_norm.weight": "self_attn.k_norm.weight",
        "post_attention_norm.weight": "post_attention_layernorm.weight",
        "post_ffw_norm.weight": "post_feedforward_layernorm.weight",
        "ffn_gate.weight": "mlp.gate_proj.weight",
        "ffn_up.weight": "mlp.up_proj.weight",
        "ffn_down.weight": "mlp.down_proj.weight",
    }.get(rest)
    if suffix is None:
        return gguf_name
    return f"model.layers.{layer_idx}.{suffix}"


class OLMo2Adapter(ModelAdapter):
    """OLMo 2 adapter (post-attention/FFN RMSNorm + QK RMSNorm, preserve-capable)."""

    name = "olmo2"
    arch_ids = ("olmo2",)
    hf_model_types: ClassVar[dict[str, str]] = {"olmo2": "olmo2"}
    strict_tensors = True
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
        hidden_size = int(config["hidden_size"])
        num_heads = int(config["num_attention_heads"])
        config["architectures"] = ["Olmo2ForCausalLM"]
        config["head_dim"] = (
            get_metadata_int(reader, "olmo2.attention.key_length")
            or hidden_size // num_heads
        )
        config["attention_bias"] = False
        config["mlp_bias"] = False
        config["rope_traditional"] = False
        return config

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        return map_olmo2_tensor_name(gguf_name)
