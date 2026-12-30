"""IBM Granite 3.x / 4.x dense architecture adapter."""

from __future__ import annotations

import math
from typing import Any, ClassVar

from gguf import GGUFReader

from .base import ModelAdapter, PreservePolicy
from .llama import map_llama_tensor_name
from .metadata import get_metadata_float


class GraniteAdapter(ModelAdapter):
    """IBM Granite dense adapter (Llama layout + four scaling multipliers)."""

    name = "granite"
    arch_ids = ("granite",)
    hf_model_types: ClassVar[dict[str, str]] = {"granite": "granite"}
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
        head_dim = hidden_size // max(num_heads, 1)

        embedding_scale = get_metadata_float(reader, "granite.embedding_scale")
        logit_scale = get_metadata_float(reader, "granite.logit_scale")
        residual_scale = get_metadata_float(reader, "granite.residual_scale")
        attention_scale = get_metadata_float(reader, "granite.attention.scale")

        tensor_names = {t.name for t in reader.tensors}
        config["architectures"] = ["GraniteForCausalLM"]
        config["embedding_multiplier"] = 1.0 if embedding_scale is None else embedding_scale
        config["logits_scaling"] = 1.0 if logit_scale is None else logit_scale
        config["residual_multiplier"] = 1.0 if residual_scale is None else residual_scale
        config["attention_multiplier"] = (
            (1.0 / math.sqrt(head_dim)) if attention_scale is None else attention_scale
        )
        config["attention_bias"] = any(
            name.endswith(("attn_q.bias", "attn_k.bias", "attn_v.bias", "attn_output.bias"))
            for name in tensor_names
        )
        config["mlp_bias"] = any(
            name.endswith(("ffn_gate.bias", "ffn_up.bias", "ffn_down.bias"))
            for name in tensor_names
        )
        return config

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        return map_llama_tensor_name(gguf_name)
