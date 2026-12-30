"""Liquid AI LFM2 hybrid ShortConv + Attention architecture adapter."""

from __future__ import annotations

import re
from typing import Any, ClassVar, cast

import numpy as np
from gguf import GGUFReader

from .base import HybridAttentionContract, ModelAdapter, PreservePolicy
from .metadata import get_metadata_int


def map_lfm2_tensor_name(gguf_name: str) -> str:
    """Map LFM2 GGUF tensors to ``mlx_lm.models.lfm2`` parameters."""
    if gguf_name == "token_embd.weight":
        return "model.embed_tokens.weight"
    if gguf_name == "output_norm.weight":
        return "model.embedding_norm.weight"
    if gguf_name == "output.weight":
        return "lm_head.weight"

    match = re.fullmatch(r"blk\.(\d+)\.(.+)", gguf_name)
    if match is None:
        return gguf_name

    layer_idx, rest = match.groups()
    suffix = {
        "attn_norm.weight": "operator_norm.weight",
        "ffn_norm.weight": "ffn_norm.weight",
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.out_proj.weight",
        "attn_q_norm.weight": "self_attn.q_layernorm.weight",
        "attn_k_norm.weight": "self_attn.k_layernorm.weight",
        "shortconv.in_proj.weight": "conv.in_proj.weight",
        "shortconv.out_proj.weight": "conv.out_proj.weight",
        "shortconv.conv.weight": "conv.conv.weight",
        "ffn_gate.weight": "feed_forward.w1.weight",
        "ffn_up.weight": "feed_forward.w3.weight",
        "ffn_down.weight": "feed_forward.w2.weight",
    }.get(rest)
    if suffix is None:
        return gguf_name
    return f"model.layers.{layer_idx}.{suffix}"


class LFM2Adapter(ModelAdapter):
    """Liquid AI LFM2 adapter (hybrid ShortConv + full attention, preserve-capable)."""

    name = "lfm2"
    arch_ids = ("lfm2",)
    hf_model_types: ClassVar[dict[str, str]] = {"lfm2": "lfm2"}
    strict_tensors = True
    direct_quant_supported = True
    rope_scaling_supported = True
    hybrid = HybridAttentionContract(
        attention_types=("full_attention", "conv"),
        float_only_patterns=("shortconv.conv",),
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
        num_layers = int(config["num_hidden_layers"])
        conv_l_cache = get_metadata_int(reader, "lfm2.shortconv.l_cache") or 3

        full_attn_idxs = sorted({
            int(match.group(1))
            for tensor in reader.tensors
            if (match := re.fullmatch(r"blk\.(\d+)\.attn_q\.weight", tensor.name))
            is not None
        })
        if not full_attn_idxs:
            full_attn_idxs = list(range(num_layers))
        full_set = set(full_attn_idxs)
        layer_types = [
            "full_attention" if idx in full_set else "conv"
            for idx in range(num_layers)
        ]

        config.update({
            "architectures": ["Lfm2ForCausalLM"],
            "norm_eps": config.get("rms_norm_eps", 1e-5),
            "conv_bias": False,
            "conv_L_cache": conv_l_cache,
            "block_dim": hidden_size,
            "block_ff_dim": ffn_size,
            "block_multiple_of": 256,
            "block_ffn_dim_multiplier": 1.0,
            "block_auto_adjust_ff_dim": False,
            "full_attn_idxs": full_attn_idxs,
            "layer_types": layer_types,
        })
        return config

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        return map_lfm2_tensor_name(gguf_name)

    def restore_tensor(
        self, gguf_name: str, arr: np.ndarray, arch: str
    ) -> np.ndarray:
        if re.fullmatch(r"blk\.\d+\.shortconv\.conv\.weight", gguf_name) and arr.ndim == 2:
            return cast(np.ndarray, arr.reshape(arr.shape[0], arr.shape[1], 1))
        return arr

    def restore_layout(self, gguf_name: str, arch: str) -> str:
        if re.fullmatch(r"blk\.\d+\.shortconv\.conv\.weight", gguf_name):
            return "reshaped"
        return "identity"
