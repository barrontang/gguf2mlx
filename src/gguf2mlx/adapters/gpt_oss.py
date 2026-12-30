"""OpenAI gpt-oss MoE + attention-sinks architecture adapter."""

from __future__ import annotations

import re
from typing import Any, ClassVar

from gguf import GGUFReader

from .base import HybridAttentionContract, ModelAdapter, MoEContract, PreservePolicy
from .metadata import get_metadata_int


def map_gpt_oss_tensor_name(gguf_name: str) -> str:
    """Map gpt-oss GGUF tensors to ``mlx_lm.models.gpt_oss`` parameters."""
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
        "post_attention_norm.weight": "post_attention_layernorm.weight",
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_q.bias": "self_attn.q_proj.bias",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_k.bias": "self_attn.k_proj.bias",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_v.bias": "self_attn.v_proj.bias",
        "attn_output.weight": "self_attn.o_proj.weight",
        "attn_output.bias": "self_attn.o_proj.bias",
        "attn_sinks.weight": "self_attn.sinks",
        "ffn_gate_inp.weight": "mlp.router.weight",
        "ffn_gate_inp.bias": "mlp.router.bias",
        "ffn_gate_exps.weight": "mlp.experts.gate_proj.weight",
        "ffn_gate_exps.bias": "mlp.experts.gate_proj.bias",
        "ffn_up_exps.weight": "mlp.experts.up_proj.weight",
        "ffn_up_exps.bias": "mlp.experts.up_proj.bias",
        "ffn_down_exps.weight": "mlp.experts.down_proj.weight",
        "ffn_down_exps.bias": "mlp.experts.down_proj.bias",
    }.get(rest)
    if suffix is None:
        return gguf_name
    return f"model.layers.{layer_idx}.{suffix}"


class GptOssAdapter(ModelAdapter):
    """OpenAI gpt-oss adapter (sliding/full attention + sinks + SwitchGLU MoE)."""

    name = "gpt-oss"
    arch_ids = ("gpt-oss",)
    hf_model_types: ClassVar[dict[str, str]] = {"gpt-oss": "gpt_oss"}
    strict_tensors = True
    direct_quant_supported = True
    rope_scaling_supported = True
    moe = MoEContract(
        router_source="ffn_gate_inp.weight",
        router_target="mlp.router.weight",
        experts_target_prefix="mlp.experts",
    )
    hybrid = HybridAttentionContract(
        attention_types=("sliding_attention", "full_attention"),
        float_only_patterns=("attn_sinks",),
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
        num_experts = get_metadata_int(reader, "gpt-oss.expert_count") or 32
        num_experts_per_tok = get_metadata_int(reader, "gpt-oss.expert_used_count") or 4
        head_dim = (
            get_metadata_int(reader, "gpt-oss.attention.key_length")
            or hidden_size // max(num_heads, 1)
        )
        sliding_window = get_metadata_int(reader, "gpt-oss.attention.sliding_window") or 128
        layer_types = [
            "sliding_attention" if idx % 2 == 0 else "full_attention"
            for idx in range(num_layers)
        ]
        config.update({
            "model_type": "gpt_oss",
            "architectures": ["GptOssForCausalLM"],
            "num_local_experts": num_experts,
            "num_experts_per_tok": num_experts_per_tok,
            "head_dim": head_dim,
            "sliding_window": sliding_window,
            "layer_types": layer_types,
            "tie_word_embeddings": False,
        })
        return config

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        return map_gpt_oss_tensor_name(gguf_name)
