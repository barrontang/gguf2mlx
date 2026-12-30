"""Qwen2, Qwen3, Qwen3.5 hybrid-attention, Qwen MoE, and Qwen-VL text adapters."""

from __future__ import annotations

import re
from typing import Any, ClassVar, cast

import numpy as np
from gguf import GGUFReader

from ..families import QWEN35_ARCHES
from ..qwen_vl_text import QWEN_VL_TEXT_ARCHES, Qwen3VLTextEncoderConverter
from .base import (
    HybridAttentionContract,
    ModelAdapter,
    MoEContract,
    PreservePolicy,
    TransformState,
)
from .llama import map_llama_tensor_name
from .metadata import alias_metadata_reader, get_metadata_array_int, get_metadata_int

_EXPERT_PATTERNS = (
    "ffn_gate_exps",
    "ffn_up_exps",
    "ffn_down_exps",
    ".switch_mlp.",
    ".experts.",
)

_QWEN35_TENSOR_SUFFIXES = {
    "attn_qkv": "linear_attn.in_proj_qkv.weight",
    "attn_gate": "linear_attn.in_proj_z.weight",
    "ssm_conv1d": "linear_attn.conv1d.weight",
    "ssm_dt": "linear_attn.dt_bias",
    "ssm_a": "linear_attn.A_log",
    "ssm_beta": "linear_attn.in_proj_b.weight",
    "ssm_alpha": "linear_attn.in_proj_a.weight",
    "ssm_norm": "linear_attn.norm.weight",
    "ssm_out": "linear_attn.out_proj.weight",
}


class Qwen2Adapter(ModelAdapter):
    """Dense Qwen2 / Qwen2.5 adapter."""

    name = "qwen2"
    arch_ids = ("qwen2",)
    hf_model_types: ClassVar[dict[str, str]] = {"qwen2": "qwen2"}
    direct_quant_supported = True
    rope_scaling_supported = True
    preserve = PreservePolicy(supported=True)

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        return map_llama_tensor_name(gguf_name)


class Qwen3Adapter(ModelAdapter):
    """Dense Qwen3 adapter (fail-closed on MoE expert tensors)."""

    name = "qwen3"
    arch_ids = ("qwen3",)
    hf_model_types: ClassVar[dict[str, str]] = {"qwen3": "qwen3"}
    strict_tensors = True
    rope_scaling_supported = True
    preserve = PreservePolicy(supported=True)

    def validate_variant(self, reader: GGUFReader, arch: str) -> str | None:
        if any(
            any(pattern in tensor.name for pattern in _EXPERT_PATTERNS)
            for tensor in reader.tensors
        ):
            return (
                f"The {arch} adapter supports dense layouts only; MoE expert tensors "
                "are not supported."
            )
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
        hidden_size = int(config["hidden_size"])
        num_heads = int(config["num_attention_heads"])
        config["head_dim"] = (
            get_metadata_int(reader, f"{arch}.attention.key_length")
            or hidden_size // num_heads
        )
        config["attention_bias"] = False
        return config

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        return map_llama_tensor_name(gguf_name)


class Qwen35Adapter(ModelAdapter):
    """Dense Qwen3.5 / Qwen3.6 / Qwen3.8 hybrid-attention (Gated DeltaNet + full attn)."""

    name = "qwen35"
    arch_ids = tuple(sorted(QWEN35_ARCHES))
    hf_model_types: ClassVar[dict[str, str]] = {aid: "qwen3_5" for aid in QWEN35_ARCHES}
    strict_tensors = True
    hybrid = HybridAttentionContract(
        attention_types=("full_attention", "linear_attention"),
        float_only_patterns=("ssm_conv1d", "ssm_dt", "ssm_a", "ssm_norm"),
    )
    preserve = PreservePolicy(supported=True)

    def validate_variant(self, reader: GGUFReader, arch: str) -> str | None:
        if any(
            any(pattern in tensor.name for pattern in _EXPERT_PATTERNS)
            for tensor in reader.tensors
        ):
            return (
                f"The {arch} adapter supports dense layouts only; MoE expert tensors "
                "are not supported."
            )
        return None

    def prepare_config_reader(
        self, reader: GGUFReader, arch: str
    ) -> tuple[GGUFReader, str]:
        if arch != "qwen35":
            return alias_metadata_reader(reader, arch, "qwen35"), arch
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
        rope_theta = config["rope_theta"]
        config["model_type"] = "qwen3_5"
        config["architectures"] = ["Qwen3_5ForCausalLM"]
        config["attention_bias"] = False
        config["head_dim"] = (
            get_metadata_int(reader, f"{arch}.attention.key_length")
            or hidden_size // num_heads
        )
        for suffix, config_key in (
            ("ssm.group_count", "linear_num_key_heads"),
            ("ssm.time_step_rank", "linear_num_value_heads"),
            ("ssm.state_size", "linear_key_head_dim"),
            ("ssm.conv_kernel", "linear_conv_kernel_dim"),
            ("full_attention_interval", "full_attention_interval"),
        ):
            value = get_metadata_int(reader, f"{arch}.{suffix}")
            if value is not None:
                config[config_key] = value
        inner_size = get_metadata_int(reader, f"{arch}.ssm.inner_size")
        value_heads = config.get("linear_num_value_heads")
        if inner_size is not None and value_heads:
            if inner_size % value_heads:
                raise ValueError(
                    "Qwen3.5 SSM inner size is not divisible by value-head count"
                )
            config["linear_value_head_dim"] = inner_size // value_heads
        mrope = get_metadata_array_int(reader, f"{arch}.rope.dimension_sections")
        if len(mrope) == 4 and mrope[-1] == 0:
            mrope.pop()
        if mrope:
            if len(mrope) != 3 or any(section <= 0 for section in mrope):
                raise ValueError(
                    "Qwen3.5 requires three positive RoPE dimension sections"
                )
            config["rope_parameters"] = {
                "type": "default",
                "mrope_section": mrope,
                "rope_theta": rope_theta,
                "partial_rotary_factor": 0.25,
            }
        config["linear_num_key_heads"] = config.get("linear_num_key_heads", 16)
        config["linear_num_value_heads"] = config.get("linear_num_value_heads", 64)
        config["linear_key_head_dim"] = config.get("linear_key_head_dim", 128)
        config["linear_value_head_dim"] = config.get("linear_value_head_dim", 128)
        config["linear_conv_kernel_dim"] = config.get("linear_conv_kernel_dim", 4)
        config["full_attention_interval"] = config.get("full_attention_interval", 4)
        return config

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        match = re.fullmatch(r"blk\.(\d+)\.post_attention_norm\.weight", gguf_name)
        if match is not None:
            return f"model.layers.{match.group(1)}.post_attention_layernorm.weight"
        match = re.fullmatch(
            r"blk\.(\d+)\.(attn_qkv|attn_gate|ssm_conv1d|ssm_dt|ssm_a|"
            r"ssm_beta|ssm_alpha|ssm_norm|ssm_out)(?:\.weight|\.bias)?",
            gguf_name,
        )
        if match is not None:
            layer, source = match.groups()
            return f"model.layers.{layer}.{_QWEN35_TENSOR_SUFFIXES[source]}"
        return map_llama_tensor_name(gguf_name)

    def restore_tensor(
        self, gguf_name: str, arr: np.ndarray, arch: str
    ) -> np.ndarray:
        if re.fullmatch(r"blk\.\d+\.ssm_a", gguf_name):
            if np.any(~np.isfinite(arr)) or np.any(arr >= 0):
                raise ValueError("Qwen3.5 ssm_a must contain finite negative values")
            return cast(np.ndarray, np.log(-arr).astype(arr.dtype))
        if re.fullmatch(r"blk\.\d+\.ssm_conv1d\.weight", gguf_name) and arr.ndim == 2:
            return cast(np.ndarray, arr.reshape(arr.shape[0], arr.shape[1], 1))
        return arr

    def restore_layout(self, gguf_name: str, arch: str) -> str:
        if re.fullmatch(r"blk\.\d+\.ssm_conv1d\.weight", gguf_name):
            return "reshaped"
        return "identity"


class Qwen35MoEAdapter(Qwen35Adapter):
    """Qwen3.5 MoE hybrid-attention adapter (Gated DeltaNet + switch_mlp + shared expert)."""

    name = "qwen35moe"
    arch_ids = ("qwen35moe",)
    hf_model_types: ClassVar[dict[str, str]] = {"qwen35moe": "qwen3_5_moe"}
    strict_tensors = True
    direct_quant_supported = True
    moe = MoEContract(
        router_source="ffn_gate_inp.weight",
        router_target="mlp.gate.weight",
        experts_target_prefix="mlp.switch_mlp",
        shared_expert_prefix="mlp.shared_expert",
        shared_expert_gate="mlp.shared_expert_gate.weight",
    )
    preserve = PreservePolicy(supported=True)

    def validate_variant(self, reader: GGUFReader, arch: str) -> str | None:
        return None

    def prepare_config_reader(
        self, reader: GGUFReader, arch: str
    ) -> tuple[GGUFReader, str]:
        if arch != "qwen35moe":
            return alias_metadata_reader(reader, arch, "qwen35moe"), arch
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
        config = super().override_config(
            reader,
            arch,
            config,
            ffn_size=ffn_size,
            shared_ffn_size=shared_ffn_size,
            strict=strict,
        )
        num_experts = get_metadata_int(reader, f"{arch}.expert_count") or 64
        num_experts_per_tok = get_metadata_int(reader, f"{arch}.expert_used_count") or 8
        config.update({
            "model_type": "qwen3_5_moe",
            "architectures": ["Qwen3_5MoeForCausalLM"],
            "num_experts": num_experts,
            "num_experts_per_tok": num_experts_per_tok,
            "moe_intermediate_size": ffn_size,
            "shared_expert_intermediate_size": shared_ffn_size,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
        })
        return config

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        match = re.fullmatch(r"blk\.(\d+)\.(.+)", gguf_name)
        if match is not None:
            layer_idx, rest = match.groups()
            moe_suffix = {
                "ffn_gate_inp.weight": "mlp.gate.weight",
                "ffn_gate_exps.weight": "mlp.switch_mlp.gate_proj.weight",
                "ffn_up_exps.weight": "mlp.switch_mlp.up_proj.weight",
                "ffn_down_exps.weight": "mlp.switch_mlp.down_proj.weight",
                "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
                "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
                "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
                "ffn_gate_inp_shexp.weight": "mlp.shared_expert_gate.weight",
            }.get(rest)
            if moe_suffix is not None:
                return f"model.layers.{layer_idx}.{moe_suffix}"
        return super().map_tensor_name(gguf_name, arch)


class Qwen2MoEAdapter(ModelAdapter):
    """Qwen2-MoE (Qwen1.5-MoE) adapter with shared expert + shared expert gate."""

    name = "qwen2moe"
    arch_ids = ("qwen2moe",)
    hf_model_types: ClassVar[dict[str, str]] = {"qwen2moe": "qwen2_moe"}
    direct_quant_supported = True
    rope_scaling_supported = True
    moe = MoEContract(
        router_source="ffn_gate_inp.weight",
        router_target="mlp.gate.weight",
        experts_target_prefix="mlp.switch_mlp",
        shared_expert_prefix="mlp.shared_expert",
        shared_expert_gate="mlp.shared_expert_gate.weight",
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
        num_experts = get_metadata_int(reader, f"{arch}.expert_count") or 8
        num_experts_per_tok = get_metadata_int(reader, f"{arch}.expert_used_count") or 2
        config.update({
            "model_type": "qwen2_moe",
            "num_experts": num_experts,
            "num_experts_per_tok": num_experts_per_tok,
            "moe_intermediate_size": ffn_size,
            "norm_topk_prob": False,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
            "shared_expert_intermediate_size": shared_ffn_size,
            "output_router_logits": False,
            "router_aux_loss_coef": 0.001,
        })
        for suffix, config_key, metadata_key, stacked in (
            ("exps", "moe_intermediate_size", "expert_feed_forward_length", True),
            ("shexp", "shared_expert_intermediate_size", "expert_shared_feed_forward_length", False),
        ):
            dimensions = set()
            for tensor in reader.tensors:
                match = re.fullmatch(
                    rf"blk\.\d+\.ffn_(gate|up|down)_{suffix}\.weight", tensor.name
                )
                if match is None:
                    continue
                shape = tuple(int(dim) for dim in tensor.shape)
                if len(shape) != (3 if stacked else 2):
                    raise ValueError(
                        f"Invalid Qwen2MoE tensor shape: {tensor.name}: {shape}"
                    )
                dimensions.add(shape[0] if match.group(1) == "down" else shape[1])
            if len(dimensions) > 1:
                raise ValueError(
                    f"Inconsistent Qwen2MoE {config_key}: {sorted(dimensions)}"
                )
            if dimensions:
                inferred = dimensions.pop()
                declared = get_metadata_int(reader, f"{arch}.{metadata_key}")
                if declared is not None and declared != inferred:
                    raise ValueError(
                        f"Qwen2MoE {metadata_key} disagrees with tensor shapes"
                    )
                config[config_key] = inferred
        return config

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        match = re.fullmatch(
            r"blk\.(\d+)\.ffn_(gate|up|down|gate_inp)_shexp\.weight", gguf_name
        )
        if match is not None:
            layer, projection = match.groups()
            suffix = (
                "shared_expert_gate.weight"
                if projection == "gate_inp"
                else f"shared_expert.{projection}_proj.weight"
            )
            return f"model.layers.{layer}.mlp.{suffix}"
        return map_llama_tensor_name(gguf_name)

    def restore_tensor(
        self, gguf_name: str, arr: np.ndarray, arch: str
    ) -> np.ndarray:
        if re.fullmatch(r"blk\.\d+\.ffn_gate_inp_shexp\.weight", gguf_name):
            return arr.reshape(1, -1)
        return arr

    def restore_layout(self, gguf_name: str, arch: str) -> str:
        if re.fullmatch(r"blk\.\d+\.ffn_gate_inp_shexp\.weight", gguf_name):
            return "reshaped"
        return "identity"

    def plan_tensor_emit(
        self,
        gguf_name: str,
        arr: np.ndarray,
        arch: str,
        state: TransformState,
    ) -> list[tuple[str, np.ndarray]]:
        arr = self.restore_tensor(gguf_name, arr, arch)
        return [(self.map_tensor_name_checked(gguf_name, arch), arr)]


class Qwen3MoEAdapter(ModelAdapter):
    """Qwen3-MoE adapter (stacked switch_mlp experts, normalized top-k probs)."""

    name = "qwen3moe"
    arch_ids = ("qwen3moe",)
    hf_model_types: ClassVar[dict[str, str]] = {"qwen3moe": "qwen3_moe"}
    direct_quant_supported = True
    rope_scaling_supported = True
    moe = MoEContract(
        router_source="ffn_gate_inp.weight",
        router_target="mlp.gate.weight",
        experts_target_prefix="mlp.switch_mlp",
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
        num_experts = get_metadata_int(reader, f"{arch}.expert_count") or 8
        num_experts_per_tok = get_metadata_int(reader, f"{arch}.expert_used_count") or 2
        head_dim = (
            get_metadata_int(reader, f"{arch}.attention.key_length")
            or get_metadata_int(reader, f"{arch}.attention.value_length")
            or (hidden_size // num_heads)
        )
        config.update({
            "model_type": "qwen3_moe",
            "num_experts": num_experts,
            "num_experts_per_tok": num_experts_per_tok,
            "moe_intermediate_size": ffn_size,
            "norm_topk_prob": True,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
            "head_dim": head_dim,
            "shared_expert_intermediate_size": shared_ffn_size,
            "output_router_logits": False,
            "router_aux_loss_coef": 0.001,
        })
        return config

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        return map_llama_tensor_name(gguf_name)


class QwenVLTextAdapter(ModelAdapter):
    """Qwen2-VL / Qwen3-VL text-encoder extraction adapter."""

    name = "qwen_vl_text"
    arch_ids = tuple(sorted(QWEN_VL_TEXT_ARCHES))
    hf_model_types: ClassVar[dict[str, str]] = {
        arch: ("qwen3_vl_text" if "3" in arch else "qwen2_vl_text")
        for arch in QWEN_VL_TEXT_ARCHES
    }
    direct_quant_supported = True

    def build_full_config(
        self, reader: GGUFReader, arch: str, dtype: str = "float16", *, strict: bool = False
    ) -> dict[str, Any] | None:
        return Qwen3VLTextEncoderConverter.build_config(reader, arch, dtype)

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        return Qwen3VLTextEncoderConverter.map_tensor_name(gguf_name)
