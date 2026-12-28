"""MLA + MoE adapters: DeepSeek-V2/V3, GLM-4 MoE, and GLM-DSA (GLM-5.2)."""

from __future__ import annotations

import re
from typing import Any, ClassVar, cast

import numpy as np
from gguf import GGUFReader

from .base import (
    HybridAttentionContract,
    ModelAdapter,
    MoEContract,
    TransformState,
)
from .llama import map_llama_tensor_name
from .metadata import (
    get_metadata_array_str,
    get_metadata_float,
    get_metadata_int,
    get_metadata_str,
)

_MLA_ATTN_MAP = {
    "attn_q_a": "q_a_proj",
    "attn_q_a_norm": "q_a_layernorm",
    "attn_q_b": "q_b_proj",
    "attn_kv_a_mqa": "kv_a_proj_with_mqa",
    "attn_kv_a_norm": "kv_a_layernorm",
    "attn_kv_b": "kv_b_proj",
    "attn_out": "o_proj",
}

_INDEXER_FRAG_MAP = {
    "attn_q_b": "wq_b",
    "attn_k": "wk",
    "proj": "weights_proj",
}


def map_mla_tensor_name(gguf_name: str) -> str | None:
    """Map MLA-family tensor names (DeepSeek-V2/V3, GLM-4 MoE, GLM-DSA)."""
    if gguf_name == "token_embd.weight":
        return "model.embed_tokens.weight"
    if gguf_name == "output.weight":
        return "lm_head.weight"
    if gguf_name == "output_norm.weight":
        return "model.norm.weight"

    if not gguf_name.startswith("blk."):
        return None
    parts = gguf_name.split(".", 2)
    if len(parts) < 3:
        return None
    layer_idx, rest = parts[1], parts[2]

    for src, dst in _MLA_ATTN_MAP.items():
        if rest == f"{src}.weight":
            return f"model.layers.{layer_idx}.self_attn.{dst}.weight"

    if rest.startswith("indexer."):
        sub = rest[len("indexer."):]
        suffix = None
        for sfx in (".weight", ".bias"):
            if sub.endswith(sfx):
                frag, suffix = sub[: -len(sfx)], sfx[1:]
                break
        if suffix is None:
            return None
        if frag == "k_norm":
            return f"model.layers.{layer_idx}.self_attn.indexer.k_norm.{suffix}"
        if frag in _INDEXER_FRAG_MAP:
            return (
                f"model.layers.{layer_idx}.self_attn.indexer."
                f"{_INDEXER_FRAG_MAP[frag]}.{suffix}"
            )
        return None

    m = re.match(r"ffn_(gate|up|down)_shexp\.weight$", rest)
    if m:
        return f"model.layers.{layer_idx}.mlp.shared_experts.{m.group(1)}_proj.weight"

    if rest == "exp_probs_b":
        return f"model.layers.{layer_idx}.mlp.gate.e_score_correction_bias"

    if rest == "nextn_shared_head_norm.weight":
        return f"model.layers.{layer_idx}.shared_head.norm.weight"

    return None


def reconstruct_kv_b(
    k_b: np.ndarray, v_b: np.ndarray, n_heads: int, dk_nope: int, dv: int
) -> np.ndarray:
    """Reconstruct HF ``kv_b_proj`` from GGUF split ``attn_k_b`` / ``attn_v_b``."""
    if k_b.ndim != 2 or v_b.ndim != 2:
        raise ValueError(
            f"kv_b reconstruction expects 2D k_b/v_b, got {k_b.ndim}D/{v_b.ndim}D"
        )
    kv_lora = k_b.shape[1]
    if v_b.shape[1] != kv_lora:
        raise ValueError(f"kv_lora mismatch: k_b has {kv_lora}, v_b has {v_b.shape[1]}")
    k = k_b.reshape(n_heads, dk_nope, kv_lora)
    v = v_b.reshape(n_heads, dv, kv_lora)
    kv = np.concatenate([k, v], axis=1)
    return cast(np.ndarray, kv.reshape(n_heads * (dk_nope + dv), kv_lora).astype(k_b.dtype))


class _MLABaseAdapter(ModelAdapter):
    """Shared MLA tensor mapping and split ``k_b``/``v_b`` reconstruction."""

    direct_quant_supported = True
    hybrid = HybridAttentionContract(attention_types=("mla",))

    def map_tensor_name(self, gguf_name: str, arch: str) -> str:
        mapped = map_mla_tensor_name(gguf_name)
        if mapped is not None:
            return mapped
        return map_llama_tensor_name(gguf_name)

    def _plan_split_kv_b(
        self, gguf_name: str, arr: np.ndarray, state: TransformState
    ) -> list[tuple[str, np.ndarray]] | None:
        m = re.match(r"blk\.(\d+)\.attn_(k_b|v_b)(?:\.weight)?$", gguf_name)
        if m is None:
            return None
        layer_idx = m.group(1)
        which = "k" if m.group(2) == "k_b" else "v"
        buf = state.pending_kv_b.setdefault(layer_idx, {})
        buf[which] = arr
        if "k" in buf and "v" in buf:
            combined = reconstruct_kv_b(
                buf["k"],
                buf["v"],
                state.dims["num_heads"],
                state.dims["qk_nope_head_dim"],
                state.dims["v_head_dim"],
            )
            del state.pending_kv_b[layer_idx]
            return [(f"model.layers.{layer_idx}.self_attn.kv_b_proj.weight", combined)]
        return []

    def plan_tensor_emit(
        self,
        gguf_name: str,
        arr: np.ndarray,
        arch: str,
        state: TransformState,
    ) -> list[tuple[str, np.ndarray]]:
        arr = self.restore_tensor(gguf_name, arr, arch)
        kv_b = self._plan_split_kv_b(gguf_name, arr, state)
        if kv_b is not None:
            return kv_b
        return [(self.map_tensor_name_checked(gguf_name, arch), arr)]


class DeepSeekAdapter(_MLABaseAdapter):
    """DeepSeek-V2 and DeepSeek-V3 MLA + MoE adapter."""

    name = "deepseek"
    arch_ids = ("deepseek2", "deepseek3")
    hf_model_types: ClassVar[dict[str, str]] = {
        "deepseek2": "deepseek_v2",
        "deepseek3": "deepseek_v3",
    }
    moe = MoEContract(
        router_source="ffn_gate_inp.weight",
        router_target="mlp.gate.weight",
        experts_target_prefix="mlp.switch_mlp",
        shared_expert_prefix="mlp.shared_experts",
    )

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
        num_experts = get_metadata_int(reader, f"{arch}.expert_count") or 8
        num_experts_per_tok = get_metadata_int(reader, f"{arch}.expert_used_count") or 2
        config.update({
            "model_type": self.hf_model_type(arch),
            "num_experts": num_experts,
            "num_experts_per_tok": num_experts_per_tok,
            "moe_intermediate_size": ffn_size,
            "norm_topk_prob": False,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
        })

        if arch == "deepseek3":
            head_dim = (
                get_metadata_int(reader, f"{arch}.attention.key_length")
                or get_metadata_int(reader, f"{arch}.attention.value_length")
                or (hidden_size // num_heads)
            )
            config["head_dim"] = head_dim
            config["shared_expert_intermediate_size"] = shared_ffn_size
            config["output_router_logits"] = False
            config["router_aux_loss_coef"] = 0.001
            return config

        # DeepSeek-V2 strict metadata validation
        def required_int(key: str) -> int:
            value = get_metadata_int(reader, f"{arch}.{key}")
            if value is None or value <= 0:
                raise ValueError(f"DeepSeek-V2 requires positive {key} metadata")
            return value

        rotary_dim = required_int("rope.dimension_count")
        key_dim = required_int("attention.key_length")
        if rotary_dim >= key_dim:
            raise ValueError(
                "DeepSeek-V2 rotary dimension must be smaller than key length"
            )
        dense_layers = get_metadata_int(reader, f"{arch}.leading_dense_block_count")
        dense_layers = 0 if dense_layers is None else dense_layers
        if not 0 <= dense_layers <= num_layers:
            raise ValueError("DeepSeek-V2 leading dense block count is out of range")
        shared_experts = get_metadata_int(reader, f"{arch}.expert_shared_count")
        if shared_experts is not None and shared_experts < 0:
            raise ValueError("DeepSeek-V2 shared expert count must be nonnegative")
        query_rank = get_metadata_int(reader, f"{arch}.attention.q_lora_rank")
        if query_rank is not None and query_rank <= 0:
            raise ValueError(
                "DeepSeek-V2 query LoRA rank must be positive when present"
            )
        routed_scale = get_metadata_float(reader, f"{arch}.expert_weights_scale")
        routed_scale = 1.0 if routed_scale is None else routed_scale
        if not np.isfinite(routed_scale) or routed_scale <= 0:
            raise ValueError(
                "DeepSeek-V2 expert weights scale must be finite and positive"
            )
        config.update({
            "intermediate_size": required_int("feed_forward_length"),
            "moe_intermediate_size": required_int("expert_feed_forward_length"),
            "n_routed_experts": required_int("expert_count"),
            "n_shared_experts": shared_experts or None,
            "first_k_dense_replace": dense_layers,
            "q_lora_rank": query_rank,
            "kv_lora_rank": required_int("attention.kv_lora_rank"),
            "qk_rope_head_dim": rotary_dim,
            "qk_nope_head_dim": key_dim - rotary_dim,
            "v_head_dim": required_int("attention.value_length"),
            "routed_scaling_factor": routed_scale,
            "topk_method": "greedy",
        })
        scaling_type = get_metadata_str(reader, f"{arch}.rope.scaling.type")
        if scaling_type not in (None, "none", "yarn"):
            raise ValueError(
                f"Unsupported DeepSeek-V2 rope scaling type: {scaling_type!r}"
            )
        config["rope_scaling"] = {"type": "yarn", "factor": 1.0}
        if scaling_type == "yarn":
            factor = get_metadata_float(reader, f"{arch}.rope.scaling.factor")
            log_multiplier = get_metadata_float(
                reader, f"{arch}.rope.scaling.yarn_log_multiplier"
            )
            log_multiplier = 0.1 if log_multiplier is None else log_multiplier
            if factor is None or not np.isfinite(factor) or factor <= 0:
                raise ValueError("DeepSeek-V2 YaRN factor must be finite and positive")
            if not np.isfinite(log_multiplier) or log_multiplier < 0:
                raise ValueError(
                    "DeepSeek-V2 YaRN log multiplier must be finite and nonnegative"
                )
            config["rope_scaling"].update({
                "factor": factor,
                "original_max_position_embeddings": required_int(
                    "rope.scaling.original_context_length"
                ),
                "mscale": log_multiplier / 0.1,
                "mscale_all_dim": log_multiplier / 0.1,
            })
        return config


class GLM4MoEAdapter(_MLABaseAdapter):
    """GLM-4 MoE adapter."""

    name = "glm4moe"
    arch_ids = ("glm4moe",)
    hf_model_types: ClassVar[dict[str, str]] = {"glm4moe": "glm4_moe"}
    moe = MoEContract(
        router_source="ffn_gate_inp.weight",
        router_target="mlp.gate.weight",
        experts_target_prefix="mlp.switch_mlp",
        shared_expert_prefix="mlp.shared_experts",
    )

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
            "model_type": "glm4_moe",
            "num_experts": num_experts,
            "num_experts_per_tok": num_experts_per_tok,
            "moe_intermediate_size": ffn_size,
            "norm_topk_prob": False,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
        })
        return config


def build_glm_dsa_config(reader: GGUFReader, config: dict[str, Any]) -> dict[str, Any]:
    """Add GLM-5.2 (glm-dsa) specific fields: MLA + DSA indexer + MoE + MTP + IndexShare."""
    arch = "glm-dsa"

    hidden = (
        get_metadata_int(reader, f"{arch}.embedding_length")
        or get_metadata_int(reader, "llama.embedding_length")
        or config["hidden_size"]
    )
    n_heads = (
        get_metadata_int(reader, f"{arch}.attention.head_count")
        or get_metadata_int(reader, "llama.attention.head_count")
        or config["num_attention_heads"]
    )
    config["hidden_size"] = hidden
    config["num_attention_heads"] = n_heads

    total_blocks = (
        get_metadata_int(reader, f"{arch}.block_count")
        or get_metadata_int(reader, "llama.block_count")
        or config["num_hidden_layers"]
    )
    num_nextn = (
        get_metadata_int(reader, f"{arch}.nextn_predict_layers")
        or get_metadata_int(reader, f"{arch}.num_nextn_predict_layers")
        or 1
    )
    num_hidden = total_blocks - num_nextn
    if num_hidden < 1:
        num_hidden = total_blocks
        num_nextn = 0
    config["num_hidden_layers"] = num_hidden
    config["num_nextn_predict_layers"] = num_nextn

    qk_nope = get_metadata_int(reader, f"{arch}.attention.qk_nope_head_dim") or 192
    qk_rope = get_metadata_int(reader, f"{arch}.attention.qk_rope_head_dim") or 64
    v_head = (
        get_metadata_int(reader, f"{arch}.attention.value_length")
        or get_metadata_int(reader, f"{arch}.attention.v_head_dim")
        or qk_nope
    )
    config["q_lora_rank"] = get_metadata_int(reader, f"{arch}.attention.q_lora_rank") or 2048
    config["kv_lora_rank"] = get_metadata_int(reader, f"{arch}.attention.kv_lora_rank") or 512
    config["qk_nope_head_dim"] = qk_nope
    config["qk_rope_head_dim"] = qk_rope
    config["qk_head_dim"] = qk_nope + qk_rope
    config["v_head_dim"] = v_head
    config["head_dim"] = qk_nope
    config["rope_interleave"] = True
    config["partial_rotary_factor"] = qk_rope / (qk_nope + qk_rope)

    n_experts = get_metadata_int(reader, f"{arch}.expert_count") or 256
    n_shared = get_metadata_int(reader, f"{arch}.expert_shared_count") or 1
    n_per_tok = get_metadata_int(reader, f"{arch}.expert_used_count") or 8
    moe_ffn = (
        get_metadata_int(reader, f"{arch}.expert_feed_forward_length")
        or get_metadata_int(reader, f"{arch}.moe_intermediate_size")
        or 2048
    )
    dense_ffn = get_metadata_int(reader, f"{arch}.feed_forward_length") or (hidden * 4)
    config["num_experts"] = n_experts
    config["num_experts_per_tok"] = n_per_tok
    config["n_shared_experts"] = n_shared
    config["moe_intermediate_size"] = moe_ffn
    config["intermediate_size"] = dense_ffn
    config["first_k_dense_replace"] = get_metadata_int(reader, f"{arch}.first_k_dense_replace") or 3
    config["topk_method"] = "noaux_tc"
    config["scoring_func"] = "sigmoid"
    config["norm_topk_prob"] = True
    config["routed_scaling_factor"] = (
        get_metadata_float(reader, f"{arch}.routed_scaling_factor") or 2.5
    )
    config["n_group"] = get_metadata_int(reader, f"{arch}.n_group") or 1
    config["topk_group"] = get_metadata_int(reader, f"{arch}.topk_group") or 1
    config["moe_layer_freq"] = 1
    config["decoder_sparse_step"] = 1
    config["mlp_only_layers"] = []

    config["index_head_dim"] = get_metadata_int(reader, f"{arch}.attention.index_head_dim") or 128
    config["index_n_heads"] = (
        get_metadata_int(reader, f"{arch}.attention.index_head_count")
        or get_metadata_int(reader, f"{arch}.attention.index_n_heads")
        or 32
    )
    config["index_topk"] = (
        get_metadata_int(reader, f"{arch}.attention.index_top_k")
        or get_metadata_int(reader, f"{arch}.attention.index_topk")
        or 2048
    )
    indexer_types = get_metadata_array_str(reader, f"{arch}.attention.indexer_types")
    if indexer_types:
        config["indexer_types"] = indexer_types
    mlp_layer_types = get_metadata_array_str(reader, f"{arch}.mlp_layer_types")
    if mlp_layer_types:
        config["mlp_layer_types"] = mlp_layer_types
    config["index_share_for_mtp_iteration"] = bool(
        get_metadata_int(reader, f"{arch}.index_share_for_mtp_iteration") or 0
    )

    config["tie_word_embeddings"] = False
    config["attention_bias"] = False
    config["model_type"] = "glm_moe_dsa"
    config["architectures"] = ["GlmMoeDsaForCausalLM"]
    return config


class GLMDSAAdapter(_MLABaseAdapter):
    """GLM-5.2 (glm-dsa): MLA + DSA lightning indexer + MoE (per-expert split)."""

    name = "glm-dsa"
    arch_ids = ("glm-dsa",)
    hf_model_types: ClassVar[dict[str, str]] = {"glm-dsa": "glm_moe_dsa"}
    hybrid = HybridAttentionContract(attention_types=("mla", "dsa_indexer"))
    moe = MoEContract(
        router_source="ffn_gate_inp.weight",
        router_target="mlp.gate.weight",
        experts_target_prefix="mlp.experts",
        shared_expert_prefix="mlp.shared_experts",
        stacked_experts=False,
        split_stacked_to_per_expert=True,
    )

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
        return build_glm_dsa_config(reader, config)

    def plan_tensor_emit(
        self,
        gguf_name: str,
        arr: np.ndarray,
        arch: str,
        state: TransformState,
    ) -> list[tuple[str, np.ndarray]]:
        arr = self.restore_tensor(gguf_name, arr, arch)
        kv_b = self._plan_split_kv_b(gguf_name, arr, state)
        if kv_b is not None:
            return kv_b
        m = re.match(r"blk\.(\d+)\.ffn_(gate|up|down)_exps(?:\.weight)?$", gguf_name)
        if m and arr.ndim == 3:
            layer_idx, kind = m.group(1), m.group(2)
            return [
                (f"model.layers.{layer_idx}.mlp.experts.{e}.{kind}_proj.weight", arr[e])
                for e in range(arr.shape[0])
            ]
        return [(self.map_tensor_name_checked(gguf_name, arch), arr)]
