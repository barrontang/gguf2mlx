"""Hugging Face ``config.json`` assembly and llama3 RoPE table recovery."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from gguf import GGUFReader

from .adapters import DEFAULT_REGISTRY
from .adapters.metadata import (
    get_metadata_array_str,
    get_metadata_float,
    get_metadata_int,
    get_metadata_str,
)

# Plausible ``original_max_position_embeddings`` values for llama3 scaling.
_ROPE_ORIGINAL_CONTEXT_CANDIDATES = tuple(
    1024 * 2**power for power in range(9)  # 1024 .. 262144
)


def _rope_freq_multiplier(
    dim: int,
    base: float,
    factor: float,
    original_context: int,
    low_freq_factor: float = 1.0,
    high_freq_factor: float = 4.0,
) -> np.ndarray:
    """Reproduce llama.cpp's ``rope_freqs`` table for llama3 rope scaling.

    The tensor is a per-pair multiplier on ``base ** (arange(0, dim, 2) / dim)``:
    1.0 below the high-frequency wavelength, ``factor`` above the low-frequency
    one, and a smooth ramp in between. Deriving it is how we prove an inferred
    ``rope_scaling`` block matches the table the file actually shipped.
    """
    freqs = base ** (np.arange(0, dim, 2, dtype=np.float64) / dim)
    wavelen = 2 * np.pi * freqs
    low_wavelen = original_context / low_freq_factor
    high_wavelen = original_context / high_freq_factor
    multiplier = np.ones_like(freqs)
    multiplier[wavelen > low_wavelen] = factor
    middle = (wavelen > high_wavelen) & (wavelen < low_wavelen)
    if np.any(middle):
        smooth = (original_context / wavelen[middle] - low_freq_factor) / (
            high_freq_factor - low_freq_factor
        )
        multiplier[middle] = 1.0 / ((1.0 - smooth) / factor + smooth)
    return multiplier


def _rope_scaling_from_table(
    table: np.ndarray,
    dim: int,
    base: float,
    arch: str,
) -> dict[str, Any] | None:
    """Infer an HF ``rope_scaling`` block from a ``rope_freqs.weight`` tensor.

    llama.cpp carries llama3 scaling as a precomputed table instead of metadata
    keys, so a GGUF with the tensor has no ``*.rope.scaling.*`` fields at all.
    Dropping the tensor would silently leave plain RoPE in the config, and
    copying it is impossible (MLX has no per-pair frequency parameter). So the
    parameters are recovered and then *verified* by regenerating the table: an
    inference that does not reproduce the file bit-for-bit is rejected.
    """
    values = np.asarray(table, dtype=np.float64).reshape(-1)
    if values.size != dim // 2:
        raise ValueError(
            f"rope_freqs.weight has {values.size} values but the rotary dimension "
            f"is {dim} (expected {dim // 2})"
        )
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("rope_freqs.weight contains non-positive or non-finite values")
    if np.allclose(values, 1.0, rtol=0, atol=1e-5):
        return None  # plain RoPE; nothing to describe
    if arch not in DEFAULT_REGISTRY.rope_scaling_arches:
        raise ValueError(
            f"rope_freqs.weight is unsupported for {arch}: no rope_scaling block "
            "can carry it, so converting would rotate positions differently"
        )

    factor = float(values.max())
    rounded = round(factor)
    if rounded < 2 or abs(factor - rounded) > 1e-3 * rounded:
        raise ValueError(
            f"rope_freqs.weight implies a non-integer llama3 factor ({factor:.6g})"
        )

    matches = [
        original
        for original in _ROPE_ORIGINAL_CONTEXT_CANDIDATES
        if np.allclose(
            _rope_freq_multiplier(dim, base, float(rounded), original),
            values,
            rtol=1e-5,
            atol=1e-4,
        )
    ]
    if len(matches) != 1:
        raise ValueError(
            "rope_freqs.weight does not match llama3 rope scaling for any known "
            f"original context (factor={rounded}, candidates={matches or 'none'}); "
            "refusing to convert with a rope this file did not use"
        )

    return {
        "type": "llama3",
        "rope_type": "llama3",
        "factor": float(rounded),
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_max_position_embeddings": matches[0],
    }


def _rope_freqs_tensor(reader: GGUFReader) -> np.ndarray | None:
    """Return the ``rope_freqs.weight`` payload, if the file ships one."""
    for tensor in reader.tensors:
        if tensor.name == "rope_freqs.weight":
            return np.asarray(tensor.data).reshape(-1)
    return None


def build_config(
    reader: GGUFReader,
    arch: str,
    dtype: str = "float16",
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Build MLX-compatible config.json from GGUF metadata.

    ``strict`` is used by the conversion path: model dimensions that cannot be
    read from the GGUF must fail loudly instead of being replaced by plausible
    defaults (which silently produce an unloadable model). Callers that only
    inspect metadata keep the lenient behaviour.
    """
    from . import gguf2mlx as core

    requested_arch = arch
    adapter = DEFAULT_REGISTRY.get(requested_arch)
    if adapter is not None:
        full_config = adapter.build_full_config(reader, requested_arch, dtype, strict=strict)
        if full_config is not None:
            return full_config
        reader, arch = adapter.prepare_config_reader(reader, requested_arch)

    missing_keys: list[str] = []

    def _warn(key: str, value: Any) -> None:
        warnings.warn(f"  ⚠ '{key}' not found in GGUF metadata, using default: {value}")

    def _dimension(key: str, value: Any) -> None:
        """Record a defaulted model dimension; fatal when ``strict``."""
        if strict:
            missing_keys.append(key)
        else:
            _warn(key, value)

    def _first_int(suffix: str) -> int | None:
        val = get_metadata_int(reader, f"{arch}.{suffix}")
        if val is not None:
            return val
        return get_metadata_int(reader, f"llama.{suffix}")

    def _first_float(suffix: str) -> float | None:
        val = get_metadata_float(reader, f"{arch}.{suffix}")
        if val is not None:
            return val
        return get_metadata_float(reader, f"llama.{suffix}")

    # --- Basic params ---
    vocab_size = _first_int("vocab_size")
    # If vocab_size not in metadata, infer from tokenizer tokens
    if vocab_size is None:
        tokens = get_metadata_array_str(reader, "tokenizer.ggml.tokens")
        if tokens:
            vocab_size = len(tokens)
        else:
            vocab_size = 32000
            _dimension("vocab_size", 32000)

    hidden_size = _first_int("embedding_length")
    if hidden_size is None:
        hidden_size = 4096
        _dimension("embedding_length", 4096)

    num_layers = _first_int("block_count")
    if num_layers is None:
        num_layers = 32
        _dimension("block_count", 32)

    num_heads = _first_int("attention.head_count")
    if num_heads is None:
        num_heads = 32
        _dimension("head_count", 32)

    if missing_keys:
        raise ValueError(
            "GGUF metadata is missing required model dimensions: "
            + ", ".join(missing_keys)
            + f" (looked for '{arch}.<key>' and 'llama.<key>'). "
            "Refusing to guess values during conversion; re-export the file with "
            "llama.cpp's converter, or call build_config(strict=False) to inspect it anyway."
        )

    num_kv_heads_meta = _first_int("attention.head_count_kv")
    num_kv_heads = num_heads if num_kv_heads_meta is None else num_kv_heads_meta

    # MoE: expert feed-forward length may differ from shared FFN
    if arch in (
        "qwen2moe",
        "qwen3moe",
        "qwen35moe",
        "qwen3_5_moe",
        "gpt-oss",
        "deepseek2",
        "deepseek3",
        "glm4moe",
        "dbrx",
        "grok-1",
    ):
        expert_ffn = get_metadata_int(reader, f"{arch}.expert_feed_forward_length")
        if expert_ffn is None:
            expert_ffn = get_metadata_int(reader, f"{arch}.feed_forward_length")
        ffn_size = hidden_size * 4 if expert_ffn is None else expert_ffn
        # Shared expert FFN (if present)
        shared_ffn = get_metadata_int(reader, f"{arch}.expert_shared_feed_forward_length")
        shared_ffn_size = ffn_size if shared_ffn is None else shared_ffn
    else:
        fallback_ffn = _first_int("feed_forward_length")
        ffn_size = hidden_size * 4 if fallback_ffn is None else fallback_ffn
        shared_ffn_size = ffn_size

    ctx_length = _first_int("context_length")
    if ctx_length is None:
        ctx_length = 4096
        _warn("context_length", 4096)

    rope_theta = _first_float("rope.freq_base")
    if rope_theta is None:
        rope_theta = 10000.0

    norm_eps = _first_float("attention.layer_norm_rms_epsilon")
    if norm_eps is None:
        norm_eps = 1e-6

    # llama.cpp stores llama3 scaling as a precomputed table plus nothing else;
    # recover the HF spelling now so the tensor itself can be dropped later.
    rope_table = _rope_freqs_tensor(reader)
    table_rope_scaling = None
    if rope_table is not None:
        rope_dim = (
            get_metadata_int(reader, f"{arch}.rope.dimension_count")
            or get_metadata_int(reader, "llama.rope.dimension_count")
            or rope_table.size * 2
        )
        table_rope_scaling = _rope_scaling_from_table(
            rope_table, rope_dim, rope_theta, arch
        )

    file_type = get_metadata_int(reader, "general.file_type") or 1
    model_name = get_metadata_str(reader, "general.name") or "unknown"
    bos_id = get_metadata_int(reader, "tokenizer.ggml.bos_token_id")
    eos_id = get_metadata_int(reader, "tokenizer.ggml.eos_token_id")
    bos_id = 1 if bos_id is None else bos_id
    eos_id = 2 if eos_id is None else eos_id

    hf_model_type = (
        adapter.hf_model_type(requested_arch)
        if adapter is not None
        else core.ARCH_MAP.get(arch, arch)
    )

    # --- Build config ---
    # Detect tied embeddings (many Qwen, Gemma, etc. models have this)
    tensor_names = {tensor.name for tensor in reader.tensors}
    # A GGUF that omits ``output.weight`` is tied by construction: llama.cpp
    # reuses the token embedding as the output projection. Deriving this from
    # the tensor list (not a per-architecture guess) is what keeps Qwen3-0.6B
    # from being converted with an ``lm_head`` the file never had.
    if "token_embd.weight" in tensor_names and "output.weight" not in tensor_names:
        tie_embeddings = True
    elif "output.weight" in tensor_names:
        tie_embeddings = False
    else:
        tie_embeddings = arch in (
            "qwen2",
            "qwen2moe",
            "gemma",
            "gemma2",
            "gemma3",
            "olmo",
            "olmo2",
            "openelm",
        )

    # Detect attention bias. Gemma projections are bias-free; Phi-3 uses a fused,
    # bias-free QKV projection in MLX-LM.
    attention_bias = arch in ("qwen2", "qwen2moe")

    # Convert model_type to CamelCase architecture class name
    arch_class = "".join(part.capitalize() for part in hf_model_type.split("_")) + "ForCausalLM"

    config: dict[str, Any] = {
        "architectures": [arch_class],
        "model_type": hf_model_type,
        "hidden_size": hidden_size,
        "intermediate_size": ffn_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "max_position_embeddings": ctx_length,
        "rms_norm_eps": norm_eps,
        "rope_theta": rope_theta,
        "vocab_size": vocab_size,
        "hidden_act": "silu",
        "tie_word_embeddings": tie_embeddings,
        "attention_bias": attention_bias,
        "torch_dtype": dtype,
        "transformers_version": "4.50.0",
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        # Extra metadata from source GGUF
        "_gguf_architecture": arch,
        "_gguf_file_type": file_type,
        "_original_name": model_name,
    }
    if table_rope_scaling is not None:
        config["rope_scaling"] = table_rope_scaling

    # --- Architecture-specific overrides ---
    if adapter is not None:
        return adapter.override_config(
            reader,
            requested_arch,
            config,
            ffn_size=ffn_size,
            shared_ffn_size=shared_ffn_size,
            strict=strict,
        )

    # Inspection-only MoE architectures without a registered conversion adapter
    if arch in ("dbrx", "grok-1"):
        config["num_experts"] = get_metadata_int(reader, f"{arch}.expert_count") or 8
        config["num_experts_per_tok"] = (
            get_metadata_int(reader, f"{arch}.expert_used_count") or 2
        )
        config["moe_intermediate_size"] = ffn_size
        config["norm_topk_prob"] = False
        config["decoder_sparse_step"] = 1
        config["mlp_only_layers"] = []

    return config
