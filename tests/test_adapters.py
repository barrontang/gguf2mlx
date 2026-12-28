"""Tests for the modular ModelAdapter architecture and registry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from gguf import GGUFWriter
from safetensors import safe_open

from gguf2mlx import gguf2mlx as core
from gguf2mlx.adapters import (
    DEFAULT_REGISTRY,
    AdapterRegistry,
    HybridAttentionContract,
    ModelAdapter,
    MoEContract,
    PreservePolicy,
    get_adapter,
    register_adapter,
)
from gguf2mlx.adapters.llama import map_llama_tensor_name
from gguf2mlx.quantize import gguf_codes


def test_registry_derived_sets_match_core_constants() -> None:
    """Every capability set in gguf2mlx.py is derived from DEFAULT_REGISTRY."""
    assert DEFAULT_REGISTRY.convertible_arches == core.CONVERTIBLE_ARCHES
    assert DEFAULT_REGISTRY.strict_arches == core.STRICT_ADAPTER_ARCHES
    assert DEFAULT_REGISTRY.moe_arches == core.MOE_ARCHES
    assert DEFAULT_REGISTRY.direct_quant_arches == core.DIRECT_QUANT_SUPPORTED_ARCHES
    assert DEFAULT_REGISTRY.preserve_arches == core.PRESERVE_SOURCE_ARCHES
    assert DEFAULT_REGISTRY.preserve_arches == gguf_codes.PRESERVE_ARCHES
    assert DEFAULT_REGISTRY.llama_attention_arches == core.LLAMA_ATTENTION_ARCHES
    assert DEFAULT_REGISTRY.rope_scaling_arches == core.ROPE_SCALING_ARCHES


def test_moe_and_hybrid_adapters_declare_explicit_contracts() -> None:
    """Every MoE and hybrid-attention family exposes structured contract metadata."""
    for arch in ("qwen2moe", "qwen3moe", "mixtral", "deepseek2", "deepseek3", "glm4moe", "glm-dsa"):
        adapter = DEFAULT_REGISTRY.require(arch)
        assert adapter.moe is not None
        assert adapter.is_moe_arch() is True

    mixtral = DEFAULT_REGISTRY.require("mixtral")
    assert mixtral.moe is not None
    assert mixtral.moe.router_target == "block_sparse_moe.gate.weight"
    assert mixtral.moe.supports_per_expert_stacking is True
    assert mixtral.preserve.rotary_interleave_qk is True

    glm_dsa = DEFAULT_REGISTRY.require("glm-dsa")
    assert glm_dsa.moe is not None
    assert glm_dsa.moe.split_stacked_to_per_expert is True
    assert glm_dsa.hybrid is not None
    assert "dsa_indexer" in glm_dsa.hybrid.attention_types

    qwen35 = DEFAULT_REGISTRY.require("qwen35")
    assert qwen35.hybrid is not None
    assert "linear_attention" in qwen35.hybrid.attention_types
    assert "ssm_conv1d" in qwen35.hybrid.float_only_patterns
    assert qwen35.preserve.supported is True

    gemma4 = DEFAULT_REGISTRY.require("gemma4")
    assert gemma4.hybrid is not None
    assert "sliding_attention" in gemma4.hybrid.attention_types
    assert gemma4.moe is not None
    assert gemma4.moe.optional is True
    assert gemma4.is_moe_arch() is False


def test_registry_lifecycle_and_validation() -> None:
    registry = AdapterRegistry()

    class _EmptyAdapter(ModelAdapter):
        name = "empty"

    with pytest.raises(ValueError, match="at least one arch_id"):
        registry.register(_EmptyAdapter())

    class _DummyAdapter(ModelAdapter):
        name = "dummy"
        arch_ids = ("dummy_arch",)
        hf_model_types: ClassVar[dict[str, str]] = {"dummy_arch": "dummy_hf"}

        def map_tensor_name(self, gguf_name: str, arch: str) -> str:
            return map_llama_tensor_name(gguf_name)

    adapter = _DummyAdapter()
    registry.register(adapter)
    assert "dummy_arch" in registry
    assert registry.require("dummy_arch") is adapter

    with pytest.raises(ValueError, match="already registered"):
        registry.register(_DummyAdapter())

    replacement = _DummyAdapter()
    registry.register(replacement, replace=True)
    assert registry.require("dummy_arch") is replacement

    registry.unregister("dummy_arch")
    assert registry.get("dummy_arch") is None
    with pytest.raises(ValueError, match="No conversion adapter registered"):
        registry.require("dummy_arch")


def test_custom_hybrid_moe_adapter_converts_end_to_end(tmp_path: Path) -> None:
    """A new hybrid-attention MoE adapter works end-to-end without editing gguf2mlx.py."""
    arch_id = "test_hybrid_moe"

    class _SyntheticHybridMoEAdapter(ModelAdapter):
        name = arch_id
        arch_ids = (arch_id,)
        hf_model_types: ClassVar[dict[str, str]] = {arch_id: "synthetic_hybrid_moe"}
        strict_tensors = True
        moe = MoEContract(
            router_source="ffn_gate_inp.weight",
            router_target="mlp.gate.weight",
            experts_target_prefix="mlp.switch_mlp",
        )
        hybrid = HybridAttentionContract(
            attention_types=("full_attention", "linear_attention"),
            float_only_patterns=("lin_decay",),
        )
        preserve = PreservePolicy(supported=False)

        def override_config(
            self,
            reader: Any,
            arch: str,
            config: dict[str, Any],
            *,
            ffn_size: int,
            shared_ffn_size: int,
            strict: bool = False,
        ) -> dict[str, Any]:
            config["model_type"] = "synthetic_hybrid_moe"
            config["num_experts"] = 2
            config["num_experts_per_tok"] = 1
            config["layer_types"] = ["linear_attention"]
            return config

        def map_tensor_name(self, gguf_name: str, arch: str) -> str:
            if gguf_name == "blk.0.lin_decay.weight":
                return "model.layers.0.linear_attn.decay.weight"
            return map_llama_tensor_name(gguf_name)

    register_adapter(_SyntheticHybridMoEAdapter())
    try:
        assert get_adapter(arch_id) is not None
        gguf_path = tmp_path / "synthetic_hybrid_moe.gguf"
        out_dir = tmp_path / "mlx_out"

        writer = GGUFWriter(str(gguf_path), arch_id)
        writer.add_name("Synthetic Hybrid MoE")
        writer.add_uint32(f"{arch_id}.vocab_size", 16)
        writer.add_uint32(f"{arch_id}.embedding_length", 8)
        writer.add_uint32(f"{arch_id}.block_count", 1)
        writer.add_uint32(f"{arch_id}.attention.head_count", 2)
        writer.add_uint32(f"{arch_id}.attention.head_count_kv", 2)
        writer.add_uint32(f"{arch_id}.feed_forward_length", 16)
        writer.add_uint32(f"{arch_id}.context_length", 64)
        writer.add_uint32(f"{arch_id}.expert_count", 2)
        writer.add_uint32(f"{arch_id}.expert_used_count", 1)
        writer.add_token_list([f"t{i}" for i in range(16)])

        rng = np.random.default_rng(7)
        writer.add_tensor("token_embd.weight", rng.standard_normal((16, 8)).astype(np.float32))
        writer.add_tensor("output_norm.weight", np.ones((8,), dtype=np.float32))
        writer.add_tensor("blk.0.attn_norm.weight", np.ones((8,), dtype=np.float32))
        writer.add_tensor("blk.0.lin_decay.weight", np.full((8,), 0.5, dtype=np.float32))
        writer.add_tensor("blk.0.ffn_gate_inp.weight", rng.standard_normal((2, 8)).astype(np.float32))
        writer.add_tensor(
            "blk.0.ffn_gate_exps.weight", rng.standard_normal((2, 16, 8)).astype(np.float32)
        )
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        ok = core.convert(str(gguf_path), str(out_dir), dtype="float16")
        assert ok is True

        config = json.loads((out_dir / "config.json").read_text())
        assert config["model_type"] == "synthetic_hybrid_moe"
        assert config["num_experts"] == 2
        assert config["layer_types"] == ["linear_attention"]

        shards = sorted(out_dir.glob("*.safetensors"))
        assert len(shards) == 1
        with safe_open(str(shards[0]), framework="numpy") as handle:
            keys = set(handle.keys())
        assert "model.layers.0.linear_attn.decay.weight" in keys
        assert "model.layers.0.mlp.gate.weight" in keys
        assert "model.layers.0.mlp.switch_mlp.gate_proj.weight" in keys
    finally:
        DEFAULT_REGISTRY.unregister(arch_id)


@pytest.mark.parametrize("arch_id", ["qwen2moe", "qwen3moe"])
def test_moe_preserve_reuses_3d_expert_codes_and_protects_router(
    tmp_path: Path, arch_id: str
) -> None:
    """MoE preserve keeps 3D stacked experts quantized and keeps the router in float."""
    from gguf.constants import GGMLQuantizationType
    from gguf.quants import quantize

    gguf_path = tmp_path / f"{arch_id}.gguf"
    out_dir = tmp_path / f"{arch_id}_preserved"

    hidden, inter, experts = 256, 256, 2
    writer = GGUFWriter(str(gguf_path), arch_id)
    writer.add_name(f"Synthetic {arch_id}")
    writer.add_uint32(f"{arch_id}.vocab_size", 32)
    writer.add_uint32(f"{arch_id}.embedding_length", hidden)
    writer.add_uint32(f"{arch_id}.block_count", 1)
    writer.add_uint32(f"{arch_id}.attention.head_count", 4)
    writer.add_uint32(f"{arch_id}.attention.head_count_kv", 4)
    writer.add_uint32(f"{arch_id}.feed_forward_length", inter)
    writer.add_uint32(f"{arch_id}.expert_feed_forward_length", inter)
    writer.add_uint32(f"{arch_id}.expert_count", experts)
    writer.add_uint32(f"{arch_id}.expert_used_count", 1)
    writer.add_uint32(f"{arch_id}.context_length", 128)
    writer.add_token_list([f"t{i}" for i in range(32)])

    rng = np.random.default_rng(11)
    q40 = GGMLQuantizationType.Q4_0
    q80 = GGMLQuantizationType.Q8_0

    writer.add_tensor(
        "token_embd.weight",
        quantize(rng.standard_normal((32, hidden)).astype(np.float32), q80),
        raw_dtype=q80,
    )
    writer.add_tensor("output_norm.weight", np.ones((hidden,), dtype=np.float32))
    writer.add_tensor("blk.0.attn_norm.weight", np.ones((hidden,), dtype=np.float32))
    writer.add_tensor("blk.0.ffn_norm.weight", np.ones((hidden,), dtype=np.float32))
    writer.add_tensor(
        "blk.0.attn_q.weight",
        quantize(rng.standard_normal((hidden, hidden)).astype(np.float32), q40),
        raw_dtype=q40,
    )
    # Router quantized in source GGUF must be kept in float16, not quantized.
    writer.add_tensor(
        "blk.0.ffn_gate_inp.weight",
        quantize(rng.standard_normal((experts, hidden)).astype(np.float32), q80),
        raw_dtype=q80,
    )
    # 3D stacked experts: [experts, inter, hidden]
    for kind in ("gate", "up", "down"):
        arr = rng.standard_normal((experts, inter, hidden)).astype(np.float32)
        writer.add_tensor(
            f"blk.0.ffn_{kind}_exps.weight",
            quantize(arr, q40),
            raw_dtype=q40,
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    assert core.convert(str(gguf_path), str(out_dir), quant_source="preserve") is True

    report = json.loads((out_dir / "conversion_report.json").read_text())
    assert report["gates"] == {"weight": "pass", "preserve": "pass"}
    assert report["preserve"]["kept_float16"]["counts"]["moe_router_protected"] == 1
    assert report["preserve"]["preserved_by_qtype"]["Q4_0"] == 4

    shard = next(out_dir.glob("*.safetensors"))
    with safe_open(str(shard), framework="numpy") as handle:
        # Router stays float16 with no scales/biases
        router = handle.get_tensor("model.layers.0.mlp.gate.weight")
        assert router.dtype == np.float16
        assert router.shape == (experts, hidden)
        assert "model.layers.0.mlp.gate.scales" not in set(handle.keys())

        # Stacked experts keep 3D quantized layout for MLX QuantizedSwitchLinear
        exp_w = handle.get_tensor("model.layers.0.mlp.switch_mlp.gate_proj.weight")
        exp_s = handle.get_tensor("model.layers.0.mlp.switch_mlp.gate_proj.scales")
        exp_b = handle.get_tensor("model.layers.0.mlp.switch_mlp.gate_proj.biases")
        assert exp_w.dtype == np.uint32
        assert exp_w.shape == (experts, inter, hidden * 4 // 32)
        assert exp_s.shape == (experts, inter, hidden // 32)
        assert exp_b.shape == (experts, inter, hidden // 32)
