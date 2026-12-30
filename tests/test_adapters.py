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


def test_hybrid_float_only_contract_protects_quantized_ssm_tensors(tmp_path: Path) -> None:
    """Quantized hybrid state tensors matching HybridAttentionContract stay float."""
    from gguf.constants import GGMLQuantizationType
    from gguf.quants import quantize

    arch_id = "test_hybrid_preserve"

    class _HybridPreserveAdapter(ModelAdapter):
        name = arch_id
        arch_ids = (arch_id,)
        hf_model_types: ClassVar[dict[str, str]] = {arch_id: "test_hybrid"}
        strict_tensors = True
        hybrid = HybridAttentionContract(
            attention_types=("full_attention", "linear_attention"),
            float_only_patterns=("ssm_state",),
        )
        preserve = PreservePolicy(supported=True)

        def map_tensor_name(self, gguf_name: str, arch: str) -> str:
            if gguf_name == "blk.0.ssm_state.weight":
                return "model.layers.0.linear_attn.state.weight"
            return map_llama_tensor_name(gguf_name)

    register_adapter(_HybridPreserveAdapter())
    try:
        gguf_path = tmp_path / "hybrid.gguf"
        out_dir = tmp_path / "hybrid_out"
        hidden = 64
        writer = GGUFWriter(str(gguf_path), arch_id)
        writer.add_name("Hybrid Preserve")
        writer.add_uint32(f"{arch_id}.vocab_size", 16)
        writer.add_uint32(f"{arch_id}.embedding_length", hidden)
        writer.add_uint32(f"{arch_id}.block_count", 1)
        writer.add_uint32(f"{arch_id}.attention.head_count", 2)
        writer.add_uint32(f"{arch_id}.attention.head_count_kv", 2)
        writer.add_uint32(f"{arch_id}.feed_forward_length", hidden)
        writer.add_uint32(f"{arch_id}.context_length", 64)
        writer.add_token_list([f"t{i}" for i in range(16)])

        rng = np.random.default_rng(19)
        q40 = GGMLQuantizationType.Q4_0
        q80 = GGMLQuantizationType.Q8_0
        writer.add_tensor(
            "token_embd.weight",
            quantize(rng.standard_normal((16, hidden)).astype(np.float32), q80),
            raw_dtype=q80,
        )
        writer.add_tensor("output_norm.weight", np.ones((hidden,), dtype=np.float32))
        for proj in ("attn_q", "attn_k", "attn_v", "attn_output"):
            writer.add_tensor(
                f"blk.0.{proj}.weight",
                quantize(rng.standard_normal((hidden, hidden)).astype(np.float32), q40),
                raw_dtype=q40,
            )
        # Even though ssm_state is quantized Q8_0 in the GGUF, the hybrid contract keeps it float.
        writer.add_tensor(
            "blk.0.ssm_state.weight",
            quantize(rng.standard_normal((hidden, hidden)).astype(np.float32), q80),
            raw_dtype=q80,
        )
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        assert core.convert(str(gguf_path), str(out_dir), quant_source="preserve") is True
        report = json.loads((out_dir / "conversion_report.json").read_text())
        assert report["gates"] == {"weight": "pass", "preserve": "pass"}
        assert report["preserve"]["kept_float16"]["counts"]["hybrid_float_only"] == 1

        shard = next(out_dir.glob("*.safetensors"))
        with safe_open(str(shard), framework="numpy") as handle:
            keys = set(handle.keys())
            assert "model.layers.0.linear_attn.state.weight" in keys
            assert "model.layers.0.linear_attn.state.scales" not in keys
            assert handle.get_tensor("model.layers.0.linear_attn.state.weight").dtype == np.float16
            assert handle.get_tensor("model.layers.0.self_attn.q_proj.weight").dtype == np.uint32
    finally:
        DEFAULT_REGISTRY.unregister(arch_id)


def test_gemma4_hybrid_moe_preserve_and_non_affine_fail_closed(tmp_path: Path) -> None:
    """Gemma4 preserves 3D MoE experts, protects router, and leaves IQ/Q2_K float."""
    from gguf.constants import GGMLQuantizationType
    from gguf.quants import quantize

    gguf_path = tmp_path / "gemma4_moe.gguf"
    out_dir = tmp_path / "gemma4_out"
    hidden, inter, experts = 256, 256, 2

    writer = GGUFWriter(str(gguf_path), "gemma4")
    writer.add_name("Gemma4 Hybrid MoE")
    writer.add_uint32("gemma4.vocab_size", 32)
    writer.add_uint32("gemma4.embedding_length", hidden)
    writer.add_uint32("gemma4.block_count", 1)
    writer.add_uint32("gemma4.attention.head_count", 4)
    writer.add_uint32("gemma4.attention.head_count_kv", 2)
    writer.add_uint32("gemma4.feed_forward_length", inter)
    writer.add_uint32("gemma4.expert_feed_forward_length", inter)
    writer.add_uint32("gemma4.expert_count", experts)
    writer.add_uint32("gemma4.expert_used_count", 1)
    writer.add_uint32("gemma4.context_length", 128)
    writer.add_token_list([f"t{i}" for i in range(32)])

    rng = np.random.default_rng(23)
    q40 = GGMLQuantizationType.Q4_0
    q80 = GGMLQuantizationType.Q8_0
    writer.add_tensor(
        "token_embd.weight",
        quantize(rng.standard_normal((32, hidden)).astype(np.float32), q80),
        raw_dtype=q80,
    )
    writer.add_tensor("output_norm.weight", np.ones((hidden,), dtype=np.float32))
    writer.add_tensor("blk.0.attn_norm.weight", np.ones((hidden,), dtype=np.float32))
    writer.add_tensor(
        "blk.0.attn_q.weight",
        quantize(rng.standard_normal((hidden, hidden)).astype(np.float32), q40),
        raw_dtype=q40,
    )
    writer.add_tensor(
        "blk.0.ffn_gate_inp.weight",
        quantize(rng.standard_normal((experts, hidden)).astype(np.float32), q80),
        raw_dtype=q80,
    )
    for kind in ("gate", "up", "down"):
        writer.add_tensor(
            f"blk.0.ffn_{kind}_exps.weight",
            quantize(rng.standard_normal((experts, inter, hidden)).astype(np.float32), q40),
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

    shard = next(out_dir.glob("*.safetensors"))
    with safe_open(str(shard), framework="numpy") as handle:
        keys = set(handle.keys())
        assert "model.layers.0.router.proj.weight" in keys
        assert "model.layers.0.router.proj.scales" not in keys
        assert handle.get_tensor("model.layers.0.experts.switch_glu.gate_proj.weight").shape == (
            experts, inter, hidden * 4 // 32
        )


def test_vlm_preserve_supports_mixed_affine_widths(tmp_path: Path) -> None:
    """VLM preserve re-expresses Q8_0 + Q4_0 language projections with per-module widths."""
    from gguf.constants import GGMLQuantizationType
    from gguf.quants import quantize

    from tests.test_vlm_qwen2 import write_fixture

    fixture = write_fixture(tmp_path, k_quantized_source=True)
    # Build a second GGUF swapping attn_v to Q8_0 (exact 8-bit) alongside Q4_K projections.
    from gguf import GGUFReader

    reader = GGUFReader(str(fixture.main))
    mixed_gguf = tmp_path / "qwen2vl-mixed.gguf"
    writer = GGUFWriter(str(mixed_gguf), "qwen2vl")
    for key, field in reader.fields.items():
        if key == "general.architecture" or key.startswith("GGUF."):
            continue
        val = field.contents()
        if isinstance(val, str):
            writer.add_string(key, val)
        elif isinstance(val, bool):
            writer.add_bool(key, val)
        elif isinstance(val, int):
            writer.add_uint32(key, val)
        elif isinstance(val, float):
            writer.add_float32(key, val)
        elif isinstance(val, list) and val:
            writer.add_array(key, val)

    rng = np.random.default_rng(31)
    q80 = GGMLQuantizationType.Q8_0
    for tensor in reader.tensors:
        if tensor.name == "blk.0.attn_v.weight":
            shape = tuple(int(d) for d in reversed(tuple(tensor.shape)))
            writer.add_tensor(
                tensor.name,
                quantize(rng.standard_normal(shape).astype(np.float32), q80),
                raw_dtype=q80,
            )
        else:
            writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    out_dir = tmp_path / "vlm_mixed_out"
    assert core.convert(
        str(mixed_gguf),
        str(out_dir),
        "float16",
        mmproj=str(fixture.mmproj),
        hf_model=str(fixture.root),
        offline=True,
        quantize=True,
        direct_quant=True,
        preserve_source_quant=True,
    )
    config = json.loads((out_dir / "config.json").read_text())
    report = json.loads((out_dir / "vlm_conversion_report.json").read_text())
    assert report["quantization"]["method"] == "preserve_source_affine"
    policies = report["quantization"]["source_precision"]
    assert policies["language_model.model.layers.0.self_attn.v_proj"]["method"] == "repack_q8_0"
    assert policies["language_model.model.layers.0.self_attn.v_proj"]["bits"] == 8
    assert config["quantization"]["bits"] == 4
    assert config["quantization"]["language_model.model.layers.0.self_attn.v_proj"] == {
        "bits": 8,
        "group_size": 32,
        "mode": "affine",
    }
    # Inexact Q6_K stays float16 with explicit reason in VLM preserve mode.
    assert policies["language_model.model.layers.0.mlp.down_proj"]["method"] == "keep_float"
    assert (
        policies["language_model.model.layers.0.mlp.down_proj"]["reason"]
        == "sub_block_scales_disagree"
    )
    assert config["quantization"]["language_model.model.layers.0.mlp.down_proj"] is False


def test_olmo2_adapter_converts_fp16_and_preserve(tmp_path: Path) -> None:
    """OLMo 2 maps post-norms and QK RMSNorms cleanly in both FP16 and preserve modes."""
    from gguf import GGMLQuantizationType, GGUFWriter

    from tests.quant_fixtures import encode_q4_k, encode_q8_0

    adapter = DEFAULT_REGISTRY.require("olmo2")
    assert adapter.hf_model_type("olmo2") == "olmo2"
    assert adapter.preserve.supported is True
    assert adapter.strict_tensors is True
    with pytest.raises(ValueError, match="Unsupported olmo2 tensor"):
        adapter.map_tensor_name_checked("blk.0.mystery.weight", "olmo2")

    hidden, inter, vocab = 256, 256, 32
    rng = np.random.default_rng(53)
    gguf_path = tmp_path / "olmo2.gguf"
    writer = GGUFWriter(str(gguf_path), "olmo2")
    writer.add_name("synthetic-olmo2")
    writer.add_uint32("olmo2.vocab_size", vocab)
    writer.add_uint32("olmo2.embedding_length", hidden)
    writer.add_uint32("olmo2.block_count", 1)
    writer.add_uint32("olmo2.attention.head_count", 4)
    writer.add_uint32("olmo2.attention.head_count_kv", 2)
    writer.add_uint32("olmo2.feed_forward_length", inter)
    writer.add_uint32("olmo2.context_length", 128)
    writer.add_float32("olmo2.attention.layer_norm_rms_epsilon", 1e-6)
    writer.add_token_list([f"t{i}" for i in range(vocab)])
    writer.add_token_types([1] * vocab)

    def _mat(rows: int, cols: int) -> np.ndarray:
        return rng.standard_normal((rows, cols)).astype(np.float32) * 0.05

    writer.add_tensor(
        "token_embd.weight",
        encode_q8_0(_mat(vocab, hidden)),
        raw_dtype=GGMLQuantizationType.Q8_0,
    )
    for suffix, rows, cols in (
        ("attn_q", hidden, hidden),
        ("attn_k", hidden // 2, hidden),
        ("attn_v", hidden // 2, hidden),
        ("attn_output", hidden, hidden),
        ("ffn_gate", inter, hidden),
        ("ffn_up", inter, hidden),
        ("ffn_down", hidden, inter),
    ):
        writer.add_tensor(
            f"blk.0.{suffix}.weight",
            encode_q4_k(_mat(rows, cols)),
            raw_dtype=GGMLQuantizationType.Q4_K,
        )
    ones = np.ones((hidden,), dtype=np.float32)
    writer.add_tensor("blk.0.attn_q_norm.weight", ones)
    writer.add_tensor("blk.0.attn_k_norm.weight", np.ones((hidden // 2,), dtype=np.float32))
    writer.add_tensor("blk.0.post_attention_norm.weight", ones)
    writer.add_tensor("blk.0.post_ffw_norm.weight", ones)
    writer.add_tensor("output_norm.weight", ones)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    fp_dir = tmp_path / "olmo2_fp16"
    assert core.convert(str(gguf_path), str(fp_dir)) is True
    fp_report = json.loads((fp_dir / "conversion_report.json").read_text())
    assert fp_report["gates"]["weight"] == "pass"
    assert fp_report["source_tensors_without_output"] == []
    fp_cfg = json.loads((fp_dir / "config.json").read_text())
    assert fp_cfg["model_type"] == "olmo2"
    assert fp_cfg["architectures"] == ["Olmo2ForCausalLM"]

    preserve_dir = tmp_path / "olmo2_preserved"
    assert core.convert(str(gguf_path), str(preserve_dir), quant_source="preserve") is True
    p_report = json.loads((preserve_dir / "conversion_report.json").read_text())
    assert p_report["gates"] == {"weight": "pass", "preserve": "pass"}
    assert p_report["preserve"]["preserved_by_qtype"] == {"Q4_K": 7, "Q8_0": 1}
    assert "model.layers.0.post_attention_layernorm.weight" in p_report["tensor_layout"]
    assert "model.layers.0.self_attn.q_norm.weight" in p_report["tensor_layout"]


def test_granite_and_smollm3_adapters_preserve_and_emit_config(tmp_path: Path) -> None:
    """Granite (4 multipliers) and SmolLM3 (NoPE layers) convert cleanly in preserve mode."""
    from gguf import GGMLQuantizationType, GGUFWriter

    from tests.quant_fixtures import encode_q4_k, encode_q8_0

    hidden, inter, vocab = 256, 256, 32
    rng = np.random.default_rng(61)

    def _mat(rows: int, cols: int) -> np.ndarray:
        return rng.standard_normal((rows, cols)).astype(np.float32) * 0.05

    for arch in ("granite", "smollm3"):
        gguf_path = tmp_path / f"{arch}.gguf"
        writer = GGUFWriter(str(gguf_path), arch)
        writer.add_name(f"synthetic-{arch}")
        writer.add_uint32(f"{arch}.vocab_size", vocab)
        writer.add_uint32(f"{arch}.embedding_length", hidden)
        writer.add_uint32(f"{arch}.block_count", 4 if arch == "smollm3" else 1)
        writer.add_uint32(f"{arch}.attention.head_count", 4)
        writer.add_uint32(f"{arch}.attention.head_count_kv", 2)
        writer.add_uint32(f"{arch}.feed_forward_length", inter)
        writer.add_uint32(f"{arch}.context_length", 128)
        writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5)
        if arch == "granite":
            writer.add_float32("granite.embedding_scale", 12.0)
            writer.add_float32("granite.logit_scale", 16.0)
            writer.add_float32("granite.residual_scale", 0.22)
            writer.add_float32("granite.attention.scale", 0.015625)
        else:
            writer.add_uint32("smollm3.attention.no_rope_layer_interval", 4)
        writer.add_token_list([f"t{i}" for i in range(vocab)])
        writer.add_token_types([1] * vocab)

        writer.add_tensor(
            "token_embd.weight",
            encode_q8_0(_mat(vocab, hidden)),
            raw_dtype=GGMLQuantizationType.Q8_0,
        )
        layers = 4 if arch == "smollm3" else 1
        ones = np.ones((hidden,), dtype=np.float32)
        for layer in range(layers):
            for suffix, rows, cols in (
                ("attn_q", hidden, hidden),
                ("attn_k", hidden // 2, hidden),
                ("attn_v", hidden // 2, hidden),
                ("attn_output", hidden, hidden),
                ("ffn_gate", inter, hidden),
                ("ffn_up", inter, hidden),
                ("ffn_down", hidden, inter),
            ):
                writer.add_tensor(
                    f"blk.{layer}.{suffix}.weight",
                    encode_q4_k(_mat(rows, cols)),
                    raw_dtype=GGMLQuantizationType.Q4_K,
                )
            writer.add_tensor(f"blk.{layer}.attn_norm.weight", ones)
            writer.add_tensor(f"blk.{layer}.ffn_norm.weight", ones)
        writer.add_tensor("output_norm.weight", ones)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        out_dir = tmp_path / f"{arch}_out"
        assert core.convert(str(gguf_path), str(out_dir), quant_source="preserve") is True
        report = json.loads((out_dir / "conversion_report.json").read_text())
        assert report["gates"] == {"weight": "pass", "preserve": "pass"}
        cfg = json.loads((out_dir / "config.json").read_text())
        assert cfg["model_type"] == arch
        if arch == "granite":
            assert cfg["embedding_multiplier"] == 12.0
            assert cfg["logits_scaling"] == 16.0
            assert cfg["residual_multiplier"] == pytest.approx(0.22)
            assert cfg["attention_multiplier"] == pytest.approx(0.015625)
        else:
            assert cfg["no_rope_layer_interval"] == 4
            assert cfg["no_rope_layers"] == [1, 1, 1, 0]


def test_qwen35moe_adapter_preserves_3d_experts_and_keeps_ssm_float(tmp_path: Path) -> None:
    """Qwen3.5 MoE preserves 3D experts + projections, protects routers, keeps SSM float."""
    from gguf import GGMLQuantizationType, GGUFWriter

    from tests.quant_fixtures import encode_q4_k, encode_q8_0

    hidden, inter, vocab, experts = 256, 256, 32, 2
    rng = np.random.default_rng(71)
    gguf_path = tmp_path / "qwen35moe.gguf"
    writer = GGUFWriter(str(gguf_path), "qwen35moe")
    writer.add_name("synthetic-qwen35moe")
    writer.add_uint32("qwen35moe.vocab_size", vocab)
    writer.add_uint32("qwen35moe.embedding_length", hidden)
    writer.add_uint32("qwen35moe.block_count", 1)
    writer.add_uint32("qwen35moe.attention.head_count", 4)
    writer.add_uint32("qwen35moe.attention.head_count_kv", 2)
    writer.add_uint32("qwen35moe.feed_forward_length", inter)
    writer.add_uint32("qwen35moe.expert_feed_forward_length", inter)
    writer.add_uint32("qwen35moe.expert_shared_feed_forward_length", inter)
    writer.add_uint32("qwen35moe.expert_count", experts)
    writer.add_uint32("qwen35moe.expert_used_count", 1)
    writer.add_uint32("qwen35moe.context_length", 128)
    writer.add_float32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6)
    writer.add_token_list([f"t{i}" for i in range(vocab)])
    writer.add_token_types([1] * vocab)

    def _mat(*shape: int) -> np.ndarray:
        return rng.standard_normal(shape).astype(np.float32) * 0.05

    writer.add_tensor(
        "token_embd.weight",
        encode_q8_0(_mat(vocab, hidden)),
        raw_dtype=GGMLQuantizationType.Q8_0,
    )
    writer.add_tensor(
        "blk.0.attn_qkv.weight",
        encode_q4_k(_mat(hidden * 3, hidden)),
        raw_dtype=GGMLQuantizationType.Q4_K,
    )
    writer.add_tensor(
        "blk.0.ssm_out.weight",
        encode_q4_k(_mat(hidden, hidden)),
        raw_dtype=GGMLQuantizationType.Q4_K,
    )
    writer.add_tensor("blk.0.ssm_a", -np.ones((4,), dtype=np.float32))
    writer.add_tensor("blk.0.ssm_conv1d.weight", np.ones((hidden, 4), dtype=np.float32))
    writer.add_tensor(
        "blk.0.ffn_gate_inp.weight",
        encode_q8_0(_mat(experts, hidden)),
        raw_dtype=GGMLQuantizationType.Q8_0,
    )
    writer.add_tensor(
        "blk.0.ffn_gate_inp_shexp.weight",
        np.ones((1, hidden), dtype=np.float32),
    )
    for proj, rows, cols in (
        ("gate", inter, hidden),
        ("up", inter, hidden),
        ("down", hidden, inter),
    ):
        writer.add_tensor(
            f"blk.0.ffn_{proj}_exps.weight",
            encode_q4_k(_mat(experts, rows, cols)),
            raw_dtype=GGMLQuantizationType.Q4_K,
        )
        writer.add_tensor(
            f"blk.0.ffn_{proj}_shexp.weight",
            encode_q4_k(_mat(rows, cols)),
            raw_dtype=GGMLQuantizationType.Q4_K,
        )
    ones = np.ones((hidden,), dtype=np.float32)
    writer.add_tensor("blk.0.attn_norm.weight", ones)
    writer.add_tensor("blk.0.post_attention_norm.weight", ones)
    writer.add_tensor("output_norm.weight", ones)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    out_dir = tmp_path / "qwen35moe_out"
    assert core.convert(str(gguf_path), str(out_dir), quant_source="preserve") is True
    report = json.loads((out_dir / "conversion_report.json").read_text())
    assert report["gates"] == {"weight": "pass", "preserve": "pass"}
    assert report["preserve"]["kept_float16"]["counts"]["moe_router_protected"] == 1
    assert report["tensor_layout"]["model.layers.0.linear_attn.A_log"]["layout"] == "transformed"
    assert (
        report["tensor_layout"]["model.layers.0.linear_attn.conv1d.weight"]["layout"]
        == "reshaped"
    )
    assert "model.layers.0.mlp.switch_mlp.gate_proj.weight" in report["preserve"]["plan"]
    assert "model.layers.0.mlp.shared_expert.gate_proj.weight" in report["preserve"]["plan"]
    cfg = json.loads((out_dir / "config.json").read_text())
    assert cfg["model_type"] == "qwen3_5_moe"
    assert cfg["num_experts"] == experts
    assert cfg["moe_intermediate_size"] == inter
    assert cfg["shared_expert_intermediate_size"] == inter


def test_cohere2_and_lfm2_adapters_preserve(tmp_path: Path) -> None:
    """Cohere2 (logit_scale + sliding window) and LFM2 (ShortConv reshape + attention) preserve."""
    from gguf import GGMLQuantizationType, GGUFWriter

    from tests.quant_fixtures import encode_q4_k, encode_q8_0

    hidden, inter, vocab = 256, 256, 32
    rng = np.random.default_rng(83)

    def _mat(rows: int, cols: int) -> np.ndarray:
        return rng.standard_normal((rows, cols)).astype(np.float32) * 0.05

    # Cohere2
    cohere_path = tmp_path / "cohere2.gguf"
    writer = GGUFWriter(str(cohere_path), "cohere2")
    writer.add_name("synthetic-cohere2")
    writer.add_uint32("cohere2.vocab_size", vocab)
    writer.add_uint32("cohere2.embedding_length", hidden)
    writer.add_uint32("cohere2.block_count", 1)
    writer.add_uint32("cohere2.attention.head_count", 4)
    writer.add_uint32("cohere2.attention.head_count_kv", 2)
    writer.add_uint32("cohere2.feed_forward_length", inter)
    writer.add_uint32("cohere2.context_length", 128)
    writer.add_float32("cohere2.logit_scale", 0.0625)
    writer.add_token_list([f"t{i}" for i in range(vocab)])
    writer.add_token_types([1] * vocab)
    writer.add_tensor(
        "token_embd.weight",
        encode_q8_0(_mat(vocab, hidden)),
        raw_dtype=GGMLQuantizationType.Q8_0,
    )
    for suffix, rows, cols in (
        ("attn_q", hidden, hidden),
        ("attn_k", hidden // 2, hidden),
        ("attn_v", hidden // 2, hidden),
        ("attn_output", hidden, hidden),
        ("ffn_gate", inter, hidden),
        ("ffn_up", inter, hidden),
        ("ffn_down", hidden, inter),
    ):
        writer.add_tensor(
            f"blk.0.{suffix}.weight",
            encode_q4_k(_mat(rows, cols)),
            raw_dtype=GGMLQuantizationType.Q4_K,
        )
    ones = np.ones((hidden,), dtype=np.float32)
    writer.add_tensor("blk.0.attn_norm.weight", ones)
    writer.add_tensor("output_norm.weight", ones)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    cohere_out = tmp_path / "cohere2_out"
    assert core.convert(str(cohere_path), str(cohere_out), quant_source="preserve") is True
    cohere_report = json.loads((cohere_out / "conversion_report.json").read_text())
    assert cohere_report["gates"] == {"weight": "pass", "preserve": "pass"}
    cohere_cfg = json.loads((cohere_out / "config.json").read_text())
    assert cohere_cfg["model_type"] == "cohere2"
    assert cohere_cfg["logit_scale"] == pytest.approx(0.0625)

    # LFM2 (layer 0 = ShortConv, layer 1 = full attention)
    lfm_path = tmp_path / "lfm2.gguf"
    writer = GGUFWriter(str(lfm_path), "lfm2")
    writer.add_name("synthetic-lfm2")
    writer.add_uint32("lfm2.vocab_size", vocab)
    writer.add_uint32("lfm2.embedding_length", hidden)
    writer.add_uint32("lfm2.block_count", 2)
    writer.add_uint32("lfm2.attention.head_count", 4)
    writer.add_uint32("lfm2.attention.head_count_kv", 2)
    writer.add_uint32("lfm2.feed_forward_length", inter)
    writer.add_uint32("lfm2.context_length", 128)
    writer.add_uint32("lfm2.shortconv.l_cache", 3)
    writer.add_token_list([f"t{i}" for i in range(vocab)])
    writer.add_token_types([1] * vocab)
    writer.add_tensor(
        "token_embd.weight",
        encode_q8_0(_mat(vocab, hidden)),
        raw_dtype=GGMLQuantizationType.Q8_0,
    )
    # Layer 0: ShortConv
    writer.add_tensor(
        "blk.0.shortconv.in_proj.weight",
        encode_q4_k(_mat(hidden * 3, hidden)),
        raw_dtype=GGMLQuantizationType.Q4_K,
    )
    writer.add_tensor(
        "blk.0.shortconv.out_proj.weight",
        encode_q4_k(_mat(hidden, hidden)),
        raw_dtype=GGMLQuantizationType.Q4_K,
    )
    writer.add_tensor("blk.0.shortconv.conv.weight", np.ones((hidden, 3), dtype=np.float32))
    # Layer 1: Full attention
    for suffix, rows, cols in (
        ("attn_q", hidden, hidden),
        ("attn_k", hidden // 2, hidden),
        ("attn_v", hidden // 2, hidden),
        ("attn_output", hidden, hidden),
    ):
        writer.add_tensor(
            f"blk.1.{suffix}.weight",
            encode_q4_k(_mat(rows, cols)),
            raw_dtype=GGMLQuantizationType.Q4_K,
        )
    writer.add_tensor("blk.1.attn_q_norm.weight", np.ones((hidden // 4,), dtype=np.float32))
    writer.add_tensor("blk.1.attn_k_norm.weight", np.ones((hidden // 4,), dtype=np.float32))
    for layer in (0, 1):
        for suffix, rows, cols in (
            ("ffn_gate", inter, hidden),
            ("ffn_up", inter, hidden),
            ("ffn_down", hidden, inter),
        ):
            writer.add_tensor(
                f"blk.{layer}.{suffix}.weight",
                encode_q4_k(_mat(rows, cols)),
                raw_dtype=GGMLQuantizationType.Q4_K,
            )
        writer.add_tensor(f"blk.{layer}.attn_norm.weight", ones)
        writer.add_tensor(f"blk.{layer}.ffn_norm.weight", ones)
    writer.add_tensor("output_norm.weight", ones)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    lfm_out = tmp_path / "lfm2_out"
    assert core.convert(str(lfm_path), str(lfm_out), quant_source="preserve") is True
    lfm_report = json.loads((lfm_out / "conversion_report.json").read_text())
    assert lfm_report["gates"] == {"weight": "pass", "preserve": "pass"}
    assert lfm_report["tensor_layout"]["model.layers.0.conv.conv.weight"]["layout"] == "reshaped"
    assert "model.embedding_norm.weight" in lfm_report["tensor_layout"]
    lfm_cfg = json.loads((lfm_out / "config.json").read_text())
    assert lfm_cfg["model_type"] == "lfm2"
    assert lfm_cfg["full_attn_idxs"] == [1]
    assert lfm_cfg["layer_types"] == ["conv", "full_attention"]


def test_gpt_oss_adapter_preserves_3d_experts_and_sinks(tmp_path: Path) -> None:
    """OpenAI gpt-oss preserves 3D SwitchGLU experts, protects router, and keeps sinks float."""
    from gguf import GGMLQuantizationType, GGUFWriter

    from tests.quant_fixtures import encode_q4_k, encode_q8_0

    hidden, inter, vocab, experts = 256, 256, 32, 2
    rng = np.random.default_rng(89)
    gguf_path = tmp_path / "gpt_oss.gguf"
    writer = GGUFWriter(str(gguf_path), "gpt-oss")
    writer.add_name("synthetic-gpt-oss")
    writer.add_uint32("gpt-oss.vocab_size", vocab)
    writer.add_uint32("gpt-oss.embedding_length", hidden)
    writer.add_uint32("gpt-oss.block_count", 2)
    writer.add_uint32("gpt-oss.attention.head_count", 4)
    writer.add_uint32("gpt-oss.attention.head_count_kv", 2)
    writer.add_uint32("gpt-oss.feed_forward_length", inter)
    writer.add_uint32("gpt-oss.expert_feed_forward_length", inter)
    writer.add_uint32("gpt-oss.expert_count", experts)
    writer.add_uint32("gpt-oss.expert_used_count", 1)
    writer.add_uint32("gpt-oss.context_length", 128)
    writer.add_token_list([f"t{i}" for i in range(vocab)])
    writer.add_token_types([1] * vocab)

    def _mat(*shape: int) -> np.ndarray:
        return rng.standard_normal(shape).astype(np.float32) * 0.05

    writer.add_tensor(
        "token_embd.weight",
        encode_q8_0(_mat(vocab, hidden)),
        raw_dtype=GGMLQuantizationType.Q8_0,
    )
    writer.add_tensor(
        "output.weight",
        encode_q8_0(_mat(vocab, hidden)),
        raw_dtype=GGMLQuantizationType.Q8_0,
    )
    ones = np.ones((hidden,), dtype=np.float32)
    for layer in (0, 1):
        for suffix, rows, cols in (
            ("attn_q", hidden, hidden),
            ("attn_k", hidden // 2, hidden),
            ("attn_v", hidden // 2, hidden),
            ("attn_output", hidden, hidden),
        ):
            writer.add_tensor(
                f"blk.{layer}.{suffix}.weight",
                encode_q4_k(_mat(rows, cols)),
                raw_dtype=GGMLQuantizationType.Q4_K,
            )
        writer.add_tensor(f"blk.{layer}.attn_sinks.weight", np.zeros((4,), dtype=np.float32))
        writer.add_tensor(
            f"blk.{layer}.ffn_gate_inp.weight",
            encode_q8_0(_mat(experts, hidden)),
            raw_dtype=GGMLQuantizationType.Q8_0,
        )
        for proj, rows, cols in (
            ("gate", inter, hidden),
            ("up", inter, hidden),
            ("down", hidden, inter),
        ):
            writer.add_tensor(
                f"blk.{layer}.ffn_{proj}_exps.weight",
                encode_q4_k(_mat(experts, rows, cols)),
                raw_dtype=GGMLQuantizationType.Q4_K,
            )
        writer.add_tensor(f"blk.{layer}.attn_norm.weight", ones)
        writer.add_tensor(f"blk.{layer}.post_attention_norm.weight", ones)
    writer.add_tensor("output_norm.weight", ones)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    out_dir = tmp_path / "gpt_oss_out"
    assert core.convert(str(gguf_path), str(out_dir), quant_source="preserve") is True
    report = json.loads((out_dir / "conversion_report.json").read_text())
    assert report["gates"] == {"weight": "pass", "preserve": "pass"}
    assert report["preserve"]["kept_float16"]["counts"]["moe_router_protected"] == 2
    assert "model.layers.0.mlp.experts.gate_proj.weight" in report["preserve"]["plan"]
    assert "model.layers.0.self_attn.sinks" in report["tensor_layout"]
    cfg = json.loads((out_dir / "config.json").read_text())
    assert cfg["model_type"] == "gpt_oss"
    assert cfg["num_local_experts"] == experts
    assert cfg["layer_types"] == ["sliding_attention", "full_attention"]
