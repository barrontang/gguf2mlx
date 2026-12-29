"""End-to-end tests for ``--quant-source preserve`` on synthetic GGUFs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from gguf import GGUFReader
from safetensors import safe_open

from gguf2mlx import fidelity, gguf2mlx
from gguf2mlx.quantize import gguf_codes
from tests.quant_fixtures import DEFAULT_DIMS, write_llama_gguf, write_qwen35_gguf


@pytest.fixture(scope="module")
def source_gguf(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("preserve-src")
    return write_llama_gguf(root / "tiny.gguf", seed=3)


def _convert(source: Path, destination: Path, **kwargs) -> bool:
    return gguf2mlx.convert(str(source), str(destination), **kwargs)


def _report(destination: Path) -> dict:
    return json.loads((destination / "conversion_report.json").read_text())


def _read_tensor(destination: Path, name: str) -> np.ndarray:
    with safe_open(str(next(destination.glob("*.safetensors"))), framework="np") as handle:
        return handle.get_tensor(name)


def test_preserve_reuses_the_source_codes(source_gguf, tmp_path):
    destination = tmp_path / "out"

    assert _convert(source_gguf, destination, quant_source="preserve") is True

    report = _report(destination)
    assert report["quant_source"] == "preserve"
    assert report["gates"] == {"weight": "pass", "preserve": "pass"}
    assert report["preserve"]["group_size"] == 32

    # Q4_K and Q8_0 keep their codes. Q6_K cannot be expressed on a 32-wide grid
    # when its 16-value scales disagree, so it is re-fitted at 6 bits and
    # reported under its own tier -- not expanded to float16, which would have
    # cost 2.4x the bytes of the tensor.
    assert report["preserve"]["preserved_by_qtype"] == {"Q4_K": 7, "Q6_K": 1, "Q8_0": 1}
    assert report["preserve"]["preserved_by_bits"] == {"4": 7, "6": 1, "8": 1}
    assert report["preserve"]["fallback"] == "6bit"
    assert report["preserve"]["kept_float16"]["counts"] == {
        "F32_has_no_affine_reexpression": 3,
    }
    assert report["preserve"]["bit_exact_tensors"] >= 1

    tiers = report["preserve"]["tiers"]
    assert set(tiers) == {"exact", "inexact"}
    assert tiers["exact"]["status"] == "pass"
    assert tiers["exact"]["tolerance"] == gguf_codes.PRESERVE_TOLERANCE
    assert tiers["exact"]["aggregate_relative_l2"] < gguf_codes.PRESERVE_TOLERANCE
    assert tiers["inexact"]["status"] == "pass"
    assert tiers["inexact"]["tolerance"] == gguf_codes.PRESERVE_INEXACT_TOLERANCE["6bit"]
    assert tiers["inexact"]["tensors_compared"] == 1

    # The tier split is load-bearing: the re-fitted tensor is far outside the
    # exact ceiling and still inside its own.
    re_fitted = next(r for r in report["preserve"]["tensors"] if r["tier"] == "inexact")
    assert re_fitted["relative_l2"] > gguf_codes.PRESERVE_TOLERANCE
    assert re_fitted["relative_l2"] < gguf_codes.PRESERVE_INEXACT_TOLERANCE["6bit"]

    # Artifact size is the whole point of the mode.
    size = report["preserve"]["size"]
    assert size["source_bytes"] > 0
    assert 1.0 <= size["ratio"] < 1.15

    config = json.loads((destination / "config.json").read_text())
    quantization = config["quantization"]
    assert quantization["group_size"] == 32
    assert quantization["mode"] == "affine"
    assert quantization["scheme"] == "gguf_preserve_v1"
    # Only the tensors that differ from the 4-bit default carry an override.
    assert quantization["model.layers.0.mlp.up_proj"] == {
        "bits": 8, "group_size": 32, "mode": "affine",
    }
    assert quantization["model.layers.0.mlp.gate_proj"] == {
        "bits": 6, "group_size": 32, "mode": "affine",
    }

    # Spot-check the audited numbers against an independent decode of the GGUF.
    reader = GGUFReader(str(source_gguf))
    by_name = {tensor.name: tensor for tensor in reader.tensors}
    reference = gguf_codes.reference_decode(
        by_name["blk.0.attn_v.weight"].data,
        by_name["blk.0.attn_v.weight"].tensor_type,
        (128, 256),
    )
    stored = _read_tensor(destination, "model.layers.0.self_attn.v_proj.weight")
    assert stored.dtype == np.uint32
    decoded = gguf_codes.affine_decode(
        stored,
        _read_tensor(destination, "model.layers.0.self_attn.v_proj.scales"),
        _read_tensor(destination, "model.layers.0.self_attn.v_proj.biases"),
        4,
    )
    assert np.linalg.norm(decoded - reference) / np.linalg.norm(reference) < 1e-3


def test_llama_rotary_rows_are_permuted_in_the_preserved_output(source_gguf, tmp_path):
    destination = tmp_path / "out"
    assert _convert(source_gguf, destination, quant_source="preserve") is True

    plan = _report(destination)["preserve"]["plan"]
    assert plan["model.layers.0.self_attn.q_proj.weight"]["rows"] == "rotary"
    assert plan["model.layers.0.self_attn.q_proj.weight"]["heads"] == DEFAULT_DIMS["heads"]
    assert plan["model.layers.0.self_attn.k_proj.weight"]["heads"] == DEFAULT_DIMS["kv_heads"]
    assert plan["model.layers.0.self_attn.o_proj.weight"]["rows"] == "identity"

    # The audit compares against the permuted reference; a missing permutation
    # would show up as a large relative L2 here.
    entry = next(
        record for record in _report(destination)["preserve"]["tensors"]
        if record["name"] == "model.layers.0.self_attn.q_proj.weight"
    )
    assert entry["relative_l2"] < gguf_codes.PRESERVE_TOLERANCE


def test_audit_fails_when_the_plan_points_at_the_wrong_source(source_gguf, tmp_path):
    destination = tmp_path / "out"
    assert _convert(source_gguf, destination, quant_source="preserve") is True
    report = _report(destination)

    plan = json.loads(json.dumps(report["preserve"]["plan"]))
    # Two same-shaped tensors: swapping them is exactly the mistake the audit
    # exists to catch.
    plan["model.layers.0.self_attn.q_proj.weight"]["source"] = "blk.0.attn_output.weight"
    plan["model.layers.0.self_attn.o_proj.weight"]["source"] = "blk.0.attn_q.weight"

    reader = GGUFReader(str(source_gguf))
    audit = fidelity.audit_preserved(destination, reader, plan)

    assert audit["gate"]["status"] == "fail"
    assert audit["gate"]["failure_count"] >= 1
    assert set(audit["gate"]["failures"]) == {
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
    }


@pytest.mark.parametrize("arch", ["deepseek2", "deepseek3", "glm4moe"])
def test_preserve_fails_closed_for_unsupported_architectures(tmp_path, capsys, arch):
    source = write_llama_gguf(tmp_path / f"{arch}.gguf", arch=arch, seed=5)
    destination = tmp_path / "out"

    assert _convert(source, destination, quant_source="preserve") is False

    captured = capsys.readouterr().out
    assert arch in captured
    assert "--quant-source requant" in captured
    assert not destination.exists()


def test_preserve_never_silently_falls_back_to_requant(source_gguf, tmp_path, capsys):
    destination = tmp_path / "out"
    assert _convert(source_gguf, destination, quant_source="preserve") is True
    report = _report(destination)
    # A requantized artifact would carry no preserve block at all.
    assert "preserve" in report
    assert report["preserve"]["gate"] == "pass"
    assert "requantiz" not in capsys.readouterr().out.lower()


def test_fallback_float16_is_the_old_lossless_path(source_gguf, tmp_path):
    """The escape hatch still exists, and still costs the bytes this mode avoids."""
    destination = tmp_path / "out"
    assert _convert(
        source_gguf, destination, quant_source="preserve", preserve_fallback="float16",
    ) is True

    report = _report(destination)
    assert report["preserve"]["fallback"] == "float16"
    assert report["preserve"]["preserved_by_bits"] == {"4": 7, "8": 1}
    assert report["preserve"]["kept_float16"]["counts"] == {
        "F32_has_no_affine_reexpression": 3,
        "sub_block_scales_disagree": 1,
    }
    assert report["preserve"]["tiers"]["inexact"]["status"] == "not_run"
    # This is the regression: Q6_K expanded to float16 dominates the output.
    assert report["preserve"]["size"]["ratio"] > 1.3


def test_8bit_fallback_buys_accuracy_with_bytes(source_gguf, tmp_path):
    six_bit = tmp_path / "six"
    eight_bit = tmp_path / "eight"
    assert _convert(source_gguf, six_bit, quant_source="preserve") is True
    assert _convert(
        source_gguf, eight_bit, quant_source="preserve", preserve_fallback="8bit",
    ) is True

    six_report = _report(six_bit)["preserve"]
    eight_report = _report(eight_bit)["preserve"]

    assert eight_report["preserved_by_bits"] == {"4": 7, "8": 2}
    assert eight_report["tiers"]["inexact"]["tolerance"] == (
        gguf_codes.PRESERVE_INEXACT_TOLERANCE["8bit"]
    )
    six_error = six_report["tiers"]["inexact"]["max_relative_l2"]
    eight_error = eight_report["tiers"]["inexact"]["max_relative_l2"]
    assert eight_error < six_error / 2
    assert eight_report["size"]["ratio"] > six_report["size"]["ratio"]


def test_unknown_fallback_is_rejected(source_gguf, tmp_path, capsys):
    assert _convert(
        source_gguf, tmp_path / "out", quant_source="preserve", preserve_fallback="4bit",
    ) is False
    assert "--preserve-fallback" in capsys.readouterr().out


@pytest.mark.parametrize("arch", ["llama", "qwen2", "qwen3", "mistral", "stablelm"])
def test_preserve_is_supported_for_the_documented_architectures(tmp_path, arch):
    source = write_llama_gguf(tmp_path / f"{arch}.gguf", arch=arch, seed=11)
    destination = tmp_path / "out"

    assert _convert(source, destination, quant_source="preserve") is True
    assert _report(destination)["preserve"]["gate"] == "pass"


def test_preserve_reuses_qwen35_projection_codes_and_keeps_ssm_vectors_float(tmp_path):
    source = write_qwen35_gguf(tmp_path / "qwen35.gguf")
    destination = tmp_path / "out"

    assert _convert(source, destination, quant_source="preserve") is True
    report = _report(destination)
    preserve = report["preserve"]
    assert preserve["gate"] == "pass"
    # The float fallbacks must still audit clean: keep-in-float is not a licence
    # to shift values, so A_log is the only tensor the plan expects to change.
    assert report["gates"]["weight"] == "pass"
    assert preserve["preserved_by_qtype"]["Q4_K"] > 0
    assert preserve["preserved_by_qtype"]["Q8_0"] == 1
    # SSM scalars and the depthwise convolution have no affine matrix form.
    assert preserve["kept_float16"]["counts"] == {
        "F32_has_no_affine_reexpression": 7,
    }

    plan = preserve["plan"]
    assert plan["model.layers.0.linear_attn.in_proj_qkv.weight"]["rows"] == "identity"
    assert plan["model.layers.0.linear_attn.in_proj_b.weight"]["bits"] == 4
    assert plan["model.layers.0.linear_attn.in_proj_a.weight"]["bits"] == 4
    assert "model.layers.0.linear_attn.A_log" not in plan
    assert "model.layers.0.linear_attn.conv1d.weight" not in plan

    layout = report["tensor_layout"]
    assert layout["model.layers.0.linear_attn.A_log"]["layout"] == "transformed"
    assert layout["model.layers.0.linear_attn.conv1d.weight"]["layout"] == "reshaped"
    assert layout["model.layers.0.linear_attn.norm.weight"]["layout"] == "identity"

    # A_log is log(-ssm_a) and the squeezed kernel gains MLX's trailing axis;
    # the norms are *not* offset (llama.cpp skips its +1 centering here).
    source_tensors = {t.name: fidelity.reference_tensor(t) for t in GGUFReader(str(source)).tensors}
    with safe_open(str(next(destination.glob("*.safetensors"))), framework="np") as handle:
        a_log = handle.get_tensor("model.layers.0.linear_attn.A_log")
        conv1d = handle.get_tensor("model.layers.0.linear_attn.conv1d.weight")
        norm = handle.get_tensor("model.layers.0.linear_attn.norm.weight")

    ssm_a = source_tensors["blk.0.ssm_a"]
    assert np.all(ssm_a < 0)  # GGUF stores -exp(A_log)
    assert np.allclose(a_log, np.log(-ssm_a), atol=1e-3)
    assert conv1d.shape == (768, 4, 1)
    assert np.allclose(conv1d[..., 0], source_tensors["blk.0.ssm_conv1d.weight"], atol=1e-3)
    assert np.allclose(norm, source_tensors["blk.0.ssm_norm.weight"], atol=1e-3)

    quantization = json.loads((destination / "config.json").read_text())["quantization"]
    assert quantization["bits"] == 4 and quantization["group_size"] == 32
    assert quantization["model.layers.0.mlp.up_proj"]["bits"] == 8
    # Neither the gated norm nor any SSM state vector may be quantized.
    assert not [
        key
        for key in quantization
        if "conv1d" in key or "A_log" in key or "dt_bias" in key or "norm" in key
    ]



@pytest.mark.parametrize("arch", ["qwen36", "qwen38"])
def test_preserve_accepts_qwen35_alias_architectures(tmp_path, arch):
    source = write_qwen35_gguf(tmp_path / f"{arch}.gguf", arch=arch)
    destination = tmp_path / "out"

    assert _convert(source, destination, quant_source="preserve") is True
    assert _report(destination)["preserve"]["gate"] == "pass"


def test_preserve_rejects_incompatible_output_options(source_gguf, tmp_path, capsys):
    assert _convert(
        source_gguf, tmp_path / "fp32", quant_source="preserve", dtype="float32"
    ) is False
    assert "float16" in capsys.readouterr().out

    assert _convert(
        source_gguf, tmp_path / "bf16", quant_source="preserve", dtype="bfloat16"
    ) is False
    assert "bfloat16" in capsys.readouterr().out

    assert _convert(
        source_gguf, tmp_path / "mxfp4", quant_source="preserve",
        q_mode="mxfp4", quantize=True,
    ) is False
    assert "affine" in capsys.readouterr().out

    assert _convert(
        source_gguf, tmp_path / "mixed", quant_source="preserve",
        mixed_precision=True, quantize=True, direct_quant=True,
    ) is False
    assert "mixed-precision" in capsys.readouterr().out


def test_deprecated_alias_still_means_preserve(source_gguf, tmp_path, capsys):
    destination = tmp_path / "alias"
    assert _convert(source_gguf, destination, preserve_source_quant=True) is True
    assert "deprecated" in capsys.readouterr().err
    assert _report(destination)["quant_source"] == "preserve"

    conflict = tmp_path / "conflict"
    assert _convert(
        source_gguf, conflict, preserve_source_quant=True, quant_source="requant"
    ) is False
    assert "conflicts" in capsys.readouterr().out
    assert not conflict.exists()


def test_requant_remains_the_default(source_gguf, tmp_path):
    destination = tmp_path / "default"

    assert _convert(source_gguf, destination) is True

    report = _report(destination)
    assert report.get("quant_source") is None
    assert "preserve" not in report
    config = json.loads((destination / "config.json").read_text())
    assert "quantization" not in config
    names = set()
    with safe_open(str(next(destination.glob("*.safetensors"))), framework="np") as handle:
        names = set(handle.keys())
    assert not any(name.endswith(".scales") for name in names)


def _run_cli(argv: list[str]) -> int:
    try:
        gguf2mlx.main(argv)
    except SystemExit as exit_info:  # non-zero paths call sys.exit
        return int(exit_info.code or 0)
    return 0


def test_cli_accepts_quant_source_and_the_alias(source_gguf, tmp_path, capsys):
    explicit = tmp_path / "cli-explicit"
    assert _run_cli([
        "convert", "--input", str(source_gguf), "--output", str(explicit),
        "--quant-source", "preserve",
    ]) == 0
    assert _report(explicit)["quant_source"] == "preserve"

    alias = tmp_path / "cli-alias"
    assert _run_cli([
        "convert", "--input", str(source_gguf), "--output", str(alias),
        "--preserve-source-quant",
    ]) == 0
    assert "deprecated" in capsys.readouterr().err
    assert _report(alias)["quant_source"] == "preserve"


def test_mlx_lm_loads_the_mixed_width_artifact(source_gguf, tmp_path):
    # Loading the artifact is a numerical check: it needs MLX, which only ships
    # Apple Silicon wheels. The rest of the preserve suite is numpy-only.
    pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    from mlx_lm import load

    destination = tmp_path / "out"
    assert _convert(source_gguf, destination, quant_source="preserve") is True

    model, _tokenizer = load(str(destination))
    modules = dict(model.named_modules())
    assert modules["model.layers.0.self_attn.q_proj"].bits == 4
    assert modules["model.layers.0.self_attn.q_proj"].group_size == 32
    assert modules["model.layers.0.mlp.up_proj"].bits == 8

    result = fidelity.load_and_run(destination)
    assert result["status"] == "pass", result


def test_cli_accepts_preserve_fallback(source_gguf, tmp_path):
    destination = tmp_path / "cli-8bit"
    assert _run_cli([
        "convert", "--input", str(source_gguf), "--output", str(destination),
        "--quant-source", "preserve", "--preserve-fallback", "8bit",
    ]) == 0
    assert _report(destination)["preserve"]["fallback"] == "8bit"


def test_preserve_report_matches_the_documented_schema(source_gguf, tmp_path):
    destination = tmp_path / "out"
    assert _convert(source_gguf, destination, quant_source="preserve") is True
    report = _report(destination)

    schema = json.loads(
        (Path(__file__).resolve().parents[1] / "docs" / "conversion-report.schema.json")
        .read_text()
    )
    preserve_schema = schema["properties"]["preserve"]
    for key in preserve_schema["required"]:
        assert key in report["preserve"]

    entry = report["preserve"]["tensors"][0]
    for key in ("name", "source", "qtype", "bits", "group_size", "max_abs_error",
                "relative_l2", "bit_exact"):
        assert key in entry


@pytest.mark.parametrize("arch", ["gemma", "gemma2", "gemma3"])
def test_preserve_gemma_reuses_codes_and_decenters_norms(tmp_path, arch):
    """Gemma 1/2/3 preserve affine projections and still de-center 1D norms by -1."""
    from gguf import GGMLQuantizationType, GGUFWriter

    from tests.quant_fixtures import encode_q4_k, encode_q8_0

    hidden, inter, vocab = 256, 256, 32
    rng = np.random.default_rng(17)
    gguf_path = tmp_path / f"{arch}.gguf"
    writer = GGUFWriter(str(gguf_path), arch)
    writer.add_name(f"synthetic-{arch}")
    writer.add_uint32(f"{arch}.vocab_size", vocab)
    writer.add_uint32(f"{arch}.embedding_length", hidden)
    writer.add_uint32(f"{arch}.block_count", 1)
    writer.add_uint32(f"{arch}.attention.head_count", 4)
    writer.add_uint32(f"{arch}.attention.head_count_kv", 2)
    writer.add_uint32(f"{arch}.feed_forward_length", inter)
    writer.add_uint32(f"{arch}.context_length", 128)
    writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)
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

    norm_val = np.full((hidden,), 2.5, dtype=np.float32)
    writer.add_tensor("blk.0.attn_norm.weight", norm_val)
    writer.add_tensor("blk.0.ffn_norm.weight", norm_val)
    if arch in ("gemma2", "gemma3"):
        writer.add_tensor("blk.0.post_attention_norm.weight", norm_val)
        writer.add_tensor("blk.0.post_ffw_norm.weight", norm_val)
    writer.add_tensor("output_norm.weight", norm_val)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    destination = tmp_path / f"{arch}_out"
    assert _convert(gguf_path, destination, quant_source="preserve") is True

    report = _report(destination)
    assert report["gates"]["preserve"] == "pass"
    # Every float tensor in Gemma 1/2/3 is a 1D norm de-centered by -1, so all
    # float tensors are marked transformed (weight gate is not_run).
    assert report["gates"]["weight"] in {"pass", "not_run"}
    assert report["preserve"]["preserved_by_qtype"] == {"Q4_K": 7, "Q8_0": 1}
    assert report["tensor_layout"]["model.norm.weight"]["layout"] == "transformed"

    shard = next(destination.glob("*.safetensors"))
    with safe_open(shard, framework="numpy") as handle:
        norm = handle.get_tensor("model.norm.weight")
    np.testing.assert_allclose(norm, np.full((hidden,), 1.5, dtype=np.float16), atol=1e-3)


@pytest.mark.parametrize("arch", ["phi3", "phi4"])
def test_preserve_phi_reuses_fused_qkv_and_skips_longrope_factors(tmp_path, arch):
    """Phi-3/Phi-4 preserve fused QKV + gate_up_proj and skip LongRoPE factor tensors."""
    from gguf import GGMLQuantizationType, GGUFWriter

    from tests.quant_fixtures import encode_q4_k, encode_q8_0

    hidden, inter, vocab = 256, 256, 32
    rng = np.random.default_rng(23)
    gguf_path = tmp_path / f"{arch}.gguf"
    writer = GGUFWriter(str(gguf_path), arch)
    writer.add_name(f"synthetic-{arch}")
    writer.add_uint32(f"{arch}.vocab_size", vocab)
    writer.add_uint32(f"{arch}.embedding_length", hidden)
    writer.add_uint32(f"{arch}.block_count", 1)
    writer.add_uint32(f"{arch}.attention.head_count", 4)
    writer.add_uint32(f"{arch}.attention.head_count_kv", 4)
    writer.add_uint32(f"{arch}.feed_forward_length", inter)
    writer.add_uint32(f"{arch}.context_length", 8192)
    writer.add_uint32(f"{arch}.rope.scaling.original_context_length", 4096)
    writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5)
    writer.add_token_list([f"t{i}" for i in range(vocab)])
    writer.add_token_types([1] * vocab)

    def _mat(rows: int, cols: int) -> np.ndarray:
        return rng.standard_normal((rows, cols)).astype(np.float32) * 0.05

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
    for suffix, rows, cols in (
        ("attn_qkv", hidden * 3, hidden),
        ("attn_output", hidden, hidden),
        ("ffn_up", inter * 2, hidden),
        ("ffn_down", hidden, inter),
    ):
        writer.add_tensor(
            f"blk.0.{suffix}.weight",
            encode_q4_k(_mat(rows, cols)),
            raw_dtype=GGMLQuantizationType.Q4_K,
        )
    ones = np.ones((hidden,), dtype=np.float32)
    writer.add_tensor("blk.0.attn_norm.weight", ones)
    writer.add_tensor("blk.0.ffn_norm.weight", ones)
    writer.add_tensor("output_norm.weight", ones)
    rope_factors = np.full((hidden // 8,), 1.25, dtype=np.float32)
    writer.add_tensor("rope_factors_long.weight", rope_factors)
    writer.add_tensor("rope_factors_short.weight", rope_factors)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    destination = tmp_path / f"{arch}_out"
    assert _convert(gguf_path, destination, quant_source="preserve") is True

    report = _report(destination)
    assert report["gates"] == {"weight": "pass", "preserve": "pass"}
    assert report["preserve"]["preserved_by_qtype"] == {"Q4_K": 4, "Q8_0": 2}
    skipped = {
        item["name"]: item["reason"]
        for item in report["source_tensors_without_output"]
    }
    assert skipped == {
        "rope_factors_long.weight": "reproduced_from_config",
        "rope_factors_short.weight": "reproduced_from_config",
    }
    config = json.loads((destination / "config.json").read_text())
    assert config["model_type"] == "phi3"
    assert config["rope_scaling"]["type"] == "longrope"
    assert config["quantization"]["scheme"] == "gguf_preserve_v1"


def test_preserve_phi_fuses_split_qkv_to_float16(tmp_path):
    """A Phi-3 GGUF with split attn_q/k/v fuses QKV in float16 while preserving other layers."""
    from gguf import GGMLQuantizationType, GGUFWriter

    from tests.quant_fixtures import encode_q4_k, encode_q8_0

    hidden, inter, vocab = 256, 256, 32
    rng = np.random.default_rng(29)
    gguf_path = tmp_path / "phi3_split.gguf"
    writer = GGUFWriter(str(gguf_path), "phi3")
    writer.add_name("synthetic-phi3-split")
    writer.add_uint32("phi3.vocab_size", vocab)
    writer.add_uint32("phi3.embedding_length", hidden)
    writer.add_uint32("phi3.block_count", 1)
    writer.add_uint32("phi3.attention.head_count", 4)
    writer.add_uint32("phi3.attention.head_count_kv", 4)
    writer.add_uint32("phi3.feed_forward_length", inter)
    writer.add_uint32("phi3.context_length", 4096)
    writer.add_float32("phi3.attention.layer_norm_rms_epsilon", 1e-5)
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
        ("attn_k", hidden, hidden),
        ("attn_v", hidden, hidden),
        ("attn_output", hidden, hidden),
        ("ffn_up", inter * 2, hidden),
        ("ffn_down", hidden, inter),
    ):
        writer.add_tensor(
            f"blk.0.{suffix}.weight",
            encode_q4_k(_mat(rows, cols)),
            raw_dtype=GGMLQuantizationType.Q4_K,
        )
    ones = np.ones((hidden,), dtype=np.float32)
    writer.add_tensor("blk.0.attn_norm.weight", ones)
    writer.add_tensor("blk.0.ffn_norm.weight", ones)
    writer.add_tensor("output_norm.weight", ones)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    destination = tmp_path / "phi3_split_out"
    assert _convert(gguf_path, destination, quant_source="preserve") is True

    report = _report(destination)
    assert report["gates"] == {"weight": "pass", "preserve": "pass"}
    assert report["preserve"]["preserved_by_qtype"] == {"Q4_K": 3, "Q8_0": 1}
    assert report["preserve"]["kept_float16"]["counts"]["fused_qkv_split_source"] == 3
    assert (
        report["tensor_layout"]["model.layers.0.self_attn.qkv_proj.weight"]["layout"]
        == "transformed"
    )
    assert report["source_tensors_without_output"] == []


def test_non_affine_fallback_refits_q2k_tensors_in_pure_numpy(tmp_path, capsys):
    """Opt-in --non-affine-fallback 4bit/8bit refits non-affine GGUFs (e.g. Q2_K/IQ*) on Linux."""
    from gguf import GGMLQuantizationType, GGUFWriter

    from tests.quant_fixtures import encode_q8_0

    hidden, inter, vocab = 256, 256, 32
    rng = np.random.default_rng(41)
    gguf_path = tmp_path / "llama_q2k.gguf"
    writer = GGUFWriter(str(gguf_path), "llama")
    writer.add_name("synthetic-llama-q2k")
    writer.add_uint32("llama.vocab_size", vocab)
    writer.add_uint32("llama.embedding_length", hidden)
    writer.add_uint32("llama.block_count", 1)
    writer.add_uint32("llama.attention.head_count", 4)
    writer.add_uint32("llama.attention.head_count_kv", 2)
    writer.add_uint32("llama.feed_forward_length", inter)
    writer.add_uint32("llama.context_length", 128)
    writer.add_float32("llama.attention.layer_norm_rms_epsilon", 1e-5)
    writer.add_token_list([f"t{i}" for i in range(vocab)])
    writer.add_token_types([1] * vocab)

    def _mat(rows: int, cols: int) -> np.ndarray:
        return rng.standard_normal((rows, cols)).astype(np.float32) * 0.05

    def _random_q2_k(rows: int, cols: int) -> np.ndarray:
        blocks = rows * (cols // 256)
        raw = np.zeros((blocks, 84), dtype=np.uint8)
        raw[:, :16] = rng.integers(1, 255, size=(blocks, 16), dtype=np.uint8)
        raw[:, 16:80] = rng.integers(0, 256, size=(blocks, 64), dtype=np.uint8)
        raw[:, 80:82] = np.array([0.01], dtype=np.float16).view(np.uint8)
        raw[:, 82:84] = np.array([0.005], dtype=np.float16).view(np.uint8)
        return raw.reshape(rows, (cols // 256) * 84)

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
            _random_q2_k(rows, cols),
            raw_dtype=GGMLQuantizationType.Q2_K,
        )
    ones = np.ones((hidden,), dtype=np.float32)
    writer.add_tensor("blk.0.attn_norm.weight", ones)
    writer.add_tensor("blk.0.ffn_norm.weight", ones)
    writer.add_tensor("output_norm.weight", ones)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    # Default (strict float16 fallback) refuses because Q2_K dominates the bytes.
    assert _convert(gguf_path, tmp_path / "strict_out", quant_source="preserve") is False
    assert "--non-affine-fallback 4bit" in capsys.readouterr().out

    # Invalid fallback is rejected cleanly.
    assert (
        _convert(
            gguf_path,
            tmp_path / "bad_out",
            quant_source="preserve",
            non_affine_fallback="3bit",
        )
        is False
    )
    assert "--non-affine-fallback" in capsys.readouterr().out

    # Opt-in 4bit refit succeeds on Linux/pure-NumPy and gates honestly under `inexact`.
    out_4bit = tmp_path / "refit_4bit"
    assert (
        _convert(
            gguf_path,
            out_4bit,
            quant_source="preserve",
            non_affine_fallback="4bit",
        )
        is True
    )
    report_4 = _report(out_4bit)
    assert report_4["gates"] == {"weight": "pass", "preserve": "pass"}
    assert report_4["preserve"]["preserved_by_qtype"] == {"Q2_K": 7, "Q8_0": 1}
    assert report_4["preserve"]["preserved_by_bits"] == {"4": 7, "8": 1}
    assert report_4["preserve"]["tiers"]["exact"]["tensors_compared"] == 1
    assert report_4["preserve"]["tiers"]["inexact"]["tensors_compared"] == 7

    # Opt-in 8bit refit achieves lower error under the 8-bit tolerance ceiling.
    out_8bit = tmp_path / "refit_8bit"
    assert (
        _convert(
            gguf_path,
            out_8bit,
            quant_source="preserve",
            non_affine_fallback="8bit",
        )
        is True
    )
    report_8 = _report(out_8bit)
    assert report_8["gates"] == {"weight": "pass", "preserve": "pass"}
    assert report_8["preserve"]["preserved_by_bits"] == {"8": 8}
    assert (
        report_8["preserve"]["tiers"]["inexact"]["max_relative_l2"]
        < report_4["preserve"]["tiers"]["inexact"]["max_relative_l2"]
    )
