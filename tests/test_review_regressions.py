"""Regression tests for bugs identified in the code review."""

from __future__ import annotations

import hashlib
import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest

from gguf2mlx import chat_validation, fidelity
from gguf2mlx import gguf2mlx as core
from gguf2mlx import publish as publishing
from gguf2mlx.quantize import gguf_codes
from gguf2mlx.tokenizer import TokenizerSchemaError, TokenizerSource
from gguf2mlx.vision_qwen3 import Qwen3VisionAdapter


class _Field:
    def __init__(self, value):
        self._value = value

    def contents(self):
        return self._value


class _Reader:
    def __init__(self, metadata, tensors=()):
        self._metadata = metadata
        self.tensors = list(tensors)

    def get_field(self, key):
        value = self._metadata.get(key)
        return None if value is None else _Field(value)


def test_q6k_negative_d_matched_pair_is_exact_without_clipping():
    # One Q6_K block: 256 values = 8 pairs of 16-value sub-blocks.
    block = np.zeros(210, dtype=np.uint8)
    # Set q = 0 everywhere (ql=0, qh=0) to trigger the asymmetric [-32, +31] edge.
    block[192:208] = np.uint8(2)  # positive sc = +2 across all sub-blocks
    block[208:210] = np.frombuffer(np.float16(-0.5).tobytes(), dtype=np.uint8)

    result = gguf_codes.q6_k_to_affine(block, (1, 256), floating_dtype="float16")
    decoded = gguf_codes.affine_decode(
        result.packed, result.scales, result.biases, result.bits, result.group_size
    )
    # Exact target: d * sc * (q - 32) = (-0.5) * 2 * (-32) = +32.0
    assert result.exact is True
    assert np.all(result.scales > 0)
    assert np.allclose(decoded, 32.0, atol=0.0)


def test_pack_and_unpack_codes_reject_invalid_inputs():
    with pytest.raises(ValueError, match="in \\[0, 15\\]"):
        gguf_codes.pack_codes(np.full((1, 32), 16, dtype=np.uint8), 4)
    with pytest.raises(ValueError, match="uint32"):
        gguf_codes.unpack_codes(np.zeros((1, 4), dtype=np.float32), 4, 32)
    empty = gguf_codes.unpack_codes(np.zeros((0, 6), dtype=np.uint32), 6, 32)
    assert empty.shape == (0, 32)
    empty_refit = gguf_codes.refit_tensor_to_affine(np.zeros((0, 32), dtype=np.float32), 4)
    assert empty_refit.packed.shape == (0, 4)


def test_audit_preserved_rejects_unknown_tier(tmp_path):
    reader = _Reader({}, tensors=[])
    plan = {"blk.0.attn_q.weight": {"source": "blk.0.attn_q.weight", "tier": "bogus"}}
    with pytest.raises(ValueError, match="unknown preserve tier"):
        fidelity.audit_preserved(tmp_path, reader, plan)


def test_detect_architecture_does_not_let_name_override_explicit_arch():
    reader = _Reader({"general.architecture": "llama", "general.name": "llama-phi-4-distill"})
    assert core.detect_architecture(reader) == "llama"
    assert core.detect_architecture(_Reader({"general.name": "dolphin-7b"})) == "unknown"


def test_build_config_prefers_arch_namespace_over_llama():
    reader = _Reader({
        "general.architecture": "qwen2",
        "qwen2.vocab_size": 151936,
        "llama.vocab_size": 32000,
        "qwen2.embedding_length": 2048,
        "llama.embedding_length": 4096,
        "qwen2.block_count": 24,
        "llama.block_count": 32,
        "qwen2.attention.head_count": 16,
        "llama.attention.head_count": 32,
        "qwen2.attention.head_count_kv": 2,
        "qwen2.feed_forward_length": 5504,
        "qwen2.context_length": 32768,
        "qwen2.rope.freq_base": 1000000.0,
        "qwen2.attention.layer_norm_rms_epsilon": 1e-6,
    })
    config = core.build_config(reader, "qwen2")
    assert config["vocab_size"] == 151936
    assert config["hidden_size"] == 2048
    assert config["num_hidden_layers"] == 24
    assert config["num_attention_heads"] == 16
    assert config["num_key_value_heads"] == 2
    assert config["intermediate_size"] == 5504


def test_package_mlx_directory_refuses_symlinks(tmp_path):
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    (model_dir / "leak.txt").symlink_to(outside)

    assert core.package_mlx_directory(str(model_dir), str(tmp_path / "out.mlx")) is False


def test_verify_mlx_bundle_rejects_duplicate_and_missing_size(tmp_path):
    payload = b"hello"
    sha = hashlib.sha256(payload).hexdigest()
    dup_bundle = tmp_path / "dup.mlx"
    manifest = {"files": [{"path": "a.bin", "size": len(payload), "sha256": sha}]}
    with zipfile.ZipFile(dup_bundle, "w") as zf:
        zf.writestr("a.bin", payload)
        zf.writestr("a.bin", payload)
        zf.writestr("manifest.json", json.dumps(manifest))
    assert core.verify_mlx_bundle(str(dup_bundle)) is False

    nosize_bundle = tmp_path / "nosize.mlx"
    manifest_nosize = {"files": [{"path": "a.bin", "sha256": sha}]}
    with zipfile.ZipFile(nosize_bundle, "w") as zf:
        zf.writestr("a.bin", payload)
        zf.writestr("manifest.json", json.dumps(manifest_nosize))
    assert core.verify_mlx_bundle(str(nosize_bundle)) is False


def test_merge_shards_refuses_standalone_gguf_containers(tmp_path):
    s1 = tmp_path / "m-00001-of-00002.gguf"
    s2 = tmp_path / "m-00002-of-00002.gguf"
    s1.write_bytes(b"GGUF\x03\x00\x00\x00shard1")
    s2.write_bytes(b"GGUF\x03\x00\x00\x00shard2")
    with pytest.raises(publishing.PublishError, match="standalone GGUF container"):
        publishing.merge_shards([s1, s2], tmp_path / "merged.gguf")


def test_discover_shards_preserves_casing():
    files = ["model-00001-OF-00002.GGUF", "model-00002-OF-00002.GGUF"]
    assert publishing.discover_shards(files[0], files) == files


def test_validate_gguf_file_rejects_control_chars():
    with pytest.raises(publishing.PublishError, match="control characters"):
        publishing.validate_gguf_file("bad\nname.gguf")


def test_chat_validation_uses_sandboxed_jinja2():
    payload = "{{ ''.__class__.__mro__[1].__subclasses__() }}"
    with pytest.raises(ValueError, match="rendering failed"):
        chat_validation.validate_chat_template(payload)


def test_tokenizer_source_build_validates():
    source = TokenizerSource(tokens=[], token_types=[], merges=[], scores=[], model="bpe")
    with pytest.raises(TokenizerSchemaError):
        source.build()


def test_qwen3_hybrid_markers_include_deepstack_and_pos_embed():
    assert ".deepstack_merger_list." in Qwen3VisionAdapter.hybrid_gguf_markers
    assert ".pos_embed." in Qwen3VisionAdapter.hybrid_gguf_markers


def test_compare_worst_record_prefers_nan():
    records = [
        {"name": "healthy", "relative_l2": 0.5, "finite": True, "bit_exact": False},
        {"name": "corrupt", "relative_l2": float("nan"), "finite": False, "bit_exact": False},
    ]
    gate = fidelity.evaluate_weight_gate(records, "float16")
    assert gate["status"] == "fail"
    assert gate["worst_tensor"] == "corrupt"


def test_hf_download_forwards_token(tmp_path):
    calls = {}

    class _FakeHub:
        def hf_hub_download(self, repo, filename, revision=None, token=None):
            calls.update(repo=repo, filename=filename, revision=revision, token=token)
            return str(tmp_path / filename)

    hub = publishing.HuggingFaceHub(token="hf_secret")
    hub._module = _FakeHub()
    hub.download("org/repo", "model.gguf", "main")
    assert calls["token"] == "hf_secret"
    assert SimpleNamespace(**calls).repo == "org/repo"
