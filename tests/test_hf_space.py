"""Unit tests for the Hugging Face Space publisher preflight and OAuth wiring."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from gguf2mlx.publish import PublishError, PublishResult

SPACE_DIR = Path(__file__).resolve().parents[1] / "spaces" / "gguf2mlx-publisher"


def _load_preflight_module() -> Any:
    spec = importlib.util.spec_from_file_location("space_preflight", SPACE_DIR / "preflight.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


PREFLIGHT = _load_preflight_module()


class _FakeSpaceHub:
    def __init__(self, files: dict[str, int], sha: str = "a" * 40) -> None:
        self._files = files
        self._sha = sha
        self.calls: list[str] = []

    def resolve_revision(self, repo_id: str, revision: str) -> str:
        self.calls.append(f"resolve:{repo_id}@{revision}")
        return self._sha

    def list_file_sizes(self, repo_id: str, revision: str) -> dict[str, int]:
        self.calls.append(f"list:{repo_id}@{revision}")
        return dict(self._files)


def test_space_readme_declares_gradio_and_hf_oauth() -> None:
    text = (SPACE_DIR / "README.md").read_text(encoding="utf-8")
    assert text.startswith("---\n")
    frontmatter = yaml.safe_load(text.split("---\n", 2)[1])
    assert frontmatter["sdk"] == "gradio"
    assert frontmatter["app_file"] == "app.py"
    assert frontmatter["hf_oauth"] is True
    assert set(frontmatter["hf_oauth_scopes"]) >= {"read-repos", "write-repos"}


@pytest.mark.parametrize(
    "gguf_file",
    [
        "Model-IQ4_NL.gguf",
        "Model-IQ2_XXS.gguf",
        "Model-Q2_K.gguf",
        "Model-Q3_K_M.gguf",
        "Model-MXFP4.gguf",
    ],
)
def test_preflight_blocks_non_affine_quants_before_hub_call(gguf_file: str) -> None:
    hub = _FakeSpaceHub({gguf_file: 1024})
    report = PREFLIGHT.preflight_check(
        source_repo="org/model-GGUF",
        gguf_file=gguf_file,
        destination_repo="user/model-MLX",
        quant_source="preserve",
        hub=hub,
    )
    assert report.ok is False
    assert "affine" in report.reason
    assert hub.calls == []


def test_preflight_blocks_oversized_gguf_and_stricter_fp16_cap() -> None:
    hub = _FakeSpaceHub({"model-Q4_K_M.gguf": 3 * 1024**3})
    cap = 4 * 1024**3

    ok_preserve = PREFLIGHT.preflight_check(
        source_repo="org/model-GGUF",
        gguf_file="model-Q4_K_M.gguf",
        destination_repo="user/model-MLX",
        quant_source="preserve",
        max_bytes=cap,
        hub=hub,
    )
    assert ok_preserve.ok is True
    assert ok_preserve.total_bytes == 3 * 1024**3

    # FP16 ('requant') enforces half the byte cap to prevent OOM on CPU Basic.
    blocked_fp16 = PREFLIGHT.preflight_check(
        source_repo="org/model-GGUF",
        gguf_file="model-Q4_K_M.gguf",
        destination_repo="user/model-MLX",
        quant_source="requant",
        max_bytes=cap,
        hub=hub,
    )
    assert blocked_fp16.ok is False
    assert "exceeds this Space's" in blocked_fp16.reason


def test_preflight_sums_split_shards_and_rejects_missing_shard() -> None:
    hub_complete = _FakeSpaceHub({
        "model-00001-of-00002.gguf": 500,
        "model-00002-of-00002.gguf": 700,
    })
    ok = PREFLIGHT.preflight_check(
        source_repo="org/model-GGUF",
        gguf_file="model-00001-of-00002.gguf",
        destination_repo="user/model-MLX",
        max_bytes=2000,
        hub=hub_complete,
    )
    assert ok.ok is True
    assert ok.shards == ("model-00001-of-00002.gguf", "model-00002-of-00002.gguf")
    assert ok.total_bytes == 1200

    hub_partial = _FakeSpaceHub({"model-00001-of-00002.gguf": 500})
    bad = PREFLIGHT.preflight_check(
        source_repo="org/model-GGUF",
        gguf_file="model-00001-of-00002.gguf",
        destination_repo="user/model-MLX",
        max_bytes=2000,
        hub=hub_partial,
    )
    assert bad.ok is False
    assert "missing" in bad.reason.lower()


def test_run_space_publish_requires_oauth_token_unless_dry_run() -> None:
    hub = _FakeSpaceHub({"model-Q4_K_M.gguf": 1024})
    captured: list[dict[str, Any]] = []

    def _fake_publish(**kwargs: Any) -> PublishResult:
        captured.append(kwargs)
        return PublishResult(
            destination=kwargs["destination_repo"],
            commit_url="" if kwargs["dry_run"] else "https://huggingface.co/user/model-MLX/commit/1",
            provenance={"quant_source": kwargs["quant_source"]},
            shards=["model-Q4_K_M.gguf"],
            files=["config.json", "model.safetensors"],
            licenses=["LICENSE"],
            commit_message="Convert",
            dry_run=kwargs["dry_run"],
            verified_load=False,
        )

    with pytest.raises(PublishError, match="Sign in"):
        PREFLIGHT.run_space_publish(
            source_repo="org/model-GGUF",
            gguf_file="model-Q4_K_M.gguf",
            destination_repo="user/model-MLX",
            dry_run=False,
            oauth_token=None,
            preflight_hub=hub,
            publish_fn=_fake_publish,
        )
    assert captured == []

    dry = PREFLIGHT.run_space_publish(
        source_repo="org/model-GGUF",
        gguf_file="model-Q4_K_M.gguf",
        destination_repo="user/model-MLX",
        dry_run=True,
        oauth_token=None,
        preflight_hub=hub,
        publish_fn=_fake_publish,
    )
    assert dry["status"] == "dry_run"
    assert captured[0]["quant_source"] == "preserve"
    assert captured[0]["quantize"] is False
    assert captured[0]["verify_load"] is False

    live = PREFLIGHT.run_space_publish(
        source_repo="org/model-GGUF",
        gguf_file="model-Q4_K_M.gguf",
        destination_repo="user/model-MLX",
        dry_run=False,
        oauth_token="hf_oauth_token",
        preflight_hub=hub,
        publish_fn=_fake_publish,
    )
    assert live["status"] == "published"
    assert live["destination_url"] == "https://huggingface.co/user/model-MLX"
    assert captured[1]["token"] == "hf_oauth_token"


def test_preflight_allows_non_affine_when_refit_fallback_selected() -> None:
    """Selecting non_affine_fallback=4bit unlocks IQ*/Q2_K/Q3_K in HF Space preflight."""
    hub = _FakeSpaceHub(files={"model-IQ4_XS.gguf": 500 * 1024**2})
    blocked = PREFLIGHT.preflight_check(
        source_repo="org/model-GGUF",
        gguf_file="model-IQ4_XS.gguf",
        destination_repo="user/model-MLX",
        quant_source="preserve",
        non_affine_fallback="float16",
        hub=hub,
    )
    assert blocked.ok is False

    allowed = PREFLIGHT.preflight_check(
        source_repo="org/model-GGUF",
        gguf_file="model-IQ4_XS.gguf",
        destination_repo="user/model-MLX",
        quant_source="preserve",
        non_affine_fallback="4bit",
        hub=hub,
    )
    assert allowed.ok is True
    assert any("IQ4_XS" in w and "4bit" in w for w in allowed.warnings)
