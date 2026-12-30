"""Preflight gating and publish orchestration for the gguf2mlx HF Space.

Kept free of Gradio imports so every validation, size-cap, OAuth, and publish
path is unit-testable offline without installing ``gradio``.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from gguf2mlx.adapters import DEFAULT_REGISTRY
from gguf2mlx.publish import (
    PublishError,
    PublishResult,
    discover_shards,
    publish,
    validate_gguf_file,
    validate_repo_id,
)

#: Default source GGUF size cap for free HF CPU Basic Spaces (16 GB RAM).
DEFAULT_MAX_GGUF_BYTES = int(4.5 * 1024**3)

#: Quantization tags in GGUF filenames that have no affine MLX re-expression.
_NON_AFFINE_FILENAME_RE = re.compile(
    r"(?:^|[._-])(IQ[1-4]_[A-Z]+|Q[23]_K(?:_[A-Z]+)?|TQ[12]_0|MXFP4)(?:[._-]|$)",
    re.IGNORECASE,
)


def max_gguf_bytes_from_env() -> int:
    """Read the configured Space GGUF size cap in bytes."""
    raw = os.environ.get("GGUF2MLX_SPACE_MAX_BYTES", "").strip()
    if not raw:
        return DEFAULT_MAX_GGUF_BYTES
    try:
        value = int(raw)
    except ValueError as error:
        raise PublishError(
            f"GGUF2MLX_SPACE_MAX_BYTES must be a positive integer, got {raw!r}"
        ) from error
    if value <= 0:
        raise PublishError("GGUF2MLX_SPACE_MAX_BYTES must be positive")
    return value


def format_gib(num_bytes: int) -> str:
    """Format a byte count as GiB (or MiB when under 1 GiB)."""
    if num_bytes < 1024**3:
        return f"{num_bytes / (1024**2):.1f} MiB"
    return f"{num_bytes / (1024**3):.2f} GiB"


@dataclass(frozen=True)
class PreflightReport:
    """Result of validating a publish request before downloading weights."""

    source_repo: str
    source_revision: str
    gguf_file: str
    destination_repo: str
    quant_source: str
    shards: tuple[str, ...] = ()
    total_bytes: int = 0
    max_bytes: int = DEFAULT_MAX_GGUF_BYTES
    ok: bool = False
    reason: str = ""
    warnings: tuple[str, ...] = field(default_factory=tuple)


class _DefaultSpaceHub:
    """Lazy Hugging Face Hub wrapper that fetches file metadata and sizes."""

    def __init__(self, token: str | None) -> None:
        from huggingface_hub import HfApi

        self._api = HfApi(token=token)

    def resolve_revision(self, repo_id: str, revision: str) -> str:
        info = self._api.model_info(repo_id=repo_id, revision=revision, files_metadata=False)
        sha = getattr(info, "sha", None)
        if not sha:
            raise PublishError(f"could not resolve commit for {repo_id}@{revision}")
        return str(sha)

    def list_file_sizes(self, repo_id: str, revision: str) -> dict[str, int]:
        info = self._api.model_info(repo_id=repo_id, revision=revision, files_metadata=True)
        sizes: dict[str, int] = {}
        for sibling in getattr(info, "siblings", None) or ():
            rfilename = getattr(sibling, "rfilename", None)
            if not rfilename:
                continue
            size = getattr(sibling, "size", None)
            if size is None:
                lfs = getattr(sibling, "lfs", None)
                if isinstance(lfs, dict):
                    size = lfs.get("size")
                elif lfs is not None:
                    size = getattr(lfs, "size", None)
            sizes[str(rfilename)] = int(size or 0)
        return sizes


def preflight_check(
    *,
    source_repo: str,
    gguf_file: str,
    destination_repo: str,
    source_revision: str = "main",
    quant_source: str = "preserve",
    non_affine_fallback: str = "float16",
    token: str | None = None,
    max_bytes: int | None = None,
    hub: Any = None,
) -> PreflightReport:
    """Validate inputs, shard completeness, quant compatibility, and size cap.

    Never downloads weight payloads. Fails closed with an actionable ``reason``
    when the request would OOM the Space or fail preserve viability.
    """
    cap = max_gguf_bytes_from_env() if max_bytes is None else max_bytes
    src = source_repo.strip()
    dst = destination_repo.strip()
    gguf = gguf_file.strip()
    rev_req = (source_revision or "main").strip() or "main"

    def _fail(reason: str, *, resolved: str = rev_req, shards: tuple[str, ...] = (), total: int = 0) -> PreflightReport:
        return PreflightReport(
            source_repo=src,
            source_revision=resolved,
            gguf_file=gguf,
            destination_repo=dst,
            quant_source=quant_source,
            shards=shards,
            total_bytes=total,
            max_bytes=cap,
            ok=False,
            reason=reason,
        )

    if quant_source not in {"preserve", "requant"}:
        return _fail(
            f"Unsupported quant_source {quant_source!r}; choose 'preserve' or 'requant'."
        )
    if non_affine_fallback not in {"float16", "4bit", "8bit"}:
        return _fail(
            f"Unsupported non_affine_fallback {non_affine_fallback!r}; "
            "choose 'float16', '4bit', or '8bit'."
        )
    try:
        validate_repo_id(src)
        validate_repo_id(dst)
        validate_gguf_file(gguf)
    except PublishError as error:
        return _fail(str(error))

    if src.lower() == dst.lower():
        return _fail("Destination repository must be different from the source repository.")

    warnings: list[str] = []
    if quant_source == "preserve":
        match = _NON_AFFINE_FILENAME_RE.search(gguf)
        if match is not None:
            tag = match.group(1).upper()
            if non_affine_fallback == "float16":
                return _fail(
                    f"{tag} uses non-uniform codebooks or 16-value sub-blocks that have no "
                    "exact MLX affine re-expression. Choose a Q4_0/Q4_K/Q5_K/Q6_K/Q8_0 GGUF "
                    "for strict preserve mode, select non-affine fallback '4bit'/'8bit' "
                    "for pure-NumPy affine refit, or switch to FP16 ('requant')."
                )
            warnings.append(
                f"{tag} is non-affine; decoded tensors will be refitted to "
                f"{non_affine_fallback} MLX affine groups in pure NumPy (inexact tier)."
            )
    else:
        warnings.append(
            "FP16 ('requant') expands quantized GGUFs by ~2-4x on disk and RAM; "
            "use 'preserve' whenever the architecture supports it."
        )

    client = hub if hub is not None else _DefaultSpaceHub(token=token)
    try:
        resolved = client.resolve_revision(src, rev_req)
        file_sizes = client.list_file_sizes(src, resolved)
        shards = tuple(discover_shards(gguf, sorted(file_sizes)))
    except Exception as error:  # noqa: BLE001
        return _fail(str(error))

    missing = [shard for shard in shards if shard not in file_sizes]
    if missing:
        return _fail(
            f"GGUF file(s) not found in {src}@{resolved[:12]}: {', '.join(missing)}",
            resolved=resolved,
            shards=shards,
        )

    total_bytes = sum(int(file_sizes.get(shard, 0)) for shard in shards)
    # FP16 expansion needs tighter headroom on Linux CPU Basic Spaces.
    effective_cap = cap if quant_source == "preserve" else max(1, cap // 2)
    if total_bytes > effective_cap:
        return _fail(
            f"Source GGUF is {format_gib(total_bytes)}, which exceeds this Space's "
            f"{format_gib(effective_cap)} limit for {quant_source} mode. "
            "Run `gguf2mlx publish` locally or via `.github/workflows/publish-mlx.yml` "
            "for larger checkpoints.",
            resolved=resolved,
            shards=shards,
            total=total_bytes,
        )

    return PreflightReport(
        source_repo=src,
        source_revision=resolved,
        gguf_file=gguf,
        destination_repo=dst,
        quant_source=quant_source,
        shards=shards,
        total_bytes=total_bytes,
        max_bytes=effective_cap,
        ok=True,
        reason="Preflight passed.",
        warnings=tuple(warnings),
    )


def supported_preserve_arches_summary() -> str:
    """Human-readable sorted list of architectures supporting preserve mode."""
    return ", ".join(sorted(DEFAULT_REGISTRY.preserve_arches))


def run_space_publish(
    *,
    source_repo: str,
    gguf_file: str,
    destination_repo: str,
    source_revision: str = "main",
    quant_source: str = "preserve",
    non_affine_fallback: str = "float16",
    private: bool = True,
    dry_run: bool = False,
    oauth_token: str | None = None,
    max_bytes: int | None = None,
    preflight_hub: Any = None,
    publish_fn: Callable[..., PublishResult] = publish,
) -> dict[str, Any]:
    """Run upfront preflight checks and invoke ``gguf2mlx.publish.publish``."""
    if not dry_run and not oauth_token:
        raise PublishError(
            "Sign in with your Hugging Face account first so the Space can create "
            "and upload to your destination repository (or enable Dry Run to inspect)."
        )

    report = preflight_check(
        source_repo=source_repo,
        gguf_file=gguf_file,
        destination_repo=destination_repo,
        source_revision=source_revision,
        quant_source=quant_source,
        non_affine_fallback=non_affine_fallback,
        token=oauth_token,
        max_bytes=max_bytes,
        hub=preflight_hub,
    )
    if not report.ok:
        raise PublishError(report.reason)

    publish_kwargs: dict[str, Any] = {
        "source_repo": report.source_repo,
        "gguf_file": report.gguf_file,
        "destination_repo": report.destination_repo,
        "source_revision": report.source_revision,
        "token": oauth_token,
        "private": private,
        "quantize": False,
        "quant_source": report.quant_source,
        "dry_run": dry_run,
        "verify_load": False,
    }
    if non_affine_fallback != "float16":
        publish_kwargs["non_affine_fallback"] = non_affine_fallback
    result = publish_fn(**publish_kwargs)
    return {
        "status": "dry_run" if result.dry_run else "published",
        "destination": result.destination,
        "destination_url": f"https://huggingface.co/{result.destination}",
        "commit_url": result.commit_url,
        "shards": result.shards,
        "files": result.files,
        "licenses": result.licenses,
        "provenance": result.provenance,
        "warnings": list(report.warnings),
    }
