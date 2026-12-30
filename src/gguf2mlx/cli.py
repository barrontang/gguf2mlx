"""Command-line interface for ``gguf2mlx``."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from . import fidelity
from .quantize import gguf_codes


def _configure_logging(*, verbose: bool = False, quiet: bool = False) -> None:
    """Send the ``gguf2mlx`` logger to stderr at the requested verbosity.

    Records never go to stdout: ``--json`` writes a single object there, and a
    log line mixed into it would make the output unparseable.
    """
    from . import gguf2mlx as core

    level = logging.DEBUG if verbose else logging.WARNING if quiet else logging.INFO
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("gguf2mlx: %(levelname)s %(message)s"))
    core._LOG.handlers.clear()
    core._LOG.addHandler(handler)
    core._LOG.setLevel(level)
    core._LOG.propagate = False


def _convert_json_summary(output_dir: Path, success: bool) -> dict[str, Any]:
    """Machine-readable result for ``--json``, read back from the report."""
    report_path = output_dir / fidelity.REPORT_NAME
    summary: dict[str, Any] = {
        "ok": success,
        "output": str(output_dir),
        "report": str(report_path) if report_path.is_file() else None,
    }
    if not report_path.is_file():
        return summary
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        summary["error"] = f"unreadable report: {error}"
        return summary
    weight = (report.get("fidelity") or {}).get("weight") or {}
    preserve = report.get("preserve") or {}
    summary.update(
        {
            "schema_version": report.get("schema_version"),
            "architecture": report.get("architecture"),
            "dtype": report.get("dtype"),
            "source": report.get("source"),
            "gates": {
                "weight": weight.get("status"),
                "preserve": preserve.get("gate"),
            },
            "weight": {
                "tensors_compared": weight.get("tensors_compared"),
                "max_relative_l2": weight.get("max_relative_l2"),
                "failures": weight.get("failures", []),
            },
        }
    )
    return summary


def _add_convert_arguments(parser: argparse.ArgumentParser) -> None:
    from . import gguf2mlx as core

    parser.add_argument(
        "--type",
        dest="model_type",
        choices=["auto", "llm", "vlm", "text-encoder"],
        default="auto",
        help="Conversion family (default: auto-detect multimodal metadata/tensors)",
    )
    parser.add_argument(
        "--mmproj",
        help="Companion vision/projector GGUF for split VLM releases",
    )
    parser.add_argument(
        "--hf-model",
        help="Matching full HF VLM repository or local directory for config/assets",
    )
    parser.add_argument(
        "--hf-fallback-vision",
        help="Use original vision weights from this matching HF VLM repository/local directory",
    )
    parser.add_argument(
        "--hf-revision",
        default="main",
        help="HF source revision; pin a commit for reproducibility",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use only local/cached HF VLM assets",
    )
    parser.add_argument("--input", "-i", required=True, help="Input GGUF file path")
    parser.add_argument("--output", "-o", help="Output MLX directory")
    parser.add_argument(
        "--dtype",
        default=None,
        choices=["float16", "float32", "bfloat16"],
        help="Output dtype (default: BF16 for text-encoder, FP16 otherwise)",
    )
    parser.add_argument(
        "--max-shard-gb",
        type=float,
        help=(
            "Maximum streamed shard payload in GiB (oversized tensors remain whole; "
            "defaults: float LLM 4.5 GB, direct-quant/VLM 256 MiB)"
        ),
    )
    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Quantize MLX output (VLM requires --direct-quant; quantizes language projections only)",
    )
    parser.add_argument(
        "--q-bits",
        type=int,
        default=4,
        help="Quantization bit-width for mlx-lm (default: 4)",
    )
    parser.add_argument(
        "--q-group-size",
        type=int,
        default=None,
        choices=sorted(core.SUPPORTED_MLX_LM_Q_GROUP_SIZES),
        help=(
            "Quantization group size for mlx-lm (default: 64; preserve mode is "
            "always 32 because the GGUF blocks are 32 values wide)"
        ),
    )
    parser.add_argument(
        "--q-mode",
        type=str,
        default="affine",
        choices=["affine", "mxfp4", "nvfp4", "mxfp8"],
        help="Quantization mode for mlx-lm (default: affine)",
    )
    parser.add_argument(
        "--direct-quant",
        action="store_true",
        help=(
            "Experimental bounded-memory direct quantization path "
            "(affine 4-bit, group size 64; VLM keeps vision/projector floating-point)"
        ),
    )
    parser.add_argument(
        "--quant-source",
        choices=list(core.QUANT_SOURCE_CHOICES),
        default=None,
        help=(
            "Where the quantized weights come from: 'requant' (default) decodes the "
            "GGUF and quantizes from scratch, 'preserve' re-expresses the GGUF "
            "blocks on MLX's affine grid and only rounds the fp16 scale/bias "
            f"(supported architectures: {', '.join(sorted(core.PRESERVE_SOURCE_ARCHES))})"
        ),
    )
    parser.add_argument(
        "--preserve-fallback",
        choices=list(gguf_codes.PRESERVE_FALLBACK_CHOICES),
        default="6bit",
        help=(
            "How --quant-source preserve stores tensors whose codes cannot be "
            "reused (Q6_K: MLX groups are 32 wide, its scale is per 16). '6bit' "
            "(default) keeps the source width at ~1.7e-2 relative L2, '8bit' "
            "costs 1.37x the source bytes for ~4e-3, 'float16' is lossless at "
            "2.4x and is what earlier releases did"
        ),
    )
    parser.add_argument(
        "--non-affine-fallback",
        choices=list(gguf_codes.NON_AFFINE_FALLBACK_CHOICES),
        default="float16",
        help=(
            "How --quant-source preserve handles non-affine block types "
            "(IQ*, Q2_K, Q3_K, TQ*, MXFP4). 'float16' (default) keeps strict "
            "preserve semantics; '4bit' or '8bit' refits decoded tensors onto "
            "MLX's 32-value affine grid in pure NumPy (tracked as inexact)"
        ),
    )
    parser.add_argument(
        "--preserve-source-quant",
        action="store_true",
        help=(
            "Deprecated alias for --quant-source preserve. Kept so existing "
            "Qwen2-VL pipelines keep working."
        ),
    )
    parser.add_argument(
        "--moe-router-protect",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep recognized MoE router tensors at FP16 (default: enabled)",
    )
    parser.add_argument(
        "--mixed-precision",
        action="store_true",
        help="Use FP16 attention/router tensors and 4-bit expert MLP tensors (experimental)",
    )
    parser.add_argument(
        "--skip-weights",
        action="store_true",
        help="Skip weight extraction (metadata + tokenizer only, for inspection)",
    )
    parser.add_argument(
        "--weight-audit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Compare every written tensor against an independent decode of the "
            "source GGUF and fail if they differ (default: enabled; roughly "
            "doubles conversion time)"
        ),
    )
    parser.add_argument(
        "--fallback-chat-template",
        action="store_true",
        help=(
            "Use a validated canonical family Jinja chat template when the GGUF "
            "omits tokenizer.chat_template"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace the contents of a non-empty --output directory",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help=(
            "Print one JSON object (ok, output, report, gates, weight) instead "
            "of a human summary; diagnostics stay on stderr"
        ),
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Log DEBUG diagnostics to stderr"
    )
    parser.add_argument(
        "-q", "--quiet", action="store_true", help="Only log warnings and errors to stderr"
    )


def _run_convert_command(args: argparse.Namespace) -> int:
    from . import gguf2mlx as core

    _configure_logging(
        verbose=bool(getattr(args, "verbose", False)),
        quiet=bool(getattr(args, "quiet", False)),
    )
    if args.output is None:
        args.output = Path(args.input).stem + "-mlx"

    if args.skip_weights:
        from .vlm import is_vlm

        reader = core.GGUFReader(args.input)
        print(f"Architecture: {core.detect_architecture(reader)}")
        print(f"Conversion type: {'vlm' if is_vlm(reader) else 'llm'}")
        print(f"Tensors: {len(reader.tensors)}")
        print(f"Fields: {len(reader.fields)}")
        for name in sorted(reader.fields.keys()):
            print(f"  {name}")
        return 0

    success = False
    if getattr(args, "json", False):
        # ``--json`` promises stdout is one parseable object, but the conversion
        # reports progress and failures with print(). Send all of that to stderr
        # for the duration and let the summary below own stdout.
        with contextlib.redirect_stdout(sys.stderr):
            success = _convert_with_args(args)
    else:
        success = _convert_with_args(args)
    if getattr(args, "json", False):
        print(json.dumps(_convert_json_summary(Path(args.output), success), indent=2))
    return 0 if success else 1


def _convert_with_args(args: argparse.Namespace) -> bool:
    from . import gguf2mlx as core

    return core.convert(
        args.input,
        args.output,
        args.dtype,
        quantize=args.quantize,
        q_bits=args.q_bits,
        q_group_size=args.q_group_size,
        q_mode=args.q_mode,
        direct_quant=args.direct_quant,
        moe_router_protect=args.moe_router_protect,
        mixed_precision=args.mixed_precision,
        model_type=args.model_type,
        mmproj=args.mmproj,
        hf_model=args.hf_model,
        hf_fallback_vision=args.hf_fallback_vision,
        hf_revision=args.hf_revision,
        offline=args.offline,
        preserve_source_quant=args.preserve_source_quant,
        max_shard_gb=args.max_shard_gb,
        weight_audit=args.weight_audit,
        quant_source=getattr(args, "quant_source", None),
        preserve_fallback=getattr(args, "preserve_fallback", "6bit"),
        non_affine_fallback=getattr(args, "non_affine_fallback", "float16"),
        fallback_chat_template=bool(getattr(args, "fallback_chat_template", False)),
        force=bool(getattr(args, "force", False)),
    )


def _run_verify_command(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Dispatch `verify` across bundle integrity, weight audit, and runtime load."""
    from . import gguf2mlx as core

    emit_json = bool(getattr(args, "json", False))

    if args.bundle:
        ok = core.verify_mlx_bundle(args.bundle)
        if emit_json:
            print(json.dumps({"mode": "bundle", "status": "pass" if ok else "fail"}))
        return 0 if ok else 1

    if not args.model_dir:
        parser.error("verify requires --bundle or --model-dir")
    if args.load and args.weights:
        parser.error("--load and --weights are separate checks; run them one at a time")
    if not args.load and not args.weights:
        parser.error("with --model-dir, pass --load or --weights")

    if args.load:
        result = fidelity.load_and_run(args.model_dir)
        if emit_json:
            print(json.dumps({"mode": "load", **result}))
        elif result["status"] == "pass":
            print(
                f"✅ {args.model_dir} loads and runs "
                f"(logits {result['logits_shape']}, all finite)"
            )
        else:
            stage = result.get("stage", "import")
            print(f"❌ Load check failed at {stage}: {result.get('error')}")
        return 0 if result["status"] == "pass" else 1

    if not args.source:
        parser.error("--weights needs --source <model.gguf>")
    try:
        result = fidelity.verify_weights(args.model_dir, args.source)
    except (FileNotFoundError, ValueError) as error:
        print(f"❌ {error}")
        return 1

    gate = result["gate"]
    if emit_json:
        print(
            json.dumps(
                {
                    "mode": "weights",
                    "status": result["status"],
                    "compared": result["compared"],
                    "skipped": result["skipped"],
                    "gate": gate,
                }
            )
        )
    elif result["status"] == "pass":
        print(
            f"✅ weights match the source decode "
            f"({result['compared']} tensors, max relative L2 "
            f"{gate['max_relative_l2']:.2e} vs tolerance {gate['tolerance']:.1e})"
        )
    else:
        print(f"❌ weight mismatch in {gate['failure_count']} tensor(s)")
        for name in gate["failures"]:
            print(f"  - {name}")
    return 0 if result["status"] == "pass" else 1


def _run_publish_command(args: argparse.Namespace) -> int:
    from .publish import PublishError, publish

    try:
        result = publish(
            args.source,
            args.gguf,
            args.dest,
            source_revision=args.source_revision,
            private=args.private,
            quantize=args.quantize,
            quant_source=args.quant_source,
            non_affine_fallback=getattr(args, "non_affine_fallback", "float16"),
            q_bits=args.q_bits,
            q_group_size=args.q_group_size,
            q_mode=args.q_mode,
            dtype=args.dtype,
            token=args.token or os.environ.get("HF_TOKEN"),
            work_dir=args.work_dir,
            keep_work_dir=args.keep_work_dir,
            dry_run=args.dry_run,
            verify_load=args.verify_load,
        )
    except PublishError as error:
        print(f"❌ Publish failed: {error}")
        return 1
    if getattr(result, "dry_run", False):
        print(f"✅ Dry run complete for {result.destination} ({len(result.files)} files)")
    else:
        print(f"✅ Published {result.destination} ({len(result.files)} files)")
    if result.commit_url:
        print(f"   {result.commit_url}")
    print(
        f"   converter {result.provenance['gguf2mlx_version']}, "
        f"{len(result.shards)} source shard(s)"
    )
    if getattr(result, "verified_load", False):
        print("   runtime load check passed (load + finite-logit forward pass)")
    return 0


def main(argv: list[str] | None = None) -> None:
    from . import gguf2mlx as core

    argv = list(argv) if argv is not None else sys.argv[1:]
    command = argv[0] if argv else None

    if command in {"convert", "package", "verify", "publish"}:
        parser = argparse.ArgumentParser(
            description=(
                "gguf2mlx command suite for conversion, packaging, publishing, "
                "and verification"
            )
        )
        subparsers = parser.add_subparsers(dest="command", required=True)

        convert_parser = subparsers.add_parser("convert", help="Convert GGUF to MLX directory")
        _add_convert_arguments(convert_parser)

        package_parser = subparsers.add_parser(
            "package", help="Package an MLX model directory into a .mlx bundle"
        )
        package_parser.add_argument(
            "--model-dir", "-m", required=True, help="Input MLX model directory"
        )
        package_parser.add_argument(
            "--output", "-o", help="Output .mlx bundle path (default: <model-dir>.mlx)"
        )

        verify_parser = subparsers.add_parser(
            "verify",
            help="Verify a .mlx bundle, an artifact's weights, or that it loads",
        )
        verify_parser.add_argument("--bundle", "-b", help="Path to .mlx bundle")
        verify_parser.add_argument(
            "--model-dir", "-m", help="Converted MLX model directory"
        )
        verify_parser.add_argument(
            "--source", "-s", help="Source GGUF that produced --model-dir"
        )
        verify_parser.add_argument(
            "--load",
            action="store_true",
            help="Load with mlx_lm and run one forward pass (requires MLX)",
        )
        verify_parser.add_argument(
            "--weights",
            action="store_true",
            help=(
                "Re-audit stored tensors against --source; needs the "
                "conversion_report.json written by conversion"
            ),
        )
        verify_parser.add_argument(
            "--json", action="store_true", help="Emit a JSON result instead of text"
        )

        publish_parser = subparsers.add_parser(
            "publish",
            help="Convert a GGUF hosted on the Hub and publish the MLX model",
            description=(
                "Download a GGUF from the Hugging Face Hub, convert it to MLX, "
                "and upload the result with a provenance record and the source "
                "license files. Split GGUFs are merged; a partial shard set is "
                "rejected before anything is downloaded."
            ),
        )
        publish_parser.add_argument(
            "--source", required=True, help="Hugging Face repo holding the GGUF"
        )
        publish_parser.add_argument(
            "--gguf", required=True, help="GGUF path inside --source (any shard of a split set)"
        )
        publish_parser.add_argument(
            "--dest", required=True, help="Hugging Face repo to create or update"
        )
        publish_parser.add_argument(
            "--source-revision",
            default="main",
            help="Source branch, tag, or commit resolved to an immutable SHA",
        )
        publish_parser.add_argument(
            "--private",
            action=argparse.BooleanOptionalAction,
            default=True,
            help="Create a missing destination repository as private (default: private)",
        )
        publish_parser.add_argument(
            "--quantize",
            action="store_true",
            help="Emit affine 4-bit weights instead of float16 (requires MLX on macOS)",
        )
        publish_parser.add_argument(
            "--quant-source",
            choices=core.QUANT_SOURCE_CHOICES,
            default="requant",
            help="Preserve the source GGUF blocks instead of quantizing float16 again",
        )
        publish_parser.add_argument(
            "--non-affine-fallback",
            choices=list(gguf_codes.NON_AFFINE_FALLBACK_CHOICES),
            default="float16",
            help=(
                "Handling for non-affine GGUF blocks (IQ*, Q2_K, Q3_K) in preserve "
                "mode: float16 (strict default), or 4bit/8bit pure-NumPy affine refit"
            ),
        )
        publish_parser.add_argument("--q-bits", type=int, default=4, choices=[4, 6, 8])
        publish_parser.add_argument(
            "--q-group-size", type=int, default=None, choices=[32, 64, 128]
        )
        publish_parser.add_argument("--q-mode", default="affine", choices=["affine"])
        publish_parser.add_argument("--dtype", default="float16", choices=["float16"])
        publish_parser.add_argument(
            "--token", default=None, help="Hugging Face token (default: HF_TOKEN)"
        )
        publish_parser.add_argument(
            "--work-dir", default=None, help="Directory for the temporary download/convert tree"
        )
        publish_parser.add_argument(
            "--keep-work-dir",
            action="store_true",
            help="Keep the temporary tree after the run (debugging)",
        )
        publish_parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Validate, download, convert, and build metadata without writing the destination",
        )
        publish_parser.add_argument(
            "--verify-load",
            action="store_true",
            help="Load and run the converted model before creating the destination repo",
        )

        args = parser.parse_args(argv)
        if args.command == "convert":
            exit_code = _run_convert_command(args)
        elif args.command == "package":
            exit_code = 0 if core.package_mlx_directory(args.model_dir, args.output) else 1
        elif args.command == "publish":
            exit_code = _run_publish_command(args)
        else:
            exit_code = _run_verify_command(args, verify_parser)
        if exit_code:
            sys.exit(exit_code)
        return

    parser = argparse.ArgumentParser(
        description="GGUF to MLX Converter — Convert GGUF models to MLX safetensors format"
    )
    _add_convert_arguments(parser)

    args = parser.parse_args(argv)
    if _run_convert_command(args):
        sys.exit(1)
