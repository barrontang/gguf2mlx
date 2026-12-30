"""Gradio Hugging Face Space for one-click GGUF-to-MLX publishing via HF OAuth."""

from __future__ import annotations

import json
from typing import Any

import gradio as gr
from preflight import (
    format_gib,
    max_gguf_bytes_from_env,
    preflight_check,
    run_space_publish,
    supported_preserve_arches_summary,
)


def _extract_token(oauth_token: gr.OAuthToken | None) -> str | None:
    if oauth_token is None:
        return None
    token = getattr(oauth_token, "token", None)
    return str(token) if token else None


def _handle_preflight(
    source_repo: str,
    gguf_file: str,
    destination_repo: str,
    source_revision: str,
    quant_source: str,
    non_affine_fallback: str = "float16",
    oauth_token: gr.OAuthToken | None = None,
) -> tuple[str, dict[str, Any]]:
    report = preflight_check(
        source_repo=source_repo,
        gguf_file=gguf_file,
        destination_repo=destination_repo,
        source_revision=source_revision,
        quant_source=quant_source,
        non_affine_fallback=non_affine_fallback,
        token=_extract_token(oauth_token),
    )
    payload: dict[str, Any] = {
        "ok": report.ok,
        "reason": report.reason,
        "source_repo": report.source_repo,
        "source_revision": report.source_revision,
        "shards": list(report.shards),
        "total_size": format_gib(report.total_bytes),
        "size_limit": format_gib(report.max_bytes),
        "quant_source": report.quant_source,
        "warnings": list(report.warnings),
    }
    if report.ok:
        msg = (
            f"### Preflight Passed\n"
            f"- **Resolved commit:** `{report.source_revision[:12]}`\n"
            f"- **Shards:** {len(report.shards)} ({format_gib(report.total_bytes)} / "
            f"limit {format_gib(report.max_bytes)})\n"
            f"- **Mode:** `{report.quant_source}`"
        )
        if report.warnings:
            msg += "\n\n**Warnings:**\n" + "\n".join(f"- {w}" for w in report.warnings)
    else:
        msg = f"### Preflight Blocked\n{report.reason}"
    return msg, payload


def _handle_publish(
    source_repo: str,
    gguf_file: str,
    destination_repo: str,
    source_revision: str,
    quant_source: str,
    non_affine_fallback: str,
    private: bool,
    dry_run: bool,
    oauth_token: gr.OAuthToken | None = None,
) -> tuple[str, dict[str, Any]]:
    try:
        outcome = run_space_publish(
            source_repo=source_repo,
            gguf_file=gguf_file,
            destination_repo=destination_repo,
            source_revision=source_revision,
            quant_source=quant_source,
            non_affine_fallback=non_affine_fallback,
            private=private,
            dry_run=dry_run,
            oauth_token=_extract_token(oauth_token),
        )
    except Exception as error:  # noqa: BLE001
        return f"### Publish Failed\n{error}", {"status": "error", "error": str(error)}

    if outcome["status"] == "dry_run":
        heading = "### Dry Run Complete (nothing uploaded)"
    else:
        heading = (
            f"### Published to [{outcome['destination']}]({outcome['destination_url']})"
        )
    summary = (
        f"{heading}\n"
        f"- **Shards merged:** {len(outcome['shards'])}\n"
        f"- **Files produced:** {len(outcome['files'])}\n"
        f"- **Commit:** {outcome['commit_url'] or '(dry run)'}"
    )
    return summary, outcome


def build_app() -> gr.Blocks:
    cap_label = format_gib(max_gguf_bytes_from_env())
    arches = supported_preserve_arches_summary()

    with gr.Blocks(title="gguf2mlx Publisher") as demo:
        gr.Markdown(
            f"# gguf2mlx Publisher\n"
            f"Convert a Hugging Face GGUF checkpoint into an MLX-LM safetensors repository "
            f"using **`--quant-source preserve`** (NumPy-only, runs on Linux CPU without "
            f"re-quantizing).\n\n"
            f"- **Source size limit:** {cap_label} (`preserve`) / half for `requant` (FP16)\n"
            f"- **Preserve-supported architectures:** `{arches}`\n"
            f"- **Non-affine GGUFs (`IQ*`, `Q2_K`, `Q3_K`):** blocked by default in strict "
            f"`preserve` mode; choose `non_affine_fallback = 4bit` or `8bit` for pure-NumPy refit"
        )

        with gr.Row():
            gr.LoginButton(value="Sign in with Hugging Face")

        with gr.Row():
            source_repo = gr.Textbox(
                label="Source GGUF Repository",
                placeholder="bartowski/Llama-3.2-1B-Instruct-GGUF",
            )
            gguf_file = gr.Textbox(
                label="GGUF Filename (or any split shard)",
                placeholder="Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            )

        with gr.Row():
            destination_repo = gr.Textbox(
                label="Destination MLX Repository",
                placeholder="your-username/Llama-3.2-1B-Instruct-MLX",
            )
            source_revision = gr.Textbox(
                label="Source Revision (branch, tag, or commit SHA)",
                value="main",
            )

        with gr.Row():
            quant_source = gr.Radio(
                choices=["preserve", "requant"],
                value="preserve",
                label="Quantization Mode",
                info="preserve keeps GGUF blocks on MLX's 32-value grid; requant emits FP16.",
            )
            non_affine_fallback = gr.Radio(
                choices=["float16", "4bit", "8bit"],
                value="float16",
                label="Non-Affine Fallback (IQ*/Q2_K/Q3_K)",
                info="float16 blocks non-affine GGUFs; 4bit/8bit refits them in pure NumPy.",
            )
            private = gr.Checkbox(value=True, label="Create destination repo as Private")
            dry_run = gr.Checkbox(
                value=False, label="Dry Run (convert & inspect without uploading)"
            )

        with gr.Row():
            preflight_btn = gr.Button("1. Preflight Check", variant="secondary")
            publish_btn = gr.Button("2. Convert & Publish", variant="primary")

        status_md = gr.Markdown(label="Status")
        details_json = gr.JSON(label="Preflight / Provenance Details")

        preflight_btn.click(
            fn=_handle_preflight,
            inputs=[
                source_repo,
                gguf_file,
                destination_repo,
                source_revision,
                quant_source,
                non_affine_fallback,
            ],
            outputs=[status_md, details_json],
        )
        publish_btn.click(
            fn=_handle_publish,
            inputs=[
                source_repo,
                gguf_file,
                destination_repo,
                source_revision,
                quant_source,
                non_affine_fallback,
                private,
                dry_run,
            ],
            outputs=[status_md, details_json],
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    # Ensure stdout stays clean JSON-safe if invoked under Space telemetry.
    _ = json.dumps({"status": "starting"})
    app.launch()
