"""Render chat templates against the Phase 1 conversation-shape contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

CONVERSATION_SHAPES: dict[str, list[dict[str, Any]]] = {
    "single_turn": [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi"},
    ],
    "multi_turn": [
        {"role": "user", "content": "One"},
        {"role": "assistant", "content": "Two"},
        {"role": "user", "content": "Three"},
        {"role": "assistant", "content": "Four"},
    ],
    "system_prompt": [
        {"role": "system", "content": "Be concise"},
        {"role": "user", "content": "Hello"},
    ],
    "tool_call": [
        {"role": "user", "content": "Check weather"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"type": "function", "function": {"name": "weather", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "name": "weather", "content": "sunny"},
    ],
    "reasoning": [
        {"role": "user", "content": "Solve 1+1"},
        {"role": "assistant", "content": "<think>addition</think>2"},
    ],
}

_CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

_LLAMA3_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "<|start_header_id|>{{ message['role'] }}<|end_header_id|>\n\n"
    "{{ message['content'] }}<|eot_id|>"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"
)

_MISTRAL_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}[INST] {{ message['content'] }} [/INST]"
    "{% elif message['role'] == 'system' %}[INST] {{ message['content'] }}\n\n [/INST]"
    "{% else %}{{ message['content'] }}{{ eos_token }}{% endif %}"
    "{% endfor %}"
)

_GEMMA_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{% set role = 'model' if message['role'] == 'assistant' else message['role'] %}"
    "<start_of_turn>{{ role }}\n{{ message['content'] }}<end_of_turn>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"
)

_PHI3_TEMPLATE = (
    "{% for message in messages %}"
    "<|{{ message['role'] }}|>\n{{ message['content'] }}<|end|>\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)

_DEEPSEEK_TEMPLATE = (
    "{{ bos_token }}"
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}{{ message['content'] }}\n\n"
    "{% elif message['role'] == 'user' %}User: {{ message['content'] }}\n\n"
    "{% elif message['role'] == 'assistant' %}Assistant: {{ message['content'] }}{{ eos_token }}"
    "{% else %}{{ message['role'] }}: {{ message['content'] }}\n\n{% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}Assistant:{% endif %}"
)

#: Canonical fallback Jinja chat templates keyed by normalized architecture ID.
#: Used when a GGUF omits ``tokenizer.chat_template`` or ships a broken one and
#: the caller explicitly opts into a canonical family fallback.
CANONICAL_CHAT_TEMPLATES: dict[str, str] = {
    "llama": _LLAMA3_TEMPLATE,
    "mistral": _MISTRAL_TEMPLATE,
    "mixtral": _MISTRAL_TEMPLATE,
    "qwen2": _CHATML_TEMPLATE,
    "qwen3": _CHATML_TEMPLATE,
    "qwen2moe": _CHATML_TEMPLATE,
    "qwen3moe": _CHATML_TEMPLATE,
    "qwen35": _CHATML_TEMPLATE,
    "gemma": _GEMMA_TEMPLATE,
    "gemma2": _GEMMA_TEMPLATE,
    "gemma3": _GEMMA_TEMPLATE,
    "gemma4": _GEMMA_TEMPLATE,
    "phi3": _PHI3_TEMPLATE,
    "phi4": _PHI3_TEMPLATE,
    "deepseek2": _DEEPSEEK_TEMPLATE,
    "deepseek3": _DEEPSEEK_TEMPLATE,
}

_TEMPLATE_ARCH_ALIASES: dict[str, str] = {
    "qwen3_5": "qwen35",
    "qwen3.5": "qwen35",
    "qwen36": "qwen35",
    "qwen3_6": "qwen35",
    "qwen3.6": "qwen35",
    "qwen38": "qwen35",
    "qwen3_8": "qwen35",
    "qwen3.8": "qwen35",
}


def get_canonical_chat_template(arch: str) -> str | None:
    """Return a validated canonical Jinja chat template for *arch*, or ``None``."""
    normalized = _TEMPLATE_ARCH_ALIASES.get(arch.lower(), arch.lower())
    return CANONICAL_CHAT_TEMPLATES.get(normalized)


def validate_chat_template(
    template_source: str, expected_markers: list[str] | None = None
) -> dict[str, str]:
    """Render canonical conversations and reject unresolved template syntax."""
    if not isinstance(template_source, str) or not template_source.strip():
        raise ValueError("Chat template must be a non-empty string")
    try:
        from jinja2 import StrictUndefined, TemplateError
        from jinja2.sandbox import ImmutableSandboxedEnvironment
    except ImportError as error:
        raise RuntimeError("Chat validation requires jinja2>=3.1.6") from error

    expected_markers = expected_markers or []
    environment = ImmutableSandboxedEnvironment(undefined=StrictUndefined, autoescape=False)
    try:
        template = environment.from_string(template_source)
        rendered = {
            name: template.render(
                messages=messages,
                bos_token="<s>",
                eos_token="</s>",
                add_generation_prompt=True,
                tools=[],
            )
            for name, messages in CONVERSATION_SHAPES.items()
        }
    except TemplateError as error:
        raise ValueError(f"Chat template rendering failed: {error}") from error

    for shape, text in rendered.items():
        if "{{" in text or "{%" in text:
            raise ValueError(f"{shape}: unresolved Jinja syntax in rendered output: {text!r}")
        missing = [marker for marker in expected_markers if marker not in text]
        if missing:
            raise ValueError(
                f"{shape}: missing expected markers {missing}; rendered output: {text!r}"
            )
    return rendered


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--expect-marker", action="append", default=[])
    args = parser.parse_args(argv)

    template_path = args.model_dir / "chat_template.jinja"
    if template_path.exists():
        template_source = template_path.read_text(encoding="utf-8")
    else:
        config_path = args.model_dir / "tokenizer_config.json"
        if not config_path.exists():
            raise SystemExit(f"No chat template or tokenizer_config.json found in {args.model_dir}")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        template_source = config.get("chat_template")
        if isinstance(template_source, list):
            default_entry = next(
                (entry for entry in template_source if isinstance(entry, dict) and entry.get("name") == "default"),
                template_source[0] if template_source else None,
            )
            template_source = (
                default_entry.get("template") if isinstance(default_entry, dict) else None
            )
        if not isinstance(template_source, str) or not template_source.strip():
            raise SystemExit("No chat template found in converted model")

    rendered = validate_chat_template(template_source, args.expect_marker)
    print(json.dumps(rendered, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
