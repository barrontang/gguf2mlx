from pathlib import Path

import pytest

from gguf2mlx.chat_validation import (
    CANONICAL_CHAT_TEMPLATES,
    CONVERSATION_SHAPES,
    get_canonical_chat_template,
    validate_chat_template,
)

FIXTURE = Path(__file__).parent / "fixtures" / "chat_templates" / "im_start.jinja"


def test_chat_template_renders_all_phase1_shapes():
    rendered = validate_chat_template(
        FIXTURE.read_text(encoding="utf-8"), ["<|im_start|>", "<|im_end|>"]
    )
    assert set(rendered) == set(CONVERSATION_SHAPES)
    assert all("{{" not in text and "{%" not in text for text in rendered.values())


def test_chat_template_failure_includes_rendered_comparison():
    with pytest.raises(ValueError, match="missing expected markers.*rendered output"):
        validate_chat_template("{{ messages[0].content }}", ["<|im_start|>"])


@pytest.mark.parametrize("arch", sorted(CANONICAL_CHAT_TEMPLATES))
def test_every_canonical_chat_template_renders_all_conversation_shapes(arch):
    template = get_canonical_chat_template(arch)
    assert template is not None
    rendered = validate_chat_template(template)
    assert set(rendered) == set(CONVERSATION_SHAPES)
    assert all("{{" not in text and "{%" not in text for text in rendered.values())


def test_canonical_chat_template_resolves_aliases_and_unknowns():
    qwen35 = get_canonical_chat_template("qwen35")
    assert qwen35 is not None
    for alias in ("qwen3_5", "qwen3.5", "qwen36", "qwen3.8"):
        assert get_canonical_chat_template(alias) == qwen35
    assert get_canonical_chat_template("unknown_arch") is None
