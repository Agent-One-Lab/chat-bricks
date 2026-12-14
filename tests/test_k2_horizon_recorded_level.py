"""k2-horizon takes an earlier turn's level only from the field its reasoning is in
(``think``, ``think_fast``, ``think_faster``), as the official template does. A
``reasoning_effort`` beside ``reasoning_content`` is refused, and with
``strict=False`` ignored: the turn is written at high (``Effort.message_field``)."""

import copy

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from chat_bricks import Chat, ConversationError, get_template

TEMPLATE = get_template("k2-horizon")
BOS = "<|ifm|begin_of_text|>"


def _conversation(**turn):
    return [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello", **turn},
        {"role": "user", "content": "Why?"},
    ]


def _official(messages):
    rendered, _ = render_jinja_template(
        conversations=[copy.deepcopy(messages)],
        chat_template=TEMPLATE.chat_template,
        add_generation_prompt=True,
        bos_token=BOS,
    )
    return rendered[0]


def _ours(messages, **kwargs):
    return Chat(TEMPLATE, copy.deepcopy(messages)).prompt(add_generation_prompt=True, **kwargs)


@pytest.mark.parametrize("level", ["high", "medium", "low"])
@pytest.mark.parametrize("field", ["reasoning_content", "reasoning"])
def test_a_recorded_level_beside_reasoning_content_is_refused(field, level):
    messages = _conversation(**{field: "Greet.", "reasoning_effort": level})
    with pytest.raises(ConversationError, match="does not read a message's reasoning_effort: put the reasoning under think, think_fast, think_faster"):
        _ours(messages)


@pytest.mark.parametrize("level", ["high", "medium", "low"])
def test_with_strict_false_the_field_is_ignored_as_the_official_template_does(level):
    messages = _conversation(reasoning_content="Greet.", reasoning_effort=level)
    prompt = _ours(messages, strict=False)
    assert "<ifm|think>\nGreet." in prompt
    assert prompt == _official(messages)


@pytest.mark.parametrize(
    "field,tag", [("think", "ifm|think"), ("think_fast", "ifm|think_fast"), ("think_faster", "ifm|think_faster")]
)
def test_a_native_field_records_the_level_whatever_reasoning_effort_says(field, tag):
    messages = _conversation(**{field: "Greet.", "reasoning_effort": "low"})
    prompt = _ours(messages)
    assert f"<{tag}>\nGreet." in prompt
    assert prompt == _official(messages)


def test_a_null_reasoning_effort_is_not_a_recorded_level():
    messages = _conversation(reasoning_content="Greet.", reasoning_effort=None)
    assert _ours(messages) == _official(messages)
