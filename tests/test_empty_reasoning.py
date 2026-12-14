"""``Aliases(empty_reasoning="refuse")``: a turn whose first reasoning field is
``""`` while a later one holds text is refused, for templates whose official
code reads the first non-empty field (Kimi K3: ``reasoning_content or reasoning``)."""

import jinja2
import pytest

from chat_bricks import (Aliases, Chat, ConversationError, JsonObject, Keep, ReasoningPolicy, Template,
                         TemplateArgumentError, ToolCallPolicy)


def toy(empty_reasoning):
    return Template(
        name="toy-empty-reasoning",
        system_template="<sys>{system_message}</sys>",
        user_template="<user>{content}</user>",
        assistant_template="<assistant>{think_block}{content}{tool_calls}</assistant>",
        generation_prompt="<assistant>{think_prefill}",
        tool_call_policy=ToolCallPolicy(tool_call="<call {name}>{arguments}</call>", arguments=JsonObject()),
        stop_words=["</assistant>"],
        reasoning=ReasoningPolicy(think_block="<think>{reasoning_content}</think>", history=Keep()),
        aliases=Aliases(empty_reasoning=empty_reasoning),
    )


def conversation(**fields):
    return [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A", **fields}]


def jinja(template, messages):
    def raise_exception(message):
        raise ConversationError(message)

    environment = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
    environment.globals["raise_exception"] = raise_exception
    return environment.from_string(template.jinja_template()).render(messages=messages)


EMPTY_THEN_TEXT = conversation(reasoning_content="", reasoning="r")


def test_refused():
    with pytest.raises(ConversationError, match="empty 'reasoning_content' but a non-empty 'reasoning'"):
        Chat(toy("refuse"), EMPTY_THEN_TEXT).prompt()
    with pytest.raises(ConversationError, match="empty 'reasoning_content' but a non-empty 'reasoning'"):
        jinja(toy("refuse"), EMPTY_THEN_TEXT)


def test_by_default_the_empty_field_is_read():
    assert Chat(toy("use"), EMPTY_THEN_TEXT).prompt().endswith("<assistant><think></think>A</assistant>")


@pytest.mark.parametrize(
    "fields, written",
    [
        (dict(reasoning_content="", reasoning=""), ""),
        (dict(reasoning_content="rc", reasoning=""), "rc"),
        (dict(reasoning_content=None, reasoning="r"), "r"),
        (dict(reasoning="r"), "r"),
    ],
)
def test_other_turns_are_written(fields, written):
    messages = conversation(**fields)
    expected = f"<assistant><think>{written}</think>A</assistant>"
    assert Chat(toy("refuse"), messages).prompt().endswith(expected)
    assert jinja(toy("refuse"), Chat(toy("refuse"), messages).messages).endswith(expected)


def test_unknown_values_are_refused():
    with pytest.raises(TemplateArgumentError, match="empty_reasoning"):
        Aliases(empty_reasoning="skip")
