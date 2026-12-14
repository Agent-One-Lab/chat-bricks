"""``Aliases(reasoning_fields=...)``: the order a template reads a turn's
reasoning fields in, first string wins."""

import pytest

from chat_bricks import Aliases, Chat, Keep, ReasoningPolicy, Template, TemplateArgumentError
from chat_bricks.policies.arguments import reasoning_fields


def toy(aliases):
    return Template(
        name="toy-reasoning-fields",
        system_template="<sys>{system_message}</sys>",
        user_template="<user>{content}</user>",
        assistant_template="<assistant>{think_block}{content}</assistant>",
        stop_words=["</assistant>"],
        reasoning=ReasoningPolicy(think_block="<think>{reasoning_content}</think>", history=Keep()),
        aliases=aliases,
    )


BOTH = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A", "reasoning_content": "rc", "reasoning": "r"}]


def test_default_order():
    assert reasoning_fields(None) == ("reasoning_content", "reasoning")
    assert reasoning_fields(Aliases(message_effort={"think_fast": "low"})) == ("reasoning_content", "reasoning", "think_fast")


@pytest.mark.parametrize("order, written", [(None, "rc"), (("reasoning", "reasoning_content"), "r")])
def test_the_first_field_holding_a_string_is_written(order, written):
    prompt = Chat(toy(Aliases(reasoning_fields=order)), BOTH).prompt()
    assert prompt.endswith(f"<assistant><think>{written}</think>A</assistant>")


def test_a_field_listed_twice_is_refused():
    with pytest.raises(TemplateArgumentError, match="lists a field twice"):
        Aliases(reasoning_fields=("reasoning", "reasoning"))


def test_every_native_field_must_be_listed():
    with pytest.raises(TemplateArgumentError, match="must list every message_effort field"):
        Aliases(message_effort={"think_fast": "low"}, reasoning_fields=("reasoning_content",))
