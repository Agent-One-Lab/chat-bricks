"""A ``ToolCallPolicy.tool_call`` may leave out ``{name}`` (Kimi writes only the
call id, which carries the name); a call without a name is still refused."""

import pytest

from chat_bricks import Chat, ConversationError, Template, ToolCallPolicy


def toy():
    return Template(
        name="toy-call-by-id",
        system_template="<sys>{system_message}</sys>",
        user_template="<user>{content}</user>",
        assistant_template="<assistant>{content}{tool_calls}</assistant>",
        stop_words=["</assistant>"],
        tool_call_policy=ToolCallPolicy(tool_call="<call {id}>{arguments}</call>"),
    )


def turn(function):
    return [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "functions.f:0", "type": "function", "function": function}]}]


def test_the_call_is_written_by_its_id():
    prompt = Chat(toy(), turn({"name": "f", "arguments": {"x": 1}})).prompt()
    assert prompt.endswith('<assistant><call functions.f:0>{"x": 1}</call></assistant>')


def test_a_call_without_a_name_is_refused():
    with pytest.raises((ConversationError, KeyError)):
        Chat(toy(), turn({"arguments": {"x": 1}})).prompt()
