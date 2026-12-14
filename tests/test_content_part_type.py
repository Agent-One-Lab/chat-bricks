"""A content part that is not a dict with a "type" is a ConversationError,
not a KeyError or TypeError."""

import pytest

from chat_bricks import Chat, ConversationError, get_template

MALFORMED = [{"id": "b", "output": "B"}, "plain string", {"text": "x"}]
CALL = {"id": "a", "type": "function", "function": {"name": "f", "arguments": {}}}


def conversation(role, part):
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [CALL]}]
    return messages + [{"role": role, "content": [part, {"type": "text", "text": "t"}]}]


@pytest.mark.parametrize("part", MALFORMED)
@pytest.mark.parametrize("role", ["user", "tool"])
def test_chat_refuses_a_part_without_a_type(role, part):
    with pytest.raises(ConversationError, match="must be a dict with a 'type'"):
        Chat("qwen3", conversation(role, part)).prompt()


@pytest.mark.parametrize("part", MALFORMED)
@pytest.mark.parametrize("role", ["user", "tool"])
def test_the_renderer_refuses_a_part_without_a_type(role, part):
    with pytest.raises(ConversationError, match="must be a dict with a 'type'"):
        get_template("qwen3").render(conversation(role, part))


@pytest.mark.parametrize("part", MALFORMED)
def test_a_single_part_without_a_type(part):
    messages = [{"role": "user", "content": [part]}]
    with pytest.raises(ConversationError, match="must be a dict with a 'type'"):
        Chat("qwen3", messages).prompt()
    with pytest.raises(ConversationError, match="must be a dict with a 'type'"):
        get_template("qwen3").render(messages)
