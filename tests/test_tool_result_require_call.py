"""ToolResultPolicy(require_call=True): a tool message must follow an
assistant message with tool calls (MiniMax-M2)."""

import pytest

from chat_bricks import Chat, ConversationError, Template, ToolCallPolicy, ToolResultPolicy


def toy(require_call=True):
    return Template(
        name="toy-require-call",
        user_template="<u>{content}</u>",
        assistant_template="<a>{content}{tool_calls}</a>",
        stop_words=["</a>"],
        tool_call_policy=ToolCallPolicy(tool_call="<c {name}>"),
        tool_result_policy=ToolResultPolicy(tool_result="<r>{content}</r>", require_call=require_call),
    )


USER = {"role": "user", "content": "q"}
CALLING = {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {}}}]}
PLAIN = {"role": "assistant", "content": "a"}
TOOL = {"role": "tool", "content": "r"}


@pytest.mark.parametrize(
    "messages",
    [[USER, CALLING, TOOL, TOOL], [USER, CALLING, USER, TOOL], [USER, CALLING, TOOL, USER, TOOL]],
    ids=["after the calls", "a user message between", "later in the same exchange"],
)
def test_allowed_after_an_assistant_message_with_calls(messages):
    Chat(toy(), messages).prompt()


@pytest.mark.parametrize(
    "messages",
    [[USER, TOOL], [USER, CALLING, TOOL, PLAIN, TOOL]],
    ids=["no assistant message", "after one without calls"],
)
def test_refused_otherwise(messages):
    with pytest.raises(ConversationError, match="does not follow an assistant message with tool calls"):
        Chat(toy(), messages).prompt()
    Chat(toy(require_call=False), messages).prompt()


def test_jinja_export_is_refused():
    with pytest.raises(NotImplementedError, match="require_call"):
        toy().jinja_template()
