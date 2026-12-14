"""Chat keeps a tool message's ``tool`` and ``name`` (the tool it came from)."""

from chat_bricks import Chat

MESSAGES = [
    {"role": "user", "content": "hi", "name": "Al"},
    {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": {}}}]},
    {"role": "tool", "content": "r1", "tool_call_id": "1", "tool": "f"},
    {"role": "tool", "content": "r2", "name": "g"},
]


def test_tool_and_name_are_kept_on_tool_messages():
    messages = Chat("qwen3", MESSAGES).messages
    assert messages[2]["tool"] == "f" and "name" not in messages[2]
    assert messages[3]["name"] == "g" and "tool" not in messages[3]


def test_other_roles_keep_names_only_with_a_name_template():
    assert "name" not in Chat("qwen3", MESSAGES).messages[0]
