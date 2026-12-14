"""ToolCallPolicy.index_start: where {index} of a turn's calls starts."""

from chat_bricks import ToolCallPolicy

CALLS = [{"function": {"name": "a", "arguments": {}}}, {"function": {"name": "b", "arguments": {}}}]


def test_index_starts_at_zero_by_default():
    policy = ToolCallPolicy(tool_call="<{name} {index}>")
    assert policy.render(CALLS) == "<a 0><b 1>"


def test_index_start():
    policy = ToolCallPolicy(tool_call="<{name} {index}>", index_start=1)
    assert policy.render(CALLS) == "<a 1><b 2>"
