"""``{tool_call_id}`` in ``ToolResultPolicy.tool_result``: each result is written
with the ``tool_call_id`` of its message (Kimi: ``## Return of {tool_call_id}``)."""

from chat_bricks import Chat, Template, ToolCallPolicy, ToolResultPolicy


def toy(merge):
    return Template(
        name="toy-call-ids",
        system_template="<sys>{system_message}{tools}</sys>",
        user_template="<user>{content}</user>",
        assistant_template="<assistant>{content}{tool_calls}</assistant>",
        stop_words=["</assistant>"],
        tool_call_policy=ToolCallPolicy(tool_call="<call {id}>{name}</call>"),
        tool_result_policy=ToolResultPolicy(
            tool_result="<result {tool_call_id}>{content}</result>", tool_results="<tool>{tool_result}</tool>", merge=merge
        ),
    )


MESSAGES = [
    {"role": "user", "content": "Q"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "f", "arguments": {}}},
            {"id": "b", "type": "function", "function": {"name": "g", "arguments": {}}},
        ],
    },
    {"role": "tool", "tool_call_id": "a", "content": "x"},
    {"role": "tool", "content": "y"},
]


def test_each_result_carries_its_call_id():
    prompt = Chat(toy(merge=False), MESSAGES).prompt()
    assert prompt.endswith("<tool><result a>x</result></tool><tool><result >y</result></tool>")


def test_merged_results_keep_their_own_ids():
    prompt = Chat(toy(merge=True), MESSAGES).prompt()
    assert prompt.endswith("<tool><result a>x</result><result >y</result></tool>")
