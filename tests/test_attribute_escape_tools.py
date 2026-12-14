"""GlobalPolicy.attribute_escape also escapes a tool call's name, each
PerArgument key and a tool result's tool name."""

from chat_bricks import (Chat, GlobalPolicy, PerArgument, Template, ToolCallPolicy, ToolResultPolicy,
                         xml_attribute)

MESSAGES = [
    {"role": "user", "content": "q"},
    {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": 'a"&b', "arguments": {'k"&': 'v"&'}}}]},
    {"role": "tool", "content": 'r"&'},
]


def toy(global_policy):
    return Template(
        name="toy-attribute-tools",
        user_template="<u>{content}</u>",
        assistant_template="<a>{content}{tool_calls}</a>",
        generation_prompt="<a>",
        stop_words=["</a>"],
        tool_call_policy=ToolCallPolicy(
            tool_call='<call tool="{name}">{arguments}</call>',
            arguments=PerArgument('<arg key="{key}">{value}</arg>'),
        ),
        tool_result_policy=ToolResultPolicy(tool_result='<result tool="{tool_name}">{content}</result>'),
        global_policy=global_policy,
    )


def test_names_and_keys_are_escaped():
    prompt = Chat(toy(GlobalPolicy(attribute_escape=xml_attribute)), MESSAGES).prompt()
    assert '<call tool="a&quot;&amp;b"><arg key="k&quot;&amp;">v"&</arg></call>' in prompt
    assert '<result tool="a&quot;&amp;b">r"&</result>' in prompt


def test_without_an_escape_they_are_written_as_given():
    prompt = Chat(toy(None), MESSAGES).prompt()
    assert '<call tool="a"&b"><arg key="k"&">v"&</arg></call>' in prompt
    assert '<result tool="a"&b">r"&</result>' in prompt
