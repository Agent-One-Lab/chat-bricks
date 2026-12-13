"""``ToolPolicy(text_from=...)``: a declared string argument whose value replaces
the formatted tool list (Kimi's ``tools_ts_str``)."""

import pytest

from chat_bricks import Argument, Chat, Template, TemplateArgumentError, ToolPolicy

TOOLS = [{"type": "function", "function": {"name": "ping", "description": "Ping.", "parameters": {"type": "object", "properties": {}}}}]
TEXT = "namespace functions { ping(): any }"


def toy(arguments=(Argument("tools_ts_str", type=str),)):
    return Template(
        name="toy-tool-text",
        system_template="<sys>{tools}{system_message}</sys>",
        tools_template="<tools>{tools}</tools>",
        user_template="<user>{content}</user>",
        assistant_template="<assistant>{content}{tool_calls}</assistant>",
        observations_template="<tool>{observation}</tool>",
        stop_words=["</assistant>"],
        arguments=list(arguments),
        tool_policy=ToolPolicy(text_from="tools_ts_str"),
    )


MESSAGES = [{"role": "system", "content": "S"}, {"role": "user", "content": "Hi"}]


def test_the_text_replaces_the_tool_list():
    assert Chat(toy(), MESSAGES, tools=TOOLS).prompt(tools_ts_str=TEXT) == f"<sys><tools>{TEXT}</tools>S</sys><user>Hi</user>"


def test_without_the_text_the_list_is_formatted():
    assert '"name": "ping"' in Chat(toy(), MESSAGES, tools=TOOLS).prompt()


def test_without_tools_the_text_is_not_written():
    assert Chat(toy(), MESSAGES).prompt(tools_ts_str=TEXT) == "<sys>S</sys><user>Hi</user>"


@pytest.mark.parametrize("arguments", [(), (Argument("tools_ts_str", type=bool, default=False),)])
def test_the_argument_must_be_a_declared_string(arguments):
    with pytest.raises(TemplateArgumentError, match="must name a declared argument of type str"):
        toy(arguments)
