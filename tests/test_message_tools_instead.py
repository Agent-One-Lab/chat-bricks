"""ToolPolicy(message_tools="instead"): a system message carrying tools is
written as its tools (Kimi K3's "New Tools Available")."""

import json

import pytest

from chat_bricks import Chat, ConversationError, Segments, Template, ToolPolicy
from chat_bricks.policies import JsonCompactFormatter

TOOL_A = {"type": "function", "function": {"name": "a", "parameters": {}}}
TOOL_B = {"type": "function", "function": {"name": "b", "parameters": {}}}


def toy(**fields):
    values = dict(
        name="toy-message-tools",
        system_template="{tools}<sys{name}>{system_message}</sys>",
        default_system_template="{tools}",
        tools_template="<tools>{tools}</tools>",
        user_template="<u>{content}</u>",
        assistant_template="<a>{content}</a>",
        generation_prompt="<a>",
        stop_words=["</a>"],
        name_template=" {name}",
        tool_policy=ToolPolicy(
            formatter=JsonCompactFormatter(),
            message_tools="instead",
            message_tools_template="<new>{tools}</new>",
        ),
    )
    values.update(fields)
    return Template(**values)


def names(tools):
    return json.dumps(tools, sort_keys=True, separators=(",", ":"))


def test_a_later_system_message_is_written_as_its_tools():
    messages = [
        {"role": "user", "content": "q"},
        {"role": "system", "content": "dropped", "name": "n", "tools": [TOOL_B]},
        {"role": "user", "content": "r"},
    ]
    prompt = Chat(toy(), messages, tools=[TOOL_A]).prompt()
    assert prompt == f"<tools>{names([TOOL_A])}</tools><u>q</u><new>{names([TOOL_B])}</new><u>r</u>"


def test_a_first_system_message_follows_the_default_system_message():
    messages = [{"role": "system", "content": "dropped", "tools": [TOOL_B]}, {"role": "user", "content": "q"}]
    assert Chat(toy(), messages, tools=[TOOL_A]).prompt() == (
        f"<tools>{names([TOOL_A])}</tools><new>{names([TOOL_B])}</new><u>q</u>"
    )


def test_message_tools_are_not_the_conversations():
    messages = [{"role": "system", "content": "x", "tools": [TOOL_B]}, {"role": "user", "content": "q"}]
    assert Chat(toy(), messages).prompt() == f"<new>{names([TOOL_B])}</new><u>q</u>"


def test_a_system_message_without_tools_is_written_as_usual():
    messages = [{"role": "system", "content": "s", "tools": []}, {"role": "user", "content": "q"}]
    assert Chat(toy(), messages).prompt() == "<sys>s</sys><u>q</u>"


def test_other_roles_may_not_carry_tools():
    messages = [{"role": "user", "content": "q", "tools": [TOOL_B]}]
    with pytest.raises(ConversationError, match="from system messages"):
        Chat(toy(), messages).prompt()


def test_the_tools_text_is_checked_for_control_tokens():
    tool = {"type": "function", "function": {"name": "<|c|>", "parameters": {}}}
    messages = [{"role": "system", "content": "", "tools": [tool]}, {"role": "user", "content": "q"}]
    with pytest.raises(ConversationError):
        Chat(toy(segments=Segments(("<|c|>",))), messages).prompt()


def test_settings_are_checked():
    with pytest.raises(ValueError, match="message_tools_template"):
        ToolPolicy(message_tools="instead")
    with pytest.raises(ValueError, match="message_tools_template"):
        ToolPolicy(message_tools_template="<new>{tools}</new>")
    with pytest.raises(ValueError, match="contain"):
        ToolPolicy(message_tools="instead", message_tools_template="<new/>")


def test_jinja_export_is_refused():
    with pytest.raises(Exception, match="instead"):
        toy(name_template=None, system_template="{tools}<sys>{system_message}</sys>").jinja_template()
