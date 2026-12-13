"""Tools on a message are read only where the official format reads them
(``ToolPolicy.message_tools``); elsewhere the message is refused. Tools passed for
the whole conversation are always accepted. The generated Jinja does the same."""

import copy

import jinja2
import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from chat_bricks import Chat, ConversationError, SystemPolicy, Template, ToolPolicy, get_template
from chat_bricks.registry import TEMPLATES
from chat_bricks.templates.jinja_generator import JinjaGenerator

TOOLS = [{"type": "function", "function": {"name": "ping", "description": "Ping.", "parameters": {"type": "object", "properties": {}}}}]


def toy(mode):
    return Template(
        name=f"toy-tools-{mode}",
        system_template="<sys>{system_message}{tools}</sys>",
        tools_template="<tools>{tools}</tools>",
        user_template="<user>{content}</user>",
        assistant_template="<assistant>{content}{tool_calls}</assistant>",
        observations_template="<tool>{observation}</tool>",
        stop_words=["</assistant>"],
        extra_roles={"developer": "<dev>{content}{tools}</dev>", "critic": "<critic>{content}</critic>"},
        tool_policy=ToolPolicy(message_tools=mode),
        system_policy=SystemPolicy(system_message_anywhere=True),
    )


def system(**extra):
    return {"role": "system", "content": "S", **extra}


CONVERSATIONS = {
    "no message tools": [system(), {"role": "user", "content": "Hi"}],
    "first system": [system(tools=TOOLS), {"role": "user", "content": "Hi"}],
    "later system": [{"role": "user", "content": "Hi"}, system(tools=TOOLS), {"role": "user", "content": "Again"}],
    "developer": [{"role": "developer", "content": "D", "tools": TOOLS}, {"role": "user", "content": "Hi"}],
    "critic": [{"role": "user", "content": "Hi"}, {"role": "critic", "content": "C", "tools": TOOLS}],
    "user": [{"role": "user", "content": "Hi", "tools": TOOLS}],
    "assistant": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "A", "tools": TOOLS}],
    "empty tools": [system(tools=[]), {"role": "user", "content": "Hi", "tools": None}],
}

ACCEPTED = {
    None: {"no message tools", "empty tools"},
    "first": {"no message tools", "empty tools", "first system"},
    "in_place": {"no message tools", "empty tools", "first system", "later system", "developer"},
}


def _ours(template, messages, tools=None):
    return Chat(template, copy.deepcopy(messages), tools=tools).prompt()


def _jinja(template, messages, tools=None):
    rendered, _ = render_jinja_template(
        conversations=[copy.deepcopy(messages)],
        tools=tools,
        chat_template=JinjaGenerator(template).generate_jinja_template(),
    )
    return rendered[0]


@pytest.mark.parametrize("conversation", sorted(CONVERSATIONS))
@pytest.mark.parametrize("mode", [None, "first", "in_place"])
def test_message_tools_are_read_or_refused(mode, conversation):
    template = toy(mode)
    messages = CONVERSATIONS[conversation]
    if conversation in ACCEPTED[mode]:
        assert _jinja(template, messages) == _ours(template, messages)
    else:
        with pytest.raises(ConversationError, match="carries tools: pass them as tools="):
            _ours(template, messages)
        with pytest.raises(jinja2.exceptions.TemplateError, match="carries tools: pass them as tools="):
            _jinja(template, messages)


@pytest.mark.parametrize("mode", [None, "first", "in_place"])
def test_tools_for_the_conversation_are_always_accepted(mode):
    template = toy(mode)
    messages = CONVERSATIONS["no message tools"]
    prompt = _ours(template, messages, tools=TOOLS)
    assert "<tools>" in prompt
    assert _jinja(template, messages, tools=TOOLS) == prompt


def test_in_place_tools_are_written_in_their_message():
    prompt = _ours(toy("in_place"), CONVERSATIONS["later system"])
    assert prompt.startswith("<sys>")  # the default system turn has no tools
    assert prompt.index("<tools>") > prompt.index("<user>Hi</user>")


def test_the_refusal_names_the_message_and_what_is_allowed():
    with pytest.raises(ConversationError) as error:
        _ours(toy("in_place"), CONVERSATIONS["user"])
    assert str(error.value) == (
        "Template 'toy-tools-in_place' reads tools from the tools argument, or from messages of role "
        "system, developer, but message 0 (role user) carries tools: pass them as tools=... instead."
    )


@pytest.mark.parametrize(
    "name,mode",
    [("deepseek-v4", "in_place"), ("deepseek-v4.1", "in_place"), ("k2-horizon", "first"), ("qwen3", None), ("glm-4.7", None)],
)
def test_builtins_follow_their_official_format(name, mode):
    assert get_template(name).tool_policy.message_tools == mode


@pytest.mark.parametrize("name", sorted(n for n, t in TEMPLATES.items() if t.tool_policy.message_tools is None))
def test_builtins_without_message_tools_refuse_a_system_message_with_tools(name):
    with pytest.raises(ConversationError, match="reads tools only from the tools argument"):
        Chat(name, [system(tools=TOOLS), {"role": "user", "content": "Hi"}]).prompt()
