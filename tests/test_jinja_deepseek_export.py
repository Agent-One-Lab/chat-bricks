"""Generated Jinja for the DeepSeek options: user messages joined, tool results
grouped by a ``ToolResultPolicy``, ``Drop(unless_tools, boundary_roles,
also_drop_roles)``, extra roles, tools attached to messages, the tool content
processor and effort text in the prompt prefix.

deepseek-v4 exports the generated Jinja (it has no official chat template), and
must render as the renderer does. deepseek-v4.1 keeps its official template; its
generated Jinja is checked against the renderer and the official template.
Tool-call arguments given as a JSON string are refused by the generated Jinja
(it cannot parse JSON); the renderer parses them.
"""

import copy
import json
import warnings
from pathlib import Path

import jinja2
import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from chat_bricks import (Chat, ConversationError, Drop, GlobalPolicy, PerArgument, ReasoningPolicy, SystemPolicy,
                         Template, TemplateArgumentError, ToolCallPolicy, ToolResultPolicy, get_template)
from chat_bricks.templates.jinja_generator import JinjaGenerator

FIXTURES = Path(__file__).parent / "test_builtin_templates" / "fixtures"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather of a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["city"],
            },
        },
    }
]
CALLS = [
    {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 2}}},
    {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Rome"}}},
    {"id": "c3", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}},
]
SKILLS = [{"name": "pdf", "description": "Read and edit PDF files."}]


def user(text):
    return {"role": "user", "content": text}


def assistant(text, reasoning=None, calls=None):
    message = {"role": "assistant", "content": text}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    if calls is not None:
        message["tool_calls"] = calls
    return message


def system(text, tools=None):
    message = {"role": "system", "content": text}
    if tools is not None:
        message["tools"] = tools
    return message


def tool(call_id, text):
    return {"role": "tool", "tool_call_id": call_id, "content": text}


CONVERSATIONS = {
    "user": ([user("Hi")], None),
    "system": ([system("Be kind."), user("Hi")], None),
    "empty system": ([system(""), user("Hi")], None),
    "tools": ([user("Weather?")], TOOLS),
    "empty system and tools": ([system(""), user("Weather?")], TOOLS),
    "system with its own tools": ([system("S", TOOLS), user("Weather?")], None),
    "two turns": ([user("Hi"), assistant("Hello", "Greet."), user("Why?")], None),
    "two turns with tools": ([user("Hi"), assistant("Hello", "Greet."), user("Why?")], TOOLS),
    "tool calls": (
        [
            user("Weather?"),
            assistant("", "Look both up.", CALLS[:2]),
            tool("c2", "Rain"),
            tool("c1", "Sun"),
            user("Thanks."),
            assistant("Rain in Rome, sun in Paris.", "Summarise."),
        ],
        TOOLS,
    ),
    "tool calls without tools": (
        [
            user("Weather?"),
            assistant("Let me check.", "Look up.", CALLS),
            tool("c3", "Snow"),
            tool("c1", "Sun"),
            tool("unknown", "?"),
            tool("c2", [{"type": "text", "text": "Rain"}]),
            assistant("Snow, sun and rain.", "Summarise."),
            user("And tomorrow?"),
        ],
        None,
    ),
    "results then a reply": (
        [user("Weather?"), assistant("", "Look up.", CALLS[:1]), tool("c1", "Sun"), assistant("Sunny.")],
        None,
    ),
    "consecutive users": ([user("a"), user("b"), assistant("c", "r"), user("d"), user("e")], None),
    "consecutive users with parts": (
        [user("a"), {"role": "user", "content": [{"type": "text", "text": "b"}]}, assistant("c", "r"), user("d")],
        None,
    ),
    "latest reminder": ([system("S"), {"role": "latest_reminder", "content": "Today"}, user("Hi")], None),
    "later system": ([user("Hi"), assistant("Hello", "Greet."), system("Be brief."), user("Why?")], None),
    "later system last": ([user("Hi"), assistant("Hello", "Greet."), system("Be brief.")], None),
    "later system with its own tools": (
        [user("Hi"), assistant("Hello", "Greet."), system("Use tools.", TOOLS), user("Weather?")],
        None,
    ),
}

# deepseek-v4 only: developer messages, which may carry the tool catalogue.
V4_CONVERSATIONS = {
    "developer": ([user("Hi"), assistant("Hello", "Greet."), {"role": "developer", "content": "Be brief."}], None),
    "developer with tools": (
        [{"role": "developer", "content": "Use tools.", "tools": TOOLS}, user("Weather?")],
        None,
    ),
    "developer before the last user": (
        [
            {"role": "developer", "content": "Note."},
            user("Hi"),
            assistant("Hello", "Greet."),
            {"role": "developer", "content": "Again."},
            assistant("Hm", "Think."),
            user("Why?"),
        ],
        None,
    ),
}

V4_SETTINGS = {
    "default": {},
    "thinking": {"thinking_mode": "thinking"},
    "high": {"thinking_mode": "thinking", "reasoning_effort": "high"},
    "max": {"thinking_mode": "thinking", "reasoning_effort": "max"},
    "max, thinking off": {"reasoning_effort": "max"},
    "keep thinking": {"thinking_mode": "thinking", "drop_thinking": False},
    "bad effort": {"reasoning_effort": "low"},
}
V4_1_SETTINGS = {
    "default": {},
    "thinking off": {"enable_thinking": False},
    "low": {"reasoning_effort": "low"},
    "max": {"reasoning_effort": "max"},
    "budget 1": {"reasoning_effort": 1},
    "keep thinking": {"drop_thinking": False},
    "bad effort": {"reasoning_effort": 101},
}


def _outcome(render):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # a later system message warns
            return render()
    except (ConversationError, TemplateArgumentError, jinja2.exceptions.TemplateError):
        return "refused"


def _jinja(chat_template, messages, tools, kwargs, skills=None):
    extra = {"skills": skills} if skills else {}
    rendered, _ = render_jinja_template(
        conversations=[messages],
        tools=tools,
        chat_template=chat_template,
        add_generation_prompt=messages[-1]["role"] != "assistant",
        **extra,
        **kwargs,
    )
    return rendered[0]


def _ours(template, messages, tools, kwargs, skills=None):
    return Chat(template, messages, tools=tools, skills=skills).prompt(
        add_generation_prompt=messages[-1]["role"] != "assistant", **kwargs
    )


def _generated(template):
    return JinjaGenerator(template).generate_jinja_template()


@pytest.mark.parametrize("skills", [None, SKILLS], ids=["no skills", "skills"])
@pytest.mark.parametrize("setting", V4_SETTINGS)
@pytest.mark.parametrize("conversation", [*CONVERSATIONS, *V4_CONVERSATIONS])
def test_deepseek_v4_generated_jinja_matches_renderer(conversation, setting, skills):
    template = get_template("deepseek-v4")
    messages, tools = {**CONVERSATIONS, **V4_CONVERSATIONS}[conversation]
    kwargs = V4_SETTINGS[setting]
    ours = _outcome(lambda: _ours(template, messages, tools, kwargs, skills))
    assert _outcome(lambda: _jinja(template.jinja_template(), messages, tools, kwargs, skills)) == ours
    if setting == "bad effort":
        assert ours == "refused"


def test_deepseek_v4_exports_the_generated_jinja():
    template = get_template("deepseek-v4")
    assert template.chat_template is None
    assert template.jinja_template() == _generated(template)


@pytest.mark.parametrize("setting", V4_1_SETTINGS)
@pytest.mark.parametrize("conversation", CONVERSATIONS)
def test_deepseek_v4_1_generated_jinja_matches_renderer_and_official(conversation, setting):
    template = get_template("deepseek-v4.1")
    messages, tools = CONVERSATIONS[conversation]
    kwargs = V4_1_SETTINGS[setting]
    ours = _outcome(lambda: _ours(template, messages, tools, kwargs))
    assert _outcome(lambda: _jinja(_generated(template), messages, tools, kwargs)) == ours
    if setting == "bad effort":
        assert ours == "refused"
    else:
        # The official template writes no generation prompt after a reply (we
        # never ask for one there), and ignores tools attached to messages.
        assert _jinja(template.chat_template, messages, tools, kwargs) == ours


def _parsed(messages):
    """The messages with tool-call arguments given as JSON strings parsed, as
    the renderer parses them; the generated Jinja refuses strings."""
    messages = copy.deepcopy(messages)
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function", call)
            if isinstance(function.get("arguments"), str):
                function["arguments"] = json.loads(function["arguments"])
    return messages


def _fixture(directory, case):
    path = FIXTURES / directory / f"test_input_{case}.json"
    if not path.exists():
        pytest.skip(f"fixtures/{directory} is not tracked; run fixtures/{directory}/fetch.py first")
    data = json.loads(path.read_text(encoding="utf-8"))
    gold = (FIXTURES / directory / f"test_output_{case}.txt").read_text(encoding="utf-8")
    return data, gold


@pytest.mark.parametrize("case", [1, 2, 3])
def test_deepseek_v4_generated_jinja_matches_the_reference_encoder(case):
    data, gold = _fixture("deepseek_v4", case)
    if isinstance(data, list):
        data = {"messages": data}
    rendered, _ = render_jinja_template(
        conversations=[_parsed(data["messages"])],
        tools=data.get("tools"),
        chat_template=get_template("deepseek-v4").jinja_template(),
    )
    assert rendered[0] == gold


@pytest.mark.parametrize("case", [1, 2, 3])
def test_deepseek_v4_1_generated_jinja_matches_the_reference_encoder(case):
    data, gold = _fixture("deepseek_v4_1", case)
    if isinstance(data, list):
        data = {"messages": data}
    kwargs = {"enable_thinking": data.get("thinking_mode", "chat") == "thinking"}
    if data.get("reasoning_effort") is not None:
        kwargs["reasoning_effort"] = data["reasoning_effort"]
    rendered, _ = render_jinja_template(
        conversations=[_parsed(data["messages"])],
        tools=data.get("tools"),
        chat_template=_generated(get_template("deepseek-v4.1")),
        **kwargs,
    )
    assert rendered[0] == gold


@pytest.mark.parametrize("name", ["deepseek-v4", "deepseek-v4.1"])
def test_json_string_arguments_are_refused(name):
    template = get_template(name)
    calls = [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]
    messages = [user("Weather?"), assistant("", "Look up.", calls), tool("c1", "Sun"), user("Thanks.")]
    assert "Paris" in _ours(template, messages, TOOLS, {})
    with pytest.raises(jinja2.exceptions.TemplateError, match="cannot parse a JSON string"):
        _jinja(_generated(template), messages, TOOLS, {})


# --- Toy templates: the options in other combinations ---------------------------


def toy(**overrides):
    fields = dict(
        name="toy-deepseek",
        system_template="<sys>{system_message}{tools}</sys>",
        tools_template="<tools>{tools}</tools>",
        user_template="<user>{content}</user>",
        assistant_template="<assistant>{think_block}{content}{tool_calls}</assistant>",
        generation_prompt="<assistant>{think_prefill}",
        observations_template="<tool>{observation}</tool>",
        stop_words=["</assistant>"],
        reasoning=ReasoningPolicy(think_block="<think>{reasoning_content}</think>", off="<off/>", history=Drop(leaves="<dropped/>")),
        tool_call_policy=ToolCallPolicy(
            tool_call="<call {name}>{arguments}</call>",
            tool_calls="<calls>{tool_call}</calls>",
            arguments=PerArgument("<{key}>{value}</{key}>", unparsed_string="as_argument"),
        ),
        tool_result_policy=ToolResultPolicy(
            tool_results="<results>{tool_result}</results>",
            tool_result="<result>{content}</result>",
            separator="|",
            merge=True,
        ),
        system_policy=SystemPolicy(system_message_anywhere=True),
    )
    fields.update(overrides)
    return Template(**fields)


def _results(**fields):
    base = dict(tool_results="<results>{tool_result}</results>", tool_result="<result>{content}</result>", separator="|", merge=True)
    return ToolResultPolicy(**{**base, **fields})


def _drop(**fields):
    return ReasoningPolicy(think_block="<think>{reasoning_content}</think>", off="<off/>", history=Drop(leaves="<dropped/>", **fields))


TOYS = {
    "results": toy(),
    "results in call order, then user": toy(tool_result_policy=_results(order="call", merge_following_user=True)),
    "user separator": toy(tool_result_policy=None, global_policy=GlobalPolicy(user_separator="\n--\n")),
    "user separator and results": toy(
        tool_result_policy=_results(merge_following_user=True), global_policy=GlobalPolicy(user_separator="+")
    ),
    "boundary roles": toy(reasoning=_drop(boundary_roles=("user", "tool"))),
    "unless tools": toy(reasoning=_drop(unless_tools=True)),
    "also drop roles": toy(
        reasoning=_drop(boundary_roles=("user", "note"), also_drop_roles=("note",)),
        extra_roles={"note": "<note>{content}{tools}</note>"},
    ),
    "message mode, boundary roles": toy(
        reasoning=ReasoningPolicy(
            think_block="<think>{reasoning_content}</think>",
            off="<off/>",
            past_thinking_from="message",
            history=Drop(leaves="<dropped/>", boundary_roles=("user", "tool")),
        )
    ),
    "prefix": toy(global_policy=GlobalPolicy(prefix="<bos>")),
    "no default system": toy(system_policy=SystemPolicy(use_system_without_system_message=False)),
}
TOY_CONVERSATIONS = {
    **CONVERSATIONS,
    "note": ([user("Hi"), assistant("Hello", "Greet."), {"role": "note", "content": "N", "tools": TOOLS}, user("Why?")], None),
}
TOY_SETTINGS = {
    "default": {},
    "thinking off": {"enable_thinking": False},
    "keep thinking": {"preserve_thinking": True},
}


@pytest.mark.parametrize("setting", TOY_SETTINGS)
@pytest.mark.parametrize("conversation", TOY_CONVERSATIONS)
@pytest.mark.parametrize("name", TOYS)
def test_toy_generated_jinja_matches_renderer(name, conversation, setting):
    template = TOYS[name]
    messages, tools = TOY_CONVERSATIONS[conversation]
    kwargs = TOY_SETTINGS[setting]
    roles = {"system", "user", "assistant", "tool", *(template.extra_roles or {})}
    if any(message["role"] not in roles for message in messages):
        # The renderer refuses a role the template does not define; the
        # generated Jinja skips it (as for every template).
        pytest.skip("a role the template does not define")
    ours = _outcome(lambda: _ours(template, messages, tools, kwargs))
    assert _outcome(lambda: _jinja(_generated(template), messages, tools, kwargs)) == ours


@pytest.mark.parametrize(
    "overrides",
    [
        {"tool_result_policy": _results(merge=False)},
        {"tool_result_policy": _results(content_separator="\n")},
        {"tool_result_policy": _results(require_content=True)},
        {"global_policy": GlobalPolicy(trim_content=True)},
        {"extra_roles": {"note": "<note>{content}{date}</note>"}},
    ],
)
def test_untranslated_options_are_refused(overrides):
    with pytest.raises(NotImplementedError, match="cannot translate"):
        _generated(toy(**overrides))
