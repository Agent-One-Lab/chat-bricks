"""Generated Jinja for templates with a reasoning or tool-call policy.

The generated chat template must render exactly what the renderer writes, and,
for built-in templates, what their official chat template writes. Options the
generator cannot translate yet raise ``NotImplementedError``.
"""

import json
import warnings

import jinja2
import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from chat_bricks import (Aliases, Chat, ConversationError, Drop, Effort, GlobalPolicy, Json, JsonObject, PerArgument,
                         ReasoningPolicy, SystemPolicy, Template, TemplateArgumentError, ToolCallPolicy,
                         get_template)
from chat_bricks.templates.jinja_generator import JinjaGenerator

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather of a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }
]


def user(text):
    return {"role": "user", "content": text}


def assistant(text, reasoning=None, calls=None, field="reasoning_content"):
    message = {"role": "assistant", "content": text}
    if reasoning is not None:
        message[field] = reasoning
    if calls is not None:
        message["tool_calls"] = calls
    return message


def call(arguments, name="get_weather"):
    return {"id": "c", "type": "function", "function": {"name": name, "arguments": arguments}}


ARGUMENTS = {"city": "Paris", "days": 2, "hourly": True, "unit": None, "hours": [1, "x"], "where": {"lat": 1.5}}

CONVERSATIONS = {
    "user": ([user("Hi")], None),
    "system and tools": ([{"role": "system", "content": "Be kind."}, user("Hi")], TOOLS),
    "past reasoning": ([user("Hi"), assistant("Hello", "Greet."), user("Why?")], None),
    "past turn without reasoning": ([user("Hi"), assistant("Hello"), user("Why?")], None),
    "last reply with reasoning": ([user("Hi"), assistant("\nHello \n", "\n Greet. \n")], None),
    "last reply without reasoning": ([user("Hi"), assistant("Hello")], None),
    "reasoning field alias": ([user("Hi"), assistant("Hello", "Greet.", field="reasoning")], None),
    "reasoning in the text": ([user("Hi"), assistant("<think>\nGreet.\n</think>\n\nHello")], None),
    "past reasoning in the text": ([user("Hi"), assistant("<think>Greet.</think>Hello"), user("Why?")], None),
    "content parts": ([user("Hi"), assistant([{"type": "text", "text": "Hel"}, {"type": "text", "text": "lo"}], "r")], None),
    "tool calls": (
        [
            user("Weather?"),
            assistant("Checking.", "Look up.", [call(ARGUMENTS), call({})]),
            {"role": "tool", "content": "Sun"},
            assistant("Sunny.", "Summarise."),
        ],
        TOOLS,
    ),
    "tool call without text": (
        [user("Weather?"), assistant("", "Look up.", [call({"city": "Paris"})]), {"role": "tool", "content": "Sun"}],
        TOOLS,
    ),
    "tool loop then user": (
        [
            user("Weather?"),
            assistant(None, "Look up.", [call({"city": "Paris"})]),
            {"role": "tool", "content": "Sun"},
            assistant("Sunny.", "Done."),
            user("Thanks"),
        ],
        TOOLS,
    ),
    "later system": ([user("Hi"), assistant("Hello", "r"), {"role": "system", "content": "Be brief."}, user("Why?")], None),
    "non-ASCII": ([user("你好"), assistant("世界", "想", [call({"城市": "巴黎"})])], TOOLS),
}


def _outcome(render):
    """The prompt, or that rendering was refused."""
    try:
        return render()
    except (ConversationError, TemplateArgumentError, jinja2.exceptions.TemplateError):
        return "refused"


def _assert_same(template, chat_template, messages, tools, kwargs):
    generated = _outcome(lambda: _render(chat_template, messages, tools, kwargs))
    assert generated == _outcome(lambda: _ours(template, messages, tools, kwargs))


def _generated(template):
    return JinjaGenerator(template).generate_jinja_template()


def _render(chat_template, messages, tools, kwargs):
    add_generation_prompt = messages[-1]["role"] != "assistant"
    rendered, _ = render_jinja_template(
        conversations=[messages],
        tools=tools,
        chat_template=chat_template,
        add_generation_prompt=add_generation_prompt,
        **kwargs,
    )
    return rendered[0]


def _ours(template, messages, tools, kwargs):
    add_generation_prompt = messages[-1]["role"] != "assistant"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a later system message warns
        return Chat(template, messages, tools=tools).prompt(
            add_generation_prompt=add_generation_prompt, **kwargs
        )


# --- Built-in templates --------------------------------------------------------

# Settings each template's official chat template also understands.
SETTINGS = {
    "glm-4.5": {"default": {}},
    "qwen3": {"default": {}, "thinking off": {"enable_thinking": False}},
    "qwen3.5": {"default": {}, "thinking off": {"enable_thinking": False}},
    "qwen3.6": {
        "default": {},
        "thinking off": {"enable_thinking": False},
        "keep thinking": {"preserve_thinking": True},
    },
    "qwen3.8": {
        "default": {},
        "thinking off": {"enable_thinking": False},
        "xhigh": {"reasoning_effort": "xhigh"},
        "medium": {"reasoning_effort": "medium"},
        "low": {"reasoning_effort": "low"},
        "low, thinking off": {"enable_thinking": False, "reasoning_effort": "low"},
        "drop thinking": {"preserve_thinking": False},
    },
}
# Settings only chat-bricks has.
OUR_SETTINGS = {"keep thinking": {"preserve_thinking": True}}
# Conversations whose official rendering differs from chat-bricks by design.
NOT_OFFICIAL = {
    # The official template writes a reply's content None as the text "None".
    ("glm-4.5", "tool loop then user"),
    # The official template ignores a reply given as content parts.
    ("qwen3", "content parts"),
}


def _cases():
    for name, settings in SETTINGS.items():
        for conversation in CONVERSATIONS:
            for setting in {**OUR_SETTINGS, **settings}:
                yield name, conversation, setting


@pytest.mark.parametrize("name,conversation,setting", list(_cases()))
def test_builtin_generated_jinja_matches_renderer(name, conversation, setting):
    template = get_template(name)
    messages, tools = CONVERSATIONS[conversation]
    kwargs = {**OUR_SETTINGS, **SETTINGS[name]}[setting]
    _assert_same(template, _generated(template), messages, tools, kwargs)


@pytest.mark.parametrize(
    "name,conversation,setting",
    [case for case in _cases() if case[2] in SETTINGS[case[0]] and case[:2] not in NOT_OFFICIAL],
)
def test_builtin_generated_jinja_matches_official(name, conversation, setting):
    template = get_template(name)
    messages, tools = CONVERSATIONS[conversation]
    kwargs = SETTINGS[name][setting]
    official = _outcome(lambda: _render(template.chat_template, messages, tools, kwargs))
    assert _outcome(lambda: _render(_generated(template), messages, tools, kwargs)) == official


@pytest.mark.parametrize("name", ["qwen3.5", "qwen3.6", "glm-4.5"])
def test_json_string_arguments_are_refused_per_argument(name):
    """Jinja cannot parse JSON: the generated template refuses arguments given
    as a string where they are written one per argument (the renderer parses them)."""
    messages = [user("Weather?"), assistant("", "r", [call(json.dumps({"city": "Paris"}))])]
    with pytest.raises(jinja2.exceptions.TemplateError, match="cannot parse a JSON string"):
        _render(_generated(get_template(name)), messages, TOOLS, {})


def test_json_string_arguments_are_written_as_given_in_a_json_object():
    template = get_template("qwen3")
    messages = [user("Weather?"), assistant("", "r", [call('{"city":"Paris"}')])]
    assert _render(_generated(template), messages, TOOLS, {}) == _ours(template, messages, TOOLS, {})


def test_thinking_off_is_refused_without_an_off_form():
    with pytest.raises(jinja2.exceptions.TemplateError, match="cannot turn thinking off"):
        _render(_generated(get_template("glm-4.5")), [user("Hi")], None, {"enable_thinking": False})


@pytest.mark.parametrize("name", ["deepseek-v4", "deepseek-v4.1", "k2-horizon"])
def test_options_without_a_translation_are_refused(name):
    with pytest.raises(NotImplementedError, match="cannot translate"):
        _generated(get_template(name))


# --- Options no checkable built-in combines this way ----------------------------


def toy(**overrides):
    fields = dict(
        name="toy-reasoning",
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
            separator="|",
            after_content="\n",
            arguments=PerArgument("<{key} string={is_string}>{value}</{key}>", separator=";"),
        ),
        system_policy=SystemPolicy(system_message_anywhere=True),
    )
    fields.update(overrides)
    return Template(**fields)


def _reasoning(**fields):
    base = dict(think_block="<think>{reasoning_content}</think>", off="<off/>", history=Drop(leaves="<dropped/>"))
    return ReasoningPolicy(**{**base, **fields})


TOYS = {
    "argument mode": toy(),
    "argument mode, strip": toy(reasoning=_reasoning(strip="\n ", inline_tags=("<t>", "</t>"))),
    "message mode, last turn": toy(reasoning=_reasoning(past_thinking_from="message", empty_think_block="last_turn")),
    "message mode, every turn": toy(reasoning=_reasoning(past_thinking_from="message", empty_think_block="every_turn")),
    "thinking off by default": toy(reasoning=_reasoning(default_enable_thinking=False)),
    "keep thinking by default": toy(reasoning=_reasoning(default_preserve_thinking=True)),
    "prefill": toy(reasoning=_reasoning(prefill="")),
    "trim content": toy(global_policy=GlobalPolicy(trim_content=True)),
    "JSON strings, python scalars": toy(
        tool_call_policy=ToolCallPolicy(
            tool_call="<call {name}>{arguments}</call>",
            arguments=PerArgument("{key}={value} ({is_string}) {{x}}", separator=", ", strings="json", scalars="python"),
        )
    ),
    "JSON object, compact and sorted": toy(
        tool_call_policy=ToolCallPolicy(
            tool_call='{{"name": "{name}", "arguments": {arguments}}}',
            arguments=JsonObject(json=Json(ensure_ascii=True, separators=(",", ":"), sort_keys=True)),
        )
    ),
    "effort": toy(
        reasoning=_reasoning(
            effort=Effort(levels=["low", "medium", "high"], default="medium", text={"low": "<low/>", "high": "<high/>"}, needs_thinking=True)
        ),
        system_template="<sys>{effort_text}{system_message}{tools}</sys>",
    ),
    "effort without needs_thinking, in sections": toy(
        reasoning=_reasoning(
            effort=Effort(levels=["low", "high"], default="high", text={"low": "Be quick.", "high": "Be thorough."})
        ),
        system_template="<sys>{effort_text}{tools}{system_message}</sys>",
        system_policy=SystemPolicy(separator="\n\n", system_message_anywhere=True),
    ),
    "integer effort levels": toy(
        reasoning=_reasoning(
            effort=Effort(levels=["max", *range(1, 4)], default=2, text={"max": "Budget max. ", 1: "Budget 1. ", 3: "Budget 3. "}, needs_thinking=True)
        ),
        system_template="<sys>{effort_text}{system_message}{tools}</sys>",
    ),
    "tool calls without reasoning": toy(reasoning=None, assistant_template="<assistant>{content}{tool_calls}</assistant>", generation_prompt="<assistant>"),
}
TOY_SETTINGS = {
    "default": {},
    "effort low": {"reasoning_effort": "low"},
    "effort low, thinking off": {"reasoning_effort": "low", "enable_thinking": False},
    "effort 3": {"reasoning_effort": 3},
    "thinking on": {"enable_thinking": True},
    "thinking off": {"enable_thinking": False},
    "keep thinking": {"preserve_thinking": True},
    "drop thinking": {"preserve_thinking": False},
}
TOY_CONVERSATIONS = {
    **CONVERSATIONS,
    "stripped inline": ([user("Hi"), assistant("<t>\n r \n</t>\n Hello"), user("Why?"), assistant("<t> s</t> Fine")], None),
}


@pytest.mark.parametrize("setting", TOY_SETTINGS)
@pytest.mark.parametrize("conversation", TOY_CONVERSATIONS)
@pytest.mark.parametrize("name", TOYS)
def test_toy_generated_jinja_matches_renderer(name, conversation, setting):
    template = TOYS[name]
    kwargs = TOY_SETTINGS[setting]
    if template.reasoning is None and kwargs:
        pytest.skip("no reasoning arguments without a reasoning policy")
    if "reasoning_effort" in kwargs and template.reasoning.effort is None:
        pytest.skip("no effort argument without effort levels")
    messages, tools = TOY_CONVERSATIONS[conversation]
    _assert_same(template, _generated(template), messages, tools, kwargs)


ALIASED = toy(
    aliases=Aliases(
        arguments={
            "thinking_mode": ("enable_thinking", {"thinking": True, "chat": False}),
            "clear_thinking": ("preserve_thinking", {True: False, False: True}),
        }
    )
)


@pytest.mark.parametrize(
    "kwargs",
    [{"thinking_mode": "chat"}, {"thinking_mode": "thinking"}, {"clear_thinking": False}, {"clear_thinking": True}],
)
def test_argument_aliases(kwargs):
    messages, tools = CONVERSATIONS["past reasoning"]
    assert _render(_generated(ALIASED), messages, tools, kwargs) == _ours(ALIASED, messages, tools, kwargs)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"thinking_mode": "fast"}, "thinking_mode=fast is not supported"),
        ({"clear_thinking": False, "preserve_thinking": True}, "set the same switch"),
        ({"enable_thinking": "yes"}, "must be a boolean"),
    ],
)
def test_bad_arguments_are_refused(kwargs, match):
    """Refused by the generated Jinja (the renderer refuses them too)."""
    with pytest.raises(jinja2.exceptions.TemplateError, match=match):
        _render(_generated(ALIASED), [user("Hi")], None, kwargs)


@pytest.mark.parametrize("name", ["effort", "integer effort levels"])
@pytest.mark.parametrize(
    "kwargs,messages",
    [
        ({"reasoning_effort": "extreme"}, [user("Hi")]),
        ({"reasoning_effort": None}, [user("Hi")]),
        ({}, [user("Hi"), {"role": "assistant", "content": "Hello", "reasoning_effort": "extreme"}, user("Why?")]),
    ],
)
def test_bad_effort_levels_are_refused(name, kwargs, messages):
    template = TOYS[name]
    assert _outcome(lambda: _ours(template, messages, None, kwargs)) == "refused"
    with pytest.raises(jinja2.exceptions.TemplateError, match="reasoning_effort"):
        _render(_generated(template), messages, None, kwargs)


@pytest.mark.parametrize(
    "overrides",
    [
        {"reasoning": _reasoning(think_block="<think{think_tag}>{reasoning_content}</think>", effort=Effort(levels=["a"], default="a", tag={"a": " a"}))},
        {
            "reasoning": _reasoning(effort=Effort(levels=["a"], default="a", text={"a": "A"})),
            "global_policy": GlobalPolicy(prefix="<s>{effort_text}"),
        },
        {"reasoning": _reasoning(history=Drop(unless_tools=True))},
        {"reasoning": _reasoning(history=Drop(boundary_roles=("user", "tool")))},
        {"reasoning": _reasoning(require_reasoning=True)},
        {"tool_call_policy": ToolCallPolicy(tool_call="<call {id} {name}>{arguments}</call>")},
        {"tool_call_policy": ToolCallPolicy(tool_call="{name}", arguments=JsonObject(raw_strings=False))},
        {"tool_call_policy": ToolCallPolicy(tool_call="{name}{arguments}", arguments=PerArgument("{key}", unparsed_string="as_argument"))},
        {"aliases": Aliases(arguments={"mode": ("tool_call_format", {"a": "b"})})},
    ],
)
def test_untranslated_options_are_refused(overrides):
    with pytest.raises(NotImplementedError, match="cannot translate"):
        _generated(toy(**overrides))
