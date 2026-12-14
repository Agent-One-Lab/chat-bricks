"""Generated Jinja for declared arguments and the options K2-Horizon uses: ``By``
(policies chosen by an argument), call instructions, ``strict`` with
``require_reasoning`` / ``require_object_arguments`` / ``require_content``,
effort tags, native message fields that record a level, a ``Keep`` history, and
tool results written one turn each with ``content_separator``.

Each toy template is checked against the renderer: the same text, or both refuse.
Under ``strict=False`` the renderer parses tool-call arguments given as a JSON
string; the generated Jinja cannot parse JSON and refuses them when they must be
written one per argument.
"""

import warnings

import jinja2
import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from chat_bricks import (Aliases, Argument, By, Chat, ConversationError, Drop, Effort, JsonFormatter, JsonObject, Keep,
                         PerArgument, ReasoningPolicy, SystemPolicy, Template, TemplateArgumentError, ToolCallPolicy,
                         ToolPolicy, ToolResultPolicy)
from chat_bricks.templates.jinja_generator import JinjaGenerator

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather of a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}},
        },
    }
]


def user(text):
    return {"role": "user", "content": text}


def assistant(text, reasoning=None, calls=None, field="reasoning_content", **extra):
    message = {"role": "assistant", "content": text, **extra}
    if reasoning is not None:
        message[field] = reasoning
    if calls is not None:
        message["tool_calls"] = calls
    return message


def call(arguments, call_id="c1"):
    return {"id": call_id, "type": "function", "function": {"name": "get_weather", "arguments": arguments}}


def tool(content, call_id="c1"):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


CONVERSATIONS = {
    "user": ([user("Hi")], None),
    "system and tools": ([{"role": "system", "content": "S"}, user("Weather?")], TOOLS),
    "two turns": ([user("Hi"), assistant("Hello", "Greet."), user("Why?")], None),
    "reasoning in a native field": ([user("Hi"), assistant("Hello", "Quick.", field="think_fast"), user("Why?")], None),
    "native field and a recorded level": (
        [user("Hi"), assistant("Hello", "Quick.", field="think_fast", reasoning_effort="high"), user("Why?")],
        None,
    ),
    "recorded level": ([user("Hi"), assistant("Hello", "Greet.", reasoning_effort="low"), user("Why?")], None),
    "unknown recorded level": ([user("Hi"), assistant("Hello", "Greet.", reasoning_effort="max"), user("Why?")], None),
    "no reasoning": ([user("Hi"), assistant("Hello"), user("Why?")], None),
    "two reasoning fields": (
        [user("Hi"), dict(assistant("Hello", "From content."), reasoning="From alias."), user("Why?")],
        None,
    ),
    "a native field and reasoning_content": (
        [user("Hi"), assistant("Hello", "From content.", think_fast="Quick."), user("Why?")],
        None,
    ),
    "no reasoning and a recorded level": ([user("Hi"), assistant("Hello", reasoning_effort="low"), user("Why?")], None),
    "tool calls": (
        [
            user("Weather?"),
            assistant("", "Look up.", [call({"city": "Paris", "days": 2}), call({"city": "Rome"}, "c2")]),
            tool("Sun"),
            tool([{"type": "text", "text": "Rain"}, {"type": "text", "text": "Wind"}], "c2"),
            assistant("Sun and rain.", "Sum up."),
        ],
        TOOLS,
    ),
    "string arguments": (
        [user("Weather?"), assistant("", "Look up.", [call('{"city": "Paris"}')]), tool("Sun"), user("Thanks")],
        TOOLS,
    ),
    "missing and null call ids": (
        [
            user("Weather?"),
            assistant(
                "",
                "Look up.",
                [
                    {"type": "function", "function": {"name": "get_weather", "arguments": {}, "id": "inner"}},
                    {"id": None, "type": "function", "function": {"name": "get_weather", "arguments": {}}},
                ],
            ),
            tool("Sun", "inner"),
            user("Thanks"),
        ],
        TOOLS,
    ),
    "null arguments": (
        [user("Weather?"), assistant("", "Look up.", [call(None)]), tool("Sun"), user("Thanks")],
        TOOLS,
    ),
    "empty tool result": (
        [user("Weather?"), assistant("", "Look up.", [call({"city": "Paris"})]), tool([]), user("Thanks")],
        TOOLS,
    ),
    "results then a user": (
        [user("Weather?"), assistant("", "Look up.", [call({"city": "Paris"})]), tool("Sun"), tool("Hot"), user("Ok")],
        None,
    ),
    "later system": ([user("Hi"), assistant("Hello", "Greet."), {"role": "system", "content": "Be brief."}, user("Why?")], None),
}


class TypeOf:
    """``{type}`` for a toy: the Python type name of the value."""

    def __call__(self, tools, tool_name, key, value):
        return type(value).__name__ + ("+" if tools else "")

    def jinja_definitions(self):
        return (
            "{% macro _type_of(tools, value) %}{% if value is string %}str{% elif value is boolean %}bool"
            "{% elif value is integer %}int{% elif value is mapping %}dict{% else %}other{% endif %}"
            "{% if tools %}+{% endif %}{% endmacro %}"
        )

    def jinja(self, tools, tool_name, key, value):
        return f"_type_of({tools}, {value})"


def toy(**overrides):
    fields = dict(
        name="toy-arguments",
        system_template="<sys>{system_message}{tools}</sys>",
        tools_template="<tools>{tools}</tools>",
        user_template="<user>{content}</user>",
        assistant_template="<assistant>{think_block}{content}{tool_calls}</assistant>",
        generation_prompt="<assistant>{think_prefill}",
        observations_template="<tool>{observation}</tool>",
        stop_words=["</assistant>"],
        reasoning=ReasoningPolicy(think_block="<think>{reasoning_content}</think>", off="<off/>", history=Drop(leaves="<dropped/>")),
        tool_call_policy=ToolCallPolicy(tool_call="<call {name}>{arguments}</call>", arguments=JsonObject()),
        system_policy=SystemPolicy(system_message_anywhere=True),
    )
    fields.update(overrides)
    return Template(**fields)


_XML = ToolCallPolicy(
    tool_call="<call {name}>{arguments}</call>",
    arguments=PerArgument("<{key} type={type}>{value}</{key}>", type_from=TypeOf()),
    instructions="Write XML calls.",
)
_JSON = ToolCallPolicy(tool_call='{{"name": "{name}", "arguments": {arguments}}}', instructions="Write JSON calls.")

TOYS = {
    "by": toy(
        arguments=[Argument("call_format", ["xml", "json"], default="xml")],
        tools_template="<tools>{tools}\n{call_instructions}</tools>",
        tool_call_policy=By("call_format", {"xml": _XML, "json": _JSON}),
        tool_policy=ToolPolicy(
            formatter=By("call_format", {"xml": JsonFormatter(indent=2), "json": JsonFormatter(tool_separator="|")})
        ),
    ),
    "by a typed argument": toy(
        arguments=[Argument("pretty", type=bool, default=False)],
        tool_call_policy=By("pretty", {True: _XML, False: _JSON}),
    ),
    "effort tags and native fields": toy(
        reasoning=ReasoningPolicy(
            think_block="<{think_tag}>{reasoning_content}</{think_tag}>",
            off="<off/>",
            history=Drop(leaves="<dropped/>"),
            effort=Effort(levels=["high", "low"], default="high", tag={"high": "think", "low": "think_fast"}),
        ),
        aliases=Aliases(message_effort={"think": "high", "think_fast": "low"}),
    ),
    "levels only in native fields": toy(
        reasoning=ReasoningPolicy(
            think_block="<{think_tag}>{reasoning_content}</{think_tag}>",
            off="<off/>",
            history=Drop(leaves="<dropped/>"),
            effort=Effort(
                levels=["high", "low"], default="high", tag={"high": "think", "low": "think_fast"}, message_field=False
            ),
        ),
        aliases=Aliases(message_effort={"think": "high", "think_fast": "low"}),
    ),
    "levels only in native fields, strict": toy(
        reasoning=ReasoningPolicy(
            think_block="<{think_tag}>{reasoning_content}</{think_tag}>",
            off=None,
            history=Keep(),
            require_reasoning=True,
            effort=Effort(
                levels=["high", "low"], default="high", tag={"high": "think", "low": "think_fast"}, message_field=False
            ),
        ),
        aliases=Aliases(message_effort={"think": "high", "think_fast": "low"}),
    ),
    "native fields read first": toy(
        reasoning=ReasoningPolicy(
            think_block="<{think_tag}>{reasoning_content}</{think_tag}>",
            off="<off/>",
            history=Keep(),
            effort=Effort(
                levels=["high", "low"], default="high", tag={"high": "think", "low": "think_fast"}, message_field=False
            ),
        ),
        aliases=Aliases(
            message_effort={"think": "high", "think_fast": "low"},
            reasoning_fields=("think", "think_fast", "reasoning_content", "reasoning"),
        ),
    ),
    "reasoning read before reasoning_content": toy(
        reasoning=ReasoningPolicy(think_block="<think>{reasoning_content}</think>", off="<off/>", history=Keep()),
        aliases=Aliases(reasoning_fields=("reasoning", "reasoning_content")),
    ),
    "drop through the last answer": toy(
        reasoning=ReasoningPolicy(
            think_block="<think>{reasoning_content}</think>",
            off="<think></think>",
            history=Drop(leaves="<think></think>", through_last_answer=True),
        )
    ),
    "preserve overrides off": toy(
        reasoning=ReasoningPolicy(
            think_block="<think>{reasoning_content}</think>",
            off="<think></think>",
            history=Drop(leaves="<think></think>", through_last_answer=True),
            preserve_overrides_off=True,
        )
    ),
    "keep": toy(reasoning=ReasoningPolicy(think_block="<think>{reasoning_content}</think>", off=None, history=Keep())),
    "require reasoning": toy(
        reasoning=ReasoningPolicy(
            think_block="<think>{reasoning_content}</think>", off="<off/>", history=Keep(), require_reasoning=True
        )
    ),
    "require object arguments": toy(
        arguments=[Argument("call_format", ["xml", "json"], default="xml")],
        tool_call_policy=By(
            "call_format",
            {
                "xml": ToolCallPolicy(
                    tool_call="<call {name}>{arguments}</call>",
                    arguments=PerArgument("<{key}>{value}</{key}>"),
                    require_object_arguments=True,
                ),
                "json": ToolCallPolicy(tool_call="<call {name}>{arguments}</call>", require_object_arguments=True),
            },
        ),
    ),
    "calls by id only": toy(
        tool_call_policy=ToolCallPolicy(tool_call="<call {id}>{arguments}</call>", arguments=JsonObject())
    ),
    "results with call ids": toy(
        tool_result_policy=ToolResultPolicy(tool_result="<tool>## Return of {tool_call_id}\n{content}</tool>", merge=False)
    ),
    "tool text from an argument": toy(
        arguments=[Argument("tools_text", type=str)],
        tool_policy=ToolPolicy(text_from="tools_text"),
    ),
    "results one turn each": toy(
        tool_result_policy=ToolResultPolicy(
            tool_result="<tool>{content}</tool>", merge=False, content_separator="\n", require_content=True
        )
    ),
}
SETTINGS = {
    "default": {},
    "json calls": {"call_format": "json"},
    "unknown call format": {"call_format": "yaml"},
    "pretty": {"pretty": True},
    "pretty not a boolean": {"pretty": "yes"},
    "low": {"reasoning_effort": "low"},
    "not strict": {"strict": False},
    "not strict, json calls": {"strict": False, "call_format": "json"},
    "drop thinking": {"preserve_thinking": False},
    "thinking off": {"enable_thinking": False},
    "thinking off, keep thinking": {"enable_thinking": False, "preserve_thinking": True},
    "keep thinking": {"preserve_thinking": True},
    "tool text": {"tools_text": "namespace functions { ping(): any }"},
    "empty tool text": {"tools_text": ""},
    "tool text not a string": {"tools_text": 3},
    "tool text null": {"tools_text": None},
}


def _outcome(render):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return render()
    except (ConversationError, TemplateArgumentError, jinja2.exceptions.TemplateError):
        return "refused"


def _jinja(template, messages, tools, kwargs):
    rendered, _ = render_jinja_template(
        conversations=[messages],
        tools=tools,
        chat_template=JinjaGenerator(template).generate_jinja_template(),
        add_generation_prompt=messages[-1]["role"] != "assistant",
        **kwargs,
    )
    return rendered[0]


def _ours(template, messages, tools, kwargs):
    return Chat(template, messages, tools=tools).prompt(
        add_generation_prompt=messages[-1]["role"] != "assistant", **kwargs
    )


@pytest.mark.parametrize("setting", SETTINGS)
@pytest.mark.parametrize("conversation", CONVERSATIONS)
@pytest.mark.parametrize("name", TOYS)
def test_toy_generated_jinja_matches_renderer(name, conversation, setting):
    template = TOYS[name]
    messages, tools = CONVERSATIONS[conversation]
    kwargs = SETTINGS[setting]
    declared = {argument.name for argument in template.declared_arguments()}
    if set(kwargs) - declared:
        # The renderer refuses an argument the template does not declare; a
        # chat template cannot tell which keywords it was given.
        pytest.skip("an argument the template does not declare")
    ours = _outcome(lambda: _ours(template, messages, tools, kwargs))
    generated = _outcome(lambda: _jinja(template, messages, tools, kwargs))
    if conversation == "string arguments" and generated != ours:
        # Parsed by the renderer; refused by the generated Jinja, only for
        # arguments written one per argument.
        assert generated == "refused" and kwargs.get("call_format") != "json" and kwargs.get("pretty") is not False
        assert name in ("by", "by a typed argument", "require object arguments")
        return
    assert generated == ours
