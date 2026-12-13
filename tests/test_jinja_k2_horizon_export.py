"""Generated Jinja for k2-horizon, against the renderer and the official template.

k2-horizon keeps its official template as its Jinja export; this checks that the
generator translates every option it uses (declared arguments, By, strict, effort
tags, native reasoning fields, Keep, tool results one turn each, and K2's tool
presentation and argument types, which run the official macros).

Known differences:
* the official template leaves out a message of an unknown role and writes a dict
  tool result as JSON; the renderer and the generated Jinja refuse both;
* with strict=False the renderer parses tool-call arguments given as a JSON
  string; the generated Jinja refuses them for the xml and xml_typed formats;
* the official template ignores a ``reasoning_effort`` recorded beside an earlier
  turn's ``reasoning_content`` and writes that turn at high; the renderer and the
  generated Jinja refuse it, and with strict=False ignore it too.
"""

import copy
import json
import warnings
from pathlib import Path

import jinja2
import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from chat_bricks import Chat, ConversationError, TemplateArgumentError, get_template
from chat_bricks.templates.jinja_generator import JinjaGenerator

FIXTURES = Path(__file__).parent / "test_builtin_templates" / "fixtures" / "k2_horizon"
BOS = "<|ifm|begin_of_text|>"
TEMPLATE = get_template("k2-horizon")
GENERATED = JinjaGenerator(TEMPLATE).generate_jinja_template()

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather of a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name."},
                    "days": {"type": "integer"},
                    "units": {"type": "string", "enum": ["c", "f"]},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["city"],
            },
        },
    }
]


def user(text):
    return {"role": "user", "content": text}


def assistant(text, reasoning="", calls=None, field="reasoning_content", **extra):
    message = {"role": "assistant", "content": text, field: reasoning, **extra}
    if calls is not None:
        message["tool_calls"] = calls
    return message


def call(arguments, call_id="c1"):
    return {"id": call_id, "type": "function", "function": {"name": "get_weather", "arguments": arguments}}


def tool(content, call_id="c1"):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


CONVERSATIONS = {
    "user": ([user("Hi")], None),
    "system": ([{"role": "system", "content": "Be kind."}, user("Hi")], None),
    "tools": ([user("Weather?")], TOOLS),
    "system and tools": ([{"role": "system", "content": "Be kind."}, user("Weather?")], TOOLS),
    "two turns": ([user("Hi"), assistant("Hello", "Greet."), user("Why?")], None),
    "native fields": (
        [user("a"), assistant("b", "q", field="think_fast"), user("c"), assistant("d", "qq", field="think_faster"), user("e")],
        None,
    ),
    "recorded level": ([user("Hi"), assistant("Hello", "Greet.", reasoning_effort="low"), user("Why?")], None),
    "tool calls": (
        [
            user("Weather?"),
            assistant("Checking.", "Look up.", [call({"city": "Paris", "days": 2, "tags": ["a"]}), call({"city": "Rome", "units": "c"}, "c2")]),
            tool("Sun"),
            tool([{"type": "text", "text": "Rain"}, {"type": "text", "text": "Wind"}], "c2"),
            assistant("Sun and rain.", "Sum up."),
            user("Thanks"),
        ],
        TOOLS,
    ),
    "later system": ([user("Hi"), assistant("Hello", "Greet."), {"role": "system", "content": "Be brief."}, user("Why?")], None),
}
SETTINGS = {
    "default": {},
    "medium": {"reasoning_effort": "medium"},
    "low": {"reasoning_effort": "low"},
    "xml presentation": {"tool_presentation_format": "xml"},
    "json presentation": {"tool_presentation_format": "json"},
    "xml_typed calls": {"tool_call_format": "xml_typed"},
    "json calls": {"tool_call_format": "json"},
    "not strict": {"strict": False},
    "unknown call format": {"tool_call_format": "yaml"},
}


def _outcome(render):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return render()
    except (ConversationError, TemplateArgumentError, jinja2.exceptions.TemplateError, TypeError, KeyError):
        return "refused"


def _jinja(chat_template, messages, tools, kwargs, add_generation_prompt):
    rendered, _ = render_jinja_template(
        conversations=[copy.deepcopy(messages)],
        tools=tools,
        chat_template=chat_template,
        add_generation_prompt=add_generation_prompt,
        bos_token=BOS,
        **kwargs,
    )
    return rendered[0]


def _ours(messages, tools, kwargs, add_generation_prompt):
    return Chat(TEMPLATE, copy.deepcopy(messages), tools=tools).prompt(
        add_generation_prompt=add_generation_prompt, **kwargs
    )


# Refused under strict, where the official template renders (see the module docstring)
REFUSED_UNDER_STRICT = {"recorded level"}


@pytest.mark.parametrize("setting", SETTINGS)
@pytest.mark.parametrize("conversation", CONVERSATIONS)
def test_generated_jinja_matches_renderer_and_official(conversation, setting):
    messages, tools = CONVERSATIONS[conversation]
    kwargs = SETTINGS[setting]
    add_generation_prompt = messages[-1]["role"] != "assistant"
    ours = _outcome(lambda: _ours(messages, tools, kwargs, add_generation_prompt))
    assert _outcome(lambda: _jinja(GENERATED, messages, tools, kwargs, add_generation_prompt)) == ours
    official = _outcome(lambda: _jinja(TEMPLATE.chat_template, messages, tools, kwargs, add_generation_prompt))
    if conversation in REFUSED_UNDER_STRICT:
        assert setting == "not strict" or ours == "refused"
        lenient = {**kwargs, "strict": False}
        assert _outcome(lambda: _ours(messages, tools, lenient, add_generation_prompt)) == official
    elif setting != "not strict":  # strict is not an argument of the official template
        assert official == ours


def test_jinja_export_is_still_the_official_template():
    assert TEMPLATE.jinja_template() == TEMPLATE.chat_template


def _fixture(name):
    path = FIXTURES / name
    if not path.exists():
        pytest.skip(f"fixtures/k2_horizon/{name} is not tracked; run its generate script first")
    return json.loads(path.read_text(encoding="utf-8"))


def test_generated_jinja_matches_the_golden_cases():
    for case in _fixture("golden.json"):
        prompt = _jinja(GENERATED, case["messages"], case["tools"], case["kwargs"], case["add_generation_prompt"])
        assert prompt == case["output"], case["name"]


# Parsed by the renderer with strict=False; the generated Jinja cannot parse JSON.
JSON_STRING_ARGUMENTS = {"call_arguments_json_string_xml"}


@pytest.mark.parametrize("strict", [True, False])
def test_generated_jinja_accepts_and_refuses_as_the_renderer(strict):
    extra = {} if strict else {"strict": False}
    for case in _fixture("rejections.json"):
        kwargs = {**case["kwargs"], **extra}
        ours = _outcome(lambda: _ours(case["messages"], None, kwargs, False))
        generated = _outcome(lambda: _jinja(GENERATED, case["messages"], None, kwargs, False))
        if not strict and case["name"] in JSON_STRING_ARGUMENTS:
            assert generated == "refused" and ours != "refused", case["name"]
            continue
        assert generated == ours, case["name"]
