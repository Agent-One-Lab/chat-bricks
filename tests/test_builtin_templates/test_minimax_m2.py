"""The ``minimax-m2`` and ``minimax-m2.5`` builtins against their official chat
templates, downloaded from the Hugging Face hub (skipped when it is not
available).

Refused where the official templates fail or write something else: content
given as None (M2.5 writes "None"), a system message that is not first
(dropped), tool content that is not a string (each part as its own
``<response>``), tools not given as ``{"function": ...}``, a tool message not
after an assistant message with tool calls, and the ``model_identity``
argument.
"""

import copy
import json
from pathlib import Path

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from chat_bricks import Chat, ConversationError, TemplateArgumentError, get_template

MODELS = {"minimax-m2": "MiniMaxAI/MiniMax-M2", "minimax-m2.5": "MiniMaxAI/MiniMax-M2.5"}

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Weather — «é».", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}, "strict": True}},
    {"type": "function", "function": {"name": "now", "parameters": {}}},
]


def user(text):
    return {"role": "user", "content": text}


def assistant(text, reasoning=None, calls=None):
    message = {"role": "assistant", "content": text}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    if calls is not None:
        message["tool_calls"] = calls
    return message


def call(name, arguments, call_id="c"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def tool(text):
    return {"role": "tool", "content": text}


SYSTEM = {"role": "system", "content": "Be kind."}
CALLS = [call("get_weather", {"city": "Paris", "days": [1, 2], "ok": True, "n": None, "o": {"é": 1.5}}), call("now", {})]

CONVERSATIONS = {
    "user": ([user("Hi")], None),
    "system": ([SYSTEM, user("Hi")], None),
    "empty system": ([{"role": "system", "content": ""}, user("Hi")], None),
    "none system": ([{"role": "system", "content": None}, user("Hi")], None),
    "system fields": ([{"role": "system", "content": "S", "current_date": "2026-01-01", "current_location": "Paris"}, user("Hi")], None),
    "fields with default system": ([{"role": "system", "content": "", "current_location": "Paris"}, user("Hi")], None),
    "list content": ([{"role": "user", "content": [{"type": "text", "text": "A "}, {"type": "text", "text": "B"}]}], None),
    "tools": ([user("Hi")], TOOLS),
    "system and tools": ([SYSTEM, user("Hi")], TOOLS),
    "two turns": ([user("Hi"), assistant("Hello"), user("Why?")], None),
    "past reasoning dropped": ([user("Hi"), assistant("Hello", "Greet."), user("Why?")], None),
    "last reply with reasoning": ([user("Hi"), assistant("\nHello\n", "\nGreet.\n")], None),
    "empty reasoning": ([user("Hi"), assistant("Hello", "")], None),
    "reasoning in the text": ([user("Hi"), assistant("\n<think>\n\nGreet.\n\n</think>\n\nHello\n\n")], None),
    "tags with a reasoning field": ([user("Hi"), assistant("<think>x</think>Hello", "field")], None),
    "empty last reply": ([user("Hi"), assistant("")], None),
    "tool calls": ([user("Weather?"), assistant("", None, CALLS), tool("Sun"), tool("9:00")], TOOLS),
    "tool calls with text and reasoning": (
        [user("Weather?"), assistant("Checking.", "Look up.", CALLS[:1]), tool("Sun"), assistant("Sunny.", "Sum.")],
        TOOLS,
    ),
    "flat tool calls": ([user("q"), assistant("", None, [{"name": "now", "arguments": {"a": "b"}}]), tool("r")], TOOLS),
    "tool loop then user": (
        [user("Time?"), assistant("", "Ask.", [call("now", {})]), tool("9"), assistant("Nine.", "Done."), user("Thanks")],
        TOOLS,
    ),
    "tool after a user message": ([user("q"), assistant("", None, [call("now", {})]), user("u"), tool("r")], TOOLS),
    "non-ASCII": ([user("你好"), assistant("世界", "想")], None),
}

_official_templates = {}


def _official_template(model):
    if model not in _official_templates:
        try:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(model, "chat_template.jinja")
            _official_templates[model] = Path(path).read_text(encoding="utf-8")
        except Exception as e:  # offline, or no access
            _official_templates[model] = e
    if isinstance(_official_templates[model], Exception):
        pytest.skip(f"chat_template.jinja of {model} not available: {_official_templates[model]}")
    return _official_templates[model]


def _official(name, messages, tools, add_generation_prompt, **kwargs):
    rendered, _ = render_jinja_template(
        conversations=[copy.deepcopy(messages)],
        tools=copy.deepcopy(tools),
        chat_template=_official_template(MODELS[name]),
        add_generation_prompt=add_generation_prompt,
        **kwargs,
    )
    return rendered[0]


def _ours(name, messages, tools, add_generation_prompt, **kwargs):
    return Chat(name, copy.deepcopy(messages), tools=copy.deepcopy(tools)).prompt(
        add_generation_prompt=add_generation_prompt, **kwargs
    )


@pytest.mark.parametrize("conversation", CONVERSATIONS)
@pytest.mark.parametrize("name", MODELS)
def test_matches_the_official_template(name, conversation):
    """With a generation prompt unless the conversation ends with a reply."""
    messages, tools = CONVERSATIONS[conversation]
    add_generation_prompt = messages[-1]["role"] != "assistant"
    assert _ours(name, messages, tools, add_generation_prompt) == _official(name, messages, tools, add_generation_prompt)


@pytest.mark.parametrize("name", MODELS)
def test_json_string_arguments_are_parsed(name):
    """The official templates fail on them; the renderer writes the parsed object."""
    as_string = [user("q"), assistant("", None, [call("now", json.dumps({"a": [1]}))])]
    parsed = [user("q"), assistant("", None, [call("now", {"a": [1]})])]
    assert _ours(name, as_string, TOOLS, False) == _official(name, parsed, TOOLS, False)


def test_m2_writes_none_content_as_nothing():
    messages = [user("q"), assistant(None, None, [call("now", {})])]
    assert _ours("minimax-m2", messages, TOOLS, False) == _official("minimax-m2", messages, TOOLS, False)


@pytest.mark.parametrize(
    "messages",
    [[user("q"), assistant(None, None, [call("now", {})])], [user("q"), assistant(None)]],
    ids=["with tool calls", "without"],
)
def test_m25_refuses_none_content(messages):
    assert "None" in _official("minimax-m2.5", messages, TOOLS, False)
    with pytest.raises(ConversationError, match="content None"):
        _ours("minimax-m2.5", messages, TOOLS, False)


REFUSED = {
    "later system": ([user("Hi"), assistant("Hello"), SYSTEM, user("Why?")], None),
    "list tool content": ([user("q"), assistant("", None, [call("now", {})]), tool([{"type": "text", "text": "r"}])], TOOLS),
    "none tool content": ([user("q"), assistant("", None, [call("now", {})]), tool(None)], TOOLS),
    "plain tools": ([user("q")], [{"name": "now", "parameters": {}}]),
    "tool without a call": ([user("q"), tool("r")], None),
    "tool after a reply without calls": ([user("q"), assistant("", None, [call("now", {})]), tool("r"), assistant("a"), tool("r")], TOOLS),
}


@pytest.mark.filterwarnings("ignore:.*a system message that is not the first message")
@pytest.mark.parametrize("case", REFUSED)
@pytest.mark.parametrize("name", MODELS)
def test_refused(name, case):
    messages, tools = REFUSED[case]
    with pytest.raises(ConversationError):
        _ours(name, messages, tools, True)


@pytest.mark.parametrize("kwargs", [{"model_identity": "I"}, {"enable_thinking": False}])
@pytest.mark.parametrize("name", MODELS)
def test_arguments_refused(name, kwargs):
    with pytest.raises(TemplateArgumentError):
        _ours(name, [user("q")], None, True, **kwargs)


@pytest.mark.parametrize("name", MODELS)
def test_jinja_export_is_refused(name):
    with pytest.raises(NotImplementedError):
        get_template(name).jinja_template()
