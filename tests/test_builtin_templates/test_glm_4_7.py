"""The ``glm-4.7`` and ``glm-5`` builtins against their official chat templates.

Both the Python renderer and the generated Jinja (``jinja_template()``) must
write what the official template writes. The official templates are downloaded
from the Hugging Face hub; the tests skip when it is not available.
"""

import json
import warnings
from pathlib import Path

import jinja2
import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from chat_bricks import Chat, get_template

MODELS = {"glm-4.7": "zai-org/GLM-4.7", "glm-5": "zai-org/GLM-5"}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather of a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            },
        },
    },
    {
        "type": "function",
        "function": {"name": "now", "description": "Time", "parameters": {"type": "object", "properties": {}}},
    },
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


def call(name, arguments):
    return {"id": "c", "type": "function", "function": {"name": name, "arguments": arguments}}


def tool(text):
    return {"role": "tool", "content": text}


CONVERSATIONS = {
    "user": ([user("Hi")], None),
    "system": ([{"role": "system", "content": "Be kind."}, user("Hi")], None),
    "empty system": ([{"role": "system", "content": ""}, user("Hi")], None),
    "tools": ([user("Hi")], TOOLS),
    "system and tools": ([{"role": "system", "content": "Be kind."}, user("Hi")], TOOLS),
    "two turns": ([user("Hi"), assistant("Hello"), user("Why?")], None),
    "two turns with reasoning": ([user("Hi"), assistant("Hello", "Greet."), user("Why?")], None),
    "last reply with reasoning": ([user("Hi"), assistant(" Hello \n", " Greet. \n")], None),
    "empty last reply": ([user("Hi"), assistant("")], None),
    "reasoning in the text": ([user("Hi"), assistant("<think>\nGreet.\n</think>\n\nHello")], None),
    "past reasoning in the text": ([user("Hi"), assistant("<think>Greet.</think>Hello"), user("Why?")], None),
    "tool calls": (
        [user("Weather?"), assistant("", None, [call("get_weather", {"city": "Paris", "days": 2})]), tool("Sun"), tool("Rain")],
        TOOLS,
    ),
    "tool calls with text and reasoning": (
        [
            user("Weather?"),
            assistant("Checking.", "Look up.", [call("get_weather", {"city": "Paris", "days": [1, "x"]}), call("now", {})]),
            tool("Sun"),
            assistant("Sunny.", "Summarise."),
        ],
        TOOLS,
    ),
    "tool loop then user": (
        [user("Time?"), assistant("", "Ask.", [call("now", {})]), tool("9"), assistant("Nine.", "Done."), user("Thanks")],
        TOOLS,
    ),
    "later system": ([user("Hi"), assistant("Hello"), {"role": "system", "content": "Be brief."}, user("Why?")], None),
    "non-ASCII": ([user("你好"), assistant("世界", "想")], None),
}
SETTINGS = {
    "default": {},
    "thinking off": {"enable_thinking": False},
    "keep thinking": {"clear_thinking": False},
    "clear thinking": {"clear_thinking": True},
    "thinking off, keep thinking": {"enable_thinking": False, "clear_thinking": False},
}

_official_templates = {}


def _official_template(name):
    model = MODELS[name]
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


def _render(chat_template, messages, tools, kwargs, add_generation_prompt):
    rendered, _ = render_jinja_template(
        conversations=[messages],
        tools=tools,
        chat_template=chat_template,
        add_generation_prompt=add_generation_prompt,
        **kwargs,
    )
    return rendered[0]


@pytest.mark.parametrize("setting", SETTINGS)
@pytest.mark.parametrize("conversation", CONVERSATIONS)
@pytest.mark.parametrize("name", MODELS)
def test_matches_the_official_template(name, conversation, setting):
    """The renderer and the generated Jinja, with a generation prompt unless the
    conversation ends with a reply."""
    messages, tools = CONVERSATIONS[conversation]
    kwargs = SETTINGS[setting]
    add_generation_prompt = messages[-1]["role"] != "assistant"
    official = _render(_official_template(name), messages, tools, kwargs, add_generation_prompt)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a later system message warns
        ours = Chat(name, messages, tools=tools).prompt(
            add_generation_prompt=add_generation_prompt, **kwargs
        )
    generated = _render(get_template(name).jinja_template(), messages, tools, kwargs, add_generation_prompt)
    assert ours == official
    assert generated == official


@pytest.mark.parametrize("name", MODELS)
def test_json_string_arguments(name):
    """The renderer parses them; the generated Jinja refuses them, as Jinja cannot
    parse JSON (the official template fails on them too)."""
    messages = [user("Weather?"), assistant("", None, [call("get_weather", json.dumps({"city": "Paris"}))])]
    parsed = [user("Weather?"), assistant("", None, [call("get_weather", {"city": "Paris"})])]
    assert Chat(name, messages, tools=TOOLS).prompt() == Chat(name, parsed, tools=TOOLS).prompt()
    with pytest.raises(jinja2.exceptions.TemplateError, match="cannot parse a JSON string"):
        _render(get_template(name).jinja_template(), messages, TOOLS, {}, False)
