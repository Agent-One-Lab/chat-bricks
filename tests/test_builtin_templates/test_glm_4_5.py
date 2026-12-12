"""The ``glm-4.5`` builtin against GLM-4.5's official chat template.

The chat template is the copy in ``chat_bricks.registry.glm_templates`` (checked
against the one on the Hugging Face hub when online).
"""

import warnings
from pathlib import Path

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from chat_bricks import Chat, TemplateArgumentError
from chat_bricks.registry.glm_templates import GLM_4_5_CHAT_TEMPLATE

NAME = "glm-4.5"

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


def _official(messages, tools, add_generation_prompt):
    rendered, _ = render_jinja_template(
        conversations=[messages],
        tools=tools,
        chat_template=GLM_4_5_CHAT_TEMPLATE,
        add_generation_prompt=add_generation_prompt,
    )
    return rendered[0]


@pytest.mark.parametrize("conversation", CONVERSATIONS)
def test_matches_the_official_template(conversation):
    """With a generation prompt unless the conversation ends with a reply."""
    messages, tools = CONVERSATIONS[conversation]
    add_generation_prompt = messages[-1]["role"] != "assistant"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a later system message warns
        prompt = Chat(NAME, messages, tools=tools).prompt(add_generation_prompt=add_generation_prompt)
    assert prompt == _official(messages, tools, add_generation_prompt)


def test_thinking_cannot_be_turned_off():
    """The official thinking-off mode appends `/nothink` to user messages,
    which is not supported."""
    with pytest.raises(TemplateArgumentError, match="cannot turn thinking off"):
        Chat(NAME, [user("Hi")]).prompt(enable_thinking=False)


def test_jinja_export_is_the_official_template():
    from chat_bricks import get_template

    assert get_template(NAME).jinja_template() == GLM_4_5_CHAT_TEMPLATE


def test_chat_template_is_the_official_one():
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download("zai-org/GLM-4.5", "chat_template.jinja")
    except Exception as e:  # offline, or no access
        pytest.skip(f"chat_template.jinja not available: {e}")
    assert GLM_4_5_CHAT_TEMPLATE == Path(path).read_text(encoding="utf-8")
