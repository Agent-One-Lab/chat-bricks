"""The ``deepseek-v4.1`` builtin against DeepSeek-V4.1's official chat template
and the test pairs of its reference encoder.

The chat template is the copy in ``chat_bricks.registry.deepseek_templates``
(checked against the one on the Hugging Face hub when online). The encoder's
pairs are in ``fixtures/deepseek_v4_1`` (downloaded by ``fetch.py`` there; not
tracked); cases 4 (``task``) and 5 (images) use features this builtin does not
support.
"""

import json
import warnings
from pathlib import Path

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from chat_bricks import Chat, ConversationError, TemplateArgumentError
from chat_bricks.registry.deepseek_templates import DEEPSEEK_V4_1_CHAT_TEMPLATE

NAME = "deepseek-v4.1"
FIXTURES = Path(__file__).parent / "fixtures" / "deepseek_v4_1"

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


def system(text):
    return {"role": "system", "content": text}


CONVERSATIONS = {
    "user": ([user("Hi")], None),
    "system": ([system("Be kind."), user("Hi")], None),
    "empty system": ([system(""), user("Hi")], None),
    "tools": ([user("Weather?")], TOOLS),
    "empty system and tools": ([system(""), user("Weather?")], TOOLS),
    "two turns": ([user("Hi"), assistant("Hello", "Greet."), user("Why?")], None),
    "two turns with tools": ([user("Hi"), assistant("Hello", "Greet."), user("Why?")], TOOLS),
    "tool calls": (
        [
            user("Weather?"),
            assistant("", "Look both up.", CALLS),
            {"role": "tool", "tool_call_id": "c2", "content": "Rain"},
            {"role": "tool", "tool_call_id": "c1", "content": "Sun"},
            user("Thanks."),
            assistant("Rain in Rome, sun in Paris.", "Summarise."),
        ],
        TOOLS,
    ),
    "consecutive users": ([user("a"), user("b"), assistant("c", "r"), user("d")], None),
    "latest reminder": ([system("S"), {"role": "latest_reminder", "content": "Today"}, user("Hi")], None),
    "later system": ([user("Hi"), assistant("Hello", "Greet."), system("Be brief."), user("Why?")], None),
    "later system last": ([user("Hi"), assistant("Hello", "Greet."), system("Be brief.")], None),
}
SETTINGS = {
    "default": {},
    "thinking off": {"enable_thinking": False},
    "low": {"reasoning_effort": "low"},
    "medium": {"reasoning_effort": "medium"},
    "max": {"reasoning_effort": "max"},
    "budget 1": {"reasoning_effort": 1},
    "budget 100": {"reasoning_effort": 100},
    "keep thinking": {"drop_thinking": False},
}


def _official(messages, tools, kwargs, add_generation_prompt):
    rendered, _ = render_jinja_template(
        conversations=[messages],
        tools=tools,
        chat_template=DEEPSEEK_V4_1_CHAT_TEMPLATE,
        add_generation_prompt=add_generation_prompt,
        **kwargs,
    )
    return rendered[0]


def _ours(messages, tools, kwargs, add_generation_prompt):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a later system message warns
        return Chat(NAME, messages, tools=tools).prompt(
            add_generation_prompt=add_generation_prompt, **kwargs
        )


@pytest.mark.parametrize("setting", SETTINGS)
@pytest.mark.parametrize("conversation", CONVERSATIONS)
def test_matches_the_official_template(conversation, setting):
    """With a generation prompt unless the conversation ends with a reply (the
    official template writes none after a reply; chat-bricks would)."""
    messages, tools = CONVERSATIONS[conversation]
    add_generation_prompt = messages[-1]["role"] != "assistant"
    kwargs = SETTINGS[setting]
    assert _ours(messages, tools, kwargs, add_generation_prompt) == _official(
        messages, tools, kwargs, add_generation_prompt
    )


def test_json_string_arguments_are_parsed_as_the_encoder_does():
    """The official chat template writes a JSON string as one ``arguments``
    parameter; the reference encoder, which it ports, parses it."""
    messages, tools = CONVERSATIONS["tool calls"]
    as_strings = [
        dict(m, tool_calls=[
            dict(c, function=dict(c["function"], arguments=json.dumps(c["function"]["arguments"])))
            for c in m["tool_calls"]
        ]) if m.get("tool_calls") else m
        for m in messages
    ]
    assert _ours(as_strings, tools, {}, False) == _official(messages, tools, {}, False)


def test_a_later_system_message_warns():
    messages, _ = CONVERSATIONS["later system"]
    with pytest.warns(UserWarning, match="not the first message"):
        Chat(NAME, messages).prompt()


def test_developer_role_is_rejected():
    with pytest.raises(ConversationError):
        Chat(NAME, [{"role": "developer", "content": "D"}, user("Hi")]).prompt()


@pytest.mark.parametrize("effort", [0, 101, "extreme"])
def test_unknown_effort_is_rejected(effort):
    with pytest.raises(TemplateArgumentError):
        Chat(NAME, [user("Hi")]).prompt(reasoning_effort=effort)


def test_chat_template_is_the_official_one():
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download("deepseek-ai/DeepSeek-V4.1-Flash", "chat_template.jinja")
    except Exception as e:  # offline, or no access
        pytest.skip(f"chat_template.jinja not available: {e}")
    assert DEEPSEEK_V4_1_CHAT_TEMPLATE == Path(path).read_text(encoding="utf-8")


# The encoder's test runner renders a case in its own thinking_mode, or in chat
# mode when it has none.
@pytest.mark.parametrize("case", [1, 2, 3])
def test_matches_the_reference_encoder(case):
    if not (FIXTURES / f"test_input_{case}.json").exists():
        pytest.skip("fixtures/deepseek_v4_1 is not tracked; run fixtures/deepseek_v4_1/fetch.py first")
    data = json.loads((FIXTURES / f"test_input_{case}.json").read_text(encoding="utf-8"))
    gold = (FIXTURES / f"test_output_{case}.txt").read_text(encoding="utf-8")
    if isinstance(data, list):
        data = {"messages": data}
    kwargs = {"enable_thinking": data.get("thinking_mode", "chat") == "thinking"}
    if data.get("reasoning_effort") is not None:
        kwargs["reasoning_effort"] = data["reasoning_effort"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        prompt = Chat(NAME, data["messages"], tools=data.get("tools")).prompt(**kwargs)
    assert prompt == gold
