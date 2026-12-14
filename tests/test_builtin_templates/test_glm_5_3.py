"""The ``glm-5.3`` builtin against the official chat templates of GLM-5.3 and
GLM-5.3-Flash (the same for text). The official templates are downloaded from
the Hugging Face hub; the tests skip when it is not available.

Refused, where the official template writes something else silently: effort
levels other than None/low/high/max (written as Max), ``enable_thinking=False``
(ignored), media parts, and the tool search result forms (``tool_reference``
items, tool messages carrying several ``output`` entries), which are not
supported yet.
"""

import copy
import warnings
from pathlib import Path

import pytest
from transformers.utils.chat_template_utils import render_jinja_template

from chat_bricks import Chat, ConversationError, TemplateArgumentError, get_template

MODELS = ["zai-org/GLM-5.3", "zai-org/GLM-5.3-Flash"]


def function(name, deferred=None, **extra):
    out = {"name": name, "description": f"The {name} tool — «é».", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}
    if deferred is not None:
        out["defer_loading"] = deferred
    out.update(extra)
    return {"type": "function", "function": out}


TOOLS = [function("get_weather", strict=True), function("now"), function("later", deferred=True), function("visible", deferred=False)]
ALL_DEFERRED = [function("later", deferred=True)]
PLAIN_TOOLS = [{"name": "plain", "parameters": {}, "strict": False}]


def user(text):
    return {"role": "user", "content": text}


def assistant(text, reasoning=None, calls=None):
    message = {"role": "assistant", "content": text}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    if calls is not None:
        message["tool_calls"] = calls
    return message


def call(name, arguments, call_id=None):
    out = {"type": "function", "function": {"name": name, "arguments": arguments}}
    if call_id is not None:
        out["id"] = call_id
    return out


def tool(text, call_id=None, **extra):
    out = {"role": "tool", "content": text, **extra}
    if call_id is not None:
        out["tool_call_id"] = call_id
    return out


SYSTEM = {"role": "system", "content": "Be kind."}
CALLS = [call("get_weather", {"x": "Paris"}, "a"), call("now", {}, "b"), call("get_weather", {"x": [1, "é"]}, "c")]

CONVERSATIONS = {
    "user": ([user("Hi")], None),
    "system": ([SYSTEM, user("Hi")], None),
    "empty system": ([{"role": "system", "content": ""}, user("Hi")], None),
    "list content": ([{"role": "user", "content": [{"type": "text", "text": "A "}, {"type": "text", "text": "B"}]}], None),
    "tools": ([user("Hi")], TOOLS),
    "system and tools": ([SYSTEM, user("Hi")], TOOLS),
    "all tools deferred": ([user("Hi")], ALL_DEFERRED),
    "plain tools": ([user("Hi")], PLAIN_TOOLS),
    "two turns": ([user("Hi"), assistant("Hello"), user("Why?")], None),
    "two turns with reasoning": ([user("Hi"), assistant("Hello", "Greet."), user("Why?")], None),
    "last reply with reasoning": ([user("Hi"), assistant(" Hello \n", " Greet. \n")], None),
    "empty reasoning": ([user("Hi"), assistant("Hello", ""), user("Why?")], None),
    "empty last reply": ([user("Hi"), assistant("")], None),
    "none reply": ([user("Hi"), assistant(None, "r")], None),
    "reasoning in the text": ([user("Hi"), assistant("<think>\nGreet.\n</think>\n\nHello")], None),
    "past reasoning in the text": ([user("Hi"), assistant("<think> Greet. </think>Hello"), user("Why?")], None),
    "tags with a reasoning field": ([user("Hi"), assistant("<think>x</think>Hello", "field")], None),
    "tags with an empty reasoning field": ([user("Hi"), assistant("<think>x</think>Hello", ""), user("Why?")], None),
    "tool calls": ([user("Weather?"), assistant("", None, CALLS[:1]), tool("Sun", "a")], TOOLS),
    "results in call order": (
        [user("Weather?"), assistant("Checking.", "Look up.", CALLS), tool("C", "c"), tool("A", "a"), tool("B", "b"), assistant("Done.", "Sum.")],
        TOOLS,
    ),
    "results by id field": ([user("q"), assistant("", None, CALLS), tool("B", id="b"), tool("A", id="a")], TOOLS),
    "results not all matched": ([user("q"), assistant("", None, CALLS), tool("B", "b"), tool("Z", "zz"), tool("A", "a")], TOOLS),
    "results with a repeated id": ([user("q"), assistant("", None, CALLS), tool("B", "b"), tool("A", "a"), tool("A2", "a")], TOOLS),
    "results without ids": ([user("q"), assistant("", None, CALLS), tool("1"), tool("2")], TOOLS),
    "calls without ids": (
        [user("q"), assistant("", None, [call("now", {}), call("now", {}, "b")]), tool("B", "b"), tool("A", "a")],
        TOOLS,
    ),
    "list tool content": ([user("q"), assistant("", None, CALLS[:1]), tool([{"type": "text", "text": "x"}, {"type": "text", "text": "y"}], "a")], TOOLS),
    "tool loop then user": (
        [user("Time?"), assistant("", "Ask.", [call("now", {}, "n")]), tool("9", "n"), assistant("Nine.", "Done."), user("Thanks")],
        TOOLS,
    ),
    "later system": ([user("Hi"), assistant("Hello", "r"), SYSTEM, user("Why?")], None),
    "non-ASCII": ([user("你好"), assistant("世界", "想")], None),
}
SETTINGS = {
    "default": {},
    "low": {"reasoning_effort": "low"},
    "high": {"reasoning_effort": "high"},
    "max": {"reasoning_effort": "max"},
    "effort None": {"reasoning_effort": None},
    "keep thinking": {"clear_thinking": False},
    "clear thinking": {"clear_thinking": True},
    "thinking on": {"enable_thinking": True},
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


def _official(model, messages, tools, kwargs, add_generation_prompt):
    rendered, _ = render_jinja_template(
        conversations=[copy.deepcopy(messages)],
        tools=copy.deepcopy(tools),
        chat_template=_official_template(model),
        add_generation_prompt=add_generation_prompt,
        **kwargs,
    )
    return rendered[0]


def _ours(messages, tools, kwargs, add_generation_prompt):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a later system message warns
        return Chat("glm-5.3", copy.deepcopy(messages), tools=copy.deepcopy(tools)).prompt(
            add_generation_prompt=add_generation_prompt, **kwargs
        )


@pytest.mark.parametrize("setting", SETTINGS)
@pytest.mark.parametrize("conversation", CONVERSATIONS)
@pytest.mark.parametrize("model", MODELS)
def test_matches_the_official_template(model, conversation, setting):
    """With a generation prompt unless the conversation ends with a reply."""
    messages, tools = CONVERSATIONS[conversation]
    kwargs = SETTINGS[setting]
    add_generation_prompt = messages[-1]["role"] != "assistant"
    assert _ours(messages, tools, kwargs, add_generation_prompt) == _official(
        model, messages, tools, kwargs, add_generation_prompt
    )


@pytest.mark.parametrize("kwargs", [{"reasoning_effort": "medium"}, {"reasoning_effort": "none"}, {"enable_thinking": False}])
def test_arguments_the_official_template_ignores_are_refused(kwargs):
    with pytest.raises(TemplateArgumentError):
        _ours([user("Hi")], None, kwargs, True)


MEDIA = [{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "What?"}]


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "user", "content": MEDIA}],
        [user("q"), assistant("", None, CALLS[:1]), tool([{"type": "tool_reference", "name": "later"}], "a")],
        [user("q"), assistant("", None, CALLS[:2]), tool([{"id": "b", "output": "B"}, {"id": "a", "output": "A"}])],
    ],
    ids=["media", "tool_reference", "several outputs"],
)
def test_unsupported_content_is_refused(messages):
    with pytest.raises(ConversationError):
        _ours(messages, TOOLS, {}, True)


def test_jinja_export_is_refused():
    """No chat_template is shipped (the GLM-5.3 licence is not MIT), and the
    generator cannot write this one."""
    with pytest.raises(NotImplementedError):
        get_template("glm-5.3").jinja_template()
