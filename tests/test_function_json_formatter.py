"""FunctionJsonFormatter: each tool's function object as JSON, without some
keys, deferred tools left out (GLM-5.3)."""

import json

import pytest

from chat_bricks import Chat, ConversationError, FunctionJsonFormatter, Template, ToolPolicy

A = {"type": "function", "function": {"name": "a", "description": "é", "parameters": {"type": "object"}, "strict": True}}
DEFERRED = {"type": "function", "function": {"name": "b", "defer_loading": True, "parameters": {}}}
OUTER_DEFERRED = {"type": "function", "defer_loading": True, "function": {"name": "c", "parameters": {}, "defer_loading": False}}
PLAIN = {"name": "plain", "parameters": {}, "strict": False, "x": 1}


def test_writes_each_function_object_followed_by_a_newline():
    text = FunctionJsonFormatter().format([A, PLAIN])
    assert text == (
        json.dumps({"name": "a", "description": "é", "parameters": {"type": "object"}}, ensure_ascii=False) + "\n"
        + json.dumps({"name": "plain", "parameters": {}, "x": 1}) + "\n"
    )


def test_deferred_tools_are_left_out():
    assert FunctionJsonFormatter().format([DEFERRED]) == ""
    # Only the function object's defer_loading counts
    assert FunctionJsonFormatter().format([OUTER_DEFERRED]) == '{"name": "c", "parameters": {}}\n'


def test_options():
    formatter = FunctionJsonFormatter(drop_keys=(), skip_deferred=False, ensure_ascii=True, tool_suffix="|")
    assert formatter.format([A, DEFERRED]) == (
        json.dumps(A["function"]) + "|" + json.dumps(DEFERRED["function"]) + "|"
    )


def test_a_tool_that_is_not_a_dict_is_refused():
    with pytest.raises(ValueError, match="must be a dict"):
        FunctionJsonFormatter().format([{"function": "x"}])


def test_in_a_template_an_all_deferred_list_is_still_written():
    template = Template(
        name="toy-function-json",
        system_template="{tools}<s>{system_message}",
        default_system_template="{tools}",
        tools_template="<tools>\n{tools}</tools>",
        user_template="<u>{content}",
        assistant_template="<a>{content}",
        stop_words=["<u>"],
        tool_policy=ToolPolicy(formatter=FunctionJsonFormatter()),
    )
    messages = [{"role": "user", "content": "q"}]
    assert Chat(template, messages, tools=[DEFERRED]).prompt() == "<tools>\n</tools><u>q"
    assert Chat(template, messages, tools=[A, DEFERRED]).prompt() == (
        '<tools>\n{"name": "a", "description": "é", "parameters": {"type": "object"}}\n</tools><u>q'
    )


@pytest.mark.parametrize("tool", [PLAIN, {"type": "function", "function": "f"}])
def test_require_function(tool):
    with pytest.raises(ConversationError, match="must have a 'function' object"):
        FunctionJsonFormatter(require_function=True).format([A, tool])
    assert FunctionJsonFormatter(require_function=True).format([A]) == FunctionJsonFormatter().format([A])
