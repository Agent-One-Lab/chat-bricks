"""ToolResultPolicy's {tool_name} and {index}: which tool a result came from,
and its position since the last assistant message."""

import pytest

from chat_bricks import Chat, ConversationError, Template, ToolCallPolicy, ToolResultPolicy


def toy(**policy):
    fields = dict(tool_result="[{tool_name} {index}]{content}", merge=False)
    fields.update(policy)
    return Template(
        name="toy-result-labels",
        system_template="<s>{system_message}</s>",
        user_template="<u>{content}</u>",
        assistant_template="<a>{content}{tool_calls}</a>",
        generation_prompt="<a>",
        stop_words=["</a>"],
        tool_call_policy=ToolCallPolicy(tool_call="<c {name}>"),
        tool_result_policy=ToolResultPolicy(**fields),
    )


def call(name, call_id=None):
    return {"id": call_id, "function": {"name": name, "arguments": {}}}


def prompt(template, messages):
    return Chat(template, messages).prompt()


def results(text):
    return [piece.split("]")[0] for piece in text.split("[")[1:]]


def test_names_come_from_tool_then_name_then_the_call():
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [call("a"), call("b"), call("c")]},
        {"role": "tool", "content": "1", "tool": "t", "name": "n"},
        {"role": "tool", "content": "2", "name": "n"},
        {"role": "tool", "content": "3"},
    ]
    assert results(prompt(toy(), messages)) == ["t 0", "n 1", "c 2"]


def test_index_start_and_count_since_the_last_assistant_message():
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [call("a"), call("b")]},
        {"role": "tool", "content": "1"},
        {"role": "user", "content": "more"},
        {"role": "tool", "content": "2"},
        {"role": "assistant", "content": "", "tool_calls": [call("c")]},
        {"role": "tool", "content": "3"},
    ]
    assert results(prompt(toy(index_start=1), messages)) == ["a 1", "b 2", "c 1"]


def test_merged_results_are_numbered_in_turn():
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [call("a"), call("b")]},
        {"role": "tool", "content": "1"},
        {"role": "tool", "content": "2"},
    ]
    assert results(prompt(toy(merge=True), messages)) == ["a 0", "b 1"]


def test_a_result_without_a_name_is_refused():
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [call("a")]},
        {"role": "tool", "content": "1"},
        {"role": "tool", "content": "2"},
    ]
    with pytest.raises(ConversationError, match="Tool result 2 .* no tool name"):
        prompt(toy(), messages)


def test_names_are_needed_only_when_written():
    messages = [{"role": "user", "content": "q"}, {"role": "tool", "content": "1"}]
    assert prompt(toy(tool_result="[{index}]{content}"), messages).endswith("[0]1")


def test_jinja_export_refuses_the_labels():
    for tool_result in ("[{tool_name}]{content}", "[{index}]{content}"):
        with pytest.raises(Exception, match="placeholders"):
            toy(tool_result=tool_result).jinja_template()
